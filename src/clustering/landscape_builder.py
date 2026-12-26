"""Landscape builder — orchestrates embed → cluster → label pipeline.

Full flow:
1. Load patents from DB
2. Prepare texts and embed via sentence-transformers
3. Store the embeddings in Qdrant
4. Cluster
5. Label each cluster by the words that set it apart
6. Return LandscapeMap
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from clustering.hdbscan_clusterer import (
    compute_intra_cluster_similarity,
    find_centroid_patents,
    run_clustering,
)
from embeddings import qdrant_store
from embeddings.embedding_engine import encode_texts
from embeddings.text_preparer import batch_prepare_patents
from models.landscape import LANDSCAPE_VERSION, ClusterInfo, LandscapeMap

logger = logging.getLogger(__name__)


class InsufficientPatentsError(Exception):
    """Not enough patents to build a landscape."""


class ClusteringFailedError(Exception):
    """HDBSCAN clustering failed after retries."""


# Words that say nothing about a cluster's topic
_STOP_WORDS = set("""
a an the and or of for in to with on by at from is are was were be been has have
had do does did will would shall should may might can could not no its it this that
these those using based method methods system systems apparatus device devices
process thereof same use used comprising including wherein said one more via
preparation application invention program medium computer product storage
""".split())


def _label_clusters(texts_by_cluster: dict[int, list[str]]) -> dict[int, str]:
    """Label each cluster with the words that set it apart from the others.

    A word scores high when it is in many of the cluster's titles and few of
    the titles elsewhere. Words common to all patents would not tell clusters
    apart, e.g. "battery" in a battery landscape.
    """
    def words(text: str) -> set[str]:
        return set(re.findall(r"[a-z]{3,}", text.lower())) - _STOP_WORDS

    counts = {
        cluster_id: Counter(word for text in texts for word in words(text))
        for cluster_id, texts in texts_by_cluster.items()
    }
    total = sum(counts.values(), Counter())
    n_texts = sum(len(texts) for texts in texts_by_cluster.values())

    labels = {}
    for cluster_id, texts in texts_by_cluster.items():
        size, others = len(texts), n_texts - len(texts)

        def score(word: str) -> float:
            inside = counts[cluster_id][word] / size
            outside = (total[word] - counts[cluster_id][word]) / others if others else 0
            return inside * (inside - outside)

        ranked = sorted(counts[cluster_id], key=lambda word: (-score(word), word))
        labels[cluster_id] = " ".join(ranked[:4]) or f"cluster {cluster_id}"
    return labels


async def build_landscape(
    session_id: str,
    db: AsyncSession,
) -> LandscapeMap:
    """Orchestrate the full embedding → clustering → labeling pipeline.

    Args:
        session_id: UUID of the analysis session.
        db: Async database session.

    Returns:
        Complete LandscapeMap with clusters and metadata.
    """
    from db.repositories import patent_repo

    # Step 1 — Load patents
    all_patents = await patent_repo.get_patents_for_session(db, session_id)

    # Without a title or abstract there is nothing to compare
    patents = [p for p in all_patents if p.title or p.abstract]
    if len(patents) < len(all_patents):
        logger.warning(
            "Skipping %d patents that have no title or abstract",
            len(all_patents) - len(patents),
        )

    if len(patents) < 5:
        raise InsufficientPatentsError(
            f"Need at least 5 patents to build landscape. "
            f"Found {len(patents)}. Run search_prior_art first."
        )

    logger.info("Building landscape for session %s (%d patents)",
                session_id, len(patents))

    # Step 2 — Prepare texts and embed
    texts = batch_prepare_patents(patents)
    embeddings = await encode_texts(texts)

    # Step 3 — Upsert to Qdrant
    patent_db_ids = [str(p.id) for p in patents]
    payloads = [
        {
            "patent_id": p.patent_id,
            "title": (p.title or "")[:200],
            "abstract": (p.abstract or "")[:512],
            "ipc_codes": p.ipc_codes or [],
            "source": p.source or "",
        }
        for p in patents
    ]
    await qdrant_store.upsert_patent_embeddings(patent_db_ids, embeddings, payloads)

    # Step 4 — Cluster
    all_ids, all_embeddings = patent_db_ids, embeddings
    labels, probabilities, params_used = run_clustering(all_embeddings)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_count = int((labels == -1).sum())

    # Step 5 — Describe each cluster, largest first
    clusters: list[ClusterInfo] = []
    cluster_ids_to_label = sorted(
        [cid for cid in set(labels) if cid != -1],
        key=lambda cid: int((labels == cid).sum()),
        reverse=True,
    )

    # Build a map from DB UUID → patent record for title lookups
    id_to_patent = {}
    for p in patents:
        id_to_patent[str(p.id)] = p

    cluster_labels = _label_clusters({
        int(cluster_id): [
            id_to_patent[db_id].title or id_to_patent[db_id].abstract
            for db_id, label in zip(all_ids, labels) if label == cluster_id
        ]
        for cluster_id in cluster_ids_to_label
    })

    for cluster_id in cluster_ids_to_label:
        mask = labels == cluster_id
        patent_count = int(mask.sum())

        # Find centroid patents
        centroid_ids = find_centroid_patents(
            all_embeddings, labels, all_ids, cluster_id, n=3
        )
        centroid_titles = []
        centroid_patent_ids = []
        for db_id in centroid_ids:
            patent = id_to_patent.get(db_id)
            if patent:
                centroid_titles.append(patent.title or "")
                centroid_patent_ids.append(patent.patent_id)

        # Compute intra-cluster similarity
        avg_sim = compute_intra_cluster_similarity(
            all_embeddings, labels, cluster_id
        )

        label = cluster_labels[int(cluster_id)]

        clusters.append(ClusterInfo(
            cluster_id=int(cluster_id),
            label=label,
            technical_domain=label,
            patent_count=patent_count,
            centroid_patent_ids=centroid_patent_ids,
            avg_internal_similarity=round(avg_sim, 4),
            representative_titles=centroid_titles[:3],
        ))

    # Step 6 — Update patent records with cluster assignments
    for i, db_id in enumerate(all_ids):
        cluster_id_val = int(labels[i])
        cluster_label = None
        if cluster_id_val != -1:
            for c in clusters:
                if c.cluster_id == cluster_id_val:
                    cluster_label = c.label
                    break

        try:
            await patent_repo.update_patent_embedding_metadata(
                db, db_id,
                abstract_similarity=1.0,
                cluster_id=cluster_id_val,
                cluster_label=cluster_label,
            )
        except Exception as e:
            logger.warning("Failed to update patent %s metadata: %s", db_id, e)

    # Step 7 — Build and return LandscapeMap
    landscape = LandscapeMap(
        session_id=session_id,
        total_patents_embedded=len(all_ids),
        n_clusters=n_clusters,
        noise_patent_count=noise_count,
        clusters=clusters,
        embedding_model="all-MiniLM-L6-v2",
        hdbscan_params={
            **params_used,
            "version": LANDSCAPE_VERSION,
            # Kept with this landscape, because other analyses can share a
            # patent and place it in a different cluster
            "assignments": {
                db_id: int(label) for db_id, label in zip(all_ids, labels)
            },
        },
        created_at=datetime.now(timezone.utc),
    )

    logger.info(
        "Landscape built: %d patents, %d clusters, %d noise",
        landscape.total_patents_embedded,
        landscape.n_clusters,
        landscape.noise_patent_count,
    )

    return landscape
