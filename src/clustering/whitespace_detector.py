"""White-space detector — finds patentable gaps in the landscape.

Compares paper claims against the patent landscape to find regions
where claims have no dense prior art coverage.
"""

from __future__ import annotations

import logging
import os
import uuid

import numpy as np

from embeddings import qdrant_store
from embeddings.embedding_engine import encode_single
from embeddings.text_preparer import prepare_claim_text
from models.landscape import (
    ClusterInfo,
    LandscapeMap,
    WhitespaceOpportunity,
)

logger = logging.getLogger(__name__)

# Scale for the novelty score, measured with this embedding model on 892 patents
# in 10 fields. The closest patent had a similarity of about 0.77 when the
# invention itself was in the landscape, 0.57 when only related patents were,
# and 0.20 when the landscape was about another field.
SAME_INVENTION_SIMILARITY = 0.85
UNRELATED_SIMILARITY = 0.20

# Below this, the search probably missed the topic
WEAK_EVIDENCE_SIMILARITY = 0.30

NOVELTY_THRESHOLD = float(os.environ.get("NOVELTY_THRESHOLD", "0.5"))
K_NEAREST = int(os.environ.get("K_NEAREST_PATENTS", "10"))


def compute_novelty_score(closest_similarity: float) -> float:
    """Score how far a claim is from the closest patent, from 0.0 to 1.0.

    Only the closest patent counts: one patent describing the same thing is
    enough to make a claim not novel, however different the others are.
    """
    scale = SAME_INVENTION_SIMILARITY - UNRELATED_SIMILARITY
    score = (SAME_INVENTION_SIMILARITY - closest_similarity) / scale
    return round(min(max(score, 0.0), 1.0), 4)


def find_nearest_centroid(
    claim_embedding: np.ndarray,
    centroids: dict[int, np.ndarray],
) -> tuple[int, float]:
    """Find the nearest cluster centroid to a claim embedding.

    Args:
        claim_embedding: Embedding vector of shape (384,).
        centroids: {cluster_id: centroid_embedding} dict.

    Returns:
        (cluster_id, euclidean_distance). (-1, 999.0) if no centroids.
    """
    if not centroids:
        return -1, 999.0

    best_id = -1
    best_dist = 999.0

    for cid, centroid in centroids.items():
        dist = float(np.linalg.norm(claim_embedding - centroid))
        if dist < best_dist:
            best_dist = dist
            best_id = cid

    return best_id, best_dist


async def detect_whitespace(
    session_id: str,
    landscape: LandscapeMap,
    claims: list,
    centroids: dict[int, np.ndarray],
    patent_db_ids: list[str],
) -> list[WhitespaceOpportunity]:
    """Detect white-space opportunities by comparing claims vs landscape.

    For each claim, find the closest patents, score the claim's novelty by the
    closest one, and find the nearest cluster.

    Args:
        session_id: UUID of the session.
        landscape: The built LandscapeMap.
        claims: List of ExtractedClaim ORM objects.
        centroids: Cluster centroids.
        patent_db_ids: Patents to compare against.

    Returns:
        One WhitespaceOpportunity per claim, sorted by novelty_score desc.
    """
    cluster_label_map = {c.cluster_id: c.label for c in landscape.clusters}
    opportunities: list[WhitespaceOpportunity] = []

    for claim in claims:
        claim_text = getattr(claim, "claim_text", "")
        claim_type = getattr(claim, "claim_type", "method")
        # Step 1 — Embed
        prepared = prepare_claim_text(claim)
        claim_embedding = await encode_single(prepared)

        # Step 2 — Search neighbors
        neighbors = await qdrant_store.search_similar(
            claim_embedding, patent_db_ids, k=K_NEAREST,
        )
        if not neighbors:
            raise ValueError("There are no patents to compare the claims with")

        # Step 3 — Similarity and novelty
        closest_similarity = max(n.score for n in neighbors)
        avg_similarity = sum(n.score for n in neighbors) / len(neighbors)
        novelty_score = compute_novelty_score(closest_similarity)

        # Step 4 — Nearest centroid
        nearest_cid, nearest_dist = find_nearest_centroid(
            claim_embedding, centroids
        )
        nearest_label = cluster_label_map.get(nearest_cid, "none")

        # Step 5 — Nearest patents
        nearest_patent_ids = [
            n.payload.get("patent_id", "") for n in neighbors[:3]
        ]
        nearest_patent_titles = [
            n.payload.get("title", "") for n in neighbors[:3]
        ]

        # Novelty assessment is delegated to the host LLM.
        # The LLM will call save_whitespace with assessments.
        gemini_assessment = ""
        gemini_confidence = 0.0
        recommended_scope = "medium"
        ipc_codes = []

        opportunity = WhitespaceOpportunity(
            opportunity_id=str(uuid.uuid4()),
            claim_text=claim_text,
            claim_type=claim_type,
            novelty_score=novelty_score,
            closest_similarity=round(closest_similarity, 4),
            weak_evidence=closest_similarity < WEAK_EVIDENCE_SIMILARITY,
            avg_neighbor_similarity=round(avg_similarity, 4),
            nearest_cluster_label=nearest_label,
            nearest_cluster_distance=round(nearest_dist, 4),
            nearest_patents=nearest_patent_ids,
            nearest_patent_titles=nearest_patent_titles,
            gemini_novelty_assessment=gemini_assessment,
            gemini_confidence=gemini_confidence,
            ipc_whitespace_codes=ipc_codes,
            recommended_claim_scope=recommended_scope,
            is_whitespace=novelty_score >= NOVELTY_THRESHOLD,
        )
        opportunities.append(opportunity)

    from observability.tracer import trace_span, log_score

    with trace_span("WhitespaceDetector.detect_whitespace", metadata={"claims_count": len(claims), "session_id": session_id}):
        # Sort by novelty score descending
        opportunities.sort(key=lambda o: o.novelty_score, reverse=True)

        whitespace_count = sum(1 for o in opportunities if o.is_whitespace)
        avg_novelty = sum(o.novelty_score for o in opportunities) / len(opportunities) if opportunities else 0.0

        log_score("whitespace_opportunity_count", float(whitespace_count), comment="Number of identified whitespace opportunities")
        log_score("avg_claim_novelty_score", float(round(avg_novelty, 4)), comment="Average calculated novelty score")

        logger.info(
            "White-space detection: %d claims analyzed, %d opportunities found",
            len(claims),
            whitespace_count,
        )

        return opportunities
