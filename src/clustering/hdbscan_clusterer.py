"""Patent clustering and centroid computation.

HDBSCAN works on density, and in 384 dimensions a small set of patents on one
topic has no dense regions: most patents end up as noise. So the embeddings are
first reduced to a few dimensions with PCA. If HDBSCAN still finds no groups,
hierarchical clustering is used instead.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from embeddings.embedding_engine import EMBEDDING_DIM

logger = logging.getLogger(__name__)

PCA_DIMENSIONS = 10
MAX_NOISE_RATIO = 0.6


def select_hdbscan_params(n_patents: int) -> dict:
    """Select HDBSCAN parameters based on dataset size.

    Returns:
        Dict with min_cluster_size and min_samples.
    """
    if n_patents < 80:
        return {"min_cluster_size": 3, "min_samples": 2}
    elif n_patents < 150:
        return {"min_cluster_size": 4, "min_samples": 2}
    else:
        return {"min_cluster_size": 5, "min_samples": 3}


def _reduce_dimensions(embeddings: np.ndarray) -> np.ndarray:
    """Project onto the main directions of variation, scaled to unit length."""
    from sklearn.decomposition import PCA

    n_components = min(PCA_DIMENSIONS, len(embeddings) - 1)
    reduced = PCA(n_components=n_components, random_state=0).fit_transform(embeddings)
    norms = np.linalg.norm(reduced, axis=1, keepdims=True)
    return np.ascontiguousarray(reduced / np.where(norms == 0, 1, norms))


def _hierarchical_clustering(points: np.ndarray) -> Optional[np.ndarray]:
    """Try several cluster counts and return the best separated result."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    best_score, best_labels = -1.0, None
    for k in range(2, max(2, min(8, len(points) // 3)) + 1):
        if k >= len(points):
            break
        labels = AgglomerativeClustering(n_clusters=k).fit_predict(points)
        score = silhouette_score(points, labels)
        if score > best_score:
            best_score, best_labels = score, labels
    return best_labels


def run_clustering(
    embeddings: np.ndarray,
    params: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Cluster patent embeddings.

    Args:
        embeddings: 2D numpy array of shape (n_patents, EMBEDDING_DIM).
        params: Optional HDBSCAN params. Auto-selected if None.

    Returns:
        (labels, probabilities, params_used) where:
        - labels: array of cluster IDs (-1 = noise)
        - probabilities: cluster membership confidence
        - params_used: the method and parameters that were used

    Raises:
        ValueError: If embeddings array has wrong shape/dimension.
    """
    assert embeddings.ndim == 2, (
        f"Expected 2D array (n_patents, {EMBEDDING_DIM}), "
        f"got shape {embeddings.shape}"
    )
    assert embeddings.shape[1] == EMBEDDING_DIM, (
        f"Wrong embedding dimension: {embeddings.shape[1]} != {EMBEDDING_DIM}"
    )

    import hdbscan

    from observability.metrics import compute_clustering_metrics
    from observability.tracer import log_score, trace_span

    n_patents = len(embeddings)
    if params is None:
        params = select_hdbscan_params(n_patents)

    with trace_span("HDBSCAN.run_clustering", metadata={"n_patents": n_patents, "initial_params": params}):
        points = _reduce_dimensions(embeddings.astype(np.float64))

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=params["min_cluster_size"],
            min_samples=params["min_samples"],
            metric="euclidean",
            cluster_selection_method="eom",
            core_dist_n_jobs=1,
            algorithm="generic",
        )
        labels = clusterer.fit_predict(points)
        probabilities = clusterer.probabilities_
        params_used = {"method": "hdbscan", **params}

        n_clusters = len(set(labels) - {-1})
        noise_ratio = float((labels == -1).mean())
        logger.info("HDBSCAN: %d clusters, %.0f%% noise", n_clusters, noise_ratio * 100)

        if n_clusters < 2 or noise_ratio > MAX_NOISE_RATIO:
            fallback = _hierarchical_clustering(points)
            if fallback is not None:
                labels, probabilities = fallback, np.ones(n_patents)
                params_used = {
                    "method": "hierarchical", "n_clusters": len(set(fallback)),
                }
                logger.info("Used hierarchical clustering instead: %s", params_used)

        metrics = compute_clustering_metrics(embeddings, labels)
        log_score("silhouette_score", metrics["silhouette_score"], comment="Cluster separation")
        log_score("noise_ratio", metrics["noise_ratio"], comment="Percentage of outlier patents")
        log_score("cluster_count", metrics["cluster_count"], comment="Total thematic clusters")

        return labels, probabilities, params_used


def compute_centroids(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> dict[int, np.ndarray]:
    """Compute cluster centroids (mean embedding per cluster).

    Excludes noise points (label == -1).

    Returns:
        {cluster_id: centroid_embedding} dict.
    """
    centroids = {}
    for cluster_id in set(labels):
        if cluster_id == -1:
            continue
        mask = labels == cluster_id
        cluster_embeddings = embeddings[mask]
        centroids[int(cluster_id)] = cluster_embeddings.mean(axis=0)
    return centroids


def find_centroid_patents(
    embeddings: np.ndarray,
    labels: np.ndarray,
    patent_ids: list[str],
    cluster_id: int,
    n: int = 3,
) -> list[str]:
    """Find the N patents closest to the centroid of a cluster.

    Args:
        embeddings: All patent embeddings.
        labels: Cluster labels for each patent.
        patent_ids: DB UUIDs corresponding to each embedding.
        cluster_id: Cluster to find central patents for.
        n: Number of central patents to return.

    Returns:
        List of patent_id strings closest to the centroid.
    """
    mask = labels == cluster_id
    cluster_embeddings = embeddings[mask]
    cluster_ids = [patent_ids[i] for i, m in enumerate(mask) if m]

    if len(cluster_ids) == 0:
        return []

    centroid = cluster_embeddings.mean(axis=0)
    distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
    sorted_indices = np.argsort(distances)[:n]

    return [cluster_ids[i] for i in sorted_indices]


def compute_intra_cluster_similarity(
    embeddings: np.ndarray,
    labels: np.ndarray,
    cluster_id: int,
) -> float:
    """Compute average cosine similarity between all pairs in a cluster.

    For large clusters (> 50), samples 50 random pairs.

    Returns:
        Average cosine similarity [0, 1].
    """
    mask = labels == cluster_id
    cluster_embeddings = embeddings[mask]
    n = len(cluster_embeddings)

    if n < 2:
        return 1.0

    # Normalize for cosine similarity
    norms = np.linalg.norm(cluster_embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normalized = cluster_embeddings / norms

    if n <= 50:
        # All pairs
        sim_matrix = normalized @ normalized.T
        # Extract upper triangle (excluding diagonal)
        upper_indices = np.triu_indices(n, k=1)
        similarities = sim_matrix[upper_indices]
    else:
        # Sample 50 random pairs
        rng = np.random.default_rng(42)
        idx1 = rng.integers(0, n, size=50)
        idx2 = rng.integers(0, n, size=50)
        # Avoid same-index pairs
        idx2 = np.where(idx1 == idx2, (idx2 + 1) % n, idx2)
        similarities = np.sum(normalized[idx1] * normalized[idx2], axis=1)

    return float(np.mean(similarities))
