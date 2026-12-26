"""Tests for whitespace_detector — scoring, thresholds, centroids."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from clustering.whitespace_detector import (
    compute_novelty_score,
    detect_whitespace,
    find_nearest_centroid,
)
from models.landscape import ClusterInfo, LandscapeMap


def _make_claim(text="test claim", confidence=0.8, claim_type="method"):
    return SimpleNamespace(
        id="claim-1",
        claim_text=text,
        claim_type=claim_type,
        confidence=confidence,
        primary_ipc="G06N",
    )


def _make_scored_point(patent_id, title, score, abstract=""):
    sp = MagicMock()
    sp.score = score
    sp.payload = {"patent_id": patent_id, "title": title, "abstract": abstract}
    return sp


def _make_landscape():
    return LandscapeMap(
        session_id="sess-1",
        total_patents_embedded=50,
        n_clusters=2,
        noise_patent_count=5,
        clusters=[
            ClusterInfo(cluster_id=0, label="attention mechanisms", patent_count=25),
            ClusterInfo(cluster_id=1, label="image recognition", patent_count=20),
        ],
    )


class TestFindNearestCentroid:
    def test_returns_nearest(self):
        claim_emb = np.array([1.0, 0.0] + [0.0] * 382, dtype=np.float32)
        centroids = {
            0: np.array([2.0, 0.0] + [0.0] * 382, dtype=np.float32),
            1: np.array([10.0, 0.0] + [0.0] * 382, dtype=np.float32),
        }
        cid, dist = find_nearest_centroid(claim_emb, centroids)
        assert cid == 0
        assert abs(dist - 1.0) < 1e-5

    def test_empty_centroids(self):
        claim_emb = np.array([1.0] + [0.0] * 383, dtype=np.float32)
        cid, dist = find_nearest_centroid(claim_emb, {})
        assert cid == -1
        assert dist == 999.0


class TestNoveltyScore:
    @pytest.mark.parametrize("similarity, expected", [
        (1.0, 0.0), (0.85, 0.0), (0.525, 0.5), (0.20, 1.0), (-0.1, 1.0),
    ])
    def test_scale(self, similarity, expected):
        assert compute_novelty_score(similarity) == expected


@patch("clustering.whitespace_detector.qdrant_store")
@patch("clustering.whitespace_detector.encode_single", new_callable=AsyncMock)
class TestDetectWhitespace:
    async def _detect(self, mock_encode, mock_qdrant, scores, confidence=0.8):
        mock_encode.return_value = np.array([1.0] + [0.0] * 383, dtype=np.float32)
        mock_qdrant.search_similar = AsyncMock(return_value=[
            _make_scored_point(f"US-{i}", f"Patent {i}", score)
            for i, score in enumerate(scores)
        ])
        centroids = {0: np.zeros(384), 1: np.array([0.9] + [0.0] * 383)}
        [result] = await detect_whitespace(
            "sess-1", _make_landscape(), [_make_claim(confidence=confidence)],
            centroids, ["id-1"],
        )
        return result

    async def test_no_similar_patent_is_whitespace(self, mock_encode, mock_qdrant):
        result = await self._detect(mock_encode, mock_qdrant, [0.4, 0.35])
        assert result.is_whitespace is True
        assert result.weak_evidence is False
        assert result.novelty_score == pytest.approx(0.6923, abs=1e-4)
        assert result.nearest_cluster_label == "image recognition"
        assert result.nearest_patents == ["US-0", "US-1"]

    async def test_one_close_patent_is_enough(self, mock_encode, mock_qdrant):
        """The other patents must not average it away."""
        result = await self._detect(mock_encode, mock_qdrant, [0.9] + [0.1] * 9)
        assert result.novelty_score == 0.0
        assert result.is_whitespace is False

    async def test_extraction_confidence_does_not_matter(self, mock_encode, mock_qdrant):
        low = await self._detect(mock_encode, mock_qdrant, [0.4], confidence=0.1)
        high = await self._detect(mock_encode, mock_qdrant, [0.4], confidence=1.0)
        assert low.novelty_score == high.novelty_score

    async def test_off_topic_landscape_is_flagged(self, mock_encode, mock_qdrant):
        result = await self._detect(mock_encode, mock_qdrant, [0.2, 0.1])
        assert result.weak_evidence is True

    async def test_nothing_to_compare_is_an_error(self, mock_encode, mock_qdrant):
        with pytest.raises(ValueError, match="no patents"):
            await self._detect(mock_encode, mock_qdrant, [])
