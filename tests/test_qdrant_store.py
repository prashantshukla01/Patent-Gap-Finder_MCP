"""Tests for qdrant_store — mock AsyncQdrantClient."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from types import SimpleNamespace

import numpy as np
import pytest


def _mock_qdrant_client():
    """Create a mock AsyncQdrantClient."""
    client = AsyncMock()
    # get_collections returns an object with .collections list
    collections_result = MagicMock()
    collections_result.collections = []
    client.get_collections.return_value = collections_result
    return client


class TestEnsureCollectionExists:
    async def test_creates_collection_when_missing(self):
        import embeddings.qdrant_store as mod
        old = mod._client_instance
        mock_client = _mock_qdrant_client()
        mod._client_instance = mock_client

        try:
            await mod.ensure_collection_exists()
            mock_client.create_collection.assert_called_once()
        finally:
            mod._client_instance = old

    async def test_idempotent_when_exists(self):
        import embeddings.qdrant_store as mod
        old = mod._client_instance
        mock_client = _mock_qdrant_client()

        # Simulate collection already exists
        existing = MagicMock()
        existing.name = "patents"
        mock_client.get_collections.return_value.collections = [existing]
        mod._client_instance = mock_client

        try:
            await mod.ensure_collection_exists()
            mock_client.create_collection.assert_not_called()
        finally:
            mod._client_instance = old


class TestUpsertPatentEmbeddings:
    async def test_upserts_correct_count(self):
        import embeddings.qdrant_store as mod
        old = mod._client_instance
        mock_client = _mock_qdrant_client()
        mod._client_instance = mock_client

        try:
            ids = ["id-1", "id-2", "id-3"]
            embeddings = np.random.rand(3, 384).astype(np.float32)
            payloads = [{"patent_id": f"US-{i}"} for i in range(3)]

            count = await mod.upsert_patent_embeddings(ids, embeddings, payloads)
            assert count == 3
            mock_client.upsert.assert_called_once()
        finally:
            mod._client_instance = old

    async def test_batches_at_500(self):
        import embeddings.qdrant_store as mod
        old = mod._client_instance
        mock_client = _mock_qdrant_client()
        mod._client_instance = mock_client

        try:
            n = 600
            ids = [f"id-{i}" for i in range(n)]
            embeddings = np.random.rand(n, 384).astype(np.float32)
            payloads = [{"patent_id": f"US-{i}"} for i in range(n)]

            count = await mod.upsert_patent_embeddings(ids, embeddings, payloads)
            assert count == 600
            assert mock_client.upsert.call_count == 2  # 500 + 100
        finally:
            mod._client_instance = old


@pytest.fixture
def client():
    import embeddings.qdrant_store as mod

    with patch.object(mod, "_client_instance", _mock_qdrant_client()):
        yield mod._client_instance


class TestSearchSimilar:
    async def test_only_searches_the_given_patents(self, client):
        from embeddings.qdrant_store import search_similar

        client.query_points.return_value.points = ["hit"]
        assert await search_similar(np.zeros(384), ["id-1", "id-2"], k=5) == ["hit"]
        kwargs = client.query_points.call_args.kwargs
        assert kwargs["limit"] == 5
        assert kwargs["query_filter"].must[0].has_id == ["id-1", "id-2"]

    async def test_failure_is_not_reported_as_no_similar_patents(self, client):
        from embeddings.qdrant_store import search_similar

        client.query_points.side_effect = ConnectionError("down")
        with pytest.raises(ConnectionError):
            await search_similar(np.zeros(384), ["id-1"])


class TestGetEmbeddings:
    async def test_ids_and_vectors_stay_aligned(self, client):
        from embeddings.qdrant_store import get_embeddings

        client.retrieve.return_value = [
            MagicMock(id="b", vector=[0.2] * 384), MagicMock(id="a", vector=[0.1] * 384),
        ]
        ids, vectors = await get_embeddings(["a", "b", "missing"])
        assert ids == ["b", "a"]
        assert vectors.shape == (2, 384)
        assert vectors[0][0] == pytest.approx(0.2)

    async def test_empty_result(self, client):
        from embeddings.qdrant_store import get_embeddings

        client.retrieve.return_value = []
        ids, vectors = await get_embeddings(["a"])
        assert ids == []
        assert vectors.shape == (0, 384)
