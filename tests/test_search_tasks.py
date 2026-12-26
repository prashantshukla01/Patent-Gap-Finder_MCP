"""Tests for the Celery search task."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import db.connection as connection
from cache.redis_client import get_redis_client
from workers.search_tasks import run_patent_search

ARGS = {"session_id": "s", "job_id": "j", "keywords": ["neural"], "ipc_codes": ["G06N"]}


@pytest.fixture(autouse=True)
def clean_connections():
    connection.reset_db()
    with patch.dict(os.environ, {"DATABASE_URL": "sqlite+aiosqlite:///:memory:"}), \
            patch("workers.search_tasks._update_job_status_sync") as mock_status:
        yield mock_status
    connection.reset_db()


@pytest.mark.parametrize("error", [None, RuntimeError("could not save")])
def test_connections_are_not_kept_for_the_next_task(clean_connections, error):
    """Reusing them breaks every search after the first one in a worker process."""
    redis_connection = AsyncMock()

    async def fake_search(**kwargs):
        connection._get_engine()
        get_redis_client()._redis = redis_connection
        if error:
            raise error
        return MagicMock(total_found=3)

    with patch("search.search_coordinator.coordinate_search", fake_search):
        result = run_patent_search.run(**ARGS)

    assert connection._engine is None
    assert get_redis_client()._redis is None
    redis_connection.close.assert_awaited_once()
    expected = "failed" if error else "complete"
    assert result["status"] == expected
    assert clean_connections.call_args.args[:2] == ("j", expected)
