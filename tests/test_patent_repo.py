"""Tests for the patent repository using in-memory SQLite."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from sqlalchemy import select

from db.connection import get_db_session, init_db, reset_db
from db.models import PatentRecord
from db.repositories import patent_repo
from models.patent import Patent, PatentSource


@pytest.fixture(autouse=True)
async def setup_test_db():
    reset_db()
    with patch.dict(os.environ, {"DATABASE_URL": "sqlite+aiosqlite:///:memory:"}):
        await init_db()
        yield
    reset_db()


def _patent(title="", abstract=""):
    return Patent(
        patent_id="EP-1", title=title, abstract=abstract, source=PatentSource.EPO
    )


async def _save_then_save_again(first, second):
    async with get_db_session() as db:
        await patent_repo.upsert_patents(db, [first])
        counts = await patent_repo.upsert_patents(db, [second])
        record = (await db.execute(select(PatentRecord))).scalars().one()
        return counts, record.title, record.abstract


async def test_blank_record_is_filled_in():
    result = await _save_then_save_again(_patent(), _patent("Title", "Abstract"))
    assert result == ((0, 1), "Title", "Abstract")


async def test_existing_text_is_not_overwritten():
    result = await _save_then_save_again(_patent("Old", "Old text"), _patent("New", "New text"))
    assert result == ((0, 1), "Old", "Old text")
