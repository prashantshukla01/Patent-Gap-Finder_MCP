"""Tests for building landscapes and saving opportunities."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from clustering.landscape_builder import _label_clusters, build_landscape
from db.connection import get_db_session, init_db, reset_db
from db.repositories import landscape_repo, session_repo
from models.landscape import LANDSCAPE_VERSION, WhitespaceOpportunity


def test_labels_use_what_sets_clusters_apart():
    labels = _label_clusters({
        0: ["Battery electrolyte additive", "Solid electrolyte for a battery"],
        1: ["Battery cooling plate", "Cooling of a battery module"],
    })
    assert labels[0].split()[0] == "electrolyte"
    assert labels[1].split()[0] == "cooling"


def test_label_without_usable_words():
    assert _label_clusters({3: ["\u96fb\u6c60"]}) == {3: "cluster 3"}


async def test_landscape_keeps_its_own_assignments():
    patents = [
        SimpleNamespace(id=f"p{i}", patent_id=f"US-{i}", title=f"Topic {i % 2}",
                        abstract="text", ipc_codes=[], source="epo")
        for i in range(12)
    ] + [SimpleNamespace(id="blank", patent_id="US-x", title="", abstract="")]
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(2, 384))
    vectors = np.array([centers[i % 2] + 0.3 * rng.normal(size=384) for i in range(12)])

    with patch("db.repositories.patent_repo.get_patents_for_session",
               AsyncMock(return_value=patents)), \
            patch("db.repositories.patent_repo.update_patent_embedding_metadata", AsyncMock()), \
            patch("clustering.landscape_builder.encode_texts", AsyncMock(return_value=vectors)), \
            patch("clustering.landscape_builder.qdrant_store", AsyncMock()):
        landscape = await build_landscape("sess", AsyncMock())

    params = landscape.hdbscan_params
    assert params["version"] == LANDSCAPE_VERSION
    assert set(params["assignments"]) == {f"p{i}" for i in range(12)}
    assert landscape.n_clusters == 2
    assert params["assignments"]["p0"] != params["assignments"]["p1"]


@pytest.fixture
async def test_db():
    reset_db()
    with patch.dict(os.environ, {"DATABASE_URL": "sqlite+aiosqlite:///:memory:"}):
        await init_db()
        yield
    reset_db()


async def test_rerun_updates_scores_and_keeps_the_assessment(test_db):
    def opportunity(new_id, score):
        return WhitespaceOpportunity(opportunity_id=new_id, claim_text="Claim", novelty_score=score)

    async with get_db_session() as db:
        session = await session_repo.create_session(db, {"paper_title": "Paper"})
        job = await landscape_repo.create_landscape_job(db, session.id)

        first = opportunity("00000000-0000-0000-0000-000000000001", 0.9)
        await landscape_repo.create_whitespace_opportunities(db, session.id, job.id, [first])
        await landscape_repo.update_whitespace_assessment(
            db, first.opportunity_id, {"gemini_assessment": "Looks new"}
        )
        second = opportunity("00000000-0000-0000-0000-000000000002", 0.2)
        await landscape_repo.create_whitespace_opportunities(db, session.id, job.id, [second])

        [saved] = await landscape_repo.get_whitespace_opportunities(db, session.id)
        assert str(saved.id) == str(first.opportunity_id) == str(second.opportunity_id)
        assert saved.novelty_score == 0.2
        assert saved.gemini_assessment == "Looks new"
