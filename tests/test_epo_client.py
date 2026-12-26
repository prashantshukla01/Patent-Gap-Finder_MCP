"""Tests for EPO OPS client."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from search.epo_client import (
    EPOAuthError,
    EPOClient,
    EPOQuotaError,
)


def _make_epo_client(key="test_key", secret="test_secret"):
    """Create an EPOClient with test credentials."""
    with patch.dict("os.environ", {
        "EPO_CONSUMER_KEY": key,
        "EPO_CONSUMER_SECRET": secret,
    }):
        return EPOClient()


class TestAvailability:
    def test_available_with_credentials(self):
        client = _make_epo_client()
        assert client.is_available()

    def test_unavailable_without_credentials(self):
        client = _make_epo_client(key="", secret="")
        assert not client.is_available()


class TestTokenManagement:
    @patch("httpx.AsyncClient.post")
    async def test_token_fetched_on_first_call(self, mock_post):
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "test_token_123",
            "expires_in": 1200,
        }
        token_response.raise_for_status = MagicMock()
        mock_post.return_value = token_response

        client = _make_epo_client()
        async with httpx.AsyncClient() as http_client:
            token = await client._ensure_token(http_client)
            assert token == "test_token_123"
            assert mock_post.call_count == 1

    @patch("httpx.AsyncClient.post")
    async def test_token_reused_on_second_call(self, mock_post):
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "test_token_123",
            "expires_in": 1200,
        }
        token_response.raise_for_status = MagicMock()
        mock_post.return_value = token_response

        client = _make_epo_client()
        async with httpx.AsyncClient() as http_client:
            await client._ensure_token(http_client)
            await client._ensure_token(http_client)
            # Only fetched once
            assert mock_post.call_count == 1


class TestQueryBuilder:
    def test_pairs_first_then_any_keyword(self):
        pairs, any_keyword = _make_epo_client()._build_queries(
            ["neural network", "attention"], ["G06N 3/08", "G06N 3/04", "G06F 40/30"]
        )
        assert pairs == (
            '((ta all "neural network" AND ta all "attention"))'
            " AND (ic=G06N OR ic=G06F)"
        )
        assert any_keyword == (
            '(ta all "neural network" OR ta all "attention") AND (ic=G06N OR ic=G06F)'
        )

    def test_single_keyword_without_ipc(self):
        assert _make_epo_client()._build_queries(["neural"], []) == ['ta all "neural"']

    def test_ipc_only(self):
        assert _make_epo_client()._build_queries([], ["G06N 3/08"]) == ["ic=G06N"]

    def test_query_size_is_limited(self):
        keywords = [f"term{i}" for i in range(40)]
        pairs, any_keyword = _make_epo_client()._build_queries(keywords, [])
        assert pairs.count(" AND ") == 15  # 6 keywords
        assert any_keyword.count("ta all") == 15

    def test_keywords_cannot_break_the_query(self):
        [query] = _make_epo_client()._build_queries(['a "quoted" (term)'], [])
        assert query == 'ta all "a quoted term"'

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            _make_epo_client()._build_queries([], [])


class TestSearch:
    async def test_missing_credentials_returns_empty(self):
        client = _make_epo_client(key="", secret="")
        result = await client.search(["neural"], ["G06N"])
        assert result == []

    @patch("httpx.AsyncClient.post")
    @patch("httpx.AsyncClient.get")
    async def test_quota_error(self, mock_get, mock_post):
        # Token response
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "token",
            "expires_in": 1200,
        }
        token_response.raise_for_status = MagicMock()
        mock_post.return_value = token_response

        # Search returns 403
        quota_resp = MagicMock()
        quota_resp.status_code = 403
        mock_get.return_value = quota_resp

        client = _make_epo_client()
        with pytest.raises(EPOQuotaError):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.search(["neural"], ["G06N"], max_results=10)


def _document(number="123", title="Neural network", abstract="A method.", **biblio):
    """Build an exchange document shaped like a real EPO search/biblio result."""
    doc = {
        "@country": "EP",
        "@doc-number": number,
        "@kind": "A1",
        "bibliographic-data": {
            "publication-reference": {"document-id": [
                {"@document-id-type": "docdb", "date": {"$": "20250115"}},
            ]},
            **biblio,
        },
    }
    if title:
        doc["bibliographic-data"]["invention-title"] = {"$": title, "@lang": "en"}
    if abstract:
        doc["abstract"] = {"@lang": "en", "p": {"$": abstract}}
    return doc


def _response(documents):
    wrapped = [{"exchange-document": d} for d in documents]
    return {"ops:world-patent-data": {"ops:biblio-search": {"ops:search-result": {
        "exchange-documents": wrapped[0] if len(wrapped) == 1 else wrapped,
    }}}}


class TestParseSearchResponse:
    def test_extracts_text_and_metadata(self):
        doc = _document(**{
            "classifications-ipcr": {"classification-ipcr": [
                {"text": {"$": "G06N   3/   042            A I"}},
                {"text": {"$": "G06N   3/  0475            A I"}},
            ]},
            "parties": {
                "applicants": {"applicant": [
                    {"@data-format": "epodoc", "applicant-name": {"name": {"$": "ACME [US]"}}},
                    {"@data-format": "original", "applicant-name": {"name": {"$": "Acme Inc."}}},
                ]},
                "inventors": {"inventor": {
                    "@data-format": "original",
                    "inventor-name": {"name": {"$": "Doe, Jane"}},
                }},
            },
        })
        [patent] = _make_epo_client()._parse_search_response(_response([doc]))
        assert patent == {
            "country": "EP",
            "doc_number": "123",
            "kind": "A1",
            "publication_number": "EP123A1",
            "title": "Neural network",
            "abstract": "A method.",
            "publication_date": "20250115",
            "applicant": "Acme Inc.",
            "inventors": ["Doe, Jane"],
            "ipc_codes": ["G06N 3/042", "G06N 3/0475"],
        }

    def test_prefers_english_and_joins_paragraphs(self):
        doc = _document()
        doc["bibliographic-data"]["invention-title"] = [
            {"$": "Neuronales Netz", "@lang": "de"},
            {"$": "Neural network", "@lang": "en"},
        ]
        doc["abstract"] = [
            {"@lang": "fr", "p": {"$": "Un procede."}},
            {"@lang": "en", "p": [{"$": "Part one."}, {"$": "Part two."}]},
        ]
        [patent] = _make_epo_client()._parse_search_response(_response([doc]))
        assert patent["title"] == "Neural network"
        assert patent["abstract"] == "Part one. Part two."

    def test_skips_patents_without_text(self):
        docs = [_document("1"), _document("2", title="", abstract="")]
        patents = _make_epo_client()._parse_search_response(_response(docs))
        assert [p["doc_number"] for p in patents] == ["1"]

    def test_empty_response(self):
        assert _make_epo_client()._parse_search_response({}) == []

    async def test_skipped_patents_do_not_stop_paging(self):
        """A full page containing a textless patent must not look like the last page."""
        page_1 = [_document(str(i)) for i in range(49)] + [_document("x", "", "")]
        page_2 = [_document(str(i)) for i in range(100, 110)]
        client = _make_epo_client()
        client._ensure_token = AsyncMock(return_value="token")
        client._search_page = AsyncMock(side_effect=[_response(page_1), _response(page_2)])
        with patch("asyncio.sleep", new_callable=AsyncMock):
            patents = await client.search(["neural"], ["G06N"], max_results=100)
        assert len(patents) == 59

    async def test_second_query_only_fills_remaining_places(self):
        client = _make_epo_client()
        client._ensure_token = AsyncMock(return_value="token")
        client._search_page = AsyncMock(side_effect=[
            _response([_document("1"), _document("2")]),
            _response([_document("2"), _document("3"), _document("4")]),
        ])
        with patch("asyncio.sleep", new_callable=AsyncMock):
            patents = await client.search(["a", "b"], ["G06N"], max_results=3)
        assert [p["doc_number"] for p in patents] == ["1", "2", "3"]

    @patch("httpx.AsyncClient.get")
    async def test_page_range_is_part_of_the_url(self, mock_get):
        """EPO ignores the range header for cached URLs and repeats page 1."""
        mock_get.return_value = MagicMock(status_code=200)
        async with httpx.AsyncClient() as http_client:
            await _make_epo_client()._search_page(http_client, "q", "51-100", "token")
        assert mock_get.call_args.kwargs["params"] == {"q": "q", "Range": "51-100"}
