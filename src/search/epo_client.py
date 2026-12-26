"""Async EPO Open Patent Services (OPS) client.

Handles OAuth 2.0 token management, CQL query construction, and
response parsing.  Gracefully skips when credentials are missing.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
from datetime import datetime, timezone
from itertools import combinations
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

# ── Custom exceptions ────────────────────────────────────────────────


class EPOAuthError(Exception):
    """OAuth token acquisition failed."""


class EPOQuotaError(Exception):
    """EPO weekly data quota exceeded."""


class EPOParseError(Exception):
    """Failed to parse EPO response."""


# ── Client ───────────────────────────────────────────────────────────

AUTH_URL = "https://ops.epo.org/3.2/auth/accesstoken"
# "/biblio" makes each result include its title, abstract, applicant and dates.
# The plain search endpoint returns publication numbers only.
SEARCH_URL = "https://ops.epo.org/3.2/rest-services/published-data/search/biblio"

# EPO rejects queries with too many terms, so keep these small
MAX_KEYWORDS = 15
MAX_PAIR_KEYWORDS = 6
MAX_IPC_PREFIXES = 5

# Rate limit: 10 req/sec → 3 concurrent + 0.35s gap
_semaphore = asyncio.Semaphore(3)


class EPOClient:
    """EPO OPS client with OAuth 2.0 token management."""

    def __init__(self) -> None:
        self._consumer_key = os.environ.get("EPO_CONSUMER_KEY", "")
        self._consumer_secret = os.environ.get("EPO_CONSUMER_SECRET", "")
        self._access_token: Optional[str] = None
        self._token_expires_at: Optional[datetime] = None

    def is_available(self) -> bool:
        """Check whether EPO credentials are configured."""
        return bool(self._consumer_key and self._consumer_secret)

    async def _ensure_token(self, client: httpx.AsyncClient) -> str:
        """Fetch or refresh OAuth token if needed.

        Returns the current access token.
        """
        now = datetime.now(timezone.utc)

        if (
            self._access_token
            and self._token_expires_at
            and (self._token_expires_at - now).total_seconds() > 60
        ):
            return self._access_token

        credentials = base64.b64encode(
            f"{self._consumer_key}:{self._consumer_secret}".encode()
        ).decode()

        try:
            response = await client.post(
                AUTH_URL,
                headers={
                    "Authorization": f"Basic {credentials}",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                data="grant_type=client_credentials",
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise EPOAuthError(f"EPO auth failed: {e.response.status_code}") from e

        token_data = response.json()
        self._access_token = token_data["access_token"]
        expires_in = int(token_data.get("expires_in", 1200))
        self._token_expires_at = now + __import__("datetime").timedelta(seconds=expires_in)
        logger.info("EPO OAuth token acquired (expires in %ds)", expires_in)
        return self._access_token

    def _build_queries(
        self, keywords: list[str], ipc_codes: list[str]
    ) -> list[str]:
        """Build CQL queries, most relevant first.

        EPO sorts by date, not relevance, so relevance has to come from the
        query. A keyword matches when all its words are in the title or abstract.

        1. Patents matching at least two of the main keywords. A single broad
           one, such as "deep learning", matches hundreds of thousands.
        2. Patents matching any keyword, to fill up the remaining places.

        Both are limited to the IPC subclasses (e.g. "G06N"), if given.
        """
        cleaned = [re.sub(r"[^\w\s-]", " ", keyword) for keyword in keywords]
        terms = [
            f'ta all "{" ".join(keyword.split())}"'
            for keyword in dict.fromkeys(cleaned)
            if keyword.strip()
        ][:MAX_KEYWORDS]

        prefixes = list(dict.fromkeys(
            code.split()[0] for code in ipc_codes if code.strip()
        ))[:MAX_IPC_PREFIXES]
        ipc_filter = " OR ".join(f"ic={prefix}" for prefix in prefixes)

        if not terms:
            if not ipc_filter:
                raise ValueError("At least one of keywords or ipc_codes required")
            return [ipc_filter]

        pairs = [
            f"({a} AND {b})" for a, b in combinations(terms[:MAX_PAIR_KEYWORDS], 2)
        ]
        queries = [" OR ".join(group) for group in (pairs, terms) if group]
        if ipc_filter:
            queries = [f"({query}) AND ({ipc_filter})" for query in queries]
        return queries

    async def search(
        self,
        keywords: list[str],
        ipc_codes: list[str],
        max_results: int = 100,
    ) -> list[dict]:
        """Search EPO OPS and return raw patent dicts.

        Args:
            keywords: Search terms for full-text search.
            ipc_codes: IPC codes for filtering.
            max_results: Maximum patents to return.

        Returns:
            List of parsed patent dicts.
        """
        if not self.is_available():
            logger.warning("EPO credentials not configured — skipping EPO search")
            return []

        found: dict[str, dict] = {}  # by publication number, most relevant first

        async with httpx.AsyncClient(timeout=30.0) as client:
            for cql in self._build_queries(keywords, ipc_codes):
                for patent in await self._run_query(client, cql, max_results):
                    found.setdefault(patent["publication_number"], patent)
                if len(found) >= max_results:
                    break

        return list(found.values())[:max_results]

    async def _run_query(
        self, client: httpx.AsyncClient, cql: str, max_results: int
    ) -> list[dict]:
        """Fetch all pages of one query, up to max_results."""
        all_patents: list[dict] = []
        token = await self._ensure_token(client)

        page_start = 1
        page_size = 50

        while page_start <= max_results:
            page_end = min(page_start + page_size - 1, max_results)
            page_range = f"{page_start}-{page_end}"

            async with _semaphore:
                try:
                    response = await self._search_page(
                        client, cql, page_range, token
                    )
                except EPOAuthError:
                    # Token might have expired mid-search — refresh and retry once
                    self._access_token = None
                    token = await self._ensure_token(client)
                    response = await self._search_page(
                        client, cql, page_range, token
                    )
                await asyncio.sleep(0.35)

            documents = self._extract_documents(response)
            patents = self._parse_search_response(response)
            all_patents.extend(patents)
            logger.info(
                "EPO page %s: %d publications (%d without text skipped)",
                page_range, len(patents), len(documents) - len(patents),
            )

            if len(documents) < page_size:
                break
            page_start += page_size

        return all_patents

    async def _search_page(
        self,
        client: httpx.AsyncClient,
        cql: str,
        page_range: str,
        token: str,
    ) -> dict:
        """Execute a single EPO search request."""
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

        response = await client.get(
            SEARCH_URL,
            # Send the range in the URL, not in the X-OPS-Range header: EPO caches
            # by URL, so with the header every page is a copy of the first one.
            params={"q": cql, "Range": page_range},
            headers=headers,
        )

        if response.status_code == 401:
            raise EPOAuthError("Token expired")
        if response.status_code == 403:
            raise EPOQuotaError("EPO weekly data quota exceeded")
        if response.status_code == 404:
            return {}
        response.raise_for_status()

        return response.json()

    @staticmethod
    def _extract_documents(data: dict) -> list[dict]:
        """Return the exchange documents in an EPO search/biblio response."""
        try:
            wrappers = _as_list(
                data["ops:world-patent-data"]["ops:biblio-search"]
                ["ops:search-result"]["exchange-documents"]
            )
        except (KeyError, TypeError):
            return []

        documents: list[dict] = []
        for wrapper in wrappers:
            documents.extend(_as_list(wrapper.get("exchange-document")))
        return documents

    def _parse_search_response(self, data: dict) -> list[dict]:
        """Parse an EPO search/biblio response into patent dicts.

        Patents with neither a title nor an abstract are skipped: they would
        all get the same embedding and distort the landscape.
        """
        patents = []
        for document in self._extract_documents(data):
            try:
                patent = _parse_document(document)
            except Exception as e:
                logger.warning("EPO document parse error: %s", e)
                continue
            if patent:
                patents.append(patent)
        return patents


# ── Response parsing helpers ─────────────────────────────────────────


def _as_list(value) -> list:
    """EPO returns a single item as a dict and several as a list."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _text(value) -> str:
    """Join the text of one or more {"$": "..."} nodes."""
    parts = [
        str(node.get("$", "")) if isinstance(node, dict) else str(node)
        for node in _as_list(value)
    ]
    return " ".join(part.strip() for part in parts if part.strip())


def _prefer_english(value) -> dict:
    """Pick the English version of a title or abstract, else the first one."""
    nodes = _as_list(value)
    for node in nodes:
        if node.get("@lang") == "en":
            return node
    return nodes[0] if nodes else {}


def _party_names(parties: dict, group: str, item: str) -> list[str]:
    """Return applicant or inventor names, without repeating each format."""
    entries = _as_list((parties.get(group) or {}).get(item))
    for data_format in ("original", "epodoc"):
        names = [
            _text((entry.get(f"{item}-name") or {}).get("name")).rstrip(",")
            for entry in entries
            if entry.get("@data-format") == data_format
        ]
        names = [name for name in names if name]
        if names:
            return names
    return []


def _parse_document(document: dict) -> Optional[dict]:
    """Convert one exchange document to a patent dict, or None if unusable."""
    country = document.get("@country", "")
    doc_number = document.get("@doc-number", "")
    kind = document.get("@kind", "")
    biblio = document.get("bibliographic-data") or {}

    title = _text(_prefer_english(biblio.get("invention-title")))
    abstract = _text(_prefer_english(document.get("abstract")).get("p"))
    if not (country and doc_number and (title or abstract)):
        return None

    publication_ids = _as_list(
        (biblio.get("publication-reference") or {}).get("document-id")
    )
    dates = [_text(doc_id.get("date")) for doc_id in publication_ids]

    parties = biblio.get("parties") or {}
    applicants = _party_names(parties, "applicants", "applicant")

    # "G06N   3/   042            A I" -> "G06N 3/042"
    ipc_codes = []
    ipc_entries = (biblio.get("classifications-ipcr") or {}).get(
        "classification-ipcr"
    )
    for entry in _as_list(ipc_entries):
        match = re.match(
            r"([A-H]\d{2}[A-Z])\s*(\d+)\s*/\s*(\d+)", _text(entry.get("text"))
        )
        if match:
            code = f"{match[1]} {match[2]}/{match[3]}"
            if code not in ipc_codes:
                ipc_codes.append(code)

    return {
        "country": country,
        "doc_number": doc_number,
        "kind": kind,
        "publication_number": f"{country}{doc_number}{kind}",
        "title": title,
        "abstract": abstract,
        "publication_date": next((d for d in dates if d), None),
        "applicant": applicants[0] if applicants else None,
        "inventors": _party_names(parties, "inventors", "inventor"),
        "ipc_codes": ipc_codes,
    }


# ── Module-level singleton ───────────────────────────────────────────

_epo_client: Optional[EPOClient] = None


def get_epo_client() -> EPOClient:
    """Return the EPO client singleton."""
    global _epo_client
    if _epo_client is None:
        _epo_client = EPOClient()
    return _epo_client


def reset_epo_client() -> None:
    """Reset singleton (for tests)."""
    global _epo_client
    _epo_client = None
