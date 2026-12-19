"""Search request validation (fail-closed §3.1), OpenSearch DSL builder (§4.3), and /healthz (§3.2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import html
import logging
import re
from typing import Any

from .config import Settings
from .opensearch import OpenSearchClient, OpenSearchError, OpenSearchTimeoutError, OpenSearchUnavailableError
from .sync import count_expected_active_docs, load_sync_state


logger = logging.getLogger(__name__)


MAX_ALLOW_DOC_IDS = 65536
MAX_KEYWORD_LEN = 500
MAX_PAGE_SIZE = 50
MAX_DEEP_PAGINATION = 10000

LANGUAGE_MAP = {
    "zh-cn": "zh",
    "zh": "zh",
    "en-us": "en",
    "en": "en",
    "both": "both",
}

MARK_TAG_RE = re.compile(r"</?mark>")


class SearchAPIError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ValidatedSearchRequest:
    allow_document_ids: list[int]
    keyword: str
    language: str  # normalized: "zh" | "en" | "both"
    page: int
    page_size: int
    business_category: int | None
    highlight: bool


def validate_search_request(payload: Any) -> ValidatedSearchRequest:
    """Strictly validate POST /api/v1/search body (fail-closed, zero silent fallbacks)."""
    if not isinstance(payload, dict):
        raise SearchAPIError(400, "invalid_request", "Request body must be a JSON object")

    # 1. allowDocumentIds (required, strict list of positive ints <= 65536)
    if "allowDocumentIds" not in payload:
        raise SearchAPIError(400, "invalid_request", "allowDocumentIds is required and must be an array of positive integers")
    raw_ids = payload["allowDocumentIds"]
    if not isinstance(raw_ids, list):
        raise SearchAPIError(400, "invalid_request", "allowDocumentIds must be an array of positive integers")
    if len(raw_ids) > MAX_ALLOW_DOC_IDS:
        raise SearchAPIError(400, "invalid_request", f"allowDocumentIds length exceeds limit ({MAX_ALLOW_DOC_IDS})")
    for item in raw_ids:
        if type(item) is not int or item < 1:
            raise SearchAPIError(400, "invalid_request", "allowDocumentIds must contain only positive integers")
    normalized_ids = sorted(set(raw_ids))

    # 2. keyword (required, non-empty string, 1..500 chars after strip, no lone surrogates)
    if "keyword" not in payload:
        raise SearchAPIError(400, "invalid_request", "keyword is required")
    raw_keyword = payload["keyword"]
    if not isinstance(raw_keyword, str):
        raise SearchAPIError(400, "invalid_request", "keyword must be a string")
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in raw_keyword):
        raise SearchAPIError(400, "invalid_request", "keyword contains invalid unicode surrogate characters")
    keyword = raw_keyword.strip()
    if not (1 <= len(keyword) <= MAX_KEYWORD_LEN):
        raise SearchAPIError(400, "invalid_request", f"keyword length after trimming must be between 1 and {MAX_KEYWORD_LEN}")

    # 3. language (optional, default "zh-cn"; strict enum, no silent fallback)
    if "language" in payload:
        raw_lang = payload["language"]
        if not isinstance(raw_lang, str):
            raise SearchAPIError(400, "invalid_request", "language must be one of: zh-cn, zh, en-us, en, both")
        lang_key = raw_lang.strip().lower()
        if lang_key not in LANGUAGE_MAP:
            raise SearchAPIError(400, "invalid_request", "language must be one of: zh-cn, zh, en-us, en, both")
        language = LANGUAGE_MAP[lang_key]
    else:
        language = "zh"

    # 4. page & pageSize (optional ints; guard deep pagination)
    if "page" in payload:
        page = payload["page"]
        if type(page) is not int or page < 1:
            raise SearchAPIError(400, "invalid_request", "page must be an integer >= 1")
    else:
        page = 1

    if "pageSize" in payload:
        page_size = payload["pageSize"]
        if type(page_size) is not int or not (1 <= page_size <= MAX_PAGE_SIZE):
            raise SearchAPIError(400, "invalid_request", f"pageSize must be an integer between 1 and {MAX_PAGE_SIZE}")
    else:
        page_size = 10

    from_offset = (page - 1) * page_size
    if from_offset + page_size > MAX_DEEP_PAGINATION:
        raise SearchAPIError(400, "invalid_request", f"from + pageSize exceeds maximum pagination window ({MAX_DEEP_PAGINATION})")

    # 5. businessCategory (optional: null, 0, or 1 strictly)
    if "businessCategory" in payload:
        biz = payload["businessCategory"]
        if biz is not None and (type(biz) is not int or biz not in (0, 1)):
            raise SearchAPIError(400, "invalid_request", "businessCategory must be null, 0, or 1")
    else:
        biz = None

    # 6. highlight (optional strict bool, default False)
    if "highlight" in payload:
        hl = payload["highlight"]
        if not isinstance(hl, bool):
            raise SearchAPIError(400, "invalid_request", "highlight must be a boolean")
    else:
        hl = False

    return ValidatedSearchRequest(
        allow_document_ids=normalized_ids,
        keyword=keyword,
        language=language,
        page=page,
        page_size=page_size,
        business_category=biz,
        highlight=hl,
    )


def build_search_dsl(req: ValidatedSearchRequest, *, minimum_should_match: str = "2<50%") -> dict[str, Any]:
    """Build §4.3 OpenSearch 3.10.1 query DSL."""
    zh_clause: dict[str, Any] = {
        "multi_match": {
            "_name": "zh_primary",
            "query": req.keyword,
            "type": "best_fields",
            "minimum_should_match": minimum_should_match,
            "fields": ["title^3", "languages.zh.headings^2", "languages.zh.search_text^1"],
        }
    }
    en_clause: dict[str, Any] = {
        "multi_match": {
            "_name": "en_primary",
            "query": req.keyword,
            "type": "best_fields",
            "minimum_should_match": minimum_should_match,
            "fields": ["title_en^3", "languages.en.headings^2", "languages.en.search_text^1"],
        }
    }

    if req.language == "zh":
        en_fallback = {
            "multi_match": {
                "_name": "en_fallback",
                "query": req.keyword,
                "type": "best_fields",
                "boost": 0.6,
                "minimum_should_match": minimum_should_match,
                "fields": ["title_en^3", "languages.en.headings^2", "languages.en.search_text^1"],
            }
        }
        must_clause: dict[str, Any] = {
            "dis_max": {
                "tie_breaker": 0.0,
                "queries": [zh_clause, en_fallback],
            }
        }
        highlight_block: dict[str, Any] = {
            "encoder": "html",
            "pre_tags": ["<mark>"],
            "post_tags": ["</mark>"],
            "number_of_fragments": 1,
            "fragment_size": 180,
            "order": "score",
            "fields": {"languages.zh.search_text": {}},
        }
    elif req.language == "en":
        must_clause = en_clause
        highlight_block = {
            "encoder": "html",
            "pre_tags": ["<mark>"],
            "post_tags": ["</mark>"],
            "number_of_fragments": 1,
            "fragment_size": 320,
            "order": "score",
            "fields": {"languages.en.search_text": {}},
        }
    else:  # "both"
        must_clause = {
            "dis_max": {
                "tie_breaker": 0.0,
                "queries": [zh_clause, en_clause],
            }
        }
        highlight_block = {
            "encoder": "html",
            "pre_tags": ["<mark>"],
            "post_tags": ["</mark>"],
            "number_of_fragments": 1,
            "order": "score",
            "fields": {
                "languages.zh.search_text": {"fragment_size": 180},
                "languages.en.search_text": {"fragment_size": 320},
            },
        }

    filters: list[dict[str, Any]] = [
        {"term": {"status": 1}},
        {"terms": {"document_id": req.allow_document_ids}},
    ]
    if req.business_category is not None:
        filters.append({"term": {"business_category": req.business_category}})

    return {
        "from": (req.page - 1) * req.page_size,
        "size": req.page_size,
        "track_total_hits": True,
        "timeout": "3s",
        "_source": [
            "document_id",
            "status",
            "business_category",
            "text_format_type",
            "slug",
            "title",
            "title_en",
            "teaser_zh",
            "teaser_en",
        ],
        "query": {
            "bool": {
                "must": [must_clause],
                "filter": filters,
            }
        },
        "sort": [
            {"_score": "desc"},
            {"document_id": "asc"},
        ],
        "highlight": highlight_block,
    }


def _select_title(source: dict[str, Any], language: str) -> str:
    """items[].title is always plain text (§3.1 & §4.3)."""
    title_zh = source.get("title") or ""
    title_en = source.get("title_en") or ""
    if language == "en":
        return title_en or title_zh
    return title_zh or title_en


def _select_content(hit: dict[str, Any], language: str, *, highlight_enabled: bool) -> str:
    """Format items[].content strictly adhering to the §4.3 escaping contract."""
    source = hit.get("_source") or {}
    hl = hit.get("highlight") or {}

    fragment: str | None = None
    if language == "zh":
        frags = hl.get("languages.zh.search_text")
        if frags:
            fragment = frags[0]
    elif language == "en":
        frags = hl.get("languages.en.search_text")
        if frags:
            fragment = frags[0]
    else:  # "both"
        zh_frags = hl.get("languages.zh.search_text") or []
        en_frags = hl.get("languages.en.search_text") or []
        if zh_frags and en_frags:
            # Prefer whichever side matched more highlighted terms; tie-break to zh.
            zh_hits = zh_frags[0].count("<mark>")
            en_hits = en_frags[0].count("<mark>")
            fragment = en_frags[0] if en_hits > zh_hits else zh_frags[0]
        elif zh_frags:
            fragment = zh_frags[0]
        elif en_frags:
            fragment = en_frags[0]

    if fragment is not None:
        if highlight_enabled:
            # OpenSearch encoder="html" already escaped text and wrapped <mark>; passthrough!
            return fragment
        # Plain text mode: strip <mark> tags, then unescape OpenSearch HTML entities once.
        return html.unescape(MARK_TAG_RE.sub("", fragment))

    # Fallback to pre-generated plain-text teaser from _source.
    teaser_zh = source.get("teaser_zh") or ""
    teaser_en = source.get("teaser_en") or ""
    if language == "en":
        teaser = teaser_en or teaser_zh
    else:
        teaser = teaser_zh or teaser_en

    if highlight_enabled:
        # _source teaser is raw plain text; escape HTML so highlight=true contract stays XSS-safe.
        return html.escape(teaser, quote=True)
    return teaser


def _build_doc_url(slug: str, portal_doc_base_url: str) -> str:
    clean_slug = (slug or "").lstrip("/")
    if portal_doc_base_url:
        return f"{portal_doc_base_url.rstrip('/')}/{clean_slug}"
    return f"/documents/{clean_slug}"


def execute_search(
    payload: Any,
    *,
    request_id: str,
    settings: Settings,
    os_client: OpenSearchClient,
) -> dict[str, Any]:
    """Validate request, short-circuit empty allowDocumentIds, query OpenSearch, format response."""
    req = validate_search_request(payload)

    # Short-circuit ONLY after full schema validation passes (§3.1).
    if not req.allow_document_ids:
        return {
            "requestId": request_id,
            "items": [],
            "total": 0,
            "page": req.page,
            "pageSize": req.page_size,
        }

    dsl = build_search_dsl(req, minimum_should_match=settings.minimum_should_match)
    try:
        os_resp = os_client.search(settings.read_alias, dsl, timeout=settings.search_timeout_seconds)
    except OpenSearchTimeoutError as exc:
        raise SearchAPIError(504, "search_timeout", "Search timed out") from exc
    except OpenSearchUnavailableError as exc:
        raise SearchAPIError(503, "upstream_unavailable", "Search engine unavailable") from exc
    except OpenSearchError as exc:
        logger.warning("OpenSearch error for requestId=%s: %s", request_id, exc)
        raise SearchAPIError(503, "upstream_unavailable", "Search engine unavailable") from exc

    if not isinstance(os_resp, dict):
        raise SearchAPIError(503, "upstream_unavailable", "Unexpected search engine response")
    if os_resp.get("timed_out") is True:
        raise SearchAPIError(504, "search_timeout", "OpenSearch query timed out")
    if os_resp.get("_shards", {}).get("failed", 0) > 0:
        raise SearchAPIError(503, "upstream_unavailable", "OpenSearch shard failure")

    hits_block = os_resp.get("hits") or {}
    total_obj = hits_block.get("total")
    if isinstance(total_obj, dict):
        total = int(total_obj.get("value", 0))
    elif isinstance(total_obj, int):
        total = total_obj
    else:
        total = 0

    items: list[dict[str, Any]] = []
    for hit in hits_block.get("hits") or []:
        src = hit.get("_source") or {}
        items.append(
            {
                "id": src["document_id"],
                "title": _select_title(src, req.language),
                "content": _select_content(hit, req.language, highlight_enabled=req.highlight),
                "businessCategory": src["business_category"],
                "TextFormatType": src["text_format_type"],
                "slug": src.get("slug", ""),
                "url": _build_doc_url(src.get("slug", ""), settings.portal_doc_base_url),
            }
        )

    return {
        "requestId": request_id,
        "items": items,
        "total": total,
        "page": req.page,
        "pageSize": req.page_size,
    }


def evaluate_healthz(
    settings: Settings,
    os_client: OpenSearchClient,
    *,
    now_utc: datetime | None = None,
) -> tuple[int, dict[str, Any]]:
    """Evaluate §3.2 /healthz three-state health (`ok` 200 / `stale` 200 / `degraded` 503)."""
    now = now_utc or datetime.now(timezone.utc)
    state = load_sync_state(settings.sync_state_path)
    synced_commit = state.get("last_synced_commit")
    last_sync_at = state.get("last_sync_at")

    sync_age_seconds: int | None = None
    if isinstance(last_sync_at, str) and last_sync_at.strip():
        try:
            parsed = datetime.fromisoformat(last_sync_at.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            sync_age_seconds = max(0, int((now - parsed.astimezone(timezone.utc)).total_seconds()))
        except ValueError:
            sync_age_seconds = None

    expected_doc_count = count_expected_active_docs(settings.doc_mirror_dir)
    if expected_doc_count is None and type(state.get("expected_doc_count")) is int:
        expected_doc_count = state["expected_doc_count"]

    cluster_status = "unreachable"
    read_alias_ready = False
    indexed_doc_count: int | None = None

    try:
        health = os_client.cluster_health(timeout=2.5)
        cluster_status = str(health.get("status", "unknown")).lower()
        targets = os_client.get_alias_targets(settings.read_alias, timeout=2.5)
        read_alias_ready = len(targets) > 0
        if read_alias_ready and cluster_status != "red":
            indexed_doc_count = os_client.count(settings.read_alias, timeout=2.5)
    except OpenSearchError:
        return (
            503,
            {
                "status": "degraded",
                "opensearch": cluster_status,
                "readAliasReady": read_alias_ready,
                "syncedCommit": synced_commit,
                "lastSyncAt": last_sync_at,
                "syncAgeSeconds": sync_age_seconds,
                "indexedDocCount": indexed_doc_count,
                "expectedDocCount": expected_doc_count,
            },
        )

    if cluster_status == "red" or not read_alias_ready:
        return (
            503,
            {
                "status": "degraded",
                "opensearch": cluster_status,
                "readAliasReady": read_alias_ready,
                "syncedCommit": synced_commit,
                "lastSyncAt": last_sync_at,
                "syncAgeSeconds": sync_age_seconds,
                "indexedDocCount": indexed_doc_count,
                "expectedDocCount": expected_doc_count,
            },
        )

    is_stale = (
        last_sync_at is None
        or sync_age_seconds is None
        or sync_age_seconds > settings.stale_after_seconds
        or expected_doc_count is None
        or indexed_doc_count != expected_doc_count
    )

    return (
        200,
        {
            "status": "stale" if is_stale else "ok",
            "opensearch": cluster_status,
            "readAliasReady": True,
            "syncedCommit": synced_commit,
            "lastSyncAt": last_sync_at,
            "syncAgeSeconds": sync_age_seconds,
            "indexedDocCount": indexed_doc_count,
            "expectedDocCount": expected_doc_count,
        },
    )
