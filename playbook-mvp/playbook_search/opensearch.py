"""OpenSearch 3.10.1 HTTP/HTTPS client, index schema, alias, and batched bulk helpers."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
import socket
import ssl
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPHandler, HTTPSHandler, ProxyHandler, Request, build_opener

from .config import DEFAULT_INDEX_NAME, DEFAULT_READ_ALIAS, DEFAULT_SYNONYMS_PATH, DEFAULT_WRITE_ALIAS


MAX_BULK_ITEMS = 500
MAX_BULK_BYTES = 10 * 1024 * 1024  # 10 MB per §5.3


class OpenSearchError(RuntimeError):
    """Base error for OpenSearch transport/HTTP failures."""


class OpenSearchTimeoutError(OpenSearchError):
    """Raised when an OpenSearch HTTP request times out."""


class OpenSearchUnavailableError(OpenSearchError):
    """Raised when OpenSearch cannot be reached or returns 5xx."""


class OpenSearchHTTPError(OpenSearchError):
    def __init__(self, status: int, message: str, payload: Any = None):
        super().__init__(message)
        self.status = status
        self.payload = payload


def load_approved_synonyms(synonyms_path: Path = DEFAULT_SYNONYMS_PATH) -> list[str]:
    data = json.loads(synonyms_path.read_text(encoding="utf-8"))
    if data.get("review_status") != "approved":
        raise ValueError("synonyms.json must have review_status == 'approved'")
    rules = [r.strip().lower() for r in data.get("approved_rules", []) if isinstance(r, str) and r.strip()]
    if not rules:
        raise ValueError("No approved synonym rules found in synonyms.json")
    return rules


def build_index_definition(
    synonyms_path: Path = DEFAULT_SYNONYMS_PATH,
    *,
    include_aliases: bool = True,
    read_alias: str = DEFAULT_READ_ALIAS,
    write_alias: str = DEFAULT_WRITE_ALIAS,
) -> dict[str, Any]:
    """Build exact §4.2 OpenSearch 3.10.1 index settings and strict mapping."""
    synonyms = load_approved_synonyms(synonyms_path)
    definition: dict[str, Any] = {
        "settings": {
            "index": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "refresh_interval": "5s",
                "max_terms_count": 65536,
                "analysis": {
                    "filter": {
                        "playbook_synonyms": {
                            "type": "synonym_graph",
                            "lenient": False,
                            "synonyms": synonyms,
                        }
                    },
                    "analyzer": {
                        "playbook_index_analyzer": {
                            "type": "custom",
                            "tokenizer": "smartcn_tokenizer",
                            "filter": ["lowercase", "porter_stem", "smartcn_stop"],
                        },
                        "playbook_search_analyzer": {
                            "type": "custom",
                            "tokenizer": "smartcn_tokenizer",
                            "filter": ["lowercase", "porter_stem", "smartcn_stop", "playbook_synonyms"],
                        },
                    },
                },
            }
        },
        "mappings": {
            "_meta": {
                "schema_version": "2.0",
            },
            "dynamic": "strict",
            "properties": {
                "document_id": {"type": "integer"},
                "status": {"type": "integer"},
                "business_category": {"type": "integer"},
                "text_format_type": {"type": "integer"},
                "language_mode": {"type": "integer"},
                "slug": {"type": "keyword"},
                "content_sha256": {"type": "keyword"},
                "updated_time": {
                    "type": "date",
                    "format": "yyyy-MM-dd'T'HH:mm:ss||yyyy-MM-dd'T'HH:mm:ss.SSS",
                },
                "synced_commit": {"type": "keyword"},
                "teaser_zh": {"type": "text", "index": False},
                "teaser_en": {"type": "text", "index": False},
                "title": {
                    "type": "text",
                    "analyzer": "playbook_index_analyzer",
                    "search_analyzer": "playbook_search_analyzer",
                    "fields": {"exact": {"type": "keyword", "ignore_above": 256}},
                },
                "title_en": {
                    "type": "text",
                    "analyzer": "playbook_index_analyzer",
                    "search_analyzer": "playbook_search_analyzer",
                    "fields": {"exact": {"type": "keyword", "ignore_above": 256}},
                },
                "languages": {
                    "properties": {
                        "zh": {
                            "properties": {
                                "headings": {
                                    "type": "text",
                                    "analyzer": "playbook_index_analyzer",
                                    "search_analyzer": "playbook_search_analyzer",
                                },
                                "search_text": {
                                    "type": "text",
                                    "analyzer": "playbook_index_analyzer",
                                    "search_analyzer": "playbook_search_analyzer",
                                },
                            }
                        },
                        "en": {
                            "properties": {
                                "headings": {
                                    "type": "text",
                                    "analyzer": "playbook_index_analyzer",
                                    "search_analyzer": "playbook_search_analyzer",
                                },
                                "search_text": {
                                    "type": "text",
                                    "analyzer": "playbook_index_analyzer",
                                    "search_analyzer": "playbook_search_analyzer",
                                },
                            }
                        },
                    }
                },
            },
        },
    }
    if include_aliases:
        definition["aliases"] = {
            read_alias: {},
            write_alias: {},
        }
    return definition


@dataclass(frozen=True)
class BulkAction:
    op: str  # "index" | "delete"
    doc_id: str
    source: dict[str, Any] | None = None

    def to_ndjson_bytes(self, target_index: str) -> bytes:
        if self.op == "index":
            header = json.dumps({"index": {"_index": target_index, "_id": self.doc_id}}, ensure_ascii=False)
            body = json.dumps(self.source, ensure_ascii=False)
            return f"{header}\n{body}\n".encode("utf-8")
        if self.op == "delete":
            header = json.dumps({"delete": {"_index": target_index, "_id": self.doc_id}}, ensure_ascii=False)
            return f"{header}\n".encode("utf-8")
        raise ValueError(f"Unsupported bulk op: {self.op}")


def chunk_bulk_actions(
    actions: list[BulkAction],
    target_index: str,
    *,
    max_items: int = MAX_BULK_ITEMS,
    max_bytes: int = MAX_BULK_BYTES,
) -> list[tuple[list[BulkAction], bytes]]:
    """Split bulk actions into <=500 items and <=10 MB NDJSON batches."""
    batches: list[tuple[list[BulkAction], bytes]] = []
    current_actions: list[BulkAction] = []
    current_chunks: list[bytes] = []
    current_size = 0

    for action in actions:
        encoded = action.to_ndjson_bytes(target_index)
        if current_actions and (len(current_actions) >= max_items or current_size + len(encoded) > max_bytes):
            batches.append((current_actions, b"".join(current_chunks)))
            current_actions = []
            current_chunks = []
            current_size = 0
        current_actions.append(action)
        current_chunks.append(encoded)
        current_size += len(encoded)

    if current_actions:
        batches.append((current_actions, b"".join(current_chunks)))
    return batches


def inspect_bulk_response(response: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Validate every item status individually per §5.3.

    - `index`: status must be 2xx (200..299)
    - `delete`: status 200 or 404 (result == "not_found") are both valid!
      Never judge success solely from top-level `errors` flag.
    """
    items = response.get("items")
    if not isinstance(items, list):
        return ([{"error": "missing_bulk_items", "response": response}], {"indexed": 0, "deleted": 0, "not_found": 0})

    failures: list[dict[str, Any]] = []
    counts = {"indexed": 0, "deleted": 0, "not_found": 0}
    for item in items:
        if not isinstance(item, dict) or len(item) != 1:
            failures.append({"error": "malformed_bulk_item", "item": item})
            continue
        op, detail = next(iter(item.items()))
        status = detail.get("status") if isinstance(detail, dict) else None
        doc_id = detail.get("_id") if isinstance(detail, dict) else None
        result = detail.get("result") if isinstance(detail, dict) else None
        if op == "index":
            if type(status) is int and 200 <= status < 300:
                counts["indexed"] += 1
            else:
                failures.append({"op": op, "id": doc_id, "status": status, "error": detail.get("error") if isinstance(detail, dict) else detail})
        elif op == "delete":
            if status == 200:
                counts["deleted"] += 1
            elif status == 404 and result in ("not_found", None):
                counts["not_found"] += 1
            else:
                failures.append({"op": op, "id": doc_id, "status": status, "result": result, "error": detail.get("error") if isinstance(detail, dict) else detail})
        else:
            failures.append({"op": op, "id": doc_id, "status": status, "error": "unexpected_op"})
    return failures, counts


class OpenSearchClient:
    """Thread-safe OpenSearch REST client with strict TLS verification and no proxy leak."""

    def __init__(
        self,
        url: str,
        *,
        user: str = "",
        password: str = "",
        ca_cert: str = "",
        verify_tls: bool = True,
        default_timeout: float = 10.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.user = user
        self.password = password
        self.ca_cert = ca_cert
        self.verify_tls = verify_tls
        self.default_timeout = default_timeout

        if self.url.startswith("https://") and not self.verify_tls:
            raise ValueError("Refusing insecure HTTPS with verify_tls=False; configure OPENSEARCH_CA_CERT")

        self._ssl_context: ssl.SSLContext | None = None
        if self.url.startswith("https://"):
            self._ssl_context = ssl.create_default_context(cafile=self.ca_cert or None)

    def _build_opener(self):
        handlers: list[Any] = [ProxyHandler({})]
        if self._ssl_context is not None:
            handlers.append(HTTPSHandler(context=self._ssl_context))
        else:
            handlers.append(HTTPHandler())
        return build_opener(*handlers)

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        expected: int | tuple[int, ...] = 200,
        timeout: float | None = None,
    ) -> Any:
        is_bytes = isinstance(body, (bytes, bytearray))
        headers = {"Content-Type": "application/x-ndjson" if is_bytes else "application/json"}
        if self.user:
            token = base64.b64encode(f"{self.user}:{self.password}".encode("utf-8")).decode("ascii")
            headers["Authorization"] = f"Basic {token}"

        data = bytes(body) if is_bytes else (None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"))
        req = Request(self.url + path, data=data, headers=headers, method=method)
        opener = self._build_opener()
        req_timeout = self.default_timeout if timeout is None else timeout

        try:
            resp = opener.open(req, timeout=req_timeout)
        except HTTPError as err:
            resp = err
        except (TimeoutError, socket.timeout) as err:
            raise OpenSearchTimeoutError(f"{method} {path} timed out after {req_timeout}s") from err
        except URLError as err:
            if isinstance(err.reason, (TimeoutError, socket.timeout)):
                raise OpenSearchTimeoutError(f"{method} {path} timed out: {err.reason}") from err
            raise OpenSearchUnavailableError(f"Cannot reach OpenSearch at {method} {path}: {err.reason}") from err
        except OSError as err:
            raise OpenSearchUnavailableError(f"OpenSearch I/O failure at {method} {path}: {err}") from err

        try:
            with resp:
                status = resp.code
                raw = resp.read().decode("utf-8", errors="replace")
        except (TimeoutError, socket.timeout) as err:
            raise OpenSearchTimeoutError(f"{method} {path} read timed out") from err
        except OSError as err:
            raise OpenSearchUnavailableError(f"OpenSearch response read failure at {method} {path}: {err}") from err

        parsed: Any = None
        if raw:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = raw

        accepted = expected if isinstance(expected, tuple) else (expected,)
        if status not in accepted:
            if status >= 500:
                raise OpenSearchUnavailableError(f"{method} {path} returned HTTP {status}: {raw[:300]}")
            raise OpenSearchHTTPError(status, f"{method} {path} returned HTTP {status} (expected {accepted}): {raw[:300]}", parsed)
        return parsed if parsed is not None else {"status": status}

    def cluster_health(self, *, timeout: float | None = None) -> dict[str, Any]:
        return self.request("GET", "/_cluster/health", expected=200, timeout=timeout)

    def get_alias_targets(self, alias: str, *, timeout: float | None = None) -> list[str]:
        resp = self.request("GET", f"/_alias/{alias}", expected=(200, 404), timeout=timeout)
        if not isinstance(resp, dict) or resp.get("status") == 404 or "error" in resp:
            return []
        return sorted(resp.keys())

    def index_exists(self, index: str) -> bool:
        resp = self.request("GET", f"/{index}", expected=(200, 404))
        return isinstance(resp, dict) and index in resp

    def create_index(
        self,
        index: str = DEFAULT_INDEX_NAME,
        definition: dict[str, Any] | None = None,
        *,
        synonyms_path: Path = DEFAULT_SYNONYMS_PATH,
        include_aliases: bool = True,
        read_alias: str = DEFAULT_READ_ALIAS,
        write_alias: str = DEFAULT_WRITE_ALIAS,
    ) -> dict[str, Any]:
        body = definition if definition is not None else build_index_definition(
            synonyms_path,
            include_aliases=include_aliases,
            read_alias=read_alias,
            write_alias=write_alias,
        )
        return self.request("PUT", f"/{index}", body, expected=200)

    def ensure_index_and_aliases(
        self,
        index: str = DEFAULT_INDEX_NAME,
        *,
        synonyms_path: Path = DEFAULT_SYNONYMS_PATH,
        read_alias: str = DEFAULT_READ_ALIAS,
        write_alias: str = DEFAULT_WRITE_ALIAS,
    ) -> tuple[str, bool]:
        """Ensure a backing index exists for read/write aliases; return (backing_index, created)."""
        write_targets = self.get_alias_targets(write_alias)
        read_targets = self.get_alias_targets(read_alias)
        if write_targets:
            backing = write_targets[0]
            if backing not in read_targets:
                self.request("POST", "/_aliases", {"actions": [{"add": {"index": backing, "alias": read_alias}}]})
            return backing, False

        if not self.index_exists(index):
            self.create_index(
                index,
                synonyms_path=synonyms_path,
                include_aliases=True,
                read_alias=read_alias,
                write_alias=write_alias,
            )
            return index, True

        self.request(
            "POST",
            "/_aliases",
            {
                "actions": [
                    {"add": {"index": index, "alias": read_alias}},
                    {"add": {"index": index, "alias": write_alias}},
                ]
            },
        )
        return index, False

    def atomic_swap_aliases(
        self,
        new_index: str,
        *,
        read_alias: str = DEFAULT_READ_ALIAS,
        write_alias: str = DEFAULT_WRITE_ALIAS,
    ) -> list[str]:
        """Atomically move both read and write aliases to new_index; return old indices removed."""
        old_read = self.get_alias_targets(read_alias)
        old_write = self.get_alias_targets(write_alias)
        actions: list[dict[str, Any]] = []
        removed: set[str] = set()
        for idx in old_read:
            if idx != new_index:
                actions.append({"remove": {"index": idx, "alias": read_alias}})
                removed.add(idx)
        for idx in old_write:
            if idx != new_index:
                actions.append({"remove": {"index": idx, "alias": write_alias}})
                removed.add(idx)
        actions.append({"add": {"index": new_index, "alias": read_alias}})
        actions.append({"add": {"index": new_index, "alias": write_alias}})
        self.request("POST", "/_aliases", {"actions": actions}, expected=200)
        return sorted(removed)

    def delete_index(self, index: str) -> None:
        self.request("DELETE", f"/{index}", expected=(200, 404))

    def bulk_execute(
        self,
        target_index: str,
        actions: list[BulkAction],
        *,
        refresh: bool = True,
        max_items: int = MAX_BULK_ITEMS,
        max_bytes: int = MAX_BULK_BYTES,
        timeout: float = 60.0,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Execute batched bulk writes (<=500 items / <=10MB) with per-item status validation."""
        all_failures: list[dict[str, Any]] = []
        totals = {"indexed": 0, "deleted": 0, "not_found": 0, "batches": 0}
        if not actions:
            return all_failures, totals

        for _, payload in chunk_bulk_actions(actions, target_index, max_items=max_items, max_bytes=max_bytes):
            resp = self.request("POST", "/_bulk?refresh=false", payload, expected=200, timeout=timeout)
            failures, counts = inspect_bulk_response(resp)
            totals["indexed"] += counts["indexed"]
            totals["deleted"] += counts["deleted"]
            totals["not_found"] += counts["not_found"]
            totals["batches"] += 1
            all_failures.extend(failures)

        if refresh and not all_failures:
            self.request("POST", f"/{target_index}/_refresh", expected=200, timeout=timeout)
        return all_failures, totals

    def count(self, target: str, query: dict[str, Any] | None = None, *, timeout: float | None = None) -> int:
        body = {"query": query} if query is not None else None
        resp = self.request("POST", f"/{target}/_count", body, expected=200, timeout=timeout)
        return int(resp["count"])

    def search(self, target: str, body: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        return self.request("POST", f"/{target}/_search", body, expected=200, timeout=timeout)

    def list_all_doc_ids(
        self,
        target: str,
        *,
        page_size: int = 1000,
        timeout: float = 30.0,
    ) -> set[str]:
        """Return every `_id` currently indexed in `target` via bounded `_search` scroll."""
        ids: set[str] = set()
        resp = self.request(
            "POST",
            f"/{target}/_search?scroll=1m",
            {"size": page_size, "_source": False, "sort": ["_doc"], "query": {"match_all": {}}},
            expected=200,
            timeout=timeout,
        )
        scroll_id = resp.get("_scroll_id") if isinstance(resp, dict) else None
        try:
            while isinstance(resp, dict):
                hits = (resp.get("hits") or {}).get("hits") or []
                if not hits:
                    break
                for hit in hits:
                    doc_id = hit.get("_id")
                    if doc_id is not None:
                        ids.add(str(doc_id))
                if len(hits) < page_size or not scroll_id:
                    break
                resp = self.request(
                    "POST",
                    "/_search/scroll",
                    {"scroll": "1m", "scroll_id": scroll_id},
                    expected=200,
                    timeout=timeout,
                )
                if isinstance(resp, dict) and resp.get("_scroll_id"):
                    scroll_id = resp["_scroll_id"]
        finally:
            if scroll_id:
                try:
                    self.request("DELETE", "/_search/scroll", {"scroll_id": [scroll_id]}, expected=(200, 404), timeout=5.0)
                except OpenSearchError:
                    pass
        return ids
