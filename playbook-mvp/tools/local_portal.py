"""Local Search Test Portal (21Vianet Blue Cloud Playbook style) for OpenSearch 3.10.1 MVP.

Development/demo helper ONLY (refuses to run when APP_ENV=production).
Simulates the upstream Portal Backend by resolving mock user permissions
server-side and calling the real S2S Search Web API (`POST /api/v1/search`)
with `X-Api-Key` and `allowDocumentIds[]`.

Usage:
    cd playbook-mvp
    uv run python -B tools/local_portal.py
    # Then open http://127.0.0.1:18088
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPHandler, ProxyHandler, Request, build_opener

import bleach
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playbook_search.config import Settings
from playbook_search.server import create_embedded_server as create_search_api_server
from playbook_search.sources import SqlDumpSource
from playbook_search.transform import normalize_source_row


logger = logging.getLogger(__name__)

UI_DIR = Path(__file__).resolve().parent / "portal_ui"
STATIC_ALLOWLIST: dict[str, str] = {
    "/": "index.html",
    "/index.html": "index.html",
    "/style.css": "style.css",
    "/app.js": "app.js",
}
CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}

EXPECTED_ACCESS_PATH = ROOT / "fixtures/expected_access.json"
GOLDEN_PATH = ROOT / "evaluation/golden_v1.json"

DOC_PATH_RE = re.compile(r"^/portal/api/documents/([1-9][0-9]*)$")

_MD = MarkdownIt("commonmark", {"html": True, "breaks": False, "linkify": True}).enable(["table", "strikethrough"])
_RENDER_TAGS = [
    "p", "br", "hr", "strong", "em", "b", "i", "u", "s", "del", "blockquote", "pre", "code",
    "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "thead", "tbody", "tfoot",
    "tr", "th", "td", "caption", "a", "div", "span", "sub", "sup", "kbd", "dl", "dt", "dd",
]
_RENDER_ATTRS = {
    "a": ["href", "title"],
    "th": ["colspan", "rowspan", "scope"],
    "td": ["colspan", "rowspan"],
    "ol": ["start", "reversed"],
    "li": ["value"],
    "code": ["class"],
    "span": ["class"],
}
_INLINE_MD_RE = re.compile(r"\[[^\]]+\]\([^\n]+\)|\*\*[^*]+\*\*")

REPRESENTATIVE_PROFILES: tuple[dict[str, str], ...] = (
    {
        "id": "pb_msft_01",
        "label": "MSFT 内部员工",
        "role": "MSFT",
        "businessLabel": "NCE + OSPA",
        "description": "微软内部代表身份，默认具备双业务全量可见权限",
    },
    {
        "id": "pb_21v_01",
        "label": "21V 内部员工",
        "role": "21V",
        "businessLabel": "NCE + OSPA",
        "description": "世纪互联内部代表身份，默认具备双业务全量可见权限",
    },
    {
        "id": "pb_partner_nce_01",
        "label": "Partner · 仅 NCE",
        "role": "Partner",
        "businessLabel": "仅 NCE (0)",
        "description": "仅拥有 NCE 业务权限的合作伙伴（28 篇 OSPA 专属文档被拦截）",
    },
    {
        "id": "pb_partner_ospa_01",
        "label": "Partner · 仅 OSPA",
        "role": "Partner",
        "businessLabel": "仅 OSPA (1)",
        "description": "仅拥有 OSPA 业务权限的合作伙伴（26 篇 NCE 专属文档被拦截）",
    },
    {
        "id": "pb_partner_both_01",
        "label": "Partner · 双业务",
        "role": "Partner",
        "businessLabel": "NCE + OSPA",
        "description": "显式同时拥有 NCE 与 OSPA 业务权限的合作伙伴",
    },
)

DEFAULT_QUICK_QUERIES: tuple[dict[str, str], ...] = (
    {"label": "预留实例 (同义词 RI)", "keyword": "预留实例", "language": "zh-cn"},
    {"label": "续订", "keyword": "续订", "language": "zh-cn"},
    {"label": "合同的生成", "keyword": "合同的生成", "language": "zh-cn"},
    {"label": "Savings Plan (同义词)", "keyword": "Savings Plan", "language": "zh-cn"},
    {"label": "CICR 变更", "keyword": "CICR", "language": "zh-cn"},
    {"label": "摊销成本账单", "keyword": "摊销成本账单", "language": "zh-cn"},
    {"label": "EN: renewal", "keyword": "renewal", "language": "en-us"},
    {"label": "EN: billing account", "keyword": "billing account owner", "language": "en-us"},
)


@dataclass(frozen=True)
class PortalProfile:
    id: str
    label: str
    role: str
    business_label: str
    description: str
    allow_document_ids: tuple[int, ...]
    deny_count: int
    is_custom: bool = False

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "role": self.role,
            "businessLabel": self.business_label,
            "description": self.description,
            "allowCount": None if self.is_custom else len(self.allow_document_ids),
            "denyCount": None if self.is_custom else self.deny_count,
            "isCustom": self.is_custom,
        }


def load_portal_profiles(expected_access_path: Path = EXPECTED_ACCESS_PATH) -> dict[str, PortalProfile]:
    """Load representative mock user ACL presets server-side."""
    by_id: dict[str, dict[str, Any]] = {}
    if expected_access_path.exists():
        raw = json.loads(expected_access_path.read_text(encoding="utf-8"))
        for entry in raw.get("expectations", []):
            pid = entry.get("profile_id")
            if isinstance(pid, str):
                by_id[pid] = entry

    profiles: dict[str, PortalProfile] = {}
    for meta in REPRESENTATIVE_PROFILES:
        pid = meta["id"]
        entry = by_id.get(pid)
        ids = tuple(sorted(set(int(x) for x in entry.get("allowed_document_ids", [])))) if entry else ()
        deny_count = int(entry.get("deny_count", 0)) if entry else 0
        profiles[pid] = PortalProfile(
            id=pid,
            label=meta["label"],
            role=meta["role"],
            business_label=meta["businessLabel"],
            description=meta["description"],
            allow_document_ids=ids,
            deny_count=deny_count,
        )

    profiles["empty"] = PortalProfile(
        id="empty",
        label="无权限访客 (空数组)",
        role="Guest",
        business_label="无业务权限",
        description="allowDocumentIds = []，演示 Search API 零引擎开销短路返回空结果",
        allow_document_ids=(),
        deny_count=130,
    )
    profiles["custom"] = PortalProfile(
        id="custom",
        label="自定义文档 ID 集合",
        role="Custom",
        business_label="手动指定 IDs",
        description="自由输入文档 ID（如 25, 42, 47, 99）复现任意联调或权限裁剪场景",
        allow_document_ids=(),
        deny_count=0,
        is_custom=True,
    )
    return profiles


def load_golden_samples(golden_path: Path = GOLDEN_PATH) -> list[dict[str, str]]:
    """Load golden questions for the '手气不错 / 随机金标试搜' button."""
    if not golden_path.exists():
        return []
    try:
        data = json.loads(golden_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    samples: list[dict[str, str]] = []
    for item in data.get("questions", []):
        query = str(item.get("query") or "").strip()
        qid = str(item.get("id") or "").strip()
        if not query:
            continue
        is_ascii = all(ord(ch) < 128 for ch in query)
        samples.append(
            {
                "id": qid,
                "keyword": query,
                "language": "en-us" if is_ascii else "zh-cn",
            }
        )
    return samples


def parse_custom_ids(raw: Any) -> list[int]:
    """Parse custom IDs from list or comma/whitespace-separated string."""
    if raw is None:
        return []
    if isinstance(raw, list):
        result: list[int] = []
        for item in raw:
            if type(item) is not int or item < 1:
                raise ValueError("自定义文档 ID 必须为正整数")
            result.append(item)
        return sorted(set(result))
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        tokens = [tok for tok in re.split(r"[\s,，;；]+", text) if tok]
        result = []
        for tok in tokens:
            if not tok.isdigit() or int(tok) < 1:
                raise ValueError(f"无效的文档 ID：{tok!r}（请输入正整数，用逗号分隔）")
            result.append(int(tok))
        return sorted(set(result))
    raise ValueError("customAllowIds 必须为整数数组或逗号分隔的字符串")


def render_safe_document_html(raw: str | None) -> str:
    """Render Markdown/HTML document content into XSS-safe HTML for local preview."""
    if not raw or not raw.strip():
        return ""
    parsed = BeautifulSoup(_MD.render(raw), "html.parser")
    for el in parsed.select("script,style,iframe,object,embed,svg,math,form,button,input,textarea,select"):
        el.decompose()
    for textnode in list(parsed.find_all(string=True)):
        if textnode.find_parent(["td", "th"]) and not textnode.find_parent(["a", "pre", "code"]):
            text = str(textnode)
            if _INLINE_MD_RE.search(text):
                part = BeautifulSoup(_MD.renderInline(text), "html.parser")
                for ch in list(part.contents):
                    textnode.insert_before(ch)
                textnode.extract()
    for img in list(parsed.find_all("img")):
        alt = (img.get("alt") or "").strip()
        src = (img.get("src") or "").strip()
        label = alt or Path(src.replace("\\", "/")).name or "内嵌图片"
        placeholder = parsed.new_tag("span", **{"class": "doc-img-placeholder"})
        placeholder.string = f"[图片附件：{label}]"
        img.replace_with(placeholder)

    cleaned = bleach.clean(
        str(parsed),
        tags=_RENDER_TAGS,
        attributes=_RENDER_ATTRS,
        protocols=["http", "https", "mailto"],
        strip=True,
        strip_comments=True,
    )
    soup = BeautifulSoup(cleaned, "html.parser")
    for anchor in soup.find_all("a"):
        href = (anchor.get("href") or "").strip()
        if href.startswith(("http://", "https://")):
            anchor["target"] = "_blank"
            anchor["rel"] = "noopener noreferrer"
        else:
            # Local attachment references (e.g., $learnfiles\...) cannot open over HTTP.
            span = soup.new_tag("span", **{"class": "doc-local-ref"})
            span.string = anchor.get_text() or href
            anchor.replace_with(span)
    return str(soup)


class LocalDocumentStore:
    """Read-only local document viewer backing store (mirror dir with SQL dump fallback)."""

    def __init__(self, mirror_dir: Path, sql_dump_path: Path) -> None:
        self.mirror_dir = mirror_dir
        self.sql_dump_path = sql_dump_path
        self._sql_cache: dict[int, dict[str, Any]] | None = None
        self._lock = threading.Lock()

    def get_document(self, doc_id: int) -> dict[str, Any] | None:
        mirror_file = self.mirror_dir / "docs" / f"{doc_id}.json"
        if mirror_file.exists():
            try:
                data = json.loads(mirror_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                pass

        with self._lock:
            if self._sql_cache is None:
                self._sql_cache = {}
                if self.sql_dump_path.exists():
                    rows = SqlDumpSource(self.sql_dump_path).fetch_documents()
                    for row in rows:
                        norm = normalize_source_row(row)
                        self._sql_cache[norm["id"]] = norm
            return self._sql_cache.get(doc_id)


def call_upstream_json(
    method: str,
    url: str,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 8.0,
) -> tuple[int, Any, float]:
    """Call local Search Web API directly (bypassing any system HTTP proxy)."""
    started = time.monotonic()
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json; charset=utf-8")

    req = Request(url, data=data, headers=req_headers, method=method)
    opener = build_opener(ProxyHandler({}), HTTPHandler())

    try:
        resp = opener.open(req, timeout=timeout)
    except HTTPError as err:
        resp = err
    except (URLError, TimeoutError, OSError) as err:
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        return (
            503,
            {
                "error": {
                    "code": "search_api_unreachable",
                    "message": f"无法连接本地 Search Web API ({url})：{err}",
                }
            },
            elapsed_ms,
        )

    with resp:
        status = int(resp.code)
        raw = resp.read().decode("utf-8", errors="replace")

    elapsed_ms = round((time.monotonic() - started) * 1000, 1)
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        parsed = {"raw": raw}
    return status, parsed, elapsed_ms


class LocalPortalHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        settings: Settings,
        search_api_url: str,
        profiles: dict[str, PortalProfile],
        golden_samples: list[dict[str, str]],
        doc_store: LocalDocumentStore,
    ) -> None:
        self.settings = settings
        self.search_api_url = search_api_url.rstrip("/")
        self.profiles = profiles
        self.golden_samples = golden_samples
        self.doc_store = doc_store
        super().__init__(server_address, LocalPortalHandler)


class LocalPortalHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: LocalPortalHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self, max_bytes: int = 256 * 1024) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_len.strip())
        except ValueError as err:
            raise ValueError("Invalid Content-Length") from err
        if length < 0 or length > max_bytes:
            raise ValueError("Request body size out of bounds")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object")
        return data

    def _resolve_profile_and_ids(
        self,
        profile_id: str,
        custom_ids_raw: Any,
    ) -> tuple[PortalProfile, list[int]]:
        profile = self.server.profiles.get(profile_id)
        if profile is None:
            raise ValueError(f"未知测试身份：{profile_id!r}")
        if profile.is_custom:
            return profile, parse_custom_ids(custom_ids_raw)
        return profile, list(profile.allow_document_ids)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        path = parsed.path

        if path in STATIC_ALLOWLIST:
            file_path = UI_DIR / STATIC_ALLOWLIST[path]
            if not file_path.exists():
                self._send_json(404, {"error": {"code": "ui_missing", "message": f"UI asset not found: {file_path.name}"}})
                return
            ctype = CONTENT_TYPES.get(file_path.suffix, "application/octet-stream")
            self._send_bytes(200, ctype, file_path.read_bytes())
            return

        if path == "/portal/api/config":
            self._send_json(
                200,
                {
                    "appEnv": self.server.settings.app_env,
                    "searchApiUrl": self.server.search_api_url,
                    "defaultProfileId": "pb_msft_01",
                    "profiles": [p.to_public_dict() for p in self.server.profiles.values()],
                    "quickQueries": list(DEFAULT_QUICK_QUERIES),
                    "goldenSamples": self.server.golden_samples,
                },
            )
            return

        if path == "/portal/api/healthz":
            status, payload, elapsed_ms = call_upstream_json(
                "GET",
                f"{self.server.search_api_url}/healthz",
                timeout=3.0,
            )
            self._send_json(
                200,
                {
                    "upstreamStatus": status,
                    "elapsedMs": elapsed_ms,
                    "payload": payload,
                },
            )
            return

        doc_match = DOC_PATH_RE.match(path)
        if doc_match:
            doc_id = int(doc_match.group(1))
            query = parse_qs(parsed.query)
            profile_id = (query.get("profileId") or ["pb_msft_01"])[0]
            custom_raw = (query.get("customAllowIds") or [""])[0]
            try:
                _, allowed_ids = self._resolve_profile_and_ids(profile_id, custom_raw)
            except ValueError as err:
                self._send_json(400, {"error": {"code": "invalid_request", "message": str(err)}})
                return

            if doc_id not in allowed_ids:
                self._send_json(404, {"error": {"code": "not_found", "message": "文档不存在或当前测试身份无权访问"}})
                return

            doc = self.server.doc_store.get_document(doc_id)
            if doc is None or doc.get("status") != 1:
                self._send_json(404, {"error": {"code": "not_found", "message": "文档不存在或已禁用 (Status != 1)"}})
                return

            self._send_json(
                200,
                {
                    "id": doc["id"],
                    "title": doc.get("title") or "",
                    "titleEn": doc.get("title_en") or "",
                    "slug": doc.get("slug") or "",
                    "businessCategory": doc.get("business_category"),
                    "TextFormatType": doc.get("text_format_type"),
                    "author": doc.get("author") or "",
                    "updatedTime": doc.get("updated_time") or "",
                    "htmlZh": render_safe_document_html(doc.get("content")),
                    "htmlEn": render_safe_document_html(doc.get("content_en")),
                },
            )
            return

        self._send_json(404, {"error": {"code": "not_found", "message": f"Route not found: {path}"}})

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path != "/portal/api/search":
            self._send_json(404, {"error": {"code": "not_found", "message": f"Route not found: {path}"}})
            return

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as err:
            self._send_json(400, {"error": {"code": "invalid_request", "message": str(err)}})
            return

        profile_id = str(body.get("profileId") or "pb_msft_01")
        simulate_missing_ids = bool(body.get("simulateMissingAllowIds", False))
        simulate_bad_key = bool(body.get("simulateBadApiKey", False))

        try:
            profile, allowed_ids = self._resolve_profile_and_ids(profile_id, body.get("customAllowIds"))
        except ValueError as err:
            self._send_json(400, {"error": {"code": "invalid_request", "message": str(err)}})
            return

        upstream_payload: dict[str, Any] = {
            "keyword": body.get("keyword", ""),
            "language": body.get("language", "zh-cn"),
            "page": body.get("page", 1),
            "pageSize": body.get("pageSize", 10),
            "businessCategory": body.get("businessCategory", None),
            "highlight": bool(body.get("highlight", True)),
        }
        if not simulate_missing_ids:
            upstream_payload["allowDocumentIds"] = allowed_ids

        api_key = "invalid-demo-key" if simulate_bad_key else (
            self.server.settings.api_keys[0] if self.server.settings.api_keys else ""
        )
        upstream_url = f"{self.server.search_api_url}/api/v1/search"
        upstream_status, upstream_resp, elapsed_ms = call_upstream_json(
            "POST",
            upstream_url,
            body=upstream_payload,
            headers={"X-Api-Key": api_key},
            timeout=max(6.0, self.server.settings.search_timeout_seconds + 2.0),
        )

        self._send_json(
            200,
            {
                "upstreamStatus": upstream_status,
                "elapsedMs": elapsed_ms,
                "profile": {
                    "id": profile.id,
                    "label": profile.label,
                    "role": profile.role,
                    "businessLabel": profile.business_label,
                    "allowCount": len(allowed_ids),
                },
                "inspector": {
                    "endpoint": f"POST {upstream_url}",
                    "requestPayload": upstream_payload,
                    "apiKeyMode": "invalid_simulated" if simulate_bad_key else "configured_dev_key",
                    "missingAllowIdsSimulated": simulate_missing_ids,
                },
                "response": upstream_resp,
            },
        )


def _is_port_reachable(url: str) -> bool:
    status, payload, _ = call_upstream_json("GET", f"{url.rstrip('/')}/healthz", timeout=0.6)
    return not (status == 503 and isinstance(payload, dict) and payload.get("error", {}).get("code") == "search_api_unreachable")


def _maybe_start_embedded_search_api(settings: Settings, search_api_url: str) -> Any | None:
    """If local Search Web API isn't running yet, auto-start it in a daemon thread for 1-command UX."""
    parsed = urlsplit(search_api_url)
    if parsed.hostname not in ("127.0.0.1", "localhost"):
        return None
    if _is_port_reachable(search_api_url):
        logger.info("Connected to existing Search Web API at %s", search_api_url)
        return None
    try:
        api_server = create_search_api_server(settings)
        api_server.start()
    except OSError as err:
        logger.warning("Could not auto-start embedded Search Web API on %s: %s", search_api_url, err)
        return None

    host, port = api_server.server_address
    logger.info("Auto-started local FastAPI Search Web API at http://%s:%d", host, port)
    return api_server


def _default_api_url(settings: Settings) -> str:
    host = "127.0.0.1" if settings.api_bind_host in ("0.0.0.0", "", "::") else settings.api_bind_host
    return f"http://{host}:{settings.api_port}"


def create_portal_server(
    *,
    host: str = "127.0.0.1",
    port: int = 18088,
    settings: Settings | None = None,
    search_api_url: str | None = None,
) -> LocalPortalHTTPServer:
    cfg = settings or Settings.from_env()
    if cfg.app_env == "production":
        raise RuntimeError("local_portal.py is strictly for local development/demo (APP_ENV=production refused)")
    api_url = (search_api_url or _default_api_url(cfg)).rstrip("/")
    profiles = load_portal_profiles()
    golden = load_golden_samples()
    doc_store = LocalDocumentStore(cfg.doc_mirror_dir, cfg.local_sql_dump_path)
    return LocalPortalHTTPServer(
        (host, port),
        settings=cfg,
        search_api_url=api_url,
        profiles=profiles,
        golden_samples=golden,
        doc_store=doc_store,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Playbook local Search Test Portal (21Vianet Playbook style, dev/demo only).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=18088, help="Bind port (default: 18088).")
    parser.add_argument("--api-url", default=None, help="Upstream Search Web API base URL (default from .env.dev).")
    parser.add_argument(
        "--no-auto-api",
        action="store_true",
        help="Do not auto-start embedded Search Web API if upstream is not already listening.",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if settings.app_env == "production":
        logger.error("Refusing to start local test portal in APP_ENV=production")
        return 2

    api_url = (args.api_url or _default_api_url(settings)).rstrip("/")
    embedded_api = None if args.no_auto_api else _maybe_start_embedded_search_api(settings, api_url)
    portal = create_portal_server(host=args.host, port=args.port, settings=settings, search_api_url=api_url)

    def _handle_stop(signum: int, _frame: object) -> None:
        logger.info("Received signal %d; stopping local test portal", signum)
        threading.Thread(target=portal.shutdown, daemon=True).start()
        if embedded_api is not None:
            threading.Thread(target=embedded_api.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    host, port = portal.server_address
    logger.info("Playbook Local Search Portal ready: http://%s:%d  (upstream API: %s)", host, port, api_url)
    try:
        portal.serve_forever()
    finally:
        portal.server_close()
        if embedded_api is not None:
            embedded_api.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
