"""FastAPI + Uvicorn internal Search Web API server (`POST /api/v1/search`, `GET /healthz`).

Usage:
    uv run python -B -m playbook_search.server
    uv run python -B -m playbook_search.server --host 127.0.0.1 --port 18081
    uv run uvicorn playbook_search.server:create_app --factory --host 127.0.0.1 --port 18081
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hmac
import json
import logging
import re
import secrets
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
import uvicorn

from .config import Settings
from .opensearch import OpenSearchClient
from .schemas import (
    ErrorResponseSchema,
    HealthzResponseSchema,
    SearchRequestSchema,
    SearchResponseSchema,
)
from .search import SearchAPIError, evaluate_healthz, execute_search


logger = logging.getLogger(__name__)

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_API_KEY_HEADER = APIKeyHeader(
    name="X-Api-Key",
    auto_error=False,
    description="Shared internal server-to-server API key (supports comma-separated rotation).",
)

_HTTP_STATUS_CODE_MAP: dict[int, str] = {
    400: "invalid_request",
    401: "invalid_api_key",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    500: "internal_error",
    503: "upstream_unavailable",
    504: "search_timeout",
}


def _redact_url(raw_url: str) -> str:
    """Strip any embedded user:pass@ credentials before logging a URL."""
    parts = urlsplit(raw_url)
    if parts.username is None and parts.password is None:
        return raw_url
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"***@{host}" + (f":{parts.port}" if parts.port is not None else "")
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _extract_request_id(header_value: str | None) -> str:
    if header_value and REQUEST_ID_RE.match(header_value.strip()):
        return header_value.strip()
    return f"req_{secrets.token_hex(6)}"


def _verify_api_key(provided: str | None, allowed_keys: tuple[str, ...]) -> bool:
    if not provided or not allowed_keys:
        return False
    provided_bytes = provided.encode("utf-8", errors="surrogatepass")
    matched = False
    for expected in allowed_keys:
        if hmac.compare_digest(provided_bytes, expected.encode("utf-8")):
            matched = True
    return matched


def _json_response(status: int, body: dict[str, Any], *, request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=body,
        headers={
            "Cache-Control": "no-store",
            "X-Request-Id": request_id,
        },
    )


def _error_response(status: int, code: str, message: str, *, request_id: str) -> JSONResponse:
    return _json_response(
        status,
        {
            "requestId": request_id,
            "error": {
                "code": code,
                "message": message,
            },
        },
        request_id=request_id,
    )


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Enforce max_body_bytes for both Content-Length and chunked transfer bodies."""
    raw_len = request.headers.get("content-length")
    if raw_len is not None:
        try:
            declared_len = int(raw_len.strip())
        except ValueError as err:
            raise SearchAPIError(400, "invalid_request", "Invalid Content-Length header") from err
        if declared_len < 0:
            raise SearchAPIError(400, "invalid_request", "Invalid Content-Length header")
        if declared_len > max_bytes:
            raise SearchAPIError(413, "payload_too_large", f"Request body exceeds {max_bytes} bytes")

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise SearchAPIError(413, "payload_too_large", f"Request body exceeds {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _request_id_for(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    if isinstance(rid, str) and rid:
        return rid
    rid = _extract_request_id(request.headers.get("x-request-id"))
    request.state.request_id = rid
    return rid


def create_app(
    settings: Settings | None = None,
    *,
    os_client: OpenSearchClient | None = None,
) -> FastAPI:
    """Create the FastAPI application for Playbook Search Web API."""
    cfg = settings or Settings.from_env()
    client = os_client or OpenSearchClient(
        cfg.opensearch_url,
        user=cfg.opensearch_user,
        password=cfg.opensearch_password,
        ca_cert=cfg.opensearch_ca_cert,
        verify_tls=cfg.opensearch_verify_tls,
        default_timeout=cfg.search_timeout_seconds,
    )

    app = FastAPI(
        title="Playbook Search Web API",
        version="1.0.0",
        description=(
            "Internal server-to-server search microservice backed by OpenSearch 3.10.1 "
            "(analysis-smartcn + approved synonyms) with fail-closed allowDocumentIds[] filtering."
        ),
        docs_url="/docs" if cfg.api_docs_enabled else None,
        redoc_url="/redoc" if cfg.api_docs_enabled else None,
        openapi_url="/openapi.json" if cfg.api_docs_enabled else None,
    )
    app.state.settings = cfg
    app.state.os_client = client

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_exception(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = _request_id_for(request)
        first = exc.errors()[0] if exc.errors() else {}
        msg = str(first.get("msg") or "Invalid request parameters")
        return _error_response(400, "invalid_request", msg, request_id=request_id)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        request_id = _request_id_for(request)
        code = _HTTP_STATUS_CODE_MAP.get(exc.status_code, "http_error")
        if exc.status_code == 404:
            message = f"Route not found: {request.url.path}"
        elif exc.status_code == 405 and request.url.path == "/api/v1/search":
            message = "Use POST for /api/v1/search"
        else:
            message = str(exc.detail)
        return _error_response(exc.status_code, code, message, request_id=request_id)

    @app.exception_handler(Exception)
    async def _handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:  # noqa: ARG001
        request_id = _request_id_for(request)
        logger.exception("Unhandled error for requestId=%s", request_id)
        return _error_response(500, "internal_error", "Internal server error", request_id=request_id)

    @app.get(
        "/healthz",
        tags=["Operations"],
        summary="Service, OpenSearch, and Sync Freshness Health Check",
        response_model=HealthzResponseSchema,
        responses={
            200: {"model": HealthzResponseSchema, "description": "Search operational (status='ok' or 'stale')."},
            503: {"model": HealthzResponseSchema, "description": "Search unavailable (status='degraded')."},
        },
    )
    async def healthz(request: Request) -> JSONResponse:
        request_id = _request_id_for(request)
        status_code, payload = await run_in_threadpool(evaluate_healthz, cfg, client)
        return _json_response(status_code, payload, request_id=request_id)

    @app.post(
        "/api/v1/search",
        tags=["Search"],
        summary="Permission-Aware Playbook Document Search",
        response_model=SearchResponseSchema,
        responses={
            200: {"model": SearchResponseSchema, "description": "Matched permitted active documents."},
            400: {"model": ErrorResponseSchema, "description": "Invalid or missing request parameters (fail-closed)."},
            401: {"model": ErrorResponseSchema, "description": "Missing or invalid X-Api-Key header."},
            413: {"model": ErrorResponseSchema, "description": "Request body exceeds 1 MB limit."},
            500: {"model": ErrorResponseSchema, "description": "Unhandled internal server error."},
            503: {"model": ErrorResponseSchema, "description": "OpenSearch unavailable, red, or read alias missing."},
            504: {"model": ErrorResponseSchema, "description": "Search timed out (partial results are never returned)."},
        },
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": SearchRequestSchema.model_json_schema(),
                    }
                },
            }
        },
    )
    async def search_documents(
        request: Request,
        api_key: str | None = Depends(_API_KEY_HEADER),
    ) -> JSONResponse:
        started = time.monotonic()
        request_id = _request_id_for(request)

        # Authenticate before reading request body to prevent unauthenticated memory exhaustion.
        if not _verify_api_key(api_key, cfg.api_keys):
            return _error_response(
                401,
                "invalid_api_key",
                "Missing or invalid X-Api-Key header",
                request_id=request_id,
            )

        try:
            raw_body = await _read_bounded_body(request, cfg.max_body_bytes)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as err:
                raise SearchAPIError(400, "invalid_request", "Request body must be valid UTF-8 JSON") from err

            result = await run_in_threadpool(
                execute_search,
                payload,
                request_id=request_id,
                settings=cfg,
                os_client=client,
            )
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            logger.info(
                "search ok requestId=%s total=%d returned=%d elapsed_ms=%.1f",
                request_id,
                result["total"],
                len(result["items"]),
                elapsed_ms,
            )
            return _json_response(200, result, request_id=request_id)
        except SearchAPIError as err:
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            logger.warning(
                "search error requestId=%s status=%d code=%s elapsed_ms=%.1f",
                request_id,
                err.status,
                err.code,
                elapsed_ms,
            )
            return _error_response(err.status, err.code, err.message, request_id=request_id)

    return app


class EmbeddedSearchServer:
    """In-process threaded Uvicorn runner for local dev helpers (e.g. tools/local_portal.py)."""

    def __init__(
        self,
        settings: Settings,
        *,
        os_client: OpenSearchClient | None = None,
    ) -> None:
        self.settings = settings
        self.app = create_app(settings, os_client=os_client)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((settings.api_bind_host, settings.api_port))
        self.server_address: tuple[str, int] = self._sock.getsockname()[:2]
        config = uvicorn.Config(
            self.app,
            host=self.server_address[0],
            port=self.server_address[1],
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        # Prevent Uvicorn from mutating process signal handlers when embedded in a thread.
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread: threading.Thread | None = None

    def start(self, *, ready_timeout: float = 5.0) -> None:
        self._thread = threading.Thread(
            target=self._server.run,
            kwargs={"sockets": [self._sock]},
            name="embedded-search-api",
            daemon=True,
        )
        self._thread.start()
        deadline = time.monotonic() + ready_timeout
        while not self._server.started and time.monotonic() < deadline:
            if not self._thread.is_alive():
                self.shutdown()
                raise RuntimeError("Embedded Uvicorn Search API exited before becoming ready")
            time.sleep(0.02)
        if not self._server.started:
            self.shutdown()
            raise RuntimeError(f"Embedded Uvicorn Search API did not become ready within {ready_timeout}s")

    def shutdown(self) -> None:
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        try:
            self._sock.close()
        except OSError:
            pass


def create_embedded_server(
    settings: Settings | None = None,
    *,
    os_client: OpenSearchClient | None = None,
) -> EmbeddedSearchServer:
    cfg = settings or Settings.from_env()
    return EmbeddedSearchServer(cfg, os_client=os_client)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Playbook OpenSearch 3.10.1 FastAPI Search Web API server.")
    parser.add_argument("--host", default=None, help="Override bind host (default from API_BIND_HOST).")
    parser.add_argument("--port", type=int, default=None, help="Override bind port (default from API_PORT / API_HOST_PORT).")
    parser.add_argument("--workers", type=int, default=None, help="Uvicorn worker count (default from API_WORKERS).")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.host is not None:
        settings = replace(settings, api_bind_host=args.host)
    if args.port is not None:
        settings = replace(settings, api_port=args.port)
    if args.workers is not None:
        if args.workers < 1:
            raise ValueError("--workers must be >= 1")
        settings = replace(settings, api_workers=args.workers)

    if not settings.api_keys:
        logger.warning("SEARCH_API_KEY is empty; all POST /api/v1/search calls will return 401 (fail-closed)")

    logger.info(
        "Starting Playbook Search Web API (FastAPI/Uvicorn) on http://%s:%d "
        "(opensearch=%s, alias=%s, docs=%s, workers=%d)",
        settings.api_bind_host,
        settings.api_port,
        _redact_url(settings.opensearch_url),
        settings.read_alias,
        "enabled" if settings.api_docs_enabled else "disabled",
        settings.api_workers,
    )

    if settings.api_workers > 1:
        uvicorn.run(
            "playbook_search.server:create_app",
            factory=True,
            host=settings.api_bind_host,
            port=settings.api_port,
            workers=settings.api_workers,
            log_level="info",
            access_log=False,
        )
    else:
        app = create_app(settings)
        uvicorn.run(
            app,
            host=settings.api_bind_host,
            port=settings.api_port,
            log_level="info",
            access_log=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
