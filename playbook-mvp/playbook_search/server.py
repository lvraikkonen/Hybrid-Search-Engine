"""Internal HTTP Search Web API server (`POST /api/v1/search`, `GET /healthz`).

Usage:
    uv run python -B -m playbook_search.server
    uv run python -B -m playbook_search.server --host 127.0.0.1 --port 18081
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import re
import secrets
import signal
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from .config import Settings
from .opensearch import OpenSearchClient
from .search import SearchAPIError, evaluate_healthz, execute_search


logger = logging.getLogger(__name__)

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _extract_request_id(header_value: str | None) -> str:
    if header_value and REQUEST_ID_RE.match(header_value.strip()):
        return header_value.strip()
    return f"req_{secrets.token_hex(6)}"


def _verify_api_key(provided: str | None, allowed_keys: tuple[str, ...]) -> bool:
    if not provided or not allowed_keys:
        return False
    matched = False
    for expected in allowed_keys:
        if hmac.compare_digest(provided, expected):
            matched = True
    return matched


class PlaybookSearchHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        settings: Settings,
        os_client: OpenSearchClient,
    ) -> None:
        self.settings = settings
        self.os_client = os_client
        super().__init__(server_address, PlaybookSearchHandler)


class PlaybookSearchHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: PlaybookSearchHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress default stderr format in favor of structured logging.
        return

    def _send_json(
        self,
        status: int,
        body: dict[str, Any],
        *,
        request_id: str | None = None,
        close_after: bool = False,
    ) -> None:
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if close_after:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if close_after:
            self.send_header("Connection", "close")
        if request_id:
            self.send_header("X-Request-Id", request_id)
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()
        if close_after:
            self._graceful_close_after_early_reply()

    def _graceful_close_after_early_reply(self) -> None:
        """Half-close write side and briefly drain unread request bytes to avoid TCP RST on 401/413."""
        try:
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            return
        try:
            self.connection.settimeout(0.2)
            drained = 0
            cap = 4 * 1024 * 1024  # Bound drain to 4 MB so huge attacks cannot tie up a worker.
            while drained < cap:
                chunk = self.connection.recv(65536)
                if not chunk:
                    break
                drained += len(chunk)
        except OSError:
            pass

    def _send_error_json(
        self,
        status: int,
        code: str,
        message: str,
        *,
        request_id: str,
        close_after: bool = False,
    ) -> None:
        self._send_json(
            status,
            {
                "requestId": request_id,
                "error": {
                    "code": code,
                    "message": message,
                },
            },
            request_id=request_id,
            close_after=close_after,
        )

    def _read_bounded_body(self, max_bytes: int) -> bytes:
        transfer_encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in transfer_encoding:
            # Reject or safely read bounded chunked stream; simple guard for S2S JSON clients.
            chunks: list[bytes] = []
            total = 0
            while True:
                size_line = self.rfile.readline(64)
                if not size_line:
                    break
                size_str = size_line.split(b";", 1)[0].strip()
                try:
                    chunk_size = int(size_str, 16)
                except ValueError as err:
                    raise SearchAPIError(400, "invalid_request", "Malformed chunked request body") from err
                if chunk_size == 0:
                    self.rfile.readline(64)
                    break
                if total + chunk_size > max_bytes:
                    raise SearchAPIError(413, "payload_too_large", f"Request body exceeds {max_bytes} bytes")
                data = self.rfile.read(chunk_size)
                self.rfile.read(2)  # trailing CRLF
                chunks.append(data)
                total += len(data)
            return b"".join(chunks)

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len.strip())
        except ValueError as err:
            raise SearchAPIError(400, "invalid_request", "Invalid Content-Length header") from err
        if length < 0:
            raise SearchAPIError(400, "invalid_request", "Invalid Content-Length header")
        if length > max_bytes:
            raise SearchAPIError(413, "payload_too_large", f"Request body exceeds {max_bytes} bytes")
        if length == 0:
            return b""
        return self.rfile.read(length)

    def do_GET(self) -> None:  # noqa: N802
        request_id = _extract_request_id(self.headers.get("X-Request-Id"))
        path = urlsplit(self.path).path

        if path == "/healthz":
            status, payload = evaluate_healthz(self.server.settings, self.server.os_client)
            self._send_json(status, payload, request_id=request_id)
            return

        if path == "/api/v1/search":
            self._send_error_json(405, "method_not_allowed", "Use POST for /api/v1/search", request_id=request_id)
            return

        self._send_error_json(404, "not_found", f"Route not found: {path}", request_id=request_id)

    def do_POST(self) -> None:  # noqa: N802
        started = time.monotonic()
        request_id = _extract_request_id(self.headers.get("X-Request-Id"))
        path = urlsplit(self.path).path

        if path != "/api/v1/search":
            self._send_error_json(404, "not_found", f"Route not found: {path}", request_id=request_id)
            return

        settings = self.server.settings
        if not _verify_api_key(self.headers.get("X-Api-Key"), settings.api_keys):
            self._send_error_json(
                401,
                "invalid_api_key",
                "Missing or invalid X-Api-Key header",
                request_id=request_id,
                close_after=True,
            )
            return

        try:
            raw_body = self._read_bounded_body(settings.max_body_bytes)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as err:
                raise SearchAPIError(400, "invalid_request", "Request body must be valid UTF-8 JSON") from err

            result = execute_search(
                payload,
                request_id=request_id,
                settings=settings,
                os_client=self.server.os_client,
            )
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            logger.info(
                "search ok requestId=%s total=%d returned=%d elapsed_ms=%.1f",
                request_id,
                result["total"],
                len(result["items"]),
                elapsed_ms,
            )
            self._send_json(200, result, request_id=request_id)
        except SearchAPIError as err:
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            logger.warning(
                "search error requestId=%s status=%d code=%s elapsed_ms=%.1f",
                request_id,
                err.status,
                err.code,
                elapsed_ms,
            )
            self._send_error_json(
                err.status,
                err.code,
                err.message,
                request_id=request_id,
                close_after=(err.status == 413),
            )
        except Exception:  # noqa: BLE001
            logger.exception("Unhandled error for requestId=%s", request_id)
            self._send_error_json(500, "internal_error", "Internal server error", request_id=request_id)


def create_server(
    settings: Settings | None = None,
    *,
    os_client: OpenSearchClient | None = None,
) -> PlaybookSearchHTTPServer:
    cfg = settings or Settings.from_env()
    client = os_client or OpenSearchClient(
        cfg.opensearch_url,
        user=cfg.opensearch_user,
        password=cfg.opensearch_password,
        ca_cert=cfg.opensearch_ca_cert,
        verify_tls=cfg.opensearch_verify_tls,
        default_timeout=cfg.search_timeout_seconds,
    )
    return PlaybookSearchHTTPServer((cfg.api_bind_host, cfg.api_port), settings=cfg, os_client=client)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Playbook OpenSearch 3.10.1 Search Web API server.")
    parser.add_argument("--host", default=None, help="Override bind host (default from API_BIND_HOST).")
    parser.add_argument("--port", type=int, default=None, help="Override bind port (default from API_PORT / API_HOST_PORT).")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.host is not None:
        settings = replace(settings, api_bind_host=args.host)
    if args.port is not None:
        settings = replace(settings, api_port=args.port)

    if not settings.api_keys:
        logger.warning("SEARCH_API_KEY is empty; all POST /api/v1/search calls will return 401 (fail-closed)")

    server = create_server(settings)

    def _handle_stop(signum: int, _frame: object) -> None:
        logger.info("Received signal %d; shutting down Search Web API", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    host, port = server.server_address
    logger.info(
        "Playbook Search Web API listening on http://%s:%d (opensearch=%s, alias=%s)",
        host,
        port,
        settings.opensearch_url,
        settings.read_alias,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
