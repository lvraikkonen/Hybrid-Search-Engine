"""Unit and loopback HTTP tests for Playbook Search Web API (`POST /api/v1/search`, `GET /healthz`)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playbook_search.config import Settings
from playbook_search.opensearch import OpenSearchError, OpenSearchTimeoutError, OpenSearchUnavailableError
from playbook_search.search import (
    SearchAPIError,
    evaluate_healthz,
    execute_search,
    validate_search_request,
)
from playbook_search.server import _redact_url, _verify_api_key, create_app


class StubSearchOpenSearchClient:
    def __init__(self) -> None:
        self.last_search_body: dict[str, Any] | None = None
        self.search_call_count = 0
        self.next_search_response: Any = None
        self.next_search_exc: Exception | None = None
        self.health_status = "green"
        self.alias_targets = ["playbook-docs-v1"]
        self.doc_count = 2
        self.health_exc: Exception | None = None

    def search(self, target: str, body: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        self.search_call_count += 1
        self.last_search_body = body
        if self.next_search_exc is not None:
            raise self.next_search_exc
        if self.next_search_response is not None:
            return self.next_search_response
        return {
            "timed_out": False,
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "hits": {
                "total": {"value": 1, "relation": "eq"},
                "hits": [
                    {
                        "_id": "101",
                        "_score": 5.2,
                        "_source": {
                            "document_id": 101,
                            "status": 1,
                            "business_category": 0,
                            "text_format_type": 1,
                            "slug": "renewal-guide",
                            "title": "续订操作指南",
                            "title_en": "Renewal Guide",
                            "teaser_zh": "原始纯文本摘要，含 <TenantId> 与 &lt;literal&gt;。",
                            "teaser_en": "Raw teaser with <script>alert(1)</script> & <TenantId>.",
                        },
                        "highlight": {
                            "languages.zh.search_text": [
                                "本文介绍如何<mark>续订</mark>订阅，请填写 &lt;TenantId&gt; &amp; 信息。"
                            ]
                        },
                    }
                ],
            },
        }

    def cluster_health(self, *, timeout: float | None = None) -> dict[str, Any]:
        if self.health_exc is not None:
            raise self.health_exc
        return {"status": self.health_status}

    def get_alias_targets(self, alias: str, *, timeout: float | None = None) -> list[str]:
        if self.health_exc is not None:
            raise self.health_exc
        return list(self.alias_targets)

    def count(self, target: str, query: dict[str, Any] | None = None, *, timeout: float | None = None) -> int:
        if self.health_exc is not None:
            raise self.health_exc
        return self.doc_count


class SearchContractTests(unittest.TestCase):
    def _settings(self, tmpdir: Path, **extra: str) -> Settings:
        mirror = tmpdir / "mirror"
        env = {
            "APP_ENV": "test",
            "OPENSEARCH_URL": "http://127.0.0.1:29200",
            "SEARCH_API_KEY": "key-primary,key-secondary",
            "PORTAL_DOC_BASE_URL": "https://example.com/documents",
            "DOC_MIRROR_DIR": str(mirror),
            "SYNC_STATE_PATH": str(mirror / ".sync_state.json"),
            "SYNC_LOCK_PATH": str(mirror / ".sync.lock"),
        }
        env.update(extra)
        return Settings.from_env(env)

    def test_fail_closed_allow_document_ids_validation(self) -> None:
        bad_payloads: list[Any] = [
            "not-an-object",
            {"keyword": "续订"},  # missing allowDocumentIds
            {"allowDocumentIds": None, "keyword": "续订"},
            {"allowDocumentIds": "101", "keyword": "续订"},
            {"allowDocumentIds": 101, "keyword": "续订"},
            {"allowDocumentIds": [True], "keyword": "续订"},  # bool is subclass of int in Python!
            {"allowDocumentIds": [0], "keyword": "续订"},
            {"allowDocumentIds": [-5], "keyword": "续订"},
            {"allowDocumentIds": ["101"], "keyword": "续订"},
            {"allowDocumentIds": list(range(1, 65538)), "keyword": "续订"},  # > 65536
        ]
        for payload in bad_payloads:
            with self.subTest(payload=str(payload)[:80]):
                with self.assertRaises(SearchAPIError) as ctx:
                    validate_search_request(payload)
                self.assertEqual(ctx.exception.status, 400)
                self.assertEqual(ctx.exception.code, "invalid_request")

    def test_fail_closed_other_fields_and_empty_array_validation_order(self) -> None:
        bad_payloads = [
            {"allowDocumentIds": [], "keyword": "   "},  # empty array MUST NOT bypass keyword validation!
            {"allowDocumentIds": [101], "keyword": "a" * 501},
            {"allowDocumentIds": [101], "keyword": "续订", "language": "fr-fr"},
            {"allowDocumentIds": [101], "keyword": "续订", "language": None},
            {"allowDocumentIds": [101], "keyword": "续订", "businessCategory": "0"},
            {"allowDocumentIds": [101], "keyword": "续订", "businessCategory": True},
            {"allowDocumentIds": [101], "keyword": "续订", "businessCategory": 2},
            {"allowDocumentIds": [101], "keyword": "续订", "highlight": "true"},
            {"allowDocumentIds": [101], "keyword": "续订", "highlight": 1},
            {"allowDocumentIds": [101], "keyword": "续订", "page": 0},
            {"allowDocumentIds": [101], "keyword": "续订", "pageSize": 51},
            {"allowDocumentIds": [101], "keyword": "续订", "page": 201, "pageSize": 50},  # 10050 > 10000
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(SearchAPIError) as ctx:
                    validate_search_request(payload)
                self.assertEqual(ctx.exception.status, 400)

    def test_empty_allow_document_ids_short_circuits_zero_engine_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub = StubSearchOpenSearchClient()
            resp = execute_search(
                {"allowDocumentIds": [], "keyword": "续订", "page": 2, "pageSize": 5},
                request_id="req_empty",
                settings=self._settings(Path(tmp)),
                os_client=stub,  # type: ignore[arg-type]
            )
            self.assertEqual(stub.search_call_count, 0)
            self.assertEqual(resp, {"requestId": "req_empty", "items": [], "total": 0, "page": 2, "pageSize": 5})

    def test_dsl_shapes_and_highlight_xss_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = self._settings(Path(tmp))
            stub = StubSearchOpenSearchClient()

            # 1. highlight=false with engine highlight hit -> strips <mark> & unescapes once
            r_plain = execute_search(
                {"allowDocumentIds": [205, 101, 101], "keyword": "续订", "language": "ZH-CN", "highlight": False},
                request_id="req_1",
                settings=settings,
                os_client=stub,  # type: ignore[arg-type]
            )
            assert stub.last_search_body is not None
            self.assertEqual(stub.last_search_body["highlight"]["encoder"], "html")
            self.assertNotIn("title", stub.last_search_body["highlight"]["fields"])
            self.assertEqual(stub.last_search_body["query"]["bool"]["filter"][1], {"terms": {"document_id": [101, 205]}})
            item = r_plain["items"][0]
            self.assertEqual(item["id"], 101)
            self.assertEqual(item["title"], "续订操作指南")
            self.assertEqual(item["content"], "本文介绍如何续订订阅，请填写 <TenantId> & 信息。")
            self.assertEqual(item["TextFormatType"], 1)
            self.assertEqual(item["url"], "https://example.com/documents/renewal-guide")

            # 2. highlight=true with engine highlight hit -> passthrough (keeps escaped &lt;TenantId&gt; + <mark>)
            r_hl = execute_search(
                {"allowDocumentIds": [101], "keyword": "续订", "language": "zh-cn", "highlight": True},
                request_id="req_2",
                settings=settings,
                os_client=stub,  # type: ignore[arg-type]
            )
            self.assertEqual(
                r_hl["items"][0]["content"],
                "本文介绍如何<mark>续订</mark>订阅，请填写 &lt;TenantId&gt; &amp; 信息。",
            )
            # title is ALWAYS plain text
            self.assertEqual(r_hl["items"][0]["title"], "续订操作指南")

            # 3. Teaser fallback: highlight=false MUST NOT unescape literal &lt;literal&gt; in teaser;
            #    highlight=true MUST html.escape() raw teaser to prevent XSS!
            stub.next_search_response = {
                "timed_out": False,
                "_shards": {"failed": 0},
                "hits": {
                    "total": {"value": 1},
                    "hits": [
                        {
                            "_id": "101",
                            "_source": {
                                "document_id": 101,
                                "status": 1,
                                "business_category": 0,
                                "text_format_type": 1,
                                "slug": "renewal-guide",
                                "title": "续订操作指南",
                                "title_en": "",  # Empty TitleEn -> falls back to Title in en-us!
                                "teaser_zh": "原始纯文本摘要，含 <TenantId> 与 &lt;literal&gt;。",
                                "teaser_en": "Raw teaser with <script>alert(1)</script> & <TenantId>.",
                            },
                        }
                    ],
                },
            }
            r_teaser_plain = execute_search(
                {"allowDocumentIds": [101], "keyword": "续订", "language": "zh-cn", "highlight": False},
                request_id="req_3",
                settings=settings,
                os_client=stub,  # type: ignore[arg-type]
            )
            self.assertEqual(r_teaser_plain["items"][0]["content"], "原始纯文本摘要，含 <TenantId> 与 &lt;literal&gt;。")

            r_teaser_hl = execute_search(
                {"allowDocumentIds": [101], "keyword": "renewal", "language": "en-us", "highlight": True},
                request_id="req_4",
                settings=settings,
                os_client=stub,  # type: ignore[arg-type]
            )
            self.assertEqual(stub.last_search_body["highlight"]["fragment_size"], 320)
            self.assertEqual(r_teaser_hl["items"][0]["title"], "续订操作指南")  # TitleEn empty -> fallback Title
            self.assertEqual(
                r_teaser_hl["items"][0]["content"],
                "Raw teaser with &lt;script&gt;alert(1)&lt;/script&gt; &amp; &lt;TenantId&gt;.",
            )

    def test_timeout_and_upstream_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = self._settings(Path(tmp))
            stub = StubSearchOpenSearchClient()

            # timed_out=true MUST map to 504, never partial 200!
            stub.next_search_response = {"timed_out": True, "_shards": {"failed": 0}, "hits": {"total": {"value": 30}, "hits": []}}
            with self.assertRaises(SearchAPIError) as ctx:
                execute_search({"allowDocumentIds": [101], "keyword": "续订"}, request_id="req_t", settings=settings, os_client=stub)  # type: ignore[arg-type]
            self.assertEqual((ctx.exception.status, ctx.exception.code), (504, "search_timeout"))

            stub.next_search_response = None
            stub.next_search_exc = OpenSearchTimeoutError("socket timeout")
            with self.assertRaises(SearchAPIError) as ctx:
                execute_search({"allowDocumentIds": [101], "keyword": "续订"}, request_id="req_t2", settings=settings, os_client=stub)  # type: ignore[arg-type]
            self.assertEqual((ctx.exception.status, ctx.exception.code), (504, "search_timeout"))

            stub.next_search_exc = OpenSearchUnavailableError("connection refused")
            with self.assertRaises(SearchAPIError) as ctx:
                execute_search({"allowDocumentIds": [101], "keyword": "续订"}, request_id="req_u", settings=settings, os_client=stub)  # type: ignore[arg-type]
            self.assertEqual((ctx.exception.status, ctx.exception.code), (503, "upstream_unavailable"))

            # Generic OpenSearchError must NOT leak raw internal exception details to callers
            stub.next_search_exc = OpenSearchError("internal cluster host 10.0.0.9 failed")
            with self.assertRaises(SearchAPIError) as ctx:
                execute_search({"allowDocumentIds": [101], "keyword": "续订"}, request_id="req_e", settings=settings, os_client=stub)  # type: ignore[arg-type]
            self.assertEqual((ctx.exception.status, ctx.exception.code), (503, "upstream_unavailable"))
            self.assertNotIn("10.0.0.9", ctx.exception.message)

    def test_healthz_three_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = self._settings(Path(tmp))
            docs_dir = settings.doc_mirror_dir / "docs"
            docs_dir.mkdir(parents=True)
            (docs_dir / "101.json").write_text(json.dumps({"id": 101, "status": 1}), encoding="utf-8")
            (docs_dir / "102.json").write_text(json.dumps({"id": 102, "status": 1}), encoding="utf-8")
            (docs_dir / "103.json").write_text(json.dumps({"id": 103, "status": 0}), encoding="utf-8")

            now = datetime(2026, 12, 15, 4, 0, 0, tzinfo=timezone.utc)
            settings.sync_state_path.write_text(
                json.dumps(
                    {
                        "last_synced_commit": "abc1234",
                        "last_sync_at": (now - timedelta(hours=2)).isoformat(),
                        "expected_doc_count": 2,
                    }
                ),
                encoding="utf-8",
            )
            stub = StubSearchOpenSearchClient()

            # 1. ok (200)
            code, body = evaluate_healthz(settings, stub, now_utc=now)  # type: ignore[arg-type]
            self.assertEqual(code, 200)
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["expectedDocCount"], 2)
            self.assertEqual(body["indexedDocCount"], 2)

            # 2. stale (200) when sync age > 26h
            code, body = evaluate_healthz(settings, stub, now_utc=now + timedelta(hours=25))  # type: ignore[arg-type]
            self.assertEqual(code, 200)
            self.assertEqual(body["status"], "stale")

            # 3. stale (200) when count mismatches
            stub.doc_count = 1
            code, body = evaluate_healthz(settings, stub, now_utc=now)  # type: ignore[arg-type]
            self.assertEqual(code, 200)
            self.assertEqual(body["status"], "stale")
            stub.doc_count = 2

            # 4. degraded (503) when alias missing or OpenSearch unreachable
            stub.alias_targets = []
            code, body = evaluate_healthz(settings, stub, now_utc=now)  # type: ignore[arg-type]
            self.assertEqual(code, 503)
            self.assertEqual(body["status"], "degraded")

            stub.alias_targets = ["playbook-docs-v1"]
            stub.health_exc = OpenSearchUnavailableError("down")
            code, body = evaluate_healthz(settings, stub, now_utc=now)  # type: ignore[arg-type]
            self.assertEqual(code, 503)
            self.assertEqual(body["status"], "degraded")

    def test_fastapi_auth_validation_payload_limit_errors_and_healthz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = self._settings(Path(tmp))
            stub = StubSearchOpenSearchClient()
            app = create_app(settings, os_client=stub)  # type: ignore[arg-type]
            client = TestClient(app, raise_server_exceptions=False)

            # Missing X-Api-Key -> 401
            resp = client.post("/api/v1/search", content=b"{}", headers={"Content-Type": "application/json"})
            self.assertEqual(resp.status_code, 401)
            self.assertEqual(resp.json()["error"]["code"], "invalid_api_key")
            self.assertEqual(resp.headers.get("cache-control"), "no-store")
            self.assertTrue(resp.headers.get("x-request-id"))

            # Non-ASCII X-Api-Key (direct unit check + raw latin-1 wire bytes) -> 401, never 500!
            self.assertFalse(_verify_api_key("caf\u00e9", ("key-primary",)))
            self.assertFalse(_verify_api_key("中文密钥", ("key-primary",)))
            resp = client.post(
                "/api/v1/search",
                content=b"{}",
                headers=[(b"content-type", b"application/json"), (b"x-api-key", b"caf\xe9")],
            )
            self.assertEqual(resp.status_code, 401)
            self.assertEqual(resp.json()["error"]["code"], "invalid_api_key")

            # URL credential redaction helper
            self.assertEqual(_redact_url("https://admin:s3cret@os.internal:9200"), "https://***@os.internal:9200")
            self.assertEqual(_redact_url("http://127.0.0.1:29200"), "http://127.0.0.1:29200")

            # Rotated secondary X-Api-Key + valid payload -> 200 + echoed requestId
            resp = client.post(
                "/api/v1/search",
                json={"allowDocumentIds": [101], "keyword": "续订"},
                headers={"X-Api-Key": "key-secondary", "X-Request-Id": "trace-42"},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["requestId"], "trace-42")
            self.assertEqual(resp.headers.get("x-request-id"), "trace-42")
            self.assertEqual(data["total"], 1)
            self.assertEqual(data["items"][0]["TextFormatType"], 1)

            # Strict fail-closed validation returns 400 (NOT FastAPI/Pydantic 422!)
            for bad_body in (
                {"keyword": "续订"},
                {"allowDocumentIds": [101], "keyword": "续订", "businessCategory": "0"},
                {"allowDocumentIds": [101], "keyword": "续订", "highlight": "true"},
            ):
                resp = client.post(
                    "/api/v1/search",
                    json=bad_body,
                    headers={"X-Api-Key": "key-primary"},
                )
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(resp.json()["error"]["code"], "invalid_request")

            # Malformed JSON -> 400
            resp = client.post(
                "/api/v1/search",
                content=b"{not-json",
                headers={"Content-Type": "application/json", "X-Api-Key": "key-primary"},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.json()["error"]["code"], "invalid_request")

            # Payload > 1 MB -> 413
            oversized = b'{"allowDocumentIds":[1],"keyword":"' + (b"a" * (1024 * 1024 + 32)) + b'"}'
            resp = client.post(
                "/api/v1/search",
                content=oversized,
                headers={"Content-Type": "application/json", "X-Api-Key": "key-primary"},
            )
            self.assertEqual(resp.status_code, 413)
            self.assertEqual(resp.json()["error"]["code"], "payload_too_large")

            # Method not allowed (405) and route not found (404) use unified error JSON
            resp = client.get("/api/v1/search")
            self.assertEqual(resp.status_code, 405)
            self.assertEqual(resp.json()["error"]["code"], "method_not_allowed")

            resp = client.get("/no-such-route")
            self.assertEqual(resp.status_code, 404)
            self.assertEqual(resp.json()["error"]["code"], "not_found")

            # Unhandled exception -> 500 internal_error with zero stack trace leak
            stub.next_search_exc = RuntimeError("sensitive internal detail")
            resp = client.post(
                "/api/v1/search",
                json={"allowDocumentIds": [101], "keyword": "续订"},
                headers={"X-Api-Key": "key-primary"},
            )
            self.assertEqual(resp.status_code, 500)
            body_500 = resp.json()
            self.assertEqual(body_500["error"]["code"], "internal_error")
            self.assertNotIn("sensitive internal detail", body_500["error"]["message"])
            stub.next_search_exc = None

            # GET /healthz needs no X-Api-Key
            resp = client.get("/healthz")
            self.assertEqual(resp.status_code, 200)
            self.assertIn(resp.json()["status"], ("ok", "stale"))

    def test_openapi_schema_and_docs_env_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub = StubSearchOpenSearchClient()

            # Non-production defaults to docs enabled
            dev_app = create_app(self._settings(Path(tmp), APP_ENV="development"), os_client=stub)  # type: ignore[arg-type]
            dev_client = TestClient(dev_app)
            schema_resp = dev_client.get("/openapi.json")
            self.assertEqual(schema_resp.status_code, 200)
            spec = schema_resp.json()
            self.assertIn("/api/v1/search", spec["paths"])
            self.assertIn("/healthz", spec["paths"])
            self.assertIn("APIKeyHeader", spec["components"]["securitySchemes"])
            req_props = spec["paths"]["/api/v1/search"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
            self.assertIn("allowDocumentIds", req_props)
            self.assertIn("highlight", req_props)
            item_props = spec["components"]["schemas"]["SearchResultItemSchema"]["properties"]
            self.assertIn("TextFormatType", item_props)
            self.assertEqual(dev_client.get("/docs").status_code, 200)

            # Production defaults to docs disabled
            prod_app = create_app(self._settings(Path(tmp), APP_ENV="production"), os_client=stub)  # type: ignore[arg-type]
            prod_client = TestClient(prod_app)
            self.assertEqual(prod_client.get("/docs").status_code, 404)
            self.assertEqual(prod_client.get("/openapi.json").status_code, 404)

            # Production with explicit API_DOCS_ENABLED=true enables internal OpenAPI/Swagger
            prod_docs_app = create_app(
                self._settings(Path(tmp), APP_ENV="production", API_DOCS_ENABLED="true"),
                os_client=stub,  # type: ignore[arg-type]
            )
            prod_docs_client = TestClient(prod_docs_app)
            self.assertEqual(prod_docs_client.get("/openapi.json").status_code, 200)


if __name__ == "__main__":
    unittest.main()
