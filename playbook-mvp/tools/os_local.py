#!/usr/bin/env python3
"""Local OpenSearch 3.10.1 bootstrap, index initialization, and capability verification.

Uses only Python 3.12 stdlib (run via `uv run python -B tools/os_local.py ...`).
Reads connection defaults from `.env.dev` if environment variables are not set.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from html import unescape
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPHandler, HTTPSHandler, ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
ENV_DEV = ROOT / ".env.dev"
SYNONYMS_PATH = ROOT / "config/synonyms.json"
INDEX_NAME = "playbook-docs-v1"
READ_ALIAS = "playbook-docs-read"
WRITE_ALIAS = "playbook-docs-write"
SMOKE_INDEX = "playbook-os-smoke-check"


def load_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip("'\"")
    return values


def get_config() -> dict[str, str]:
    file_env = load_dotenv(ENV_DEV)
    host_port = os.environ.get("OPENSEARCH_HOST_PORT") or file_env.get("OPENSEARCH_HOST_PORT", "29200")
    url = (
        os.environ.get("OPENSEARCH_LOCAL_URL")
        or file_env.get("OPENSEARCH_LOCAL_URL")
        or f"http://127.0.0.1:{host_port}"
    )
    return {
        "url": url.rstrip("/"),
        "user": os.environ.get("OPENSEARCH_USER") or file_env.get("OPENSEARCH_USER", ""),
        "password": os.environ.get("OPENSEARCH_PASSWORD") or file_env.get("OPENSEARCH_PASSWORD", ""),
        "ca_cert": os.environ.get("OPENSEARCH_CA_CERT") or file_env.get("OPENSEARCH_CA_CERT", ""),
        "verify_tls": (
            os.environ.get("OPENSEARCH_VERIFY_TLS") or file_env.get("OPENSEARCH_VERIFY_TLS", "true")
        ).lower()
        not in ("false", "0", "no"),
    }


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


class OpenSearchHTTPError(RuntimeError):
    def __init__(self, status: int, message: str, payload: object = None):
        super().__init__(message)
        self.status = status
        self.payload = payload


def os_request(
    method: str,
    path: str,
    body: object = None,
    expected: int | tuple[int, ...] = 200,
    *,
    cfg: dict[str, str] | None = None,
) -> dict | list | str:
    conf = cfg or get_config()
    is_bytes = isinstance(body, (bytes, bytearray))
    headers = {"Content-Type": "application/x-ndjson" if is_bytes else "application/json"}
    if conf["user"]:
        token = base64.b64encode(f"{conf['user']}:{conf['password']}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {token}"

    handlers: list[object] = [ProxyHandler({})]
    if conf["url"].startswith("https://"):
        if conf["verify_tls"]:
            ctx = ssl.create_default_context(cafile=conf["ca_cert"] or None)
        else:
            raise RuntimeError("Refusing insecure HTTPS with verify_tls=false; provide OPENSEARCH_CA_CERT or use local HTTP")
        handlers.append(HTTPSHandler(context=ctx))
    else:
        handlers.append(HTTPHandler())

    opener = build_opener(*handlers)
    data = bytes(body) if is_bytes else (None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"))
    req = Request(conf["url"] + path, data=data, headers=headers, method=method)
    try:
        resp = opener.open(req, timeout=30)
    except HTTPError as err:
        resp = err
    except URLError as err:
        raise RuntimeError(f"Cannot connect to OpenSearch at {conf['url']}{path}: {err}") from err

    with resp:
        status = resp.code
        raw = resp.read().decode("utf-8", errors="replace")

    parsed: object = None
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw

    accepted = expected if isinstance(expected, tuple) else (expected,)
    if status not in accepted:
        raise OpenSearchHTTPError(status, f"{method} {path} returned HTTP {status} (expected {accepted}): {raw[:400]}", parsed)
    return parsed if parsed is not None else {"status": status}


def load_approved_synonyms() -> list[str]:
    data = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
    require(data.get("review_status") == "approved", "config/synonyms.json must have review_status == 'approved'")
    rules = [r.strip().lower() for r in data.get("approved_rules", []) if isinstance(r, str) and r.strip()]
    require(len(rules) >= 1, "No approved synonym rules found in config/synonyms.json")
    return rules


def build_index_definition(*, include_aliases: bool = True) -> dict:
    synonyms = load_approved_synonyms()
    definition: dict = {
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
            READ_ALIAS: {},
            WRITE_ALIAS: {},
        }
    return definition


def cmd_status() -> dict:
    cfg = get_config()
    info = os_request("GET", "/", cfg=cfg)
    health = os_request("GET", "/_cluster/health", cfg=cfg)
    plugins = os_request("GET", "/_cat/plugins?format=json", cfg=cfg)
    aliases = os_request("GET", "/_aliases", cfg=cfg)

    assert isinstance(info, dict) and isinstance(health, dict) and isinstance(plugins, list) and isinstance(aliases, dict)
    read_targets = [idx for idx, meta in aliases.items() if READ_ALIAS in meta.get("aliases", {})]
    write_targets = [idx for idx, meta in aliases.items() if WRITE_ALIAS in meta.get("aliases", {})]

    summary = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "url": cfg["url"],
        "cluster_name": info.get("cluster_name"),
        "node_name": info.get("name"),
        "distribution": info.get("version", {}).get("distribution"),
        "version": info.get("version", {}).get("number"),
        "lucene_version": info.get("version", {}).get("lucene_version"),
        "cluster_status": health.get("status"),
        "plugins": sorted({p.get("component") for p in plugins if isinstance(p, dict) and p.get("component")}),
        "read_alias_targets": read_targets,
        "write_alias_targets": write_targets,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def cmd_init_index() -> dict:
    cfg = get_config()
    existing = os_request("GET", f"/{INDEX_NAME}", expected=(200, 404), cfg=cfg)
    created = False
    if isinstance(existing, dict) and existing.get("status") == 404 or (
        isinstance(existing, dict) and INDEX_NAME not in existing
    ):
        os_request("PUT", f"/{INDEX_NAME}", build_index_definition(include_aliases=True), expected=200, cfg=cfg)
        created = True
    else:
        # Ensure both read/write aliases are explicitly bound even if index already existed.
        os_request(
            "POST",
            "/_aliases",
            {
                "actions": [
                    {"add": {"index": INDEX_NAME, "alias": READ_ALIAS}},
                    {"add": {"index": INDEX_NAME, "alias": WRITE_ALIAS}},
                ]
            },
            expected=200,
            cfg=cfg,
        )

    alias_resp = os_request("GET", f"/{INDEX_NAME}/_alias", expected=200, cfg=cfg)
    assert isinstance(alias_resp, dict)
    bound_aliases = sorted(alias_resp.get(INDEX_NAME, {}).get("aliases", {}).keys())
    require(READ_ALIAS in bound_aliases and WRITE_ALIAS in bound_aliases, f"Aliases missing on {INDEX_NAME}: {bound_aliases}")

    result = {
        "index": INDEX_NAME,
        "created": created,
        "aliases": bound_aliases,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def analyze_tokens(index: str, analyzer: str, text: str, cfg: dict[str, str]) -> list[str]:
    resp = os_request("POST", f"/{index}/_analyze", {"analyzer": analyzer, "text": text}, expected=200, cfg=cfg)
    assert isinstance(resp, dict)
    return [t["token"] for t in resp.get("tokens", [])]


def run_smoke_verification(cfg: dict[str, str]) -> dict:
    os_request("DELETE", f"/{SMOKE_INDEX}", expected=(200, 404), cfg=cfg)
    os_request("PUT", f"/{SMOKE_INDEX}", build_index_definition(include_aliases=False), expected=200, cfg=cfg)
    try:
        bulk_lines = [
            json.dumps({"index": {"_index": SMOKE_INDEX, "_id": "101"}}),
            json.dumps(
                {
                    "document_id": 101,
                    "status": 1,
                    "business_category": 0,
                    "text_format_type": 1,
                    "language_mode": 2,
                    "slug": "renewal-guide",
                    "content_sha256": "smoke-sha-101",
                    "updated_time": "2026-09-28T10:54:58",
                    "synced_commit": "smoke",
                    "teaser_zh": "本文介绍如何续订订阅及配置 <TenantId> 参数。",
                    "teaser_en": "This guide explains how to renew Azure RI and configure <TenantId>.",
                    "title": "续订操作指南",
                    "title_en": "Renewal Operations Guide",
                    "languages": {
                        "zh": {
                            "headings": ["续订步骤"],
                            "search_text": "本文介绍如何续订订阅，请在门户填写 <TenantId> 与预留实例信息。",
                        },
                        "en": {
                            "headings": ["Renewal Steps"],
                            "search_text": "This guide explains how to renew subscriptions and Azure RI with <TenantId>.",
                        },
                    },
                },
                ensure_ascii=False,
            ),
            json.dumps({"index": {"_index": SMOKE_INDEX, "_id": "102"}}),
            json.dumps(
                {
                    "document_id": 102,
                    "status": 0,
                    "business_category": 0,
                    "text_format_type": 1,
                    "language_mode": 2,
                    "slug": "disabled-renewal-doc",
                    "content_sha256": "smoke-sha-102",
                    "updated_time": "2026-09-28T10:54:58",
                    "synced_commit": "smoke",
                    "teaser_zh": "已禁用的续订旧文档",
                    "teaser_en": "Disabled renewal doc",
                    "title": "已禁用续订文档",
                    "title_en": "Disabled Renewal Doc",
                    "languages": {
                        "zh": {"headings": [], "search_text": "这篇续订文档 status=0，即使传入 allowDocumentIds 也必须被拦截。"},
                        "en": {"headings": [], "search_text": "Disabled status=0 renewal document."},
                    },
                },
                ensure_ascii=False,
            ),
            json.dumps({"index": {"_index": SMOKE_INDEX, "_id": "205"}}),
            json.dumps(
                {
                    "document_id": 205,
                    "status": 1,
                    "business_category": 1,
                    "text_format_type": 1,
                    "language_mode": 2,
                    "slug": "unpermitted-renewal-doc",
                    "content_sha256": "smoke-sha-205",
                    "updated_time": "2026-09-28T10:54:58",
                    "synced_commit": "smoke",
                    "teaser_zh": "未授权的 OSPA 续订文档",
                    "teaser_en": "Unpermitted OSPA renewal doc",
                    "title": "OSPA 续订内部规范",
                    "title_en": "OSPA Renewal Internal Spec",
                    "languages": {
                        "zh": {"headings": [], "search_text": "这篇续订文档不在当前请求的 allowDocumentIds 中。"},
                        "en": {"headings": [], "search_text": "Unpermitted OSPA renewal spec."},
                    },
                },
                ensure_ascii=False,
            ),
        ]
        ndjson = ("\n".join(bulk_lines) + "\n").encode("utf-8")
        bulk_resp = os_request("POST", f"/{SMOKE_INDEX}/_bulk?refresh=true", ndjson, expected=200, cfg=cfg)
        assert isinstance(bulk_resp, dict)
        item_statuses = [list(item.values())[0]["status"] for item in bulk_resp.get("items", [])]
        require(all(200 <= s < 300 for s in item_statuses), f"Smoke bulk write failed: {item_statuses}")

        # 1. Query with allowDocumentIds=[101, 102] (102 has status=0 -> must be filtered out; 205 not in list -> filtered out)
        dsl = {
            "from": 0,
            "size": 10,
            "track_total_hits": True,
            "timeout": "3s",
            "_source": ["document_id", "status", "title", "teaser_zh"],
            "query": {
                "bool": {
                    "must": [
                        {
                            "dis_max": {
                                "tie_breaker": 0.0,
                                "queries": [
                                    {
                                        "multi_match": {
                                            "_name": "zh_primary",
                                            "query": "续订 RI",
                                            "type": "best_fields",
                                            "minimum_should_match": "70%",
                                            "fields": ["title^3", "languages.zh.headings^2", "languages.zh.search_text^1"],
                                        }
                                    }
                                ],
                            }
                        }
                    ],
                    "filter": [
                        {"term": {"status": 1}},
                        {"terms": {"document_id": [101, 102]}},
                    ],
                }
            },
            "highlight": {
                "encoder": "html",
                "pre_tags": ["<mark>"],
                "post_tags": ["</mark>"],
                "number_of_fragments": 1,
                "fragment_size": 180,
                "order": "score",
                "fields": {"languages.zh.search_text": {}},
            },
        }
        search_resp = os_request("POST", f"/{SMOKE_INDEX}/_search", dsl, expected=200, cfg=cfg)
        assert isinstance(search_resp, dict)
        require(search_resp.get("timed_out") is False, "Search unexpectedly timed out")
        total = search_resp["hits"]["total"]["value"]
        hits = search_resp["hits"]["hits"]
        require(total == 1 and len(hits) == 1, f"Expected exactly 1 permitted active doc, got total={total}")
        hit = hits[0]
        require(hit["_source"]["document_id"] == 101, f"Unexpected hit document_id: {hit['_source']['document_id']}")

        raw_fragment = hit["highlight"]["languages.zh.search_text"][0]
        require("&lt;TenantId&gt;" in raw_fragment and "<mark>" in raw_fragment, f"encoder=html failed: {raw_fragment}")
        plain_fragment = unescape(re.sub(r"</?mark>", "", raw_fragment))
        require("<TenantId>" in plain_fragment and "<mark>" not in plain_fragment, f"Plain unescape failed: {plain_fragment}")

        # 2. Verify bulk delete of non-existent doc sets top-level errors=true with per-item status=404
        del_payload = (json.dumps({"delete": {"_index": SMOKE_INDEX, "_id": "999999"}}) + "\n").encode("utf-8")
        del_resp = os_request("POST", f"/{SMOKE_INDEX}/_bulk", del_payload, expected=200, cfg=cfg)
        assert isinstance(del_resp, dict)
        del_item = del_resp["items"][0]["delete"]
        require(del_item["status"] == 404, f"Expected 404 for missing doc delete, got {del_item}")

        return {
            "permitted_active_hit_ids": [h["_source"]["document_id"] for h in hits],
            "highlight_html_fragment": raw_fragment,
            "highlight_plain_fragment": plain_fragment,
            "delete_404_top_level_errors_flag": del_resp.get("errors"),
        }
    finally:
        os_request("DELETE", f"/{SMOKE_INDEX}", expected=(200, 404), cfg=cfg)


def restart_opensearch_and_wait(cfg: dict[str, str]) -> None:
    subprocess.check_call(
        ["docker", "compose", "--env-file", str(ENV_DEV), "restart", "opensearch"],
        cwd=ROOT,
    )
    deadline = time.time() + 90
    last_err = ""
    while time.time() < deadline:
        try:
            health = os_request("GET", "/_cluster/health", expected=200, cfg=cfg)
            if isinstance(health, dict) and health.get("status") in ("green", "yellow"):
                return
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(2)
    raise RuntimeError(f"OpenSearch did not become healthy within 90s after restart: {last_err}")


def cmd_check(*, restart: bool = False) -> dict:
    cfg = get_config()
    cmd_init_index()
    status = cmd_status()

    require(status["distribution"] == "opensearch", f"Expected distribution 'opensearch', got {status['distribution']}")
    require(str(status["version"]).startswith("3.10."), f"Expected OpenSearch 3.10.x, got {status['version']}")
    require("analysis-smartcn" in status["plugins"], f"analysis-smartcn plugin missing: {status['plugins']}")
    require(status["cluster_status"] in ("green", "yellow"), f"Unhealthy cluster status: {status['cluster_status']}")
    require(status["read_alias_targets"] == [INDEX_NAME], f"Unexpected read alias targets: {status['read_alias_targets']}")
    require(status["write_alias_targets"] == [INDEX_NAME], f"Unexpected write alias targets: {status['write_alias_targets']}")

    # Verify index settings & UUID before optional restart
    idx_meta = os_request("GET", f"/{INDEX_NAME}", expected=200, cfg=cfg)
    assert isinstance(idx_meta, dict)
    uuid_before = idx_meta[INDEX_NAME]["settings"]["index"]["uuid"]
    require(idx_meta[INDEX_NAME]["mappings"].get("dynamic") == "strict", "Index mapping must be dynamic=strict")

    # Verify Chinese/English tokenization & synonym expansion
    token_samples = {}
    for sample in ("续订操作指南", "合同的生成", "Azure 预留实例", "RI", "Savings Plan", "CICR"):
        token_samples[sample] = {
            "index_tokens": analyze_tokens(INDEX_NAME, "playbook_index_analyzer", sample, cfg),
            "search_tokens": analyze_tokens(INDEX_NAME, "playbook_search_analyzer", sample, cfg),
        }
    require("预留" in token_samples["RI"]["search_tokens"], f"Synonym RI -> 预留实例 failed: {token_samples['RI']}")
    require("节省" in token_samples["Savings Plan"]["search_tokens"], f"Synonym Savings Plan -> 节省计划 failed: {token_samples['Savings Plan']}")

    smoke = run_smoke_verification(cfg)

    restarted = False
    if restart:
        restart_opensearch_and_wait(cfg)
        idx_after = os_request("GET", f"/{INDEX_NAME}", expected=200, cfg=cfg)
        assert isinstance(idx_after, dict)
        uuid_after = idx_after[INDEX_NAME]["settings"]["index"]["uuid"]
        require(uuid_after == uuid_before, f"Index UUID changed across restart: {uuid_before} != {uuid_after}")
        aliases_after = sorted(idx_after[INDEX_NAME].get("aliases", {}).keys())
        require(aliases_after == [READ_ALIAS, WRITE_ALIAS], f"Aliases lost after restart: {aliases_after}")
        restarted = True

    report = {
        "passed": True,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "opensearch_version": status["version"],
        "lucene_version": status["lucene_version"],
        "index": INDEX_NAME,
        "index_uuid": uuid_before,
        "aliases": [READ_ALIAS, WRITE_ALIAS],
        "restart_verified": restarted,
        "token_samples": token_samples,
        "smoke_verification": smoke,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Local OpenSearch 3.10.1 bootstrap and verification utility.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Show OpenSearch version, plugins, cluster health, and read/write aliases.")
    sub.add_parser("init-index", help="Create playbook-docs-v1 and bind playbook-docs-read/write aliases idempotently.")
    chk = sub.add_parser("check", help="Run full analyzer, synonym, filter, HTML-highlight, and persistence checks.")
    chk.add_argument("--restart", action="store_true", help="Also restart opensearch container and verify persistence.")

    args = parser.parse_args()
    if args.command == "status":
        cmd_status()
    elif args.command == "init-index":
        cmd_init_index()
    elif args.command == "check":
        cmd_check(restart=args.restart)


if __name__ == "__main__":
    main()
