"""Unit tests for playbook_search Git-Diff incremental sync engine and cron scheduler."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playbook_search.config import Settings
from playbook_search.opensearch import BulkAction, OpenSearchClient, inspect_bulk_response
from playbook_search.sources import InMemorySource
from playbook_search import sync as sync_mod
from playbook_search.sync import (
    SyncAlreadyRunningError,
    SyncExecutionError,
    SyncSafetyBlockedError,
    acquire_sync_lock,
    load_sync_state,
    run_sync,
)
from playbook_search.sync_daemon import CronSchedule, _run_scheduled_cycle
from playbook_search.transform import clean_language_body, normalize_source_row, serialize_snapshot_json


def _make_row(
    doc_id: int,
    *,
    title: str = "续订操作指南",
    title_en: str | None = "Renewal Guide",
    content: str | None = "本文介绍如何续订订阅。\r\n\r\n请在门户填写 <TenantId>。",
    content_en: str | None = "This guide explains how to renew subscriptions.",
    status: int = 1,
    business_category: int = 0,
    updated_time: Any = "2026-09-28 10:54:58.000",
) -> dict[str, Any]:
    return {
        "Id": doc_id,
        "Title": title,
        "TitleEn": title_en,
        "Slug": f"doc-{doc_id}",
        "Content": content,
        "ContentEn": content_en,
        "TextFormatType": 1,
        "Author": "  admin  ",
        "LanguageMode": 2,
        "CreatedTime": datetime(2026, 9, 1, 10, 0, 0, 123000),
        "UpdatedTime": updated_time,
        "Status": status,
        "BusinessCategory": business_category,
    }


class FakeOpenSearchClient:
    """In-memory OpenSearch stub supporting indices, aliases, batched bulk, and injectable faults."""

    def __init__(self) -> None:
        self.indices: dict[str, dict[str, dict[str, Any]]] = {}
        self.aliases: dict[str, set[str]] = {}
        self.bulk_calls: list[tuple[str, list[BulkAction]]] = []
        self.fail_next_bulk_index_ids: set[str] = set()
        self.refreshed: list[str] = []

    def _resolve_index(self, name: str) -> str:
        if name in self.indices:
            return name
        targets = sorted(self.aliases.get(name, set()))
        if not targets:
            raise RuntimeError(f"Index/alias not found: {name}")
        return targets[0]

    def get_alias_targets(self, alias: str, *, timeout: float | None = None) -> list[str]:
        return sorted(self.aliases.get(alias, set()))

    def index_exists(self, index: str) -> bool:
        return index in self.indices

    def create_index(
        self,
        index: str = "playbook-docs-v1",
        definition: dict[str, Any] | None = None,
        *,
        synonyms_path: Path | None = None,
        include_aliases: bool = True,
        read_alias: str = "playbook-docs-read",
        write_alias: str = "playbook-docs-write",
    ) -> dict[str, Any]:
        self.indices[index] = {}
        if include_aliases:
            self.aliases.setdefault(read_alias, set()).add(index)
            self.aliases.setdefault(write_alias, set()).add(index)
        return {"acknowledged": True}

    def ensure_index_and_aliases(
        self,
        index: str = "playbook-docs-v1",
        *,
        synonyms_path: Path | None = None,
        read_alias: str = "playbook-docs-read",
        write_alias: str = "playbook-docs-write",
    ) -> tuple[str, bool]:
        write_targets = self.get_alias_targets(write_alias)
        if write_targets:
            backing = write_targets[0]
            self.aliases.setdefault(read_alias, set()).add(backing)
            return backing, False
        if index not in self.indices:
            self.create_index(index, include_aliases=True, read_alias=read_alias, write_alias=write_alias)
            return index, True
        self.aliases.setdefault(read_alias, set()).add(index)
        self.aliases.setdefault(write_alias, set()).add(index)
        return index, False

    def atomic_swap_aliases(
        self,
        new_index: str,
        *,
        read_alias: str = "playbook-docs-read",
        write_alias: str = "playbook-docs-write",
    ) -> list[str]:
        removed = (self.aliases.get(read_alias, set()) | self.aliases.get(write_alias, set())) - {new_index}
        self.aliases[read_alias] = {new_index}
        self.aliases[write_alias] = {new_index}
        return sorted(removed)

    def delete_index(self, index: str) -> None:
        self.indices.pop(index, None)
        for alias_targets in self.aliases.values():
            alias_targets.discard(index)

    def bulk_execute(
        self,
        target_index: str,
        actions: list[BulkAction],
        *,
        refresh: bool = True,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        self.bulk_calls.append((target_index, list(actions)))
        if not actions:
            return [], {"indexed": 0, "deleted": 0, "not_found": 0, "batches": 0}
        backing = self._resolve_index(target_index)
        store = self.indices[backing]
        raw_items: list[dict[str, Any]] = []
        top_errors = False
        for act in actions:
            if act.op == "index":
                if act.doc_id in self.fail_next_bulk_index_ids:
                    top_errors = True
                    raw_items.append({"index": {"_id": act.doc_id, "status": 400, "error": {"type": "mapper_parsing_exception"}}})
                else:
                    assert act.source is not None
                    store[act.doc_id] = dict(act.source)
                    raw_items.append({"index": {"_id": act.doc_id, "status": 201, "result": "created"}})
            elif act.op == "delete":
                if act.doc_id in store:
                    del store[act.doc_id]
                    raw_items.append({"delete": {"_id": act.doc_id, "status": 200, "result": "deleted"}})
                else:
                    # Simulate ES/OS behavior where delete 404 may set top-level errors=True.
                    top_errors = True
                    raw_items.append({"delete": {"_id": act.doc_id, "status": 404, "result": "not_found"}})

        self.fail_next_bulk_index_ids.clear()
        failures, counts = inspect_bulk_response({"errors": top_errors, "items": raw_items})
        counts["batches"] = 1
        if refresh and not failures:
            self.refreshed.append(backing)
        return failures, counts

    def count(self, target: str, query: dict[str, Any] | None = None, *, timeout: float | None = None) -> int:
        backing = self._resolve_index(target)
        return len(self.indices[backing])

    def search(self, target: str, body: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        backing = self._resolve_index(target)
        store = self.indices[backing]
        # Only used in sync tests for §5.5 status != 1 reconciliation.
        hits = [
            {"_id": doc_id, "_source": doc}
            for doc_id, doc in store.items()
            if doc.get("status") != 1
        ]
        return {"timed_out": False, "_shards": {"failed": 0}, "hits": {"total": {"value": len(hits)}, "hits": hits}}

    def list_all_doc_ids(self, target: str, *, page_size: int = 1000, timeout: float = 30.0) -> set[str]:
        backing = self._resolve_index(target)
        return set(self.indices[backing].keys())


class SyncEngineTests(unittest.TestCase):
    def _make_settings(self, tmpdir: Path) -> Settings:
        mirror = tmpdir / "doc-mirror"
        return Settings.from_env(
            {
                "APP_ENV": "test",
                "OPENSEARCH_URL": "http://127.0.0.1:29200",
                "DOC_MIRROR_DIR": str(mirror),
                "SYNC_STATE_PATH": str(mirror / ".sync_state.json"),
                "SYNC_LOCK_PATH": str(mirror / ".sync.lock"),
                "SEARCH_API_KEY": "test-key",
            }
        )

    def test_five_rule_deterministic_serialization(self) -> None:
        row_a = _make_row(101, content="行1\r\n行2  ", updated_time="2026-09-28 10:54:58.000", title_en=None)
        row_b = _make_row(101, content="  行1\n行2", updated_time=datetime(2026, 9, 28, 10, 54, 58, 999000), title_en=None)
        norm_a = normalize_source_row(row_a)
        norm_b = normalize_source_row(row_b)
        self.assertEqual(norm_a, norm_b)
        self.assertIsNone(norm_a["title_en"])  # NULL stays null, not ""
        self.assertEqual(norm_a["updated_time"], "2026-09-28T10:54:58")
        self.assertEqual(norm_a["created_time"], "2026-09-01T10:00:00")
        self.assertEqual(norm_a["author"], "admin")
        serialized = serialize_snapshot_json(norm_a)
        self.assertTrue(serialized.endswith("\n"))
        self.assertFalse(serialized.endswith("\n\n"))

    def test_delete_404_with_top_level_errors_true_is_not_failure(self) -> None:
        failures, counts = inspect_bulk_response(
            {
                "errors": True,
                "items": [
                    {"index": {"_id": "101", "status": 200, "result": "updated"}},
                    {"delete": {"_id": "102", "status": 404, "result": "not_found"}},
                ],
            }
        )
        self.assertEqual(failures, [])
        self.assertEqual(counts, {"indexed": 1, "deleted": 0, "not_found": 1})

    def test_full_incremental_and_status_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-sync-") as tmp:
            settings = self._make_settings(Path(tmp))
            os_client = FakeOpenSearchClient()

            # 1. Bootstrap: 101 active, 102 disabled (status=0), 103 active
            rows_v1 = [_make_row(101, status=1), _make_row(102, status=0), _make_row(103, status=1)]
            r1 = run_sync(settings, InMemorySource(rows_v1), os_client)
            self.assertEqual(r1.mode, "bootstrap")
            self.assertTrue(r1.git_committed)
            self.assertEqual(r1.indexed, 2)
            self.assertEqual(r1.not_found, 1)  # 102 delete 404 tolerated
            self.assertEqual(set(os_client.indices["playbook-docs-v1"].keys()), {"101", "103"})
            self.assertTrue(r1.reconcile_count_match)
            # Mirror keeps disabled doc 102 for Git audit trail (§5.2).
            self.assertTrue((settings.doc_mirror_dir / "docs/102.json").exists())

            # 2. Re-run with identical data -> noop, zero git commit, zero bulk ops
            os_client.bulk_calls.clear()
            r2 = run_sync(settings, InMemorySource(rows_v1), os_client)
            self.assertEqual(r2.mode, "noop")
            self.assertFalse(r2.git_committed)
            self.assertEqual(r2.indexed, 0)
            self.assertEqual(r2.deleted, 0)

            # 3. Incremental: 101 disabled (1->0), 102 enabled (0->1), 103 physically deleted, 104 added
            rows_v2 = [
                _make_row(101, status=0),
                _make_row(102, status=1, title="重新启用文档"),
                _make_row(104, status=1, title="新增文档"),
            ]
            # Without explicit approval, physical deletion of 103 MUST be blocked before mutating mirror or index!
            os_client.bulk_calls.clear()
            with self.assertRaises(SyncSafetyBlockedError) as blocked:
                run_sync(settings, InMemorySource(rows_v2), os_client)
            self.assertEqual(blocked.exception.reason, "physical_delete_requires_approval")
            self.assertEqual(blocked.exception.details["physical_delete_ids_sample"], [103])
            self.assertEqual(os_client.bulk_calls, [])
            self.assertTrue((settings.doc_mirror_dir / "docs/103.json").exists())
            self.assertIn("103", os_client.indices["playbook-docs-v1"])

            # With explicit approval, physical deletion + incremental updates proceed cleanly.
            r3 = run_sync(settings, InMemorySource(rows_v2), os_client, approve_deletes=True)
            self.assertEqual(r3.mode, "incremental")
            self.assertTrue(r3.git_committed)
            self.assertEqual(r3.indexed, 2)  # 102 + 104
            self.assertEqual(r3.deleted, 2)  # 101 (disabled) + 103 (physically deleted)
            self.assertEqual(set(os_client.indices["playbook-docs-v1"].keys()), {"102", "104"})
            self.assertFalse((settings.doc_mirror_dir / "docs/103.json").exists())
            self.assertTrue((settings.doc_mirror_dir / "docs/101.json").exists())
            self.assertTrue(r3.reconcile_count_match)

    def test_bulk_failure_preserves_cursor_and_replays_on_retry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-sync-retry-") as tmp:
            settings = self._make_settings(Path(tmp))
            os_client = FakeOpenSearchClient()

            r1 = run_sync(settings, InMemorySource([_make_row(101, status=1)]), os_client)
            commit_v1 = r1.head_commit
            self.assertEqual(load_sync_state(settings.sync_state_path)["last_synced_commit"], commit_v1)

            # Inject failure on doc 102 during incremental sync
            rows_v2 = [_make_row(101, status=1), _make_row(102, status=1, title="第二篇")]
            os_client.fail_next_bulk_index_ids.add("102")
            with self.assertRaises(SyncExecutionError):
                run_sync(settings, InMemorySource(rows_v2), os_client)

            # Cursor MUST stay on commit_v1 even though Git committed v2!
            self.assertEqual(load_sync_state(settings.sync_state_path)["last_synced_commit"], commit_v1)
            self.assertNotIn("102", os_client.indices["playbook-docs-v1"])

            # Next run replays diff commit_v1..HEAD and recovers doc 102
            r_retry = run_sync(settings, InMemorySource(rows_v2), os_client)
            self.assertEqual(r_retry.mode, "incremental")
            self.assertEqual(r_retry.indexed, 1)
            self.assertIn("102", os_client.indices["playbook-docs-v1"])
            self.assertEqual(load_sync_state(settings.sync_state_path)["last_synced_commit"], r_retry.head_commit)
            self.assertNotEqual(r_retry.head_commit, commit_v1)

    def test_exclusive_lock_blocks_concurrent_sync(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-sync-lock-") as tmp:
            settings = self._make_settings(Path(tmp))
            os_client = FakeOpenSearchClient()
            with acquire_sync_lock(settings.sync_lock_path):
                with self.assertRaises(SyncAlreadyRunningError):
                    run_sync(settings, InMemorySource([_make_row(101)]), os_client)

    def test_windows_msvcrt_lock_fallback(self) -> None:
        calls: list[tuple[int, int]] = []

        class _FakeMsvcrt:
            LK_NBLCK = 2
            LK_UNLCK = 0

            def __init__(self, *, fail_lock: bool = False) -> None:
                self.fail_lock = fail_lock

            def locking(self, fd: int, mode: int, nbytes: int) -> None:
                calls.append((mode, nbytes))
                if mode == self.LK_NBLCK and self.fail_lock:
                    raise PermissionError("locked by another process")

        with tempfile.TemporaryDirectory(prefix="pb-win-lock-") as tmp:
            lock_path = Path(tmp) / ".sync.lock"
            with mock.patch.object(sync_mod, "fcntl", None), mock.patch.object(sync_mod, "msvcrt", _FakeMsvcrt()):
                with acquire_sync_lock(lock_path):
                    self.assertTrue(lock_path.exists())
            self.assertEqual(calls, [(2, 1), (0, 1)])

            with mock.patch.object(sync_mod, "fcntl", None), mock.patch.object(
                sync_mod, "msvcrt", _FakeMsvcrt(fail_lock=True)
            ):
                with self.assertRaises(SyncAlreadyRunningError):
                    with acquire_sync_lock(lock_path):
                        pass

    def test_full_reconcile_blue_green_alias_swap_and_failure_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-sync-bg-") as tmp:
            settings = self._make_settings(Path(tmp))
            os_client = FakeOpenSearchClient()

            r1 = run_sync(settings, InMemorySource([_make_row(101), _make_row(102)]), os_client)
            old_index = r1.target_index
            assert old_index is not None

            # Failure during full_reconcile must leave live index & aliases untouched
            os_client.fail_next_bulk_index_ids.add("102")
            with self.assertRaises(SyncExecutionError):
                run_sync(settings, InMemorySource([_make_row(101), _make_row(102)]), os_client, full_reconcile=True)
            self.assertEqual(os_client.get_alias_targets(settings.read_alias), [old_index])
            self.assertEqual(list(os_client.indices.keys()), [old_index])

            # Successful full_reconcile swaps aliases to fresh index and drops old index
            r2 = run_sync(settings, InMemorySource([_make_row(101), _make_row(102)]), os_client, full_reconcile=True)
            self.assertEqual(r2.mode, "full_reconcile")
            self.assertNotEqual(r2.target_index, old_index)
            self.assertEqual(os_client.get_alias_targets(settings.read_alias), [r2.target_index])
            self.assertEqual(os_client.get_alias_targets(settings.write_alias), [r2.target_index])
            self.assertNotIn(old_index, os_client.indices)

    def test_post_sync_status_reconciliation_purges_stray_inactive_doc(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-sync-reconcile-") as tmp:
            settings = self._make_settings(Path(tmp))
            os_client = FakeOpenSearchClient()
            run_sync(settings, InMemorySource([_make_row(101, status=1)]), os_client)

            # Manually inject a stray status=0 doc into backing index
            os_client.indices["playbook-docs-v1"]["999"] = {"document_id": 999, "status": 0}
            r2 = run_sync(settings, InMemorySource([_make_row(101, status=1)]), os_client)
            self.assertEqual(r2.reconcile_purged_inactive, 1)
            self.assertNotIn("999", os_client.indices["playbook-docs-v1"])
            self.assertTrue(r2.reconcile_count_match)

    def test_cron_schedule_matcher(self) -> None:
        nightly = CronSchedule("0 2 * * *")
        self.assertTrue(nightly.matches(datetime(2026, 12, 15, 2, 0)))
        self.assertFalse(nightly.matches(datetime(2026, 12, 15, 2, 1)))

        weekday = CronSchedule("*/15 1-3 * * 1-5")
        self.assertTrue(weekday.matches(datetime(2026, 12, 15, 1, 30)))  # Tuesday
        self.assertFalse(weekday.matches(datetime(2026, 12, 13, 1, 30)))  # Sunday

        sunday = CronSchedule("0 4 * * 7")
        self.assertTrue(sunday.matches(datetime(2026, 12, 13, 4, 0)))  # Sunday

    def test_sync_daemon_cycle_catches_source_config_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-daemon-err-") as tmp:
            bad_settings = Settings.from_env(
                {
                    "APP_ENV": "test",
                    "SYNC_SOURCE_MODE": "mssql",
                    "DOC_MIRROR_DIR": tmp,
                    # Intentionally missing MSSQL_CONN_STR / MSSQL_SERVER -> must log, not crash daemon
                }
            )
            _run_scheduled_cycle(bad_settings)

    def test_safety_valve_blocks_empty_snapshot_and_protects_full_reconcile(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-safety-empty-") as tmp:
            settings = self._make_settings(Path(tmp))
            os_client = FakeOpenSearchClient()

            seed_rows = [_make_row(i, status=1) for i in range(1, 6)]
            r1 = run_sync(settings, InMemorySource(seed_rows), os_client)
            commit_v1 = r1.head_commit

            # Empty snapshot must block BOTH incremental and full_reconcile without mutating mirror or index.
            for full_reconcile in (False, True):
                os_client.bulk_calls.clear()
                with self.assertRaises(SyncSafetyBlockedError) as ctx:
                    run_sync(settings, InMemorySource([]), os_client, full_reconcile=full_reconcile)
                self.assertEqual(ctx.exception.reason, "empty_snapshot")
                self.assertEqual(ctx.exception.details["previous_active_docs"], 5)
                self.assertEqual(ctx.exception.details["incoming_active_docs"], 0)
                self.assertEqual(os_client.bulk_calls, [])
                self.assertEqual(len(os_client.indices["playbook-docs-v1"]), 5)
                self.assertEqual(load_sync_state(settings.sync_state_path)["last_synced_commit"], commit_v1)

            # Empty snapshot with ONLY approve_mass_delete still requires approve_deletes when rows disappeared
            with self.assertRaises(SyncSafetyBlockedError) as ctx2:
                run_sync(settings, InMemorySource([]), os_client, approve_mass_delete=True)
            self.assertEqual(ctx2.exception.reason, "physical_delete_requires_approval")

            # Passing BOTH explicit flags allows intentional wipe
            r_wipe = run_sync(
                settings,
                InMemorySource([]),
                os_client,
                approve_mass_delete=True,
                approve_deletes=True,
            )
            self.assertEqual(r_wipe.deleted, 5)
            self.assertEqual(len(os_client.indices["playbook-docs-v1"]), 0)

    def test_safety_valve_blocks_mass_active_drop_and_fresh_mirror_wipe(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-safety-drop-") as tmp:
            settings = self._make_settings(Path(tmp))
            os_client = FakeOpenSearchClient()

            # Seed 10 active docs
            seed_rows = [_make_row(i, status=1) for i in range(1, 11)]
            run_sync(settings, InMemorySource(seed_rows), os_client)

            # Disable 4 of 10 via Status=0 (40% drop > 20%, drop_count=4 >= 3, zero physical deletes)
            degraded_rows = [_make_row(i, status=(0 if i <= 4 else 1)) for i in range(1, 11)]
            with self.assertRaises(SyncSafetyBlockedError) as ctx:
                run_sync(settings, InMemorySource(degraded_rows), os_client)
            self.assertEqual(ctx.exception.reason, "mass_active_drop")
            self.assertEqual(ctx.exception.details["active_drop_count"], 4)
            self.assertAlmostEqual(ctx.exception.details["active_drop_ratio"], 0.4)
            self.assertEqual(len(os_client.indices["playbook-docs-v1"]), 10)

            # Explicit mass-delete approval allows Status=0 mass disable without needing approve_deletes
            r_ok = run_sync(settings, InMemorySource(degraded_rows), os_client, approve_mass_delete=True)
            self.assertEqual(r_ok.deleted, 4)
            self.assertEqual(len(os_client.indices["playbook-docs-v1"]), 6)
            self.assertTrue(r_ok.reconcile_count_match)

            # Even if mirror dir is brand new/empty, live OpenSearch index count (6) still blocks empty source!
            fresh_settings = self._make_settings(Path(tmp) / "fresh")
            with self.assertRaises(SyncSafetyBlockedError) as ctx_fresh:
                run_sync(fresh_settings, InMemorySource([]), os_client)
            self.assertEqual(ctx_fresh.exception.reason, "empty_snapshot")
            self.assertEqual(ctx_fresh.exception.details["previous_active_docs"], 6)

    def test_bootstrap_cleans_orphan_documents_from_index(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-bootstrap-orphan-") as tmp:
            settings = self._make_settings(Path(tmp))
            os_client = FakeOpenSearchClient()

            # Initial sync with docs 101 and 102
            run_sync(settings, InMemorySource([_make_row(101), _make_row(102)]), os_client)
            # Inject an orphan doc 888 directly into OpenSearch and remove .sync_state.json to force bootstrap
            os_client.indices["playbook-docs-v1"]["888"] = {"document_id": 888, "status": 1}
            settings.sync_state_path.unlink()

            r_boot = run_sync(settings, InMemorySource([_make_row(101), _make_row(102)]), os_client)
            self.assertEqual(r_boot.mode, "bootstrap")
            self.assertEqual(r_boot.bootstrap_orphans_cleaned, 1)
            self.assertEqual(r_boot.deleted, 1)
            self.assertNotIn("888", os_client.indices["playbook-docs-v1"])
            self.assertEqual(set(os_client.indices["playbook-docs-v1"].keys()), {"101", "102"})
            self.assertTrue(r_boot.reconcile_count_match)

    def test_opensearch_client_list_all_doc_ids_scroll_pagination_and_cleanup(self) -> None:
        client = OpenSearchClient("http://127.0.0.1:29200")
        calls: list[tuple[str, str]] = []
        responses = [
            {"_scroll_id": "s1", "hits": {"hits": [{"_id": "1"}, {"_id": "2"}]}},
            {"_scroll_id": "s2", "hits": {"hits": [{"_id": "3"}]}},
            {"succeeded": True},
        ]

        def fake_request(method: str, path: str, body: Any = None, **kwargs: Any) -> Any:
            calls.append((method, path))
            return responses.pop(0)

        with mock.patch.object(client, "request", side_effect=fake_request):
            ids = client.list_all_doc_ids("playbook-docs-read", page_size=2)
        self.assertEqual(ids, {"1", "2", "3"})
        self.assertEqual(calls[0], ("POST", "/playbook-docs-read/_search?scroll=1m"))
        self.assertEqual(calls[1], ("POST", "/_search/scroll"))
        self.assertEqual(calls[2], ("DELETE", "/_search/scroll"))

    def test_html_table_cleaning_and_xss_sanitization(self) -> None:
        sample_html = (
            "<h2>操作步骤</h2>\n"
            "<script>alert('xss')</script>\n"
            "<svg><circle r='5'/></svg>\n"
            "<ol><li>登录门户</li><li>点击续订</li></ol>\n"
            "<table>\n"
            "<thead><tr><th>角色</th><th>说明</th></tr></thead>\n"
            "<tbody>\n"
            "<tr><td rowspan='2'>Partner</td><td>可看 NCE</td></tr>\n"
            "<tr><td>可看 OSPA</td></tr>\n"
            "</tbody>\n"
            "</table>\n"
        )
        cleaned = clean_language_body(sample_html, "Content", "d-test-zh")
        self.assertEqual(cleaned["headings"], ["操作步骤"])
        self.assertNotIn("alert", cleaned["search_text"])
        self.assertIn("1. 登录门户", cleaned["search_text"])
        self.assertIn("2. 点击续订", cleaned["search_text"])
        self.assertIn("角色[1]：Partner | 说明[2]：可看 NCE", cleaned["search_text"])
        self.assertIn("角色[1]：Partner | 说明[2]：可看 OSPA", cleaned["search_text"])


if __name__ == "__main__":
    unittest.main()
