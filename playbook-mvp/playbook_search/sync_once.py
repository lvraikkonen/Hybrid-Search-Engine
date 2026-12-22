"""CLI entrypoint for single-run incremental or full-reconcile sync.

Usage:
    uv run python -B -m playbook_search.sync_once
    uv run python -B -m playbook_search.sync_once --full-reconcile
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
import sys

from .config import Settings
from .opensearch import OpenSearchClient
from .sources import build_source
from .sync import SyncAlreadyRunningError, SyncExecutionError, SyncSafetyBlockedError, run_sync


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Playbook Git-Diff -> OpenSearch sync once.")
    parser.add_argument(
        "--full-reconcile",
        action="store_true",
        help="Rebuild a fresh index from Git HEAD and atomically swap read/write aliases (§5.6).",
    )
    parser.add_argument("--source", choices=("mssql",), default=None, help="Override SYNC_SOURCE_MODE (mssql).")
    parser.add_argument("--mirror-dir", type=Path, default=None, help="Override DOC_MIRROR_DIR.")
    parser.add_argument(
        "--approve-deletes",
        action="store_true",
        help="Explicitly approve physical document deletions detected against the Git mirror.",
    )
    parser.add_argument(
        "--approve-mass-delete",
        action="store_true",
        help="Explicitly approve an empty snapshot or active-doc drop exceeding SYNC_MAX_DROP_RATIO.",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.mirror_dir is not None:
        mirror = args.mirror_dir.resolve()
        settings = replace(
            settings,
            doc_mirror_dir=mirror,
            sync_state_path=mirror / ".sync_state.json",
            sync_lock_path=mirror / ".sync.lock",
        )

    source = build_source(settings, source_mode=args.source)
    os_client = OpenSearchClient(
        settings.opensearch_url,
        user=settings.opensearch_user,
        password=settings.opensearch_password,
        ca_cert=settings.opensearch_ca_cert,
        verify_tls=settings.opensearch_verify_tls,
    )

    try:
        report = run_sync(
            settings,
            source,
            os_client,
            full_reconcile=args.full_reconcile,
            approve_deletes=args.approve_deletes,
            approve_mass_delete=args.approve_mass_delete,
        )
    except SyncAlreadyRunningError as exc:
        print(json.dumps({"status": "already_running", "message": str(exc)}, ensure_ascii=False))
        return 0
    except SyncSafetyBlockedError as exc:
        print(
            json.dumps(
                {
                    "status": "blocked_by_safety_valve",
                    "reason": exc.reason,
                    "message": str(exc),
                    "details": exc.details,
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    except SyncExecutionError as exc:
        print(
            json.dumps(
                {"status": "failed", "message": str(exc), "failures": exc.failures[:20]},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
