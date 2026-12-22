"""Read-only SQL Server connectivity, schema, and dry-run transform probe CLI.

Designed for validating corporate dev/prod SQL Server connections before touching
OpenSearch or the live Git mirror.

Usage:
    # 1. Offline validation of MSSQL_CONN_STR / MSSQL_* settings (redacted output):
    uv run python -B -m playbook_search.mssql_probe --config-only

    # 2. Live read-only probe (connect + schema check + full dry-run transform):
    uv run python -B -m playbook_search.mssql_probe

    # 3. Live probe + 2-round isolated Git snapshot idempotency check:
    uv run python -B -m playbook_search.mssql_probe --check-idempotent

    # 4. Dry-run the same audit report against local SQL dump offline:
    uv run python -B -m playbook_search.mssql_probe --source sql-dump
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from .config import Settings
from .mssql import (
    MssqlConfigError,
    MssqlConnectionConfig,
    MssqlConnectionError,
    connect_mssql,
    resolve_driver_name,
)
from .sources import MSSQL_COLUMNS, MssqlSource, SqlDumpSource
from .sync import write_snapshot_to_mirror
from .transform import build_opensearch_document, normalize_source_row


SCHEMA_PROBE_SQL = (
    "SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE "
    "FROM INFORMATION_SCHEMA.COLUMNS "
    "WHERE TABLE_SCHEMA = 'dbo' AND TABLE_NAME = 'Document' "
    "ORDER BY ORDINAL_POSITION"
)

IDENTITY_PROBE_SQL = "SELECT @@VERSION, DB_NAME(), SUSER_SNAME()"


def probe_mssql_metadata(
    config: MssqlConnectionConfig,
    *,
    connector=connect_mssql,
) -> dict[str, Any]:
    """Run read-only server version, login identity, and dbo.Document schema inspection."""
    started = time.monotonic()
    conn, driver = connector(config)
    connect_ms = round((time.monotonic() - started) * 1000, 1)
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute(IDENTITY_PROBE_SQL)
        ident_row = cursor.fetchone() or ("", "", "")
        version_line = str(ident_row[0]).splitlines()[0] if ident_row[0] else ""
        db_name = str(ident_row[1] or "")
        login_name = str(ident_row[2] or "")

        cursor.execute(SCHEMA_PROBE_SQL)
        schema_rows = cursor.fetchall()
        columns_found = [
            {
                "name": str(r[0]),
                "data_type": str(r[1]),
                "is_nullable": str(r[2]),
            }
            for r in schema_rows
        ]
        found_lower = {c["name"].lower() for c in columns_found}
        missing_columns = [c for c in MSSQL_COLUMNS if c.lower() not in found_lower]

        return {
            "driver": driver,
            "connect_ms": connect_ms,
            "server_version": version_line,
            "database": db_name,
            "login_name": login_name,
            "table": "dbo.Document",
            "columns_found_count": len(columns_found),
            "missing_required_columns": missing_columns,
            "schema_columns": columns_found,
        }
    except Exception as exc:  # noqa: BLE001
        raise MssqlConnectionError(config.sanitize_error_message(str(exc))) from None
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def audit_document_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Dry-run normalize + HTML/table clean + OpenSearch transform on every fetched row."""
    status_counts: Counter[int] = Counter()
    biz_counts: Counter[int] = Counter()
    lang_mode_counts: Counter[int] = Counter()
    format_counts: Counter[int] = Counter()
    null_counts: Counter[str] = Counter()
    doc_sizes: list[tuple[int, int, str]] = []
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []

    class _WarningCollector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                warnings.append(record.getMessage())

    transform_logger = logging.getLogger("playbook_search.transform")
    collector = _WarningCollector()
    transform_logger.addHandler(collector)
    try:
        for row in rows:
            raw_id = row.get("Id", row.get("id"))
            try:
                norm = normalize_source_row(row)
                os_doc = build_opensearch_document(norm, synced_commit="dry-run")
            except Exception as exc:  # noqa: BLE001
                errors.append({"id": raw_id, "error": str(exc)})
                continue

            status_counts[norm["status"]] += 1
            biz_counts[norm["business_category"]] += 1
            lang_mode_counts[norm["language_mode"]] += 1
            format_counts[norm["text_format_type"]] += 1

            for field in ("title", "title_en", "slug", "content", "content_en", "updated_time"):
                val = norm.get(field)
                if val is None or (isinstance(val, str) and not val):
                    null_counts[field] += 1

            payload_bytes = len(json.dumps(os_doc, ensure_ascii=False).encode("utf-8"))
            doc_sizes.append((payload_bytes, norm["id"], norm["title"]))
    finally:
        transform_logger.removeHandler(collector)

    doc_sizes.sort(reverse=True)
    unexpected_statuses = sorted(s for s in status_counts if s not in (0, 1))
    unexpected_biz = sorted(b for b in biz_counts if b not in (0, 1))

    return {
        "total_rows": len(rows),
        "transform_errors_count": len(errors),
        "transform_errors_sample": errors[:10],
        "table_or_clean_warnings_count": len(warnings),
        "table_or_clean_warnings_sample": warnings[:10],
        "status_distribution": {str(k): v for k, v in sorted(status_counts.items())},
        "unexpected_status_values": unexpected_statuses,
        "business_category_distribution": {str(k): v for k, v in sorted(biz_counts.items())},
        "unexpected_business_categories": unexpected_biz,
        "language_mode_distribution": {str(k): v for k, v in sorted(lang_mode_counts.items())},
        "text_format_type_distribution": {str(k): v for k, v in sorted(format_counts.items())},
        "null_or_empty_fields": dict(sorted(null_counts.items())),
        "max_doc_bytes": doc_sizes[0][0] if doc_sizes else 0,
        "largest_docs_top5": [
            {"id": doc_id, "bytes": size, "title": title}
            for size, doc_id, title in doc_sizes[:5]
        ],
    }


def verify_idempotent_git_snapshot(rows: list[dict[str, Any]], *, tz_name: str = "Asia/Shanghai") -> dict[str, Any]:
    """Verify two consecutive snapshot writes into an isolated temp Git mirror yield zero diff."""
    with tempfile.TemporaryDirectory(prefix="pb-mssql-idempotent-") as tmp:
        mirror = Path(tmp) / "doc-mirror"
        commit1, committed1, total1, active1 = write_snapshot_to_mirror(mirror, rows, tz_name=tz_name)
        commit2, committed2, total2, active2 = write_snapshot_to_mirror(mirror, rows, tz_name=tz_name)
        return {
            "passed": (committed1 or total1 == 0) and (not committed2) and (commit1 == commit2),
            "round1_committed": committed1,
            "round2_committed": committed2,
            "commit_sha": commit2,
            "total_docs": total2,
            "active_docs": active2,
        }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    parser = argparse.ArgumentParser(
        description="Read-only SQL Server connection, schema, and dry-run transform probe."
    )
    parser.add_argument(
        "--source",
        choices=("mssql", "sql-dump"),
        default="mssql",
        help="Data source to probe (default: mssql; use sql-dump to run offline audit).",
    )
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Validate and print redacted SQL Server configuration without connecting.",
    )
    parser.add_argument(
        "--check-idempotent",
        action="store_true",
        help="Also verify 2-round Git snapshot idempotency inside a temporary directory.",
    )
    parser.add_argument(
        "--sql-dump",
        type=Path,
        default=None,
        help="Override LOCAL_SQL_DUMP_PATH when --source=sql-dump.",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()

    if args.source == "sql-dump":
        dump_path = args.sql_dump or settings.local_sql_dump_path
        rows = SqlDumpSource(dump_path).fetch_documents()
        audit = audit_document_rows(rows)
        report: dict[str, Any] = {
            "status": "ok" if audit["transform_errors_count"] == 0 else "failed",
            "source": "sql-dump",
            "sql_dump_path": str(dump_path),
            "audit": audit,
        }
        if args.check_idempotent:
            report["idempotent_git_check"] = verify_idempotent_git_snapshot(rows, tz_name=settings.sync_timezone)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "ok" else 1

    try:
        config = MssqlConnectionConfig.from_settings(settings)
        resolved_driver = resolve_driver_name(config.driver_preference)
    except (MssqlConfigError, MssqlConnectionError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    if args.config_only:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "mode": "config_only",
                    "resolved_driver": resolved_driver,
                    "config": config.redacted_dict(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    try:
        meta = probe_mssql_metadata(config)
        started = time.monotonic()
        rows = MssqlSource(config).fetch_documents()
        fetch_ms = round((time.monotonic() - started) * 1000, 1)
    except (MssqlConnectionError, ValueError) as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "config": config.redacted_dict(),
                    "error": str(exc),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    audit = audit_document_rows(rows)
    ok = (len(meta["missing_required_columns"]) == 0) and (audit["transform_errors_count"] == 0)
    report = {
        "status": "ok" if ok else "failed",
        "source": "mssql",
        "config": config.redacted_dict(),
        "connection": meta,
        "fetch_ms": fetch_ms,
        "audit": audit,
    }
    if args.check_idempotent:
        idem = verify_idempotent_git_snapshot(rows, tz_name=settings.sync_timezone)
        report["idempotent_git_check"] = idem
        if not idem["passed"]:
            report["status"] = "failed"
            ok = False

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
