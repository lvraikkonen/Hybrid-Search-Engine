"""Offline unit tests for SQL Server (server+user+pwd) config, MssqlSource, and mssql_probe."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import unittest
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playbook_search.config import Settings
from playbook_search.mssql import (
    MssqlConfigError,
    MssqlConnectionConfig,
    MssqlConnectionError,
    parse_connection_string,
    resolve_driver_name,
    split_server_and_port,
)
from playbook_search.mssql_probe import audit_document_rows, probe_mssql_metadata, verify_idempotent_git_snapshot
from playbook_search.sources import MSSQL_COLUMNS, MssqlSource, build_source


class FakeCursor:
    def __init__(self, script: list[tuple[list[tuple[str]], list[tuple[Any, ...]]]], *, fail_with: Exception | None = None) -> None:
        self._script = list(script)
        self._fail_with = fail_with
        self.description: list[tuple[str]] = []
        self._rows: list[tuple[Any, ...]] = []
        self.executed: list[str] = []
        self.closed = False

    def execute(self, sql: str) -> None:
        self.executed.append(sql)
        if self._fail_with is not None:
            raise self._fail_with
        desc, rows = self._script.pop(0)
        self.description = desc
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def close(self) -> None:
        self.closed = True


class FakeConnection:
    def __init__(self, cursor: FakeCursor) -> None:
        self._cursor = cursor
        self.closed = False

    def cursor(self) -> FakeCursor:
        return self._cursor

    def close(self) -> None:
        self.closed = True


class MssqlLayerTests(unittest.TestCase):
    def test_parse_adonet_csharp_connection_string_and_escape_special_password(self) -> None:
        raw = (
            "Server=tcp:playbook-dev.database.windows.net,1433;"
            "Initial Catalog=PlaybookDb;"
            "Persist Security Info=False;"
            "User ID=playbook_ro;"
            "Password={P@ss;word}}1=2};"
            "MultipleActiveResultSets=False;"
            "Encrypt=True;"
            "TrustServerCertificate=False;"
            "Connection Timeout=45;"
        )
        cfg = MssqlConnectionConfig.from_connection_string(raw)
        self.assertEqual(cfg.server, "playbook-dev.database.windows.net")
        self.assertEqual(cfg.port, 1433)
        self.assertEqual(cfg.server_spec, "playbook-dev.database.windows.net,1433")
        self.assertEqual(cfg.database, "PlaybookDb")
        self.assertEqual(cfg.user, "playbook_ro")
        self.assertEqual(cfg.password, "P@ss;word}1=2")
        self.assertTrue(cfg.encrypt)
        self.assertFalse(cfg.trust_server_certificate)
        self.assertEqual(cfg.timeout_seconds, 45)
        self.assertTrue(cfg.readonly)

        out = cfg.to_mssql_python_conn_str()
        self.assertIn("SERVER=playbook-dev.database.windows.net,1433", out)
        self.assertIn("DATABASE=PlaybookDb", out)
        self.assertIn("UID=playbook_ro", out)
        self.assertIn("PWD={P@ss;word}}1=2}", out)
        self.assertIn("Encrypt=yes", out)
        self.assertIn("TrustServerCertificate=no", out)
        self.assertIn("ApplicationIntent=ReadOnly", out)
        self.assertNotIn("Connection Timeout", out)
        self.assertNotIn("Persist Security Info", out)
        self.assertNotIn("MultipleActiveResultSets", out)

        # Validate generated string against official mssql-python's own parser
        from mssql_python.connection_string_parser import _ConnectionStringParser

        parsed_by_driver = _ConnectionStringParser()._parse(out)
        self.assertTrue(any(k.lower() == "database" and v == "PlaybookDb" for k, v in parsed_by_driver.items()))

        pyodbc_out = cfg.to_pyodbc_conn_str()
        self.assertTrue(pyodbc_out.startswith("DRIVER={ODBC Driver 18 for SQL Server};"))
        self.assertIn("Connection Timeout=45", pyodbc_out)

    def test_structured_env_vars_and_conn_str_override_precedence(self) -> None:
        # 1. Pure structured env vars
        s1 = Settings.from_env(
            {
                "APP_ENV": "development",
                "SYNC_SOURCE_MODE": "mssql",
                "MSSQL_SERVER": "10.20.30.40:1435",
                "MSSQL_DATABASE": "PlaybookDev",
                "MSSQL_USER": "dev_reader",
                "MSSQL_PASSWORD": "Secret!123;value",
                "MSSQL_ENCRYPT": "true",
                "MSSQL_TRUST_SERVER_CERTIFICATE": "true",
                "MSSQL_TIMEOUT_SECONDS": "20",
            }
        )
        cfg1 = MssqlConnectionConfig.from_settings(s1)
        self.assertEqual(cfg1.server, "10.20.30.40")
        self.assertEqual(cfg1.port, 1435)
        self.assertEqual(cfg1.database, "PlaybookDev")
        self.assertTrue(cfg1.trust_server_certificate)
        self.assertEqual(cfg1.timeout_seconds, 20)
        src = build_source(s1)
        self.assertIsInstance(src, MssqlSource)

        # 2. MSSQL_CONN_STR values preserved when structured overrides are omitted; overridden when set
        s2 = Settings.from_env(
            {
                "APP_ENV": "development",
                "MSSQL_CONN_STR": (
                    "Data Source=sql.corp.local,1444;Database=PbTest;UID=ro;PWD=abc;"
                    "Encrypt=Mandatory;TrustServerCertificate=Yes;Connect Timeout=15;"
                ),
                "MSSQL_TRUST_SERVER_CERTIFICATE": "false",
            }
        )
        cfg2 = MssqlConnectionConfig.from_settings(s2)
        self.assertEqual(cfg2.server, "sql.corp.local")
        self.assertEqual(cfg2.port, 1444)
        self.assertTrue(cfg2.encrypt)
        self.assertFalse(cfg2.trust_server_certificate)  # explicitly overridden
        self.assertEqual(cfg2.timeout_seconds, 15)  # preserved from conn string

        # 3. Full structured override over MSSQL_CONN_STR must pop old keys & never leak old password (P1-1)
        s3 = Settings.from_env(
            {
                "APP_ENV": "development",
                "MSSQL_CONN_STR": (
                    "Server=old-sql.local,1433;Port=1439;Initial Catalog=OldDb;"
                    "User ID=old_user;UID=old_user_2;Password=OLD_SECRET_PWD;PWD=OLD_SECRET_2;"
                    "Encrypt=True;TrustServerCertificate=False;"
                ),
                "MSSQL_SERVER": "new-sql.local",
                "MSSQL_PORT": "1440",
                "MSSQL_DATABASE": "NewDb",
                "MSSQL_USER": "new_user",
                "MSSQL_PASSWORD": "NEW_SECRET_PWD",
            }
        )
        cfg3 = MssqlConnectionConfig.from_settings(s3)
        self.assertEqual(cfg3.server, "new-sql.local")
        self.assertEqual(cfg3.port, 1440)
        self.assertEqual(cfg3.database, "NewDb")
        self.assertEqual(cfg3.user, "new_user")
        self.assertEqual(cfg3.password, "NEW_SECRET_PWD")
        self.assertEqual(cfg3.extra_params, ())

        rendered = cfg3.to_mssql_python_conn_str()
        self.assertNotIn("old-sql.local", rendered)
        self.assertNotIn("OldDb", rendered)
        self.assertNotIn("old_user", rendered)
        self.assertNotIn("OLD_SECRET_PWD", rendered)
        self.assertNotIn("OLD_SECRET_2", rendered)
        self.assertEqual(rendered.upper().count("SERVER="), 1)
        self.assertEqual(rendered.upper().count("DATABASE="), 1)
        self.assertEqual(rendered.upper().count("UID="), 1)
        self.assertEqual(rendered.upper().count("PWD="), 1)
        # repr(cfg) must never expose password (field(repr=False))
        self.assertNotIn("NEW_SECRET_PWD", repr(cfg3))
        self.assertNotIn("OLD_SECRET_PWD", repr(cfg3))

    def test_server_port_parsing_and_invalid_configs(self) -> None:
        self.assertEqual(split_server_and_port("tcp:db.local,1433"), ("db.local", 1433))
        self.assertEqual(split_server_and_port("db.local:1434"), ("db.local", 1434))
        self.assertEqual(split_server_and_port("db.local\\SQLEXPRESS"), ("db.local\\SQLEXPRESS", None))
        self.assertEqual(split_server_and_port("[::1]:1433"), ("[::1]", 1433))

        # Named instance should omit default port 1433 unless explicitly provided
        cfg_inst = MssqlConnectionConfig.from_connection_string(
            "Server=devbox\\SQLEXPRESS;Database=Pb;UID=u;PWD=p;"
        )
        self.assertIsNone(cfg_inst.port)
        self.assertEqual(cfg_inst.server_spec, "devbox\\SQLEXPRESS")

        for bad_conn in (
            "Server=db;Database=Pb;UID=u;",  # missing PWD
            "Server=db;Database=Pb;PWD=p;",  # missing UID
            "Server=db,99999;Database=Pb;UID=u;PWD=p;",  # bad port
            "Server=db;Database=Pb;UID=u;PWD={unclosed;",  # malformed brace
            "no-equals-sign",
        ):
            with self.subTest(bad_conn=bad_conn):
                with self.assertRaises(MssqlConfigError):
                    MssqlConnectionConfig.from_connection_string(bad_conn)

        self.assertEqual(parse_connection_string("A='x;y';B=\"z\""), {"a": "x;y", "b": "z"})

    def test_redaction_and_error_sanitization_never_leak_password(self) -> None:
        secret = "Sup3r;S3cret}Pwd!"
        cfg = MssqlConnectionConfig(
            server="sql.internal",
            port=1433,
            database="Playbook",
            user="ro_user",
            password=secret,
        )
        redacted = cfg.redacted_dict()
        self.assertEqual(redacted["password"], "***")
        self.assertNotIn(secret, str(redacted))
        self.assertNotIn(secret, repr(cfg))

        # extra_params must reject credential keys defensively
        with self.assertRaises(MssqlConfigError):
            MssqlConnectionConfig(
                server="sql.internal",
                port=1433,
                database="Playbook",
                user="ro_user",
                password=secret,
                extra_params=(("pwd", "leaked"),),
            )

        raw_err = f"Login failed for PWD={cfg.to_mssql_python_conn_str()} and raw {secret}"
        sanitized = cfg.sanitize_error_message(raw_err)
        self.assertNotIn(secret, sanitized)
        self.assertNotIn("Sup3r;S3cret}}Pwd!", sanitized)

    def test_mssql_source_fetches_canonicalizes_validates_and_closes(self) -> None:
        cfg = MssqlConnectionConfig(
            server="sql.internal",
            port=1433,
            database="Playbook",
            user="ro_user",
            password="SecretPassword!",
        )
        # Deliberately lowercase column names & descending Id order to verify canonicalization + sort
        desc = [(c.lower(),) for c in MSSQL_COLUMNS]
        rows = [
            (
                47,
                "设置RI的续订",
                "RI Renewal",
                "set-up-ri-renewal",
                "中文正文",
                "English body",
                1,
                "21V",
                2,
                datetime(2025, 5, 28, 9, 10, 12),
                datetime(2025, 4, 22, 0, 0, 0),
                1,
                0,
            ),
            (
                25,
                "合同的生成",
                None,
                "creation-of-contract",
                "正文",
                None,
                1,
                "21V",
                1,
                datetime(2025, 5, 28, 9, 10, 12),
                None,
                1,
                0,
            ),
        ]
        cur = FakeCursor([(desc, rows)])
        conn = FakeConnection(cur)

        src = MssqlSource(cfg, connector=lambda _c: (conn, "mssql-python"))
        fetched = src.fetch_documents()
        self.assertEqual([r["Id"] for r in fetched], [25, 47])
        self.assertEqual(fetched[0]["Title"], "合同的生成")
        self.assertIsNone(fetched[0]["TitleEn"])
        self.assertTrue(cur.closed)
        self.assertTrue(conn.closed)

        # Missing required column -> ValueError
        bad_cur = FakeCursor([([("Id",), ("Title",)], [(1, "only two cols")])])
        bad_conn = FakeConnection(bad_cur)
        with self.assertRaises(ValueError):
            MssqlSource(cfg, connector=lambda _c: (bad_conn, "mssql-python")).fetch_documents()
        self.assertTrue(bad_conn.closed)

        # Query failure redacts password
        err_cur = FakeCursor([], fail_with=RuntimeError("Driver error with SecretPassword!"))
        err_conn = FakeConnection(err_cur)
        with self.assertRaises(MssqlConnectionError) as ctx:
            MssqlSource(cfg, connector=lambda _c: (err_conn, "mssql-python")).fetch_documents()
        self.assertNotIn("SecretPassword!", str(ctx.exception))
        self.assertTrue(err_conn.closed)

    def test_probe_metadata_dry_run_audit_and_sql_dump_rejected(self) -> None:
        cfg = MssqlConnectionConfig(
            server="sql.internal",
            port=1433,
            database="Playbook",
            user="ro_user",
            password="SecretPassword!",
        )
        schema_rows = [(col, "nvarchar" if "Title" in col or "Content" in col else "int", "YES") for col in MSSQL_COLUMNS]
        cur = FakeCursor(
            [
                ([("v",), ("db",), ("u",)], [("Microsoft SQL Server 2022\nBuild 16.0", "Playbook", "ro_user")]),
                ([("COLUMN_NAME",), ("DATA_TYPE",), ("IS_NULLABLE",)], schema_rows),
            ]
        )
        conn = FakeConnection(cur)
        meta = probe_mssql_metadata(cfg, connector=lambda _c: (conn, "mssql-python"))
        self.assertEqual(meta["driver"], "mssql-python")
        self.assertEqual(meta["database"], "Playbook")
        self.assertEqual(meta["missing_required_columns"], [])
        self.assertEqual(meta["columns_found_count"], len(MSSQL_COLUMNS))
        self.assertTrue(conn.closed)

        # Audit synthetic bilingual rows + verify 2-round Git snapshot idempotency offline
        sample_rows = [
            {
                "Id": 25,
                "Title": "合同的生成",
                "TitleEn": "Creation of Contract",
                "Slug": "creation-of-contract",
                "Content": "<h2>步骤</h2><p>在门户中创建合同。</p>",
                "ContentEn": "<h2>Steps</h2><p>Create a contract in the portal.</p>",
                "TextFormatType": 1,
                "Author": "21V",
                "LanguageMode": 2,
                "CreatedTime": datetime(2025, 5, 28, 9, 10, 12),
                "UpdatedTime": datetime(2025, 6, 1, 10, 0, 0),
                "Status": 1,
                "BusinessCategory": 0,
            },
            {
                "Id": 47,
                "Title": "设置RI的续订",
                "TitleEn": "Set Up RI Renewal",
                "Slug": "set-up-ri-renewal",
                "Content": "通过门户开启预留实例自动续订。",
                "ContentEn": "Enable reserved instance auto-renewal in the portal.",
                "TextFormatType": 1,
                "Author": "21V",
                "LanguageMode": 2,
                "CreatedTime": datetime(2025, 5, 28, 9, 10, 12),
                "UpdatedTime": datetime(2025, 6, 2, 11, 30, 0),
                "Status": 1,
                "BusinessCategory": 1,
            },
        ]
        audit = audit_document_rows(sample_rows)
        self.assertEqual(audit["total_rows"], 2)
        self.assertEqual(audit["transform_errors_count"], 0)
        self.assertEqual(audit["status_distribution"], {"1": 2})
        self.assertEqual(audit["unexpected_status_values"], [])

        idem = verify_idempotent_git_snapshot(sample_rows)
        self.assertTrue(idem["passed"])
        self.assertTrue(idem["round1_committed"])
        self.assertFalse(idem["round2_committed"])

        # Legacy sql-dump mode is removed and must be rejected explicitly
        legacy_settings = Settings.from_env({"APP_ENV": "development", "SYNC_SOURCE_MODE": "sql-dump"})
        with self.assertRaises(ValueError):
            build_source(legacy_settings)

    def test_official_mssql_python_driver_is_available(self) -> None:
        self.assertEqual(resolve_driver_name("auto"), "mssql-python")
        self.assertEqual(resolve_driver_name("mssql-python"), "mssql-python")


if __name__ == "__main__":
    unittest.main()
