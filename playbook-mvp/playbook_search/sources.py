"""Document data sources for nightly sync: local SQL dump and production Azure SQL Server."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

from .config import Settings
from .mssql import MssqlConnectionConfig, MssqlConnectionError, connect_mssql
from .sql_parser import decode_sql, parse_document_inserts


MSSQL_SELECT_SQL = (
    "SELECT Id, Title, TitleEn, Slug, Content, ContentEn, "
    "TextFormatType, Author, LanguageMode, CreatedTime, "
    "UpdatedTime, Status, BusinessCategory "
    "FROM dbo.Document ORDER BY Id ASC"
)

MSSQL_COLUMNS = (
    "Id",
    "Title",
    "TitleEn",
    "Slug",
    "Content",
    "ContentEn",
    "TextFormatType",
    "Author",
    "LanguageMode",
    "CreatedTime",
    "UpdatedTime",
    "Status",
    "BusinessCategory",
)

_CANONICAL_COLUMN_MAP = {col.lower(): col for col in MSSQL_COLUMNS}


class DocumentSource(Protocol):
    def fetch_documents(self) -> list[dict[str, Any]]:
        """Return all rows from dbo.Document ordered by Id ascending."""


def _validate_and_sort_rows(rows: list[dict[str, Any]], *, source_label: str) -> list[dict[str, Any]]:
    seen: set[int] = set()
    for row in rows:
        doc_id = row.get("Id")
        if type(doc_id) is not int or doc_id < 1:
            raise ValueError(f"Invalid Document.Id in {source_label}: {doc_id!r}")
        if doc_id in seen:
            raise ValueError(f"Duplicate Document.Id in {source_label}: {doc_id}")
        seen.add(doc_id)
    return sorted(rows, key=lambda r: r["Id"])


class SqlDumpSource:
    """Read-only static SQL INSERT parser for local development snapshots."""

    def __init__(self, sql_dump_path: Path) -> None:
        self.sql_dump_path = Path(sql_dump_path)

    def fetch_documents(self) -> list[dict[str, Any]]:
        if not self.sql_dump_path.exists():
            raise FileNotFoundError(f"SQL dump not found: {self.sql_dump_path}")
        raw = self.sql_dump_path.read_bytes()
        decoded, _ = decode_sql(raw)
        docs = parse_document_inserts(decoded)
        return _validate_and_sort_rows(docs, source_label="SQL dump")


class MssqlSource:
    """Production/development read-only SQL Server source for dbo.Document."""

    def __init__(
        self,
        config_or_conn_str: MssqlConnectionConfig | str,
        *,
        connector: Callable[[MssqlConnectionConfig], tuple[Any, str]] = connect_mssql,
    ) -> None:
        if isinstance(config_or_conn_str, str):
            self.config = MssqlConnectionConfig.from_connection_string(config_or_conn_str)
        else:
            self.config = config_or_conn_str
        self._connector = connector

    def fetch_documents(self) -> list[dict[str, Any]]:
        conn, driver = self._connector(self.config)
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(MSSQL_SELECT_SQL)
            description = cursor.description or ()
            raw_columns = [str(desc[0]) for desc in description]
            canonical_columns = [_CANONICAL_COLUMN_MAP.get(col.lower(), col) for col in raw_columns]
            missing = [col for col in MSSQL_COLUMNS if col not in canonical_columns]
            if missing:
                raise ValueError(f"dbo.Document query missing expected columns: {missing}")

            rows: list[dict[str, Any]] = []
            for record in cursor.fetchall():
                rows.append(dict(zip(canonical_columns, record)))
            return _validate_and_sort_rows(rows, source_label=f"SQL Server ({driver})")
        except (ValueError, MssqlConnectionError):
            raise
        except Exception as exc:  # noqa: BLE001
            safe_msg = self.config.sanitize_error_message(str(exc))
            raise MssqlConnectionError(
                f"Failed to query dbo.Document from SQL Server ({self.config.server_spec}/{self.config.database}): "
                f"{safe_msg}"
            ) from None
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


class InMemorySource:
    """Deterministic in-memory source used for testing and synthetic sync scenarios."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = list(rows)

    def fetch_documents(self) -> list[dict[str, Any]]:
        return sorted(self._rows, key=lambda r: r.get("Id", r.get("id", 0)))


def build_source(
    settings: Settings,
    *,
    source_mode: str | None = None,
    sql_dump_path: Path | None = None,
) -> DocumentSource:
    mode = (source_mode or settings.sync_source_mode).strip().lower()
    if mode in ("sql-dump", "sql_dump", "sqldump"):
        return SqlDumpSource(sql_dump_path or settings.local_sql_dump_path)
    if mode == "mssql":
        return MssqlSource(MssqlConnectionConfig.from_settings(settings))
    raise ValueError(f"Unsupported SYNC_SOURCE_MODE: {mode!r} (expected 'sql-dump' or 'mssql')")
