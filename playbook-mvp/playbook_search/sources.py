"""Document data sources for nightly sync: local SQL dump and production Azure SQL Server."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from .config import Settings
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


class DocumentSource(Protocol):
    def fetch_documents(self) -> list[dict[str, Any]]:
        """Return all rows from dbo.Document ordered by Id ascending."""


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
        seen: set[int] = set()
        for row in docs:
            doc_id = row.get("Id")
            if type(doc_id) is not int or doc_id < 1:
                raise ValueError(f"Invalid Document.Id in SQL dump: {doc_id!r}")
            if doc_id in seen:
                raise ValueError(f"Duplicate Document.Id in SQL dump: {doc_id}")
            seen.add(doc_id)
        return sorted(docs, key=lambda r: r["Id"])


class MssqlSource:
    """Production read-only Azure SQL Server source for dbo.Document."""

    def __init__(self, conn_str: str) -> None:
        self.conn_str = conn_str.strip()
        if not self.conn_str:
            raise ValueError("MSSQL_CONN_STR is required when SYNC_SOURCE_MODE=mssql")

    def fetch_documents(self) -> list[dict[str, Any]]:
        try:
            import pyodbc  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "SYNC_SOURCE_MODE=mssql requires 'pyodbc' and Microsoft ODBC Driver for SQL Server. "
                "Install pyodbc (e.g. `uv add pyodbc`) in the production image."
            ) from exc

        rows: list[dict[str, Any]] = []
        with pyodbc.connect(self.conn_str, readonly=True, timeout=30) as conn:
            cursor = conn.cursor()
            cursor.execute(MSSQL_SELECT_SQL)
            columns = [desc[0] for desc in cursor.description]
            for record in cursor.fetchall():
                rows.append(dict(zip(columns, record)))
        return sorted(rows, key=lambda r: r["Id"])


class InMemorySource:
    """Deterministic in-memory source used for testing and synthetic sync scenarios."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = list(rows)

    def fetch_documents(self) -> list[dict[str, Any]]:
        return sorted(self._rows, key=lambda r: r.get("Id", r.get("id", 0)))


def build_source(settings: Settings, *, source_mode: str | None = None, sql_dump_path: Path | None = None) -> DocumentSource:
    mode = (source_mode or settings.sync_source_mode).strip().lower()
    if mode in ("sql-dump", "sql_dump", "sqldump"):
        return SqlDumpSource(sql_dump_path or settings.local_sql_dump_path)
    if mode == "mssql":
        return MssqlSource(settings.mssql_conn_str)
    raise ValueError(f"Unsupported SYNC_SOURCE_MODE: {mode!r} (expected 'sql-dump' or 'mssql')")
