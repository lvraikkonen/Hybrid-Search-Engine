"""Static SSMS SQL INSERT dump parser for dbo.Document (never executes SQL)."""

from __future__ import annotations

import bisect
import re
from typing import Any


INSERT_HEAD_RE = re.compile(r"INSERT\s+(?:INTO\s+)?\[dbo\]\.\[([^\]]+)\]\s*\(([^)]+)\)\s*VALUES\s*\(", re.I)
SQL_STR_RE = re.compile(r"N?'((?:[^']|'')*)'", re.I | re.S)
SQL_CAST_RE = re.compile(r"CAST\(\s*(N?'(?:[^']|'')*')\s+AS\s+(DateTime(?:2)?(?:\(\d+\))?)\s*\)", re.I | re.S)


def decode_sql(raw: bytes) -> tuple[str, str]:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    return raw.decode("utf-8-sig"), "utf-8-sig"


def _skip_string(text: str, index: int) -> int:
    assert text[index] == "'"
    pos = index + 1
    while pos < len(text):
        if text[pos] == "'":
            if pos + 1 < len(text) and text[pos + 1] == "'":
                pos += 2
                continue
            return pos + 1
        pos += 1
    raise ValueError(f"Unterminated SQL string literal at offset {index}")


def _parse_value(token: str) -> Any:
    token = token.strip()
    if token.upper() == "NULL":
        return None
    if re.fullmatch(r"[+-]?\d+", token):
        return int(token)
    match = SQL_STR_RE.fullmatch(token)
    if match:
        return match.group(1).replace("''", "'")
    match = SQL_CAST_RE.fullmatch(token)
    if match:
        return _parse_value(match.group(1))
    raise ValueError(f"Unsupported SQL value literal: {token[:120]!r}")


def parse_document_inserts(sql_text: str) -> list[dict[str, Any]]:
    """Lexically scan an SSMS SQL dump and extract only [dbo].[Document] rows."""
    rows: list[dict[str, Any]] = []
    newlines = [idx for idx, ch in enumerate(sql_text) if ch == "\n"]
    pos = 0
    length = len(sql_text)

    while pos < length:
        if sql_text.startswith("--", pos):
            end = sql_text.find("\n", pos + 2)
            pos = length if end < 0 else end + 1
            continue
        if sql_text.startswith("/*", pos):
            depth = 1
            cur = pos + 2
            while cur < length and depth:
                if sql_text.startswith("/*", cur):
                    depth += 1
                    cur += 2
                elif sql_text.startswith("*/", cur):
                    depth -= 1
                    cur += 2
                else:
                    cur += 1
            if depth:
                raise ValueError("Unterminated SQL block comment")
            pos = cur
            continue
        if sql_text[pos] == "'":
            pos = _skip_string(sql_text, pos)
            continue
        if sql_text[pos] == "[":
            cur = pos + 1
            while cur < length:
                if sql_text.startswith("]]", cur):
                    cur += 2
                elif sql_text[cur] == "]":
                    cur += 1
                    break
                else:
                    cur += 1
            pos = cur
            continue

        if sql_text[pos : pos + 6].upper() == "INSERT" and (
            pos == 0 or not (sql_text[pos - 1].isalnum() or sql_text[pos - 1] == "_")
        ):
            match = INSERT_HEAD_RE.match(sql_text, pos)
            if not match:
                raise ValueError(f"Unsupported INSERT syntax at line {bisect.bisect_left(newlines, pos) + 1}")
            table = match.group(1)
            cols = re.findall(r"\[([^\]]+)\]", match.group(2))
            cur = match.end()
            start = cur
            depth = 1
            tokens: list[str] = []
            while cur < length:
                ch = sql_text[cur]
                if ch == "'":
                    cur = _skip_string(sql_text, cur)
                    continue
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        tokens.append(sql_text[start:cur])
                        break
                elif ch == "," and depth == 1:
                    tokens.append(sql_text[start:cur])
                    start = cur + 1
                cur += 1
            if depth:
                raise ValueError(f"Unterminated VALUES clause for table {table}")

            if table == "Document":
                vals = [_parse_value(tok) for tok in tokens]
                if len(cols) != len(vals) or len(set(cols)) != len(cols):
                    raise ValueError("Column/value mismatch in dbo.Document INSERT")
                tail = cur + 1
                while tail < length and sql_text[tail].isspace():
                    tail += 1
                if tail < length and sql_text[tail] == ",":
                    raise ValueError("Multi-row VALUES is unsupported; export one INSERT per row")
                rows.append(dict(zip(cols, vals)))

            pos = cur + 1
            continue
        pos += 1

    return rows
