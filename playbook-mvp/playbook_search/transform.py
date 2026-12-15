"""Deterministic document normalization, HTML/table cleaning, and OpenSearch document builder."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import logging
import re
from typing import Any

import bleach
from bs4 import BeautifulSoup, NavigableString
from markdown_it import MarkdownIt


logger = logging.getLogger(__name__)

TEASER_ZH_LIMIT = 180
TEASER_EN_LIMIT = 320

_MD = MarkdownIt("commonmark", {"html": True, "breaks": False, "linkify": False}).enable(["table", "strikethrough"])
_SAFE_TAGS = [
    "p", "br", "hr", "strong", "em", "b", "i", "u", "s", "del", "blockquote", "pre", "code",
    "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "thead", "tbody", "tfoot",
    "tr", "th", "td", "caption", "colgroup", "col", "a", "img", "div", "span", "details",
    "summary", "sub", "sup", "kbd", "abbr", "dl", "dt", "dd",
]
_SAFE_ATTRS = {
    "a": ["href", "title"],
    "img": ["src", "alt", "title"],
    "th": ["colspan", "rowspan", "scope"],
    "td": ["colspan", "rowspan"],
    "ol": ["start", "reversed"],
    "li": ["value"],
    "code": ["class"],
    "abbr": ["title"],
}
_INLINE_MD_RE = re.compile(r"\[[^\]]+\]\([^\n]+\)|\*\*[^*]+\*\*")
_HEADING_RE = re.compile(r"^h[1-6]$")
_NOISE_SELECTOR = (
    "script,style,iframe,object,embed,svg,math,form,button,input,"
    "textarea,select,video,audio,source,link,meta,base"
)


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_string(value: Any) -> str | None:
    """Rule 2, 4, 5 (§5.2): NULL stays None; strings normalize CRLF->LF and strip ends."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    return normalize_newlines(value).strip()


def normalize_timestamp(value: Any) -> str | None:
    """Rule 3 (§5.2): Normalize datetime or SQL datetime strings to ISO-8601 seconds."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None).isoformat(timespec="seconds")
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        normalized = cleaned.replace(" ", "T")
        if normalized.endswith("Z"):
            normalized = normalized[:-1]
        dt = datetime.fromisoformat(normalized)
        return dt.replace(tzinfo=None).isoformat(timespec="seconds")
    raise ValueError(f"Unsupported timestamp value: {value!r}")


def _require_int(value: Any, field: str, *, min_value: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"Field '{field}' must be an int, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"Field '{field}' must be >= {min_value}, got {value}")
    return value


def normalize_source_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw dbo.Document row into the deterministic Git snapshot schema (§5.2).

    Accepts PascalCase SQL column names (`Id`, `Title`, ...) or snake_case snapshot keys.
    """
    def pick(pascal: str, snake: str) -> Any:
        if pascal in row:
            return row[pascal]
        return row.get(snake)

    doc_id = _require_int(pick("Id", "id"), "id", min_value=1)
    status = _require_int(pick("Status", "status"), "status")
    business_category = _require_int(pick("BusinessCategory", "business_category"), "business_category")
    text_format_type = _require_int(pick("TextFormatType", "text_format_type"), "text_format_type")
    language_mode = _require_int(pick("LanguageMode", "language_mode"), "language_mode")

    title = normalize_string(pick("Title", "title"))
    if title is None:
        title = ""
    slug = normalize_string(pick("Slug", "slug"))
    if slug is None:
        slug = ""

    return {
        "author": normalize_string(pick("Author", "author")),
        "business_category": business_category,
        "content": normalize_string(pick("Content", "content")),
        "content_en": normalize_string(pick("ContentEn", "content_en")),
        "created_time": normalize_timestamp(pick("CreatedTime", "created_time")),
        "id": doc_id,
        "language_mode": language_mode,
        "slug": slug,
        "status": status,
        "text_format_type": text_format_type,
        "title": title,
        "title_en": normalize_string(pick("TitleEn", "title_en")),
        "updated_time": normalize_timestamp(pick("UpdatedTime", "updated_time")),
    }


def serialize_snapshot_json(snapshot_doc: dict[str, Any]) -> str:
    """Rule 1 (§5.2): UTF-8, sorted keys, indent=2, single trailing newline."""
    return json.dumps(snapshot_doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def compute_content_sha256(snapshot_doc: dict[str, Any]) -> str:
    payload = {
        "content": snapshot_doc.get("content"),
        "content_en": snapshot_doc.get("content_en"),
        "title": snapshot_doc.get("title"),
        "title_en": snapshot_doc.get("title_en"),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def make_teaser(text: str, limit: int, *, word_boundary: bool = False) -> str:
    """Generate clean, deterministic plain-text teaser for fallback display (§4.1)."""
    compact = re.sub(r"\s+", " ", text or "").strip()
    if not compact:
        return ""
    if len(compact) <= limit:
        return compact
    clipped = compact[:limit].rstrip()
    if word_boundary:
        last_space = clipped.rfind(" ")
        if last_space > limit - 40 and last_space > 0:
            clipped = clipped[:last_space].rstrip()
    return clipped + "…"


def _sanitize_markdown_to_soup(raw: str) -> tuple[BeautifulSoup, list[str]]:
    """Render Markdown/HTML and sanitize scripts, styles, SVGs, and unsafe tags."""
    parsed = BeautifulSoup(_MD.render(raw or ""), "html.parser")
    for el in parsed.select(_NOISE_SELECTOR):
        el.decompose()
    # Render inline Markdown embedded inside HTML table cells (common in Playbook docs).
    for textnode in list(parsed.find_all(string=True)):
        if textnode.find_parent(["td", "th"]) and not textnode.find_parent(["a", "pre", "code"]):
            text = str(textnode)
            if _INLINE_MD_RE.search(text):
                part = BeautifulSoup(_MD.renderInline(text), "html.parser")
                for ch in list(part.contents):
                    textnode.insert_before(ch)
                textnode.extract()

    cleaned = bleach.clean(
        str(parsed),
        tags=_SAFE_TAGS,
        attributes=_SAFE_ATTRS,
        protocols=["http", "https", "mailto"],
        strip=True,
        strip_comments=True,
    )
    soup = BeautifulSoup(cleaned, "html.parser")
    # Drop raw <img> tags so image alt/src noise does not pollute search snippets.
    for img in list(soup.find_all("img")):
        img.decompose()
    headings = [h.get_text(" ", strip=True) for h in soup.find_all(_HEADING_RE) if h.get_text(" ", strip=True)]
    return soup, headings


def flatten_html_table(table: Any) -> str:
    """Expand rowspan/colspan merged cells and label every data cell with its column header."""
    if table.find("table"):
        raise ValueError("nested_table_requires_review")
    rows = table.find_all("tr")
    grid: dict[tuple[int, int], str] = {}
    headers: list[int] = []

    for row_index, row in enumerate(rows):
        cells = row.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        if all(cell.name == "th" for cell in cells):
            headers.append(row_index)
        column = 0
        for cell in cells:
            while (row_index, column) in grid:
                column += 1
            rowspan = int(cell.get("rowspan", 1))
            colspan = int(cell.get("colspan", 1))
            if not (1 <= rowspan <= 1000 and 1 <= colspan <= 100):
                raise ValueError("invalid_table_span")
            group = row.find_parent(["thead", "tbody", "tfoot"])
            end = row_index + 1
            while end < len(rows) and rows[end].find_parent(["thead", "tbody", "tfoot"]) is group:
                end += 1
            if rowspan > end - row_index:
                rowspan = end - row_index
            text = " ".join(cell.get_text(" ", strip=True).split())
            for r in range(row_index, row_index + rowspan):
                for c in range(column, column + colspan):
                    if (r, c) in grid:
                        raise ValueError("overlapping_table_cells")
                    grid[r, c] = text
            column += colspan

    if not grid:
        return ""
    width = max(c for _, c in grid) + 1
    names: list[str] = []
    for c in range(width):
        labels = list(dict.fromkeys(grid.get((r, c), "") for r in headers))
        names.append(" / ".join(x for x in labels if x) or f"列{c + 1}")

    lines: list[str] = []
    for r in range(len(rows)):
        if r in headers:
            continue
        values: list[str] = []
        for c, label in enumerate(names):
            if (r, c) not in grid:
                raise ValueError("ragged_table_requires_review")
            values.append(f"{label}[{c + 1}]：{grid[r, c] or '〔空白〕'}")
        lines.append(" | ".join(values))
    return "\n".join(lines)


def clean_language_body(raw: str | None, field: str, prefix: str) -> dict[str, Any]:
    """Clean Markdown/HTML into high-signal search_text and headings (§4.1)."""
    if not raw:
        return {"headings": [], "search_text": ""}

    soup, headings = _sanitize_markdown_to_soup(raw)

    for table in list(soup.find_all("table")):
        try:
            semantic_text = flatten_html_table(table)
        except ValueError as err:
            logger.warning("Structured table cleaning fell back for %s (%s): %s", prefix, field, err)
            semantic_text = " ".join(table.get_text(" ", strip=True).split())
        table.replace_with(NavigableString("\n" + semantic_text + "\n"))

    # Preserve ordered step numbers from <ol> lists in plain search text.
    for listing in soup.find_all("ol"):
        items = listing.find_all("li", recursive=False)
        number = int(listing.get("start", len(items) if listing.has_attr("reversed") else 1))
        for item in items:
            number = int(item.get("value", number))
            item.insert(0, f"{number}. ")
            number += -1 if listing.has_attr("reversed") else 1

    for element in soup.find_all(["p", "div", "li", "blockquote", "pre", "br", "hr", "h1", "h2", "h3", "h4", "h5", "h6"]):
        element.insert_before(NavigableString("\n"))
        element.insert_after(NavigableString("\n"))

    text = "\n".join(line.strip() for line in soup.get_text().splitlines() if line.strip())
    return {
        "headings": headings,
        "search_text": text,
    }


def build_opensearch_document(snapshot_doc: dict[str, Any], *, synced_commit: str) -> dict[str, Any]:
    """Transform a normalized Git snapshot JSON dict into a strict §4.2 OpenSearch document."""
    doc_id = snapshot_doc["id"]
    zh_clean = clean_language_body(snapshot_doc.get("content"), "Content", f"d{doc_id}-zh")
    en_clean = clean_language_body(snapshot_doc.get("content_en"), "ContentEn", f"d{doc_id}-en")

    os_doc: dict[str, Any] = {
        "document_id": doc_id,
        "status": snapshot_doc["status"],
        "business_category": snapshot_doc["business_category"],
        "text_format_type": snapshot_doc["text_format_type"],
        "language_mode": snapshot_doc["language_mode"],
        "slug": snapshot_doc["slug"],
        "content_sha256": compute_content_sha256(snapshot_doc),
        "synced_commit": synced_commit,
        "teaser_zh": make_teaser(zh_clean["search_text"], TEASER_ZH_LIMIT, word_boundary=False),
        "teaser_en": make_teaser(en_clean["search_text"], TEASER_EN_LIMIT, word_boundary=True),
        "title": snapshot_doc["title"],
        "title_en": snapshot_doc["title_en"] or "",
        "languages": {
            "zh": {
                "headings": zh_clean["headings"],
                "search_text": zh_clean["search_text"],
            },
            "en": {
                "headings": en_clean["headings"],
                "search_text": en_clean["search_text"],
            },
        },
    }
    if snapshot_doc.get("updated_time"):
        os_doc["updated_time"] = snapshot_doc["updated_time"]
    return os_doc
