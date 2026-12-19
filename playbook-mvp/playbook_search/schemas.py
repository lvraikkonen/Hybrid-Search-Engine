"""Pydantic OpenAPI schemas for Playbook Search Web API (`POST /api/v1/search`, `GET /healthz`).

Note: Runtime fail-closed validation (zero implicit type coercion, exact 400 error codes,
1 MB streaming body limit, empty-array short-circuit order) is enforced by
`playbook_search.search.validate_search_request` and `playbook_search.server`.
These models define the authoritative OpenAPI 3.1 contract for Swagger UI and client generation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SearchRequestSchema(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "allowDocumentIds": [25, 42, 47, 99],
                    "keyword": "预留实例",
                    "language": "zh-cn",
                    "page": 1,
                    "pageSize": 10,
                    "businessCategory": None,
                    "highlight": False,
                }
            ]
        }
    )

    allowDocumentIds: list[int] = Field(
        ...,
        max_length=65536,
        description=(
            "Required list of positive Document.Id integers accessible to the current user "
            "(fail-closed: missing or null returns 400; explicit empty list [] short-circuits to total=0)."
        ),
    )
    keyword: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Search keyword (1..500 characters after trimming whitespace).",
    )
    language: Literal["zh-cn", "zh", "en-us", "en", "both"] = Field(
        default="zh-cn",
        description="Query and display language mode (case-insensitive).",
    )
    page: int = Field(
        default=1,
        ge=1,
        description="1-based page number; (page - 1) * pageSize + pageSize must be <= 10000.",
    )
    pageSize: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of items per page (1..50).",
    )
    businessCategory: Literal[0, 1] | None = Field(
        default=None,
        description="Optional business line filter: 0 = NCE (21VCA-E), 1 = OSPA, null = unfiltered.",
    )
    highlight: bool = Field(
        default=False,
        description=(
            "When false (default), items[].content is plain text. When true, items[].content is "
            "HTML-escaped with <mark>...</mark> around matches. items[].title is always plain text."
        ),
    )


class SearchResultItemSchema(BaseModel):
    id: int = Field(..., description="dbo.Document.Id")
    title: str = Field(..., description="Plain-text document title.")
    content: str = Field(..., description="Cleaned plain-text or HTML-escaped <mark> snippet.")
    businessCategory: int = Field(..., description="0 = NCE (21VCA-E), 1 = OSPA.")
    TextFormatType: int = Field(..., description="dbo.Document.TextFormatType (PascalCase preserved for upstream DTO).")
    slug: str = Field(..., description="dbo.Document.Slug.")
    url: str = Field(..., description="Resolved portal document URL or relative /documents/{slug}.")


class SearchResponseSchema(BaseModel):
    requestId: str = Field(..., description="Per-request trace identifier.")
    items: list[SearchResultItemSchema] = Field(..., description="Current page of matched documents.")
    total: int = Field(..., ge=0, description="Exact count of matching permitted active documents.")
    page: int = Field(..., ge=1)
    pageSize: int = Field(..., ge=1, le=50)


class ErrorDetailSchema(BaseModel):
    code: str = Field(..., description="Machine-readable error code (e.g. invalid_request, invalid_api_key).")
    message: str = Field(..., description="Human-readable error description.")


class ErrorResponseSchema(BaseModel):
    requestId: str = Field(..., description="Per-request trace identifier.")
    error: ErrorDetailSchema


class HealthzResponseSchema(BaseModel):
    status: Literal["ok", "stale", "degraded"] = Field(
        ...,
        description="ok (200), stale (200, alert without draining traffic), or degraded (503, drain traffic).",
    )
    opensearch: str = Field(..., description="OpenSearch cluster health color or 'unreachable'.")
    readAliasReady: bool = Field(..., description="Whether playbook-docs-read alias resolves to a backing index.")
    syncedCommit: str | None = Field(default=None, description="Last synced Git mirror commit SHA.")
    lastSyncAt: str | None = Field(default=None, description="ISO-8601 timestamp of last successful sync.")
    syncAgeSeconds: int | None = Field(default=None, description="Seconds elapsed since last successful sync.")
    indexedDocCount: int | None = Field(default=None, description="Current document count in read alias.")
    expectedDocCount: int | None = Field(default=None, description="Active (status=1) document count in Git mirror.")
