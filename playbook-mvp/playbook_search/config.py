"""Unified environment configuration loader for playbook_search."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_DEV = ROOT / ".env.dev"
DEFAULT_SYNONYMS_PATH = ROOT / "config/synonyms.json"

DEFAULT_INDEX_NAME = "playbook-docs-v1"
DEFAULT_READ_ALIAS = "playbook-docs-read"
DEFAULT_WRITE_ALIAS = "playbook-docs-write"


def load_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE dotenv file without mutating os.environ."""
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


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw == "":
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    return default


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None or raw.strip() == "":
        return None
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean environment value: {raw!r}")


def _parse_optional_int(raw: str | None, *, name: str, min_value: int | None = None) -> int | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw.strip())
    except ValueError as err:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from err
    if min_value is not None and value < min_value:
        raise ValueError(f"Environment variable {name} must be >= {min_value}, got {value}")
    return value


def _parse_float(raw: str | None, default: float, *, name: str, min_value: float = 0.0, max_value: float = 1.0) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as err:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from err
    if not (min_value <= value <= max_value):
        raise ValueError(f"Environment variable {name} must be between {min_value} and {max_value}, got {value}")
    return value


def _parse_api_keys(raw: str) -> tuple[str, ...]:
    """Support comma-separated API keys for zero-downtime key rotation."""
    return tuple(k.strip() for k in raw.split(",") if k.strip())


@dataclass(frozen=True)
class Settings:
    app_env: str
    opensearch_url: str
    opensearch_user: str
    opensearch_password: str
    opensearch_ca_cert: str
    opensearch_verify_tls: bool
    read_alias: str
    write_alias: str
    index_prefix: str
    synonyms_path: Path
    api_keys: tuple[str, ...]
    api_bind_host: str
    api_port: int
    api_docs_enabled: bool
    api_workers: int
    portal_doc_base_url: str
    search_timeout_seconds: float
    minimum_should_match: str
    max_body_bytes: int
    stale_after_seconds: int
    doc_mirror_dir: Path
    sync_state_path: Path
    sync_lock_path: Path
    sync_source_mode: str
    mssql_conn_str: str
    mssql_driver: str
    mssql_server: str
    mssql_port: int | None
    mssql_database: str
    mssql_user: str
    mssql_password: str
    mssql_encrypt: bool | None
    mssql_trust_server_certificate: bool | None
    mssql_timeout_seconds: int | None
    mssql_readonly: bool
    sync_cron_schedule: str
    sync_timezone: str
    sync_max_drop_ratio: float
    sync_min_drop_count: int
    sync_allow_physical_deletes: bool

    @classmethod
    def from_env(
        cls,
        env: dict[str, str] | None = None,
        *,
        dotenv_path: Path | None = None,
    ) -> Settings:
        use_os_env = env is None
        source_env = dict(os.environ) if use_os_env else dict(env)
        # Load .env.dev only when running locally (never auto-load in explicit prod env unless requested).
        file_env: dict[str, str] = {}
        candidate_dotenv = dotenv_path
        if candidate_dotenv is None and use_os_env and source_env.get("APP_ENV", "").lower() != "production":
            candidate_dotenv = DEFAULT_ENV_DEV
        if candidate_dotenv is not None and candidate_dotenv.exists():
            file_env = load_dotenv(candidate_dotenv)

        def get(key: str, default: str = "") -> str:
            val = source_env.get(key)
            if val is not None and val != "":
                return val
            fval = file_env.get(key)
            if fval is not None and fval != "":
                return fval
            return default

        app_env = get("APP_ENV", "development").lower()
        host_port = get("OPENSEARCH_HOST_PORT", "29200")
        # Prefer explicit OPENSEARCH_URL from process env; on host dev runs fallback to OPENSEARCH_LOCAL_URL.
        os_url = source_env.get("OPENSEARCH_URL") or (
            file_env.get("OPENSEARCH_LOCAL_URL")
            if not Path("/.dockerenv").exists()
            else file_env.get("OPENSEARCH_URL")
        ) or f"http://127.0.0.1:{host_port}"

        doc_mirror_raw = get("DOC_MIRROR_DIR", str(ROOT / ".local/doc-mirror"))
        doc_mirror_dir = Path(doc_mirror_raw)
        if not doc_mirror_dir.is_absolute():
            doc_mirror_dir = (ROOT / doc_mirror_dir).resolve()

        sync_state_raw = get("SYNC_STATE_PATH", str(doc_mirror_dir / ".sync_state.json"))
        sync_state_path = Path(sync_state_raw)
        if not sync_state_path.is_absolute():
            sync_state_path = (ROOT / sync_state_path).resolve()

        sync_lock_raw = get("SYNC_LOCK_PATH", str(doc_mirror_dir / ".sync.lock"))
        sync_lock_path = Path(sync_lock_raw)
        if not sync_lock_path.is_absolute():
            sync_lock_path = (ROOT / sync_lock_path).resolve()

        synonyms_raw = get("SYNONYMS_PATH", str(DEFAULT_SYNONYMS_PATH))
        synonyms_path = Path(synonyms_raw)
        if not synonyms_path.is_absolute():
            synonyms_path = (ROOT / synonyms_path).resolve()

        api_port_raw = get("API_PORT", get("API_HOST_PORT", "8080"))
        api_workers_raw = _parse_optional_int(get("API_WORKERS", ""), name="API_WORKERS", min_value=1)

        return cls(
            app_env=app_env,
            opensearch_url=os_url.rstrip("/"),
            opensearch_user=get("OPENSEARCH_USER", ""),
            opensearch_password=get("OPENSEARCH_PASSWORD", ""),
            opensearch_ca_cert=get("OPENSEARCH_CA_CERT", ""),
            opensearch_verify_tls=_parse_bool(get("OPENSEARCH_VERIFY_TLS", ""), True),
            read_alias=get("OPENSEARCH_READ_ALIAS", DEFAULT_READ_ALIAS),
            write_alias=get("OPENSEARCH_WRITE_ALIAS", DEFAULT_WRITE_ALIAS),
            index_prefix=get("OPENSEARCH_INDEX_PREFIX", DEFAULT_INDEX_NAME),
            synonyms_path=synonyms_path,
            api_keys=_parse_api_keys(get("SEARCH_API_KEY", "")),
            api_bind_host=get("API_BIND_HOST", "127.0.0.1"),
            api_port=int(api_port_raw),
            api_docs_enabled=_parse_bool(get("API_DOCS_ENABLED", ""), app_env != "production"),
            api_workers=api_workers_raw or 1,
            portal_doc_base_url=get("PORTAL_DOC_BASE_URL", "").rstrip("/"),
            search_timeout_seconds=float(get("SEARCH_TIMEOUT_SECONDS", "5.0")),
            minimum_should_match=get("SEARCH_MIN_SHOULD_MATCH", "2<50%"),
            max_body_bytes=int(get("MAX_REQUEST_BODY_BYTES", str(1024 * 1024))),
            stale_after_seconds=int(get("HEALTHZ_STALE_SECONDS", str(26 * 3600))),
            doc_mirror_dir=doc_mirror_dir,
            sync_state_path=sync_state_path,
            sync_lock_path=sync_lock_path,
            sync_source_mode=get("SYNC_SOURCE_MODE", "mssql").lower(),
            mssql_conn_str=get("MSSQL_CONN_STR", ""),
            mssql_driver=get("MSSQL_DRIVER", "auto").strip().lower(),
            mssql_server=get("MSSQL_SERVER", ""),
            mssql_port=_parse_optional_int(get("MSSQL_PORT", ""), name="MSSQL_PORT", min_value=1),
            mssql_database=get("MSSQL_DATABASE", ""),
            mssql_user=get("MSSQL_USER", ""),
            mssql_password=get("MSSQL_PASSWORD", ""),
            mssql_encrypt=_parse_optional_bool(get("MSSQL_ENCRYPT", "")),
            mssql_trust_server_certificate=_parse_optional_bool(get("MSSQL_TRUST_SERVER_CERTIFICATE", "")),
            mssql_timeout_seconds=_parse_optional_int(
                get("MSSQL_TIMEOUT_SECONDS", ""),
                name="MSSQL_TIMEOUT_SECONDS",
                min_value=1,
            ),
            mssql_readonly=_parse_bool(get("MSSQL_READONLY", ""), True),
            sync_cron_schedule=get("SYNC_CRON_SCHEDULE", "0 2 * * *"),
            sync_timezone=get("SYNC_TIMEZONE", "Asia/Shanghai"),
            sync_max_drop_ratio=_parse_float(
                get("SYNC_MAX_DROP_RATIO", ""),
                0.20,
                name="SYNC_MAX_DROP_RATIO",
                min_value=0.0,
                max_value=1.0,
            ),
            sync_min_drop_count=_parse_optional_int(
                get("SYNC_MIN_DROP_COUNT", ""),
                name="SYNC_MIN_DROP_COUNT",
                min_value=1,
            )
            or 3,
            sync_allow_physical_deletes=_parse_bool(get("SYNC_ALLOW_PHYSICAL_DELETES", ""), False),
        )
