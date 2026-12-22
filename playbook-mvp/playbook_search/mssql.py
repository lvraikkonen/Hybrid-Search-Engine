"""SQL Server (server + user + pwd) connection config parser and driver adapter.

Supports:
- Both raw ADO.NET / ODBC `MSSQL_CONN_STR` (e.g. from C#/.NET appsettings) and
  structured `MSSQL_SERVER` / `MSSQL_PORT` / `MSSQL_DATABASE` / `MSSQL_USER` / `MSSQL_PASSWORD` env vars.
- Official Microsoft `mssql-python` driver (bundled ODBC 18 binaries, zero OS driver setup)
  with optional `pyodbc` fallback via `MSSQL_DRIVER=pyodbc`.
- Strict credential redaction so passwords never appear in logs, CLI output, or exceptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .config import Settings


class MssqlConfigError(ValueError):
    """Raised when SQL Server connection parameters are missing or invalid."""


class MssqlConnectionError(RuntimeError):
    """Raised when connecting to SQL Server fails (with credentials redacted)."""


_SUPPORTED_DRIVERS = ("auto", "mssql-python", "pyodbc")

# ADO.NET-only keywords commonly present in C# connection strings that ODBC/DDBC drivers reject.
_DROP_ONLY_ADONET_KEYS = frozenset(
    {
        "persist security info",
        "multipleactiveresultsets",
        "pooling",
        "min pool size",
        "max pool size",
        "packet size",
        "load balance timeout",
        "connectretrycount",
        "connectretryinterval",
        "integrated security",
    }
)

_FORBIDDEN_EXTRA_KEYS = frozenset({"pwd", "password"})

_SERVER_PREFIX_RE = re.compile(r"^(?:tcp|np|lpc):", re.IGNORECASE)
_NEEDS_ODBC_BRACE_RE = re.compile(r"[;{}]|^\s|\s$")


def _escape_odbc_value(value: str) -> str:
    """Escape a value per ODBC connection-string rules (brace-wrap and double `}`)."""
    if _NEEDS_ODBC_BRACE_RE.search(value):
        return "{" + value.replace("}", "}}") + "}"
    return value


def _parse_sql_bool(raw: str, *, field: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on", "mandatory", "strict"):
        return True
    if lowered in ("0", "false", "no", "off", "optional"):
        return False
    raise MssqlConfigError(f"Invalid boolean value for SQL Server option '{field}': {raw!r}")


def _parse_port(raw: str, *, field: str = "port") -> int:
    try:
        port = int(raw.strip())
    except ValueError as err:
        raise MssqlConfigError(f"Invalid SQL Server {field}: {raw!r}") from err
    if not (1 <= port <= 65535):
        raise MssqlConfigError(f"SQL Server {field} out of range (1..65535): {port}")
    return port


def split_server_and_port(raw_server: str) -> tuple[str, int | None]:
    """Parse `tcp:host,1433`, `host,1433`, `host:1433`, `[::1]:1433`, or `host\\INSTANCE`."""
    cleaned = _SERVER_PREFIX_RE.sub("", raw_server.strip()).strip()
    if not cleaned:
        raise MssqlConfigError("SQL Server host ('Server') cannot be empty")

    # Standard SQL Server comma notation: host,1433
    if "," in cleaned:
        host_part, port_part = cleaned.rsplit(",", 1)
        host = host_part.strip()
        if not host:
            raise MssqlConfigError(f"Invalid SQL Server address: {raw_server!r}")
        return host, _parse_port(port_part, field="port")

    # Bracketed IPv6 with optional port: [::1]:1433
    if cleaned.startswith("["):
        end_bracket = cleaned.find("]")
        if end_bracket == -1:
            raise MssqlConfigError(f"Unclosed IPv6 bracket in SQL Server address: {raw_server!r}")
        host = cleaned[: end_bracket + 1]
        rest = cleaned[end_bracket + 1 :].strip()
        if not rest:
            return host, None
        if rest.startswith(":"):
            return host, _parse_port(rest[1:], field="port")
        raise MssqlConfigError(f"Invalid SQL Server address suffix: {raw_server!r}")

    # Common host:port notation (single colon only so bare IPv6 isn't split)
    if cleaned.count(":") == 1:
        host_part, port_part = cleaned.split(":", 1)
        host = host_part.strip()
        if not host:
            raise MssqlConfigError(f"Invalid SQL Server address: {raw_server!r}")
        return host, _parse_port(port_part, field="port")

    return cleaned, None


def parse_connection_string(raw: str) -> dict[str, str]:
    """Parse semicolon-delimited ADO.NET / ODBC connection strings safely.

    Handles `{braced;values}` with `}}` escaping as well as single/double quoted values.
    Keys are normalized to lowercase with collapsed whitespace.
    """
    pairs: dict[str, str] = {}
    i = 0
    n = len(raw)

    while i < n:
        while i < n and raw[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break

        eq = raw.find("=", i)
        if eq == -1:
            raise MssqlConfigError("Malformed MSSQL_CONN_STR: missing '=' in connection string segment")

        key = " ".join(raw[i:eq].strip().lower().split())
        if not key:
            raise MssqlConfigError("Malformed MSSQL_CONN_STR: empty parameter key")

        i = eq + 1
        while i < n and raw[i] in " \t":
            i += 1

        if i < n and raw[i] == "{":
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                ch = raw[i]
                if ch == "}":
                    if i + 1 < n and raw[i + 1] == "}":
                        buf.append("}")
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                buf.append(ch)
                i += 1
            if not closed:
                raise MssqlConfigError(f"Malformed MSSQL_CONN_STR: unclosed '{{' for key '{key}'")
            value = "".join(buf)
            while i < n and raw[i] in " \t\r\n":
                i += 1
            if i < n:
                if raw[i] != ";":
                    raise MssqlConfigError(f"Malformed MSSQL_CONN_STR: expected ';' after braced value for '{key}'")
                i += 1
        elif i < n and raw[i] in ("'", '"'):
            quote = raw[i]
            i += 1
            buf = []
            closed = False
            while i < n:
                ch = raw[i]
                if ch == quote:
                    if i + 1 < n and raw[i + 1] == quote:
                        buf.append(quote)
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                buf.append(ch)
                i += 1
            if not closed:
                raise MssqlConfigError(f"Malformed MSSQL_CONN_STR: unclosed quote for key '{key}'")
            value = "".join(buf)
            while i < n and raw[i] in " \t\r\n":
                i += 1
            if i < n:
                if raw[i] != ";":
                    raise MssqlConfigError(f"Malformed MSSQL_CONN_STR: expected ';' after quoted value for '{key}'")
                i += 1
        else:
            semi = raw.find(";", i)
            if semi == -1:
                value = raw[i:].strip()
                i = n
            else:
                value = raw[i:semi].strip()
                i = semi + 1

        pairs[key] = value

    return pairs


@dataclass(frozen=True)
class MssqlConnectionConfig:
    server: str
    port: int | None
    database: str
    user: str
    password: str = field(repr=False)
    encrypt: bool = True
    trust_server_certificate: bool = False
    timeout_seconds: int = 30
    readonly: bool = True
    driver_preference: str = "auto"
    odbc_driver: str = "ODBC Driver 18 for SQL Server"
    extra_params: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.server.strip():
            raise MssqlConfigError("SQL Server host ('MSSQL_SERVER' or 'Server=') is required")
        if not self.database.strip():
            raise MssqlConfigError("SQL Server database ('MSSQL_DATABASE' or 'Database=') is required")
        if not self.user.strip():
            raise MssqlConfigError("SQL Server username ('MSSQL_USER' or 'UID=') is required")
        if not self.password:
            raise MssqlConfigError("SQL Server password ('MSSQL_PASSWORD' or 'PWD=') is required")
        if self.port is not None and not (1 <= self.port <= 65535):
            raise MssqlConfigError(f"SQL Server port out of range (1..65535): {self.port}")
        if self.timeout_seconds < 1:
            raise MssqlConfigError(f"SQL Server timeout must be >= 1s, got {self.timeout_seconds}")
        if self.driver_preference not in _SUPPORTED_DRIVERS:
            raise MssqlConfigError(
                f"Unsupported MSSQL_DRIVER={self.driver_preference!r}; expected one of {_SUPPORTED_DRIVERS}"
            )
        for k, _ in self.extra_params:
            if k.strip().lower() in _FORBIDDEN_EXTRA_KEYS:
                raise MssqlConfigError(f"Credential key {k!r} is not allowed in extra_params")

    @property
    def server_spec(self) -> str:
        # Named instances like host\SQLEXPRESS use SQL Browser unless an explicit port is supplied.
        if self.port is None:
            return self.server
        return f"{self.server},{self.port}"

    def _base_pairs(self, *, include_conn_timeout: bool = False) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = [
            ("SERVER", self.server_spec),
            ("DATABASE", self.database),
            ("UID", self.user),
            ("PWD", self.password),
            ("Encrypt", "yes" if self.encrypt else "no"),
            ("TrustServerCertificate", "yes" if self.trust_server_certificate else "no"),
        ]
        if include_conn_timeout:
            pairs.append(("Connection Timeout", str(self.timeout_seconds)))
        if self.readonly:
            pairs.append(("ApplicationIntent", "ReadOnly"))
        pairs.extend(self.extra_params)
        return pairs

    def to_mssql_python_conn_str(self) -> str:
        # mssql-python accepts login timeout via connect(..., timeout=...) kwarg, not as a conn-str keyword.
        return ";".join(f"{k}={_escape_odbc_value(v)}" for k, v in self._base_pairs(include_conn_timeout=False))

    def to_pyodbc_conn_str(self) -> str:
        driver_val = self.odbc_driver.strip().strip("{}")
        pairs = [("DRIVER", "{" + driver_val + "}")] + [
            (k, _escape_odbc_value(v)) for k, v in self._base_pairs(include_conn_timeout=True)
        ]
        return ";".join(f"{k}={v}" for k, v in pairs)

    def redacted_dict(self) -> dict[str, Any]:
        return {
            "server": self.server,
            "port": self.port,
            "server_spec": self.server_spec,
            "database": self.database,
            "user": self.user,
            "password": "***",
            "encrypt": self.encrypt,
            "trust_server_certificate": self.trust_server_certificate,
            "timeout_seconds": self.timeout_seconds,
            "readonly": self.readonly,
            "driver_preference": self.driver_preference,
            "odbc_driver": self.odbc_driver,
        }

    def sanitize_error_message(self, message: str) -> str:
        sanitized = message
        if self.password:
            sanitized = sanitized.replace(_escape_odbc_value(self.password), "***")
            sanitized = sanitized.replace(self.password, "***")
        return sanitized

    @classmethod
    def from_connection_string(
        cls,
        raw: str,
        *,
        driver_preference: str = "auto",
        readonly: bool = True,
    ) -> MssqlConnectionConfig:
        parsed = parse_connection_string(raw)

        def pop_any(*keys: str) -> str | None:
            found: str | None = None
            for k in keys:
                if k in parsed:
                    val = parsed.pop(k)
                    if found is None:
                        found = val
            return found

        raw_server = pop_any("server", "data source", "address", "addr", "network address") or ""
        server, parsed_port = split_server_and_port(raw_server) if raw_server.strip() else ("", None)
        explicit_port = pop_any("port")
        if explicit_port is not None:
            parsed_port = _parse_port(explicit_port, field="port")
        # Default to TCP 1433 unless using a named instance without explicit port.
        port = parsed_port if parsed_port is not None else (None if "\\" in server else 1433)

        database = (pop_any("database", "initial catalog") or "").strip()
        user = (pop_any("uid", "user id", "user", "username") or "").strip()
        password = pop_any("pwd", "password") or ""

        encrypt_raw = pop_any("encrypt")
        encrypt = _parse_sql_bool(encrypt_raw, field="Encrypt") if encrypt_raw is not None else True

        trust_raw = pop_any("trustservercertificate", "trust server certificate")
        trust_cert = (
            _parse_sql_bool(trust_raw, field="TrustServerCertificate")
            if trust_raw is not None
            else False
        )

        timeout_raw = pop_any("connection timeout", "connect timeout", "timeout")
        timeout_seconds = 30
        if timeout_raw is not None:
            try:
                timeout_seconds = int(timeout_raw.strip())
            except ValueError as err:
                raise MssqlConfigError(f"Invalid Connection Timeout value: {timeout_raw!r}") from err

        intent_raw = pop_any("applicationintent", "application intent")
        effective_readonly = readonly
        if intent_raw is not None:
            effective_readonly = intent_raw.strip().lower() == "readonly"

        odbc_driver = (pop_any("driver") or "ODBC Driver 18 for SQL Server").strip().strip("{}")

        for ignored in _DROP_ONLY_ADONET_KEYS:
            parsed.pop(ignored, None)

        extra = tuple(
            sorted((k, v) for k, v in parsed.items() if v != "" and k not in _FORBIDDEN_EXTRA_KEYS)
        )
        return cls(
            server=server,
            port=port,
            database=database,
            user=user,
            password=password,
            encrypt=encrypt,
            trust_server_certificate=trust_cert,
            timeout_seconds=timeout_seconds,
            readonly=effective_readonly,
            driver_preference=driver_preference.strip().lower() or "auto",
            odbc_driver=odbc_driver or "ODBC Driver 18 for SQL Server",
            extra_params=extra,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> MssqlConnectionConfig:
        """Build SQL Server config from `MSSQL_CONN_STR` and/or structured `MSSQL_*` env vars."""
        driver_pref = (settings.mssql_driver or "auto").strip().lower()
        has_conn_str = bool(settings.mssql_conn_str.strip())
        has_structured = any(
            (
                settings.mssql_server.strip(),
                settings.mssql_database.strip(),
                settings.mssql_user.strip(),
                bool(settings.mssql_password),
            )
        )

        if not has_conn_str and not has_structured:
            raise MssqlConfigError(
                "SQL Server configuration is missing. Set MSSQL_CONN_STR or structured "
                "MSSQL_SERVER + MSSQL_DATABASE + MSSQL_USER + MSSQL_PASSWORD."
            )

        if has_conn_str:
            parsed = parse_connection_string(settings.mssql_conn_str)

            def pop_any(*keys: str) -> str | None:
                found: str | None = None
                for k in keys:
                    if k in parsed:
                        val = parsed.pop(k)
                        if found is None:
                            found = val
                return found

            # Always pop all known keys unconditionally so overridden connection-string
            # values (especially old passwords) never leak into extra_params.
            conn_server = pop_any("server", "data source", "address", "addr", "network address") or ""
            conn_port = pop_any("port")
            conn_database = (pop_any("database", "initial catalog") or "").strip()
            conn_user = (pop_any("uid", "user id", "user", "username") or "").strip()
            conn_password = pop_any("pwd", "password") or ""
            encrypt_raw = pop_any("encrypt")
            trust_raw = pop_any("trustservercertificate", "trust server certificate")
            timeout_raw = pop_any("connection timeout", "connect timeout", "timeout")
            intent_raw = pop_any("applicationintent", "application intent")
            odbc_driver = (pop_any("driver") or "ODBC Driver 18 for SQL Server").strip().strip("{}")

            raw_server = settings.mssql_server.strip() or conn_server
            server, parsed_port = split_server_and_port(raw_server) if raw_server.strip() else ("", None)
            if settings.mssql_port is not None:
                port: int | None = settings.mssql_port
            elif parsed_port is not None:
                port = parsed_port
            elif conn_port is not None:
                port = _parse_port(conn_port)
            else:
                port = None if "\\" in server else 1433

            database = settings.mssql_database.strip() or conn_database
            user = settings.mssql_user.strip() or conn_user
            password = settings.mssql_password or conn_password

            if settings.mssql_encrypt is not None:
                encrypt = settings.mssql_encrypt
            elif encrypt_raw is not None:
                encrypt = _parse_sql_bool(encrypt_raw, field="Encrypt")
            else:
                encrypt = True

            if settings.mssql_trust_server_certificate is not None:
                trust_cert = settings.mssql_trust_server_certificate
            elif trust_raw is not None:
                trust_cert = _parse_sql_bool(trust_raw, field="TrustServerCertificate")
            else:
                trust_cert = False

            if settings.mssql_timeout_seconds is not None:
                timeout_seconds = settings.mssql_timeout_seconds
            elif timeout_raw is not None:
                try:
                    timeout_seconds = int(timeout_raw.strip())
                except ValueError as err:
                    raise MssqlConfigError(f"Invalid Connection Timeout value: {timeout_raw!r}") from err
            else:
                timeout_seconds = 30

            readonly = settings.mssql_readonly
            if intent_raw is not None and settings.mssql_readonly:
                readonly = intent_raw.strip().lower() == "readonly"

            for ignored in _DROP_ONLY_ADONET_KEYS:
                parsed.pop(ignored, None)
            extra = tuple(
                sorted((k, v) for k, v in parsed.items() if v != "" and k not in _FORBIDDEN_EXTRA_KEYS)
            )

            return cls(
                server=server,
                port=port,
                database=database,
                user=user,
                password=password,
                encrypt=encrypt,
                trust_server_certificate=trust_cert,
                timeout_seconds=timeout_seconds,
                readonly=readonly,
                driver_preference=driver_pref,
                odbc_driver=odbc_driver or "ODBC Driver 18 for SQL Server",
                extra_params=extra,
            )

        # Structured env vars only
        server, parsed_port = split_server_and_port(settings.mssql_server)
        port = settings.mssql_port if settings.mssql_port is not None else (
            parsed_port if parsed_port is not None else (None if "\\" in server else 1433)
        )
        return cls(
            server=server,
            port=port,
            database=settings.mssql_database.strip(),
            user=settings.mssql_user.strip(),
            password=settings.mssql_password,
            encrypt=True if settings.mssql_encrypt is None else settings.mssql_encrypt,
            trust_server_certificate=(
                False if settings.mssql_trust_server_certificate is None else settings.mssql_trust_server_certificate
            ),
            timeout_seconds=30 if settings.mssql_timeout_seconds is None else settings.mssql_timeout_seconds,
            readonly=settings.mssql_readonly,
            driver_preference=driver_pref,
        )


def resolve_driver_name(preference: str = "auto") -> str:
    """Return the active Python SQL Server driver name ('mssql-python' or 'pyodbc')."""
    pref = preference.strip().lower()
    if pref not in _SUPPORTED_DRIVERS:
        raise MssqlConfigError(f"Unsupported MSSQL_DRIVER={preference!r}; expected one of {_SUPPORTED_DRIVERS}")

    if pref in ("auto", "mssql-python"):
        try:
            import mssql_python  # noqa: F401
            return "mssql-python"
        except ImportError:
            if pref == "mssql-python":
                raise MssqlConnectionError(
                    "MSSQL_DRIVER=mssql-python requested, but 'mssql-python' is not installed. Run `uv sync`."
                ) from None

    if pref in ("auto", "pyodbc"):
        try:
            import pyodbc  # type: ignore[import-not-found]  # noqa: F401
            return "pyodbc"
        except ImportError:
            raise MssqlConnectionError(
                "No SQL Server Python driver installed. Run `uv sync` (installs official `mssql-python`) "
                "or install `pyodbc` + Microsoft ODBC Driver 18."
            ) from None

    raise MssqlConnectionError(f"Could not resolve SQL Server driver for preference={preference!r}")


def connect_mssql(config: MssqlConnectionConfig) -> tuple[Any, str]:
    """Open a read-only SQL Server DB-API 2.0 connection and return `(connection, driver_name)`."""
    driver = resolve_driver_name(config.driver_preference)
    try:
        if driver == "mssql-python":
            import mssql_python

            conn = mssql_python.connect(
                config.to_mssql_python_conn_str(),
                timeout=config.timeout_seconds,
            )
            return conn, driver

        import pyodbc  # type: ignore[import-not-found]

        conn = pyodbc.connect(
            config.to_pyodbc_conn_str(),
            readonly=config.readonly,
            timeout=config.timeout_seconds,
        )
        return conn, driver
    except MssqlConnectionError:
        raise
    except Exception as exc:  # noqa: BLE001
        safe_msg = config.sanitize_error_message(str(exc))
        raise MssqlConnectionError(
            f"Failed to connect to SQL Server ({config.server_spec}/{config.database} "
            f"as {config.user} via {driver}): {safe_msg}"
        ) from None
