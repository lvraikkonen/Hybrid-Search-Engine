"""Nightly cron daemon for Playbook Git-Diff -> OpenSearch sync (zero third-party scheduler deps)."""

from __future__ import annotations

from datetime import datetime
import json
import logging
import os
import signal
import threading

from .config import Settings
from .opensearch import OpenSearchClient
from .sources import build_source
from .sync import (
    SyncAlreadyRunningError,
    SyncExecutionError,
    SyncSafetyBlockedError,
    _resolve_timezone,
    run_sync,
)


logger = logging.getLogger(__name__)


def _parse_cron_field(expr: str, minimum: int, maximum: int, *, map_seven_to_zero: bool = False) -> set[int]:
    values: set[int] = set()
    for part in expr.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Empty cron field segment in {expr!r}")
        step = 1
        if "/" in part:
            base, step_str = part.split("/", 1)
            step = int(step_str)
            if step < 1:
                raise ValueError(f"Cron step must be >= 1 in {expr!r}")
        else:
            base = part

        if base == "*":
            start, end = minimum, maximum
        elif "-" in base:
            start_str, end_str = base.split("-", 1)
            start, end = int(start_str), int(end_str)
        else:
            start = end = int(base)

        if start > end or start < minimum or end > maximum:
            raise ValueError(f"Cron value out of range [{minimum}, {maximum}] in {expr!r}")

        for val in range(start, end + 1, step):
            values.add(0 if (map_seven_to_zero and val == 7) else val)
    return values


class CronSchedule:
    """Standard 5-field cron expression matcher: `minute hour dom month dow`."""

    def __init__(self, expression: str) -> None:
        fields = expression.strip().split()
        if len(fields) != 5:
            raise ValueError(f"Cron expression must have 5 fields, got {expression!r}")
        self.expression = expression.strip()
        self.minutes = _parse_cron_field(fields[0], 0, 59)
        self.hours = _parse_cron_field(fields[1], 0, 23)
        self.days_of_month = _parse_cron_field(fields[2], 1, 31)
        self.months = _parse_cron_field(fields[3], 1, 12)
        self.days_of_week = _parse_cron_field(fields[4], 0, 7, map_seven_to_zero=True)
        self._dom_wildcard = fields[2].strip() == "*"
        self._dow_wildcard = fields[4].strip() == "*"

    def matches(self, dt: datetime) -> bool:
        if dt.minute not in self.minutes or dt.hour not in self.hours or dt.month not in self.months:
            return False
        # Standard cron dow: Sunday=0, Monday=1 .. Saturday=6
        cron_dow = (dt.weekday() + 1) % 7
        dom_match = dt.day in self.days_of_month
        dow_match = cron_dow in self.days_of_week
        if not self._dom_wildcard and not self._dow_wildcard:
            return dom_match or dow_match
        return dom_match and dow_match


def _run_scheduled_cycle(settings: Settings) -> None:
    try:
        source = build_source(settings)
        os_client = OpenSearchClient(
            settings.opensearch_url,
            user=settings.opensearch_user,
            password=settings.opensearch_password,
            ca_cert=settings.opensearch_ca_cert,
            verify_tls=settings.opensearch_verify_tls,
        )
        report = run_sync(settings, source, os_client, full_reconcile=False)
        logger.info("Scheduled sync finished: %s", json.dumps(report.to_dict(), ensure_ascii=False))
    except SyncAlreadyRunningError as exc:
        logger.info("%s", exc)
    except SyncSafetyBlockedError as exc:
        logger.error(
            "Scheduled sync BLOCKED by safety valve (reason=%s, manual approval required): %s | details=%s",
            exc.reason,
            exc,
            json.dumps(exc.details, ensure_ascii=False),
        )
    except SyncExecutionError as exc:
        logger.error("Scheduled sync failed (cursor preserved): %s | sample_failures=%s", exc, exc.failures[:5])
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error during scheduled sync")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = Settings.from_env()
    schedule = CronSchedule(settings.sync_cron_schedule)
    tz = _resolve_timezone(settings.sync_timezone)
    stop_event = threading.Event()

    def _handle_stop(signum: int, _frame: object) -> None:
        logger.info("Received signal %d; stopping sync daemon", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    logger.info(
        "Playbook sync daemon started (schedule=%r, tz=%s, source=%s, mirror=%s)",
        schedule.expression,
        settings.sync_timezone,
        settings.sync_source_mode,
        settings.doc_mirror_dir,
    )

    if os.environ.get("SYNC_RUN_ON_STARTUP", "").lower() in ("1", "true", "yes"):
        _run_scheduled_cycle(settings)

    last_triggered_minute: tuple[int, int, int, int, int] | None = None
    while not stop_event.is_set():
        now = datetime.now(tz)
        minute_key = (now.year, now.month, now.day, now.hour, now.minute)
        if schedule.matches(now) and minute_key != last_triggered_minute:
            last_triggered_minute = minute_key
            _run_scheduled_cycle(settings)
        stop_event.wait(timeout=15.0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
