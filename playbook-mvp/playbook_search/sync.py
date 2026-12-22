"""Git-Diff incremental sync engine: SQL Server -> Git mirror -> OpenSearch."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import secrets
import subprocess
from typing import Any, Iterator
from zoneinfo import ZoneInfo

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:
    msvcrt = None  # type: ignore[assignment]

from .config import Settings
from .opensearch import BulkAction, OpenSearchClient
from .sources import DocumentSource
from .transform import build_opensearch_document, normalize_source_row, serialize_snapshot_json


logger = logging.getLogger(__name__)

DOC_RELPATH_RE = re.compile(r"^docs/([1-9][0-9]*)\.json$")


class SyncAlreadyRunningError(RuntimeError):
    """Raised when another sync process holds the exclusive `.sync.lock`."""


class SyncExecutionError(RuntimeError):
    """Raised when OpenSearch bulk indexing fails; cursor MUST NOT advance."""

    def __init__(self, message: str, failures: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.failures = failures or []


class SyncSafetyBlockedError(SyncExecutionError):
    """Raised when the pre-sync safety valve blocks an empty snapshot, mass drop, or unapproved deletion.

    Neither the Git mirror nor OpenSearch is mutated when this error is raised.
    """

    def __init__(self, message: str, *, reason: str, details: dict[str, Any]) -> None:
        super().__init__(message)
        self.reason = reason
        self.details = details


@dataclass
class SyncReport:
    status: str  # "ok" | "already_running"
    mode: str  # "incremental" | "bootstrap" | "full_reconcile" | "noop" | "skipped"
    head_commit: str | None
    previous_commit: str | None
    target_index: str | None
    total_snapshot_docs: int
    expected_active_docs: int
    git_committed: bool
    indexed: int
    deleted: int
    not_found: int
    batches: int
    reconcile_indexed_count: int | None
    reconcile_count_match: bool | None
    reconcile_purged_inactive: int
    synced_at: str
    bootstrap_orphans_cleaned: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "mode": self.mode,
            "head_commit": self.head_commit,
            "previous_commit": self.previous_commit,
            "target_index": self.target_index,
            "total_snapshot_docs": self.total_snapshot_docs,
            "expected_active_docs": self.expected_active_docs,
            "git_committed": self.git_committed,
            "indexed": self.indexed,
            "deleted": self.deleted,
            "not_found": self.not_found,
            "batches": self.batches,
            "reconcile_indexed_count": self.reconcile_indexed_count,
            "reconcile_count_match": self.reconcile_count_match,
            "reconcile_purged_inactive": self.reconcile_purged_inactive,
            "bootstrap_orphans_cleaned": self.bootstrap_orphans_cleaned,
            "synced_at": self.synced_at,
        }


def _resolve_timezone(tz_name: str):
    try:
        return ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001
        if tz_name.strip().lower() in ("asia/shanghai", "asia/chongqing", "asia/beijing"):
            return timezone(timedelta(hours=8))
        return timezone.utc


def _now_iso(tz_name: str) -> str:
    return datetime.now(_resolve_timezone(tz_name)).isoformat(timespec="seconds")


def _acquire_fd_lock(fd: int, lock_path: Path) -> None:
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise SyncAlreadyRunningError(f"sync already running (lock held: {lock_path})") from err
        return

    if msvcrt is not None:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as err:
            raise SyncAlreadyRunningError(f"sync already running (lock held: {lock_path})") from err
        return

    raise RuntimeError("No supported file-locking backend (neither fcntl nor msvcrt available)")


def _release_fd_lock(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    if msvcrt is not None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


@contextmanager
def acquire_sync_lock(lock_path: Path) -> Iterator[None]:
    """Exclusive non-blocking file lock (fcntl on POSIX, msvcrt on Windows) (§5.3)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    try:
        _acquire_fd_lock(fd, lock_path)
        locked = True
        pid_bytes = f"{os.getpid()}\n".encode("ascii")
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, pid_bytes)
        os.ftruncate(fd, len(pid_bytes))
        yield
    finally:
        try:
            if locked:
                _release_fd_lock(fd)
        finally:
            os.close(fd)


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "playbook-sync")
    env.setdefault("GIT_AUTHOR_EMAIL", "playbook-sync@localhost")
    env.setdefault("GIT_COMMITTER_NAME", "playbook-sync")
    env.setdefault("GIT_COMMITTER_EMAIL", "playbook-sync@localhost")
    # Ensure git outputs raw UTF-8 paths without octal quoting.
    if os.name != "nt":
        env["LC_ALL"] = "C.UTF-8"
    return env


def _run_git(mirror_dir: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-c", "safe.directory=*", "-c", "core.quotepath=false", "-c", "core.autocrlf=false", *args]
    proc = subprocess.run(
        cmd,
        cwd=str(mirror_dir),
        env=_git_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return proc


def ensure_git_mirror(mirror_dir: Path) -> Path:
    mirror_dir.mkdir(parents=True, exist_ok=True)
    docs_dir = mirror_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    gitignore = mirror_dir / ".gitignore"
    desired_ignore = ".sync_state.json\n.sync_state.json.tmp*\n.sync.lock\n"
    if not gitignore.exists() or gitignore.read_text(encoding="utf-8") != desired_ignore:
        with open(gitignore, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(desired_ignore)

    if not (mirror_dir / ".git").exists():
        _run_git(mirror_dir, "init")
    return docs_dir


def write_snapshot_to_mirror(
    mirror_dir: Path,
    raw_rows: list[dict[str, Any]],
    *,
    tz_name: str = "Asia/Shanghai",
) -> tuple[str | None, bool, int, int]:
    """Deterministically materialize all rows into docs/{id}.json and commit if changed.

    Returns: (head_commit, committed, total_docs, active_docs).
    """
    docs_dir = ensure_git_mirror(mirror_dir)
    normalized_by_id: dict[int, dict[str, Any]] = {}
    for row in raw_rows:
        norm = normalize_source_row(row)
        doc_id = norm["id"]
        if doc_id in normalized_by_id:
            raise ValueError(f"Duplicate Document.Id detected during snapshot normalization: {doc_id}")
        normalized_by_id[doc_id] = norm

    # Write deterministic LF-only JSON files (only touch disk when bytes differ).
    for doc_id in sorted(normalized_by_id):
        target = docs_dir / f"{doc_id}.json"
        content = serialize_snapshot_json(normalized_by_id[doc_id])
        content_bytes = content.encode("utf-8")
        if not target.exists() or target.read_bytes() != content_bytes:
            target.write_bytes(content_bytes)

    # Delete files for rows physically deleted from SQL Server.
    existing_ids = set(normalized_by_id)
    for existing in list(docs_dir.glob("*.json")):
        stem = existing.stem
        if stem.isdigit() and int(stem) not in existing_ids:
            existing.unlink()

    active_docs = sum(1 for d in normalized_by_id.values() if d["status"] == 1)
    total_docs = len(normalized_by_id)

    status_out = _run_git(mirror_dir, "status", "--porcelain", "--", "docs/").stdout.strip()
    committed = False
    if status_out:
        _run_git(mirror_dir, "add", "-A", "--", "docs/")
        msg = f"snapshot: {_now_iso(tz_name)} (total={total_docs}, active={active_docs})"
        _run_git(mirror_dir, "commit", "-m", msg)
        committed = True

    head_proc = _run_git(mirror_dir, "rev-parse", "HEAD", check=False)
    head_commit = head_proc.stdout.strip() if head_proc.returncode == 0 else None
    return head_commit, committed, total_docs, active_docs


def load_sync_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_sync_state_atomic(state_path: Path, state: dict[str, Any]) -> None:
    """Atomically write `.sync_state.json` via sibling temp file + fsync + os.replace (§5.3)."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_name(f"{state_path.name}.tmp.{os.getpid()}")
    payload = json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, state_path)


def count_expected_active_docs(mirror_dir: Path) -> int | None:
    """Count files in Git mirror `docs/*.json` with `status == 1` (§3.2 & §5.5)."""
    docs_dir = mirror_dir / "docs"
    if not docs_dir.exists():
        return None
    count = 0
    for path in docs_dir.glob("*.json"):
        if not path.stem.isdigit():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and doc.get("status") == 1:
                count += 1
        except (OSError, json.JSONDecodeError):
            continue
    return count


def _commit_exists(mirror_dir: Path, commit: str | None) -> bool:
    if not commit:
        return False
    proc = _run_git(mirror_dir, "cat-file", "-e", f"{commit}^{{commit}}", check=False)
    return proc.returncode == 0


def _collect_all_doc_actions(mirror_dir: Path, *, synced_commit: str, include_deletes: bool) -> list[BulkAction]:
    docs_dir = mirror_dir / "docs"
    actions: list[BulkAction] = []
    for path in sorted(docs_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
        if not path.stem.isdigit():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc_id = str(doc["id"])
        if doc["status"] == 1:
            actions.append(BulkAction("index", doc_id, build_opensearch_document(doc, synced_commit=synced_commit)))
        elif include_deletes:
            actions.append(BulkAction("delete", doc_id))
    return actions


def _collect_diff_actions(mirror_dir: Path, from_commit: str, to_commit: str) -> list[BulkAction]:
    """Extract A/M/D document operations via `git diff --name-status --no-renames` (§5.3 & §5.4)."""
    diff_out = _run_git(
        mirror_dir,
        "diff",
        "--name-status",
        "--no-renames",
        f"{from_commit}..{to_commit}",
        "--",
        "docs/",
    ).stdout

    actions: list[BulkAction] = []
    for raw_line in diff_out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        change_type, relpath = parts[0].strip(), parts[1].strip()
        match = DOC_RELPATH_RE.match(relpath)
        if not match:
            continue
        doc_id = match.group(1)

        if change_type.startswith("D"):
            actions.append(BulkAction("delete", doc_id))
            continue

        file_path = mirror_dir / relpath
        if not file_path.exists():
            actions.append(BulkAction("delete", doc_id))
            continue

        doc = json.loads(file_path.read_text(encoding="utf-8"))
        if doc["status"] == 1:
            actions.append(BulkAction("index", doc_id, build_opensearch_document(doc, synced_commit=to_commit)))
        else:
            # Status=0 (disabled): physically remove from OpenSearch (§5.4).
            actions.append(BulkAction("delete", doc_id))
    return actions


def run_post_sync_reconciliation(
    os_client: OpenSearchClient,
    *,
    read_alias: str,
    write_alias: str,
    expected_active_docs: int,
) -> tuple[int, bool, int]:
    """Run §5.5 daily reconciliation (never rolls back already committed writes):

    1. Status reconciliation: find and force-delete any indexed doc where `status != 1`.
    2. Count reconciliation: compare Git mirror active doc count against OpenSearch `_count`.
    """
    purged = 0
    try:
        stray_resp = os_client.search(
            read_alias,
            {
                "size": 1000,
                "_source": False,
                "query": {"bool": {"must_not": [{"term": {"status": 1}}]}},
            },
        )
        stray_hits = stray_resp.get("hits", {}).get("hits", [])
        if stray_hits:
            stray_ids = [str(hit["_id"]) for hit in stray_hits]
            logger.warning("Reconciliation found %d non-active docs in %s; force-deleting: %s", len(stray_ids), read_alias, stray_ids)
            del_actions = [BulkAction("delete", doc_id) for doc_id in stray_ids]
            failures, counts = os_client.bulk_execute(write_alias, del_actions, refresh=True)
            purged = counts["deleted"]
            if failures:
                logger.error("Reconciliation force-delete encountered failures: %s", failures)
    except Exception as exc:  # noqa: BLE001
        logger.error("Post-sync status reconciliation error (non-fatal): %s", exc)

    indexed_count = -1
    count_match = False
    try:
        indexed_count = os_client.count(read_alias)
        count_match = indexed_count == expected_active_docs
        if not count_match:
            logger.error(
                "Post-sync count mismatch: OpenSearch %s has %d docs, Git mirror has %d active (status=1) docs",
                read_alias,
                indexed_count,
                expected_active_docs,
            )
    except Exception as exc:  # noqa: BLE001
        logger.error("Post-sync count reconciliation error (non-fatal): %s", exc)

    return indexed_count, count_match, purged


def _inspect_existing_mirror(mirror_dir: Path) -> tuple[set[int], set[int]]:
    """Read existing Git mirror doc IDs and active (`status == 1`) IDs without mutating disk."""
    docs_dir = mirror_dir / "docs"
    if not docs_dir.exists():
        return set(), set()
    all_ids: set[int] = set()
    active_ids: set[int] = set()
    for path in docs_dir.glob("*.json"):
        if not path.stem.isdigit():
            continue
        doc_id = int(path.stem)
        all_ids.add(doc_id)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and doc.get("status") == 1:
                active_ids.add(doc_id)
        except (OSError, json.JSONDecodeError):
            continue
    return all_ids, active_ids


def evaluate_sync_safety_valve(
    raw_rows: list[dict[str, Any]],
    *,
    settings: Settings,
    state: dict[str, Any],
    live_index_count: int,
    approve_deletes: bool = False,
    approve_mass_delete: bool = False,
) -> None:
    """Block empty snapshots, abnormal mass active-doc drops, or unapproved physical deletions.

    Runs BEFORE `write_snapshot_to_mirror` and OpenSearch writes so a blocked run leaves
    the Git mirror, cursor, and live OpenSearch index completely untouched.
    """
    incoming_all_ids: set[int] = set()
    incoming_active_ids: set[int] = set()
    for row in raw_rows:
        norm = normalize_source_row(row)
        doc_id = norm["id"]
        if doc_id in incoming_all_ids:
            raise ValueError(f"Duplicate Document.Id detected during safety precheck: {doc_id}")
        incoming_all_ids.add(doc_id)
        if norm["status"] == 1:
            incoming_active_ids.add(doc_id)

    existing_all_ids, existing_active_ids = _inspect_existing_mirror(settings.doc_mirror_dir)
    state_expected = state.get("expected_doc_count")
    state_expected_int = state_expected if type(state_expected) is int and state_expected >= 0 else 0
    previous_active_docs = max(len(existing_active_ids), state_expected_int, max(0, live_index_count))

    physical_delete_ids = sorted(existing_all_ids - incoming_all_ids)
    deactivated_ids = sorted((existing_active_ids & incoming_all_ids) - incoming_active_ids)
    active_drop_count = max(0, previous_active_docs - len(incoming_active_ids))
    active_drop_ratio = round(active_drop_count / previous_active_docs, 4) if previous_active_docs > 0 else 0.0

    base_details = {
        "previous_active_docs": previous_active_docs,
        "incoming_total_docs": len(incoming_all_ids),
        "incoming_active_docs": len(incoming_active_ids),
        "active_drop_count": active_drop_count,
        "active_drop_ratio": active_drop_ratio,
        "max_drop_ratio": settings.sync_max_drop_ratio,
        "min_drop_count": settings.sync_min_drop_count,
        "physical_delete_count": len(physical_delete_ids),
        "physical_delete_ids_sample": physical_delete_ids[:20],
        "deactivated_count": len(deactivated_ids),
        "deactivated_ids_sample": deactivated_ids[:20],
    }

    # 1. Empty snapshot guard: never auto-wipe a populated index/mirror to 0 active docs.
    if previous_active_docs > 0 and len(incoming_active_ids) == 0 and not approve_mass_delete:
        flags = ["--approve-mass-delete"]
        if physical_delete_ids and not (approve_deletes or settings.sync_allow_physical_deletes):
            flags.append("--approve-deletes")
        hint = " ".join(flags)
        raise SyncSafetyBlockedError(
            f"Safety valve blocked empty snapshot (previous active={previous_active_docs}, incoming active=0). "
            f"Verify source database; if intentional, re-run with `{hint}`.",
            reason="empty_snapshot",
            details={**base_details, "approval_hint": hint},
        )

    # 2. Abnormal mass active-doc drop guard (e.g. >20% drop with >=3 docs deactivated/deleted).
    if (
        previous_active_docs > 0
        and active_drop_count >= settings.sync_min_drop_count
        and active_drop_ratio > settings.sync_max_drop_ratio
        and not approve_mass_delete
    ):
        flags = ["--approve-mass-delete"]
        if physical_delete_ids and not (approve_deletes or settings.sync_allow_physical_deletes):
            flags.append("--approve-deletes")
        hint = " ".join(flags)
        raise SyncSafetyBlockedError(
            f"Safety valve blocked abnormal active-doc drop: {previous_active_docs} -> {len(incoming_active_ids)} "
            f"(-{active_drop_count}, {active_drop_ratio * 100:.1f}% > {settings.sync_max_drop_ratio * 100:.1f}%). "
            f"Review source diff; if intentional, re-run with `{hint}`.",
            reason="mass_active_drop",
            details={**base_details, "approval_hint": hint},
        )

    # 3. Physical deletion approval guard (AGENTS.md: physical deletions require explicit approval).
    if physical_delete_ids and not (approve_deletes or settings.sync_allow_physical_deletes):
        hint = "--approve-deletes"
        raise SyncSafetyBlockedError(
            f"Safety valve blocked {len(physical_delete_ids)} unapproved physical deletion(s): "
            f"{physical_delete_ids[:10]}. Review diff; if intentional, re-run with `{hint}`.",
            reason="physical_delete_requires_approval",
            details={**base_details, "approval_hint": hint},
        )


def run_sync(
    settings: Settings,
    source: DocumentSource,
    os_client: OpenSearchClient,
    *,
    full_reconcile: bool = False,
    approve_deletes: bool = False,
    approve_mass_delete: bool = False,
) -> SyncReport:
    """Execute one full lock-protected sync cycle (§5.3–§5.6)."""
    with acquire_sync_lock(settings.sync_lock_path):
        raw_rows = source.fetch_documents()
        state = load_sync_state(settings.sync_state_path)
        prev_commit = state.get("last_synced_commit")

        # Inspect live read alias count (if already initialized) before any disk/index mutation.
        live_index_count = 0
        try:
            if os_client.get_alias_targets(settings.read_alias):
                live_index_count = os_client.count(settings.read_alias)
        except Exception:  # noqa: BLE001
            live_index_count = 0

        evaluate_sync_safety_valve(
            raw_rows,
            settings=settings,
            state=state,
            live_index_count=live_index_count,
            approve_deletes=approve_deletes,
            approve_mass_delete=approve_mass_delete,
        )

        head_commit, git_committed, total_docs, active_docs = write_snapshot_to_mirror(
            settings.doc_mirror_dir,
            raw_rows,
            tz_name=settings.sync_timezone,
        )

        now_str = _now_iso(settings.sync_timezone)

        if head_commit is None:
            # Source has 0 rows and Git repo has never had a commit.
            backing_index, _ = os_client.ensure_index_and_aliases(
                settings.index_prefix,
                synonyms_path=settings.synonyms_path,
                read_alias=settings.read_alias,
                write_alias=settings.write_alias,
            )
            indexed_count, count_match, purged = run_post_sync_reconciliation(
                os_client,
                read_alias=settings.read_alias,
                write_alias=settings.write_alias,
                expected_active_docs=0,
            )
            save_sync_state_atomic(
                settings.sync_state_path,
                {
                    "expected_doc_count": 0,
                    "last_sync_at": now_str,
                    "last_synced_commit": None,
                    "mode": "noop",
                    "target_index": backing_index,
                },
            )
            return SyncReport(
                status="ok",
                mode="noop",
                head_commit=None,
                previous_commit=prev_commit,
                target_index=backing_index,
                total_snapshot_docs=0,
                expected_active_docs=0,
                git_committed=False,
                indexed=0,
                deleted=0,
                not_found=0,
                batches=0,
                reconcile_indexed_count=indexed_count,
                reconcile_count_match=count_match,
                reconcile_purged_inactive=purged,
                synced_at=now_str,
            )

        if full_reconcile:
            # §5.6 Blue-green full rebuild from Git HEAD + atomic read/write alias swap.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            new_index = f"{settings.index_prefix}-{stamp}-{secrets.token_hex(2)}"
            os_client.create_index(
                new_index,
                synonyms_path=settings.synonyms_path,
                include_aliases=False,
            )
            actions = _collect_all_doc_actions(settings.doc_mirror_dir, synced_commit=head_commit, include_deletes=False)
            failures, totals = os_client.bulk_execute(new_index, actions, refresh=True)
            if failures:
                # Clean up broken staging index; live aliases and sync_state remain untouched!
                try:
                    os_client.delete_index(new_index)
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to clean up staging index %s after bulk error", new_index)
                raise SyncExecutionError(
                    f"Full-reconcile bulk write failed on {len(failures)} items; cursor preserved",
                    failures=failures,
                )

            old_indices = os_client.atomic_swap_aliases(
                new_index,
                read_alias=settings.read_alias,
                write_alias=settings.write_alias,
            )
            for old_idx in old_indices:
                try:
                    os_client.delete_index(old_idx)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to drop retired index %s after alias swap: %s", old_idx, exc)

            save_sync_state_atomic(
                settings.sync_state_path,
                {
                    "expected_doc_count": active_docs,
                    "last_sync_at": now_str,
                    "last_synced_commit": head_commit,
                    "mode": "full_reconcile",
                    "target_index": new_index,
                },
            )
            indexed_count, count_match, purged = run_post_sync_reconciliation(
                os_client,
                read_alias=settings.read_alias,
                write_alias=settings.write_alias,
                expected_active_docs=active_docs,
            )
            return SyncReport(
                status="ok",
                mode="full_reconcile",
                head_commit=head_commit,
                previous_commit=prev_commit,
                target_index=new_index,
                total_snapshot_docs=total_docs,
                expected_active_docs=active_docs,
                git_committed=git_committed,
                indexed=totals["indexed"],
                deleted=totals["deleted"],
                not_found=totals["not_found"],
                batches=totals["batches"],
                reconcile_indexed_count=indexed_count,
                reconcile_count_match=count_match,
                reconcile_purged_inactive=purged,
                synced_at=now_str,
            )

        # Standard path: ensure target backing index & aliases exist.
        backing_index, newly_created = os_client.ensure_index_and_aliases(
            settings.index_prefix,
            synonyms_path=settings.synonyms_path,
            read_alias=settings.read_alias,
            write_alias=settings.write_alias,
        )

        # Decide between bootstrap (empty index / missing cursor) vs incremental diff vs noop.
        current_index_count = os_client.count(settings.read_alias)
        need_bootstrap = (
            newly_created
            or not _commit_exists(settings.doc_mirror_dir, prev_commit)
            or (current_index_count == 0 and active_docs > 0)
        )

        bootstrap_orphans_cleaned = 0
        if need_bootstrap:
            mode = "bootstrap"
            actions = _collect_all_doc_actions(settings.doc_mirror_dir, synced_commit=head_commit, include_deletes=True)
            if current_index_count > 0:
                indexed_ids = os_client.list_all_doc_ids(settings.read_alias)
                expected_active_ids = {act.doc_id for act in actions if act.op == "index"}
                already_deleting_ids = {act.doc_id for act in actions if act.op == "delete"}
                orphan_ids = sorted(indexed_ids - expected_active_ids - already_deleting_ids)
                if orphan_ids:
                    logger.warning(
                        "Bootstrap found %d orphan document(s) in %s absent from mirror; scheduling delete: %s",
                        len(orphan_ids),
                        settings.read_alias,
                        orphan_ids[:20],
                    )
                    actions.extend(BulkAction("delete", doc_id) for doc_id in orphan_ids)
                    bootstrap_orphans_cleaned = len(orphan_ids)
        elif prev_commit != head_commit:
            mode = "incremental"
            actions = _collect_diff_actions(settings.doc_mirror_dir, prev_commit, head_commit)
        else:
            mode = "noop"
            actions = []

        failures, totals = os_client.bulk_execute(settings.write_alias, actions, refresh=True)
        if failures:
            raise SyncExecutionError(
                f"Sync ({mode}) bulk write failed on {len(failures)} items; cursor NOT advanced",
                failures=failures,
            )

        # Advance cursor atomically ONLY after all bulk item checks pass (§5.3 step 9).
        save_sync_state_atomic(
            settings.sync_state_path,
            {
                "expected_doc_count": active_docs,
                "last_sync_at": now_str,
                "last_synced_commit": head_commit,
                "mode": mode,
                "target_index": backing_index,
            },
        )

        indexed_count, count_match, purged = run_post_sync_reconciliation(
            os_client,
            read_alias=settings.read_alias,
            write_alias=settings.write_alias,
            expected_active_docs=active_docs,
        )

        return SyncReport(
            status="ok",
            mode=mode,
            head_commit=head_commit,
            previous_commit=prev_commit,
            target_index=backing_index,
            total_snapshot_docs=total_docs,
            expected_active_docs=active_docs,
            git_committed=git_committed,
            indexed=totals["indexed"],
            deleted=totals["deleted"],
            not_found=totals["not_found"],
            batches=totals["batches"],
            reconcile_indexed_count=indexed_count,
            reconcile_count_match=count_match,
            reconcile_purged_inactive=purged,
            bootstrap_orphans_cleaned=bootstrap_orphans_cleaned,
            synced_at=now_str,
        )
