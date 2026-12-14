"""Cleanup after document deletion: SQLite journal, job history, in-memory search data.

What it does (audit R1–R3, docs/AUDYT_USUWANIA.md):

1. redacts the file SHA-256 from finished jobs of contents that no longer exist (R2);
2. runs registered hooks, e.g. compaction of the search snapshot (R3);
3. ``PRAGMA wal_checkpoint(TRUNCATE)``: copies the latest page versions (with deleted
   content already overwritten by ``secure_delete``) into the database file and
   truncates the WAL, where old page images with the deleted text would otherwise
   remain until overwritten (R1).

Time limits. The checkpoint runs on its own short-lived connection, outside the
catalog lock, with ``busy_timeout`` = 200 ms: when another process holds a read
transaction, TRUNCATE waits for it only that long and reports "busy". Because the
busy handler bounds waiting but not the whole operation, a DELETE does not call it
directly: the attempt runs in a background thread and DELETE waits for it at most
``ATTEMPT_WAIT_SECONDS``. Whatever happens, the persistent ``purge`` job queued with
the deletion stays open until a cleanup succeeds; the worker retries it with a capped
backoff, also after a restart or a crash. Every step is idempotent.

Races. Each deletion writes a new request token into the open purge job. A pass
remembers the token it saw when it started and may close the job only if the token is
unchanged, so a pass whose checkpoint began before a later deletion committed never
closes the job on that deletion's behalf. Attempts for the same job that have not
started yet are merged into one.

A successful checkpoint removes the data from the SQLite files. It does not erase
it physically from the SSD, APFS snapshots or backups (docs/AUDYT_USUWANIA.md, 6).
"""

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path

from app.storage.catalog import Catalog

logger = logging.getLogger(__name__)

CHECKPOINT_BUSY_TIMEOUT_MS = 200
ATTEMPT_WAIT_SECONDS = 0.25
PURGE_MAX_ATTEMPTS = 100_000  # retried until it succeeds; the backoff is capped by the worker
DONE_NOTE = "dziennik SQLite oczyszczony (bez gwarancji fizycznego usunięcia z nośnika)"


@dataclass(frozen=True)
class CleanupResult:
    ok: bool
    busy: bool
    elapsed_ms: float
    wal_bytes_before: int
    redacted_jobs: int
    detail: str = ""


def checkpoint_truncate(db_path: Path, busy_timeout_ms: int = CHECKPOINT_BUSY_TIMEOUT_MS) -> tuple[bool, str]:
    """(done, detail). Uses its own connection, so the catalog lock is never held while waiting."""
    connection = sqlite3.connect(db_path, timeout=busy_timeout_ms / 1000, isolation_level=None,
                                 check_same_thread=False)
    try:
        connection.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
        busy, log_frames, checkpointed = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    except sqlite3.OperationalError as error:  # e.g. "database is locked" by another writer
        return False, f"{type(error).__name__}: {error}"
    finally:
        connection.close()
    if busy:
        return False, f"SQLite: punkt kontrolny zajęty przez inne połączenie (ramki {checkpointed}/{log_frames})"
    return True, ""


class CleanupService:
    def __init__(self, catalog: Catalog, hooks: list[Callable[[], None]] | None = None) -> None:
        self.catalog = catalog
        self.hooks = hooks if hooks is not None else []
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cleanup")
        self._run_lock = threading.Lock()  # one cleanup at a time in this process (thread or worker)
        self._waiting: dict[str | None, object] = {}  # job id -> attempt queued but not started yet
        self._waiting_lock = threading.Lock()

    @property
    def wal_path(self) -> Path:
        return Path(f"{self.catalog.path}-wal")

    def run(self, *, sweep: bool = True) -> CleanupResult:
        """One idempotent cleanup pass. ``sweep=False`` (after a DELETE, whose transaction
        already redacted its own jobs) skips the full scan of the job history."""
        with self._run_lock:
            started = time.perf_counter()
            wal_before = self.wal_path.stat().st_size if self.wal_path.exists() else 0
            redacted = self.catalog.redact_finished_jobs() if sweep else 0
            for hook in self.hooks:
                try:
                    hook()
                except Exception:  # noqa: BLE001 - memory cleanup must not block the journal cleanup
                    logger.exception("Cleanup hook failed")
            done, detail = checkpoint_truncate(self.catalog.path)
            return CleanupResult(done, not done, round((time.perf_counter() - started) * 1000, 2), wal_before,
                                 redacted, detail)

    def finish(self, job_id: str, result: CleanupResult, token: str | None) -> None:
        """After a successful pass done outside the worker: close the job unless a newer
        deletion asked for another pass; keep a bounded history."""
        if result.ok and self.catalog.complete_unclaimed_job(job_id, DONE_NOTE, expected_note=token):
            self.catalog.prune_finished_jobs("purge", keep_latest=1)

    def attempt_now(self, job_id: str | None) -> CleanupResult | None:
        """Try a cleanup right away; wait at most ATTEMPT_WAIT_SECONDS. None: still running or failed to start."""
        def attempt() -> CleanupResult:
            with self._waiting_lock:  # from now on, new requests need a new attempt
                self._waiting.pop(job_id, None)
            token = self.catalog.job_note(job_id) if job_id is not None else None
            result = self.run(sweep=job_id is None)
            if job_id is not None:
                self.finish(job_id, result, token)
            return result

        with self._waiting_lock:
            future = self._waiting.get(job_id)  # an attempt that has not started covers this request too
            if future is None:
                try:
                    future = self._executor.submit(attempt)
                except RuntimeError:  # executor already shut down (service stopping)
                    return None
                self._waiting[job_id] = future
        try:
            return future.result(timeout=ATTEMPT_WAIT_SECONDS)
        except FutureTimeout:
            return None  # the job stays open; the thread or the worker finishes it later
        except Exception:  # noqa: BLE001 - the deletion is already committed; the job retries the cleanup
            logger.exception("Cleanup attempt failed; the purge job stays open")
            return None

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def status(self, index_id: str) -> dict:
        job = self.catalog.latest_job("purge", index_id)
        open_job = job if job is not None and job.state in ("queued", "processing") else None
        last_success = self.catalog.latest_finished_at("purge")
        return {
            "cleanup_pending": open_job is not None,
            "cleanup_attempts": open_job.attempts if open_job else 0,
            "cleanup_last_error": open_job.last_error if open_job else None,
            "cleanup_last_success": last_success,
        }
