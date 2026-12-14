"""Exclusive lock on the data directory: one application process at a time.

Local ChromaDB is not safe for concurrent writers in several processes, and the
concurrency limits are per process; running e.g. ``uvicorn --workers 2`` must fail
loudly instead of corrupting the index. The lock is released by the OS if the
process dies, so a crash never leaves a stale lock behind.
"""

import fcntl
import os
from pathlib import Path


class DataDirLockedError(RuntimeError):
    """Another process already uses this data directory."""


class DataDirLock:
    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / ".lock"
        self._handle = None

    def acquire(self) -> "DataDirLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise DataDirLockedError(
                f"Data directory {self.path.parent} is used by another process; "
                "run a single application process (no --workers > 1)."
            ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        self._handle = handle
        return self

    def release(self) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "DataDirLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
