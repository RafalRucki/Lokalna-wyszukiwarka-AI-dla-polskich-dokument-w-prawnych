"""Non-blocking limit on concurrently running work.

Requests over the limit are rejected immediately instead of waiting in an
unbounded queue. Thread-safe and independent of any particular event loop.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class ConcurrencyLimitReached(Exception):
    """All slots are taken."""


class ConcurrencyLimit:
    def __init__(self, max_concurrent: int) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        self.max_concurrent = max_concurrent
        self._in_use = 0
        self._lock = threading.Lock()

    @property
    def in_use(self) -> int:
        with self._lock:
            return self._in_use

    @contextmanager
    def slot(self) -> Iterator[None]:
        """Hold one slot for the duration of the block, or raise if none is free.

        The slot is released however the block exits: normally, with an error,
        or through cancellation.
        """
        with self._lock:
            if self._in_use >= self.max_concurrent:
                raise ConcurrencyLimitReached
            self._in_use += 1
        try:
            yield
        finally:
            with self._lock:
                self._in_use -= 1
