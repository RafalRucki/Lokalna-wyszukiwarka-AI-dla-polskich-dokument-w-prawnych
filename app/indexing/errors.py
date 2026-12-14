"""Classification of job errors into transient (retried) and permanent (failed at once)."""

import sqlite3

from app.embeddings import EmbeddingInputTooLongError, EmbeddingModelNotFoundError
from app.storage.vector_index import IncompatibleIndexError, InvalidVectorError, VectorIndexMissingError


class PermanentJobError(Exception):
    """Retrying cannot help (bad input, missing model, incompatible index)."""


class TransientJobError(Exception):
    """May succeed on a later attempt (busy database, I/O, temporary model failure)."""


class JobInterrupted(Exception):
    """The worker is stopping; the job is handed back unfinished."""


_PERMANENT = (
    PermanentJobError,
    EmbeddingInputTooLongError,
    EmbeddingModelNotFoundError,
    IncompatibleIndexError,
    InvalidVectorError,
    VectorIndexMissingError,
)


def is_permanent(error: BaseException) -> bool:
    if isinstance(error, TransientJobError):
        return False
    if isinstance(error, _PERMANENT):
        return True
    if isinstance(error, sqlite3.IntegrityError):
        return True  # a constraint violation will not fix itself
    # Unknown errors (OSError, database busy, a crash inside the model runtime, ...)
    # are treated as transient: bounded by max_attempts, so never retried forever.
    return False


def describe(error: BaseException) -> str:
    """Error text for the job record: type and message, never document content."""
    message = str(error).strip().splitlines()[0][:300] if str(error).strip() else ""
    return f"{type(error).__name__}: {message}" if message else type(error).__name__
