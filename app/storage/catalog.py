"""SQLite catalog: the source of truth for documents, text, chunks and index state.

The vector index (ChromaDB) is derived data and can always be rebuilt from here.

Data model (content-addressed, deduplicated):

* ``contents``        one row per distinct file (key: SHA-256 of the file bytes);
* ``content_pages``   extracted text of each page (the original file is NOT stored);
* ``documents``       one row per upload (API UUID) pointing at a content;
* ``chunks``          one row per distinct chunk text (key: SHA-256 of the text),
                      so identical chunks share one embedding;
* ``chunk_locations`` every place a chunk occurs: (content, chunk_index) -> chunk,
                      with page and character offsets;
* ``index_registry`` / ``index_entries``  which chunks have vectors in which index;
* ``jobs``            background work (used from step C3.3).

Every write is a single ``BEGIN IMMEDIATE`` transaction, so a crash leaves either
the old or the new state. Content and chunks are removed only when nothing refers
to them any more.
"""

import sqlite3
import threading
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.chunking import Chunk, sha256_hex
from app.index_spec import IndexSpec

SCHEMA_VERSION = 2

_MIGRATIONS: dict[int, str] = {
    1: """
    CREATE TABLE contents (
        file_sha256   TEXT PRIMARY KEY CHECK (length(file_sha256) = 64),
        document_type TEXT NOT NULL CHECK (document_type IN ('pdf', 'txt')),
        size_bytes    INTEGER NOT NULL CHECK (size_bytes > 0),
        page_count    INTEGER,
        created_at    TEXT NOT NULL
    );
    CREATE TABLE content_pages (
        file_sha256 TEXT NOT NULL REFERENCES contents(file_sha256) ON DELETE CASCADE,
        page_index  INTEGER NOT NULL CHECK (page_index >= 0),
        page_number INTEGER,
        text        TEXT NOT NULL,
        PRIMARY KEY (file_sha256, page_index)
    );
    CREATE TABLE documents (
        document_id TEXT PRIMARY KEY,
        file_sha256 TEXT NOT NULL REFERENCES contents(file_sha256),
        filename    TEXT NOT NULL,
        uploaded_at TEXT NOT NULL
    );
    CREATE INDEX documents_by_content ON documents(file_sha256);
    CREATE TABLE chunks (
        chunk_sha256 TEXT PRIMARY KEY CHECK (length(chunk_sha256) = 64),
        text         TEXT NOT NULL,
        created_at   TEXT NOT NULL
    );
    CREATE TABLE chunk_locations (
        file_sha256  TEXT NOT NULL REFERENCES contents(file_sha256) ON DELETE CASCADE,
        chunk_index  INTEGER NOT NULL CHECK (chunk_index >= 0),
        chunk_sha256 TEXT NOT NULL REFERENCES chunks(chunk_sha256),
        page_number  INTEGER,
        start_char   INTEGER NOT NULL,
        end_char     INTEGER NOT NULL CHECK (end_char > start_char),
        PRIMARY KEY (file_sha256, chunk_index)
    );
    CREATE INDEX chunk_locations_by_chunk ON chunk_locations(chunk_sha256);
    CREATE TABLE index_registry (
        index_id        TEXT PRIMARY KEY,
        spec_json       TEXT NOT NULL,
        collection_name TEXT NOT NULL UNIQUE,
        state           TEXT NOT NULL CHECK (state IN ('building', 'active', 'retired')),
        created_at      TEXT NOT NULL,
        activated_at    TEXT
    );
    CREATE UNIQUE INDEX one_active_index ON index_registry(state) WHERE state = 'active';
    CREATE TABLE index_entries (
        index_id     TEXT NOT NULL REFERENCES index_registry(index_id) ON DELETE CASCADE,
        chunk_sha256 TEXT NOT NULL REFERENCES chunks(chunk_sha256),
        PRIMARY KEY (index_id, chunk_sha256)
    );
    CREATE TABLE jobs (
        job_id       TEXT PRIMARY KEY,
        kind         TEXT NOT NULL,
        file_sha256  TEXT,
        index_id     TEXT,
        state        TEXT NOT NULL CHECK (state IN ('queued', 'processing', 'completed', 'failed')),
        attempts     INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        last_error   TEXT,
        lease_until  TEXT,
        created_at   TEXT NOT NULL,
        updated_at   TEXT NOT NULL
    );
    CREATE UNIQUE INDEX one_open_job_per_target ON jobs(kind, file_sha256, index_id)
        WHERE state IN ('queued', 'processing');
    """,
    2: """
    ALTER TABLE jobs ADD COLUMN started_at TEXT;
    ALTER TABLE jobs ADD COLUMN finished_at TEXT;
    ALTER TABLE jobs ADD COLUMN next_attempt_at TEXT;
    ALTER TABLE jobs ADD COLUMN lease_owner TEXT;
    ALTER TABLE jobs ADD COLUMN error_kind TEXT CHECK (error_kind IS NULL OR error_kind IN ('transient', 'permanent'));
    ALTER TABLE jobs ADD COLUMN note TEXT;
    CREATE INDEX jobs_ready ON jobs(state, next_attempt_at, created_at);
    CREATE INDEX jobs_by_content ON jobs(file_sha256, created_at)
    """,
}

JOB_KINDS = ("index_content", "reconcile", "rebuild", "purge")
PURGE_REQUEST = "żądanie oczyszczania "  # prefix of the per-deletion token kept in a purge job's note
REDACTED = "[usunięto]"  # replaces a removed file's SHA-256 in kept, non-identifying job history
GLOBAL_TARGET = ""  # file_sha256 of jobs that concern the whole index (NULLs would defeat the unique index)


class CatalogError(Exception):
    """Base class for catalog errors."""


class SchemaVersionError(CatalogError):
    """The database was created by a newer version of the application."""


class JobNotOwnedError(CatalogError):
    """The job is no longer leased by this worker (recovered or finished elsewhere)."""


class DocumentNotFoundError(CatalogError):
    pass


class ContentMismatchError(CatalogError):
    """An existing content with the same SHA-256 has different metadata (should never happen)."""


@dataclass(frozen=True)
class PageText:
    page_number: int | None  # 1-based PDF page; None for TXT
    text: str


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    file_sha256: str
    filename: str
    uploaded_at: str


@dataclass(frozen=True)
class DocumentDetails:
    document_id: str
    file_sha256: str
    filename: str
    uploaded_at: str
    document_type: str
    size_bytes: int
    page_count: int | None
    chunk_count: int  # chunk locations of the content (0 until it has been chunked)


@dataclass(frozen=True)
class AddDocumentResult:
    document: DocumentRecord
    content_created: bool  # False when the same file was already stored (deduplicated)


@dataclass(frozen=True)
class DeleteDocumentResult:
    document: DocumentRecord
    content_removed: bool  # True when this was the last document using the content
    orphaned_chunks: tuple[str, ...]  # chunk SHA-256s no longer used anywhere: remove their vectors
    purge_job_id: str | None = None  # cleanup job queued in the same transaction (see app/indexing/cleanup.py)


@dataclass(frozen=True)
class ChunkSource:
    chunk_sha256: str
    document_id: str
    filename: str
    file_sha256: str
    chunk_index: int
    page_number: int | None
    start_char: int
    end_char: int


@dataclass(frozen=True)
class ConsistencyReport:
    documents: int
    contents: int
    contents_without_documents: int
    chunks: int
    chunks_without_locations: int
    locations: int
    required_unique_chunks: int  # vectors the active index must contain
    active_index_entries: int
    active_index_missing: int  # required chunks without a vector entry
    active_index_extra: int  # entries for chunks that are no longer required

    @property
    def is_consistent(self) -> bool:
        return (
            self.contents_without_documents == 0
            and self.chunks_without_locations == 0
            and self.active_index_missing == 0
            and self.active_index_extra == 0
        )


@dataclass(frozen=True)
class Job:
    job_id: str
    kind: str
    file_sha256: str
    index_id: str
    state: str
    attempts: int
    max_attempts: int
    last_error: str | None
    error_kind: str | None
    note: str | None
    lease_owner: str | None
    lease_until: str | None
    next_attempt_at: str | None
    created_at: str
    started_at: str | None
    finished_at: str | None
    updated_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class Catalog:
    """Thread-safe access to the catalog database (one connection, one lock)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False, timeout=30)
        self._connection.row_factory = sqlite3.Row
        # journal_size_limit = 0: the WAL file is truncated whenever SQLite resets it after a
        # checkpoint, so old page images (e.g. of deleted documents) do not linger in it.
        for pragma in ("journal_mode = WAL", "synchronous = FULL", "foreign_keys = ON",
                       "secure_delete = ON", "busy_timeout = 30000", "journal_size_limit = 0"):
            self._connection.execute(f"PRAGMA {pragma}")
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    # --- Infrastructure ----------------------------------------------------------

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
            self._connection.execute("COMMIT")

    def _query(self, sql: str, params: Sequence = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(sql, params).fetchall()

    def _migrate(self) -> None:
        with self._transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
            row = db.execute("SELECT version FROM schema_version").fetchone()
            current = row["version"] if row else 0
            if current > SCHEMA_VERSION:
                raise SchemaVersionError(
                    f"Catalog schema {current} is newer than supported {SCHEMA_VERSION}; upgrade the application."
                )
            for version in range(current + 1, SCHEMA_VERSION + 1):
                for statement in _MIGRATIONS[version].split(";"):
                    if statement.strip():
                        db.execute(statement)
            if row is None:
                db.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
            else:
                db.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))

    @property
    def schema_version(self) -> int:
        return self._query("SELECT version FROM schema_version")[0]["version"]

    def pragma(self, name: str):
        return self._query(f"PRAGMA {name}")[0][0]

    # --- Documents and contents --------------------------------------------------

    def add_document(
        self,
        *,
        document_id: str,
        filename: str,
        file_sha256: str,
        document_type: str,
        size_bytes: int,
        pages: Sequence[PageText],
    ) -> AddDocumentResult:
        """Record an upload; the content (text) is stored once per distinct file."""
        if not pages:
            raise ValueError("A document needs at least one page of text.")
        page_count = None if document_type == "txt" else len(pages)
        uploaded_at = _now()
        with self._transaction() as db:
            existing = db.execute(
                "SELECT document_type, size_bytes FROM contents WHERE file_sha256 = ?", (file_sha256,)
            ).fetchone()
            if existing is None:
                db.execute(
                    "INSERT INTO contents (file_sha256, document_type, size_bytes, page_count, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (file_sha256, document_type, size_bytes, page_count, uploaded_at),
                )
                db.executemany(
                    "INSERT INTO content_pages (file_sha256, page_index, page_number, text) VALUES (?, ?, ?, ?)",
                    [(file_sha256, i, p.page_number, p.text) for i, p in enumerate(pages)],
                )
            elif (existing["document_type"], existing["size_bytes"]) != (document_type, size_bytes):
                raise ContentMismatchError(f"Content {file_sha256} already stored with different metadata.")
            db.execute(
                "INSERT INTO documents (document_id, file_sha256, filename, uploaded_at) VALUES (?, ?, ?, ?)",
                (document_id, file_sha256, filename, uploaded_at),
            )
        record = DocumentRecord(document_id, file_sha256, filename, uploaded_at)
        return AddDocumentResult(document=record, content_created=existing is None)

    def get_document(self, document_id: str) -> DocumentRecord:
        rows = self._query("SELECT * FROM documents WHERE document_id = ?", (document_id,))
        if not rows:
            raise DocumentNotFoundError(document_id)
        return _document(rows[0])

    def list_documents(self) -> list[DocumentRecord]:
        return [_document(r) for r in self._query("SELECT * FROM documents ORDER BY uploaded_at, document_id")]

    def document_details(self, document_id: str | None = None) -> list[DocumentDetails]:
        """Documents with their content metadata; one document, or all in upload order."""
        rows = self._query(
            "SELECT d.document_id, d.file_sha256, d.filename, d.uploaded_at, c.document_type, c.size_bytes, "
            "c.page_count, (SELECT COUNT(*) FROM chunk_locations l WHERE l.file_sha256 = d.file_sha256) AS chunk_count "
            "FROM documents d JOIN contents c ON c.file_sha256 = d.file_sha256 "
            + ("WHERE d.document_id = ? " if document_id is not None else "")
            + "ORDER BY d.uploaded_at, d.document_id",
            (document_id,) if document_id is not None else (),
        )
        if document_id is not None and not rows:
            raise DocumentNotFoundError(document_id)
        return [DocumentDetails(**dict(r)) for r in rows]

    def job_counts(self) -> dict[str, dict[str, int]]:
        """{kind: {state: count}} over the whole queue."""
        out: dict[str, dict[str, int]] = {}
        for kind, state, count in self._query("SELECT kind, state, COUNT(*) FROM jobs GROUP BY kind, state"):
            out.setdefault(kind, {})[state] = count
        return out

    def documents_for_content(self, file_sha256: str) -> list[DocumentRecord]:
        rows = self._query("SELECT * FROM documents WHERE file_sha256 = ? ORDER BY uploaded_at", (file_sha256,))
        return [_document(r) for r in rows]

    def get_pages(self, file_sha256: str) -> list[PageText]:
        rows = self._query(
            "SELECT page_number, text FROM content_pages WHERE file_sha256 = ? ORDER BY page_index", (file_sha256,)
        )
        return [PageText(r["page_number"], r["text"]) for r in rows]

    def delete_document(self, document_id: str, *, purge_index_id: str | None = None,
                        purge_max_attempts: int = 3) -> DeleteDocumentResult:
        """Remove an upload. Shared content and chunks stay while anything still uses them.

        When the content goes, finished jobs keep only non-identifying diagnostics (R2):
        their file SHA-256 is cleared. With ``purge_index_id`` a ``purge`` job (clearing
        the SQLite journal) is queued in the same transaction, so it survives a crash.
        """
        with self._transaction() as db:
            row = db.execute("SELECT * FROM documents WHERE document_id = ?", (document_id,)).fetchone()
            if row is None:
                raise DocumentNotFoundError(document_id)
            record = _document(row)
            db.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            still_used = db.execute(
                "SELECT 1 FROM documents WHERE file_sha256 = ? LIMIT 1", (record.file_sha256,)
            ).fetchone()
            orphaned: list[str] = []
            if still_used is None:
                candidates = [r[0] for r in db.execute(
                    "SELECT DISTINCT chunk_sha256 FROM chunk_locations WHERE file_sha256 = ?", (record.file_sha256,)
                )]
                db.execute("DELETE FROM contents WHERE file_sha256 = ?", (record.file_sha256,))  # cascades
                orphaned = self._remove_unreferenced_chunks(db, candidates)
                self._redact_finished_jobs(db, record.file_sha256)
            purge_job_id = None
            if purge_index_id is not None:
                purge_job_id = self._enqueue(db, "purge", GLOBAL_TARGET, purge_index_id, purge_max_attempts)
                # A fresh request token: a cleanup pass that started before this commit
                # must not close the job (see complete_unclaimed_job / complete_job_if_note).
                db.execute("UPDATE jobs SET note = ? WHERE job_id = ?", (f"{PURGE_REQUEST}{uuid.uuid4()}", purge_job_id))
        return DeleteDocumentResult(record, content_removed=still_used is None, orphaned_chunks=tuple(orphaned),
                                    purge_job_id=purge_job_id)

    @staticmethod
    def _redact_finished_jobs(db: sqlite3.Connection, file_sha256: str | None = None) -> int:
        """Clear the file SHA-256 of finished jobs whose content no longer exists.

        Open jobs keep it: the worker needs it to notice the content is gone and skip.
        Kind, state, attempts, timestamps, error kind and texts stay (no document data
        in them; the SHA-256 is also removed from their texts, just in case).
        """
        where = "state IN ('completed', 'failed') AND file_sha256 IS NOT NULL AND file_sha256 != ''"
        params: tuple = ()
        if file_sha256 is not None:
            where += " AND file_sha256 = ?"
            params = (file_sha256,)
        cursor = db.execute(
            "UPDATE jobs SET last_error = REPLACE(last_error, file_sha256, ?), note = REPLACE(note, file_sha256, ?), "
            f"file_sha256 = NULL WHERE {where} AND NOT EXISTS "
            "(SELECT 1 FROM contents c WHERE c.file_sha256 = jobs.file_sha256)",
            (REDACTED, REDACTED, *params),
        )
        return cursor.rowcount

    def redact_finished_jobs(self) -> int:
        """Sweep (idempotent): redact every finished job of a content that no longer exists."""
        with self._transaction() as db:
            return self._redact_finished_jobs(db)

    # --- Chunks ------------------------------------------------------------------

    def store_chunks(self, file_sha256: str, chunks: Sequence[Chunk]) -> tuple[str, ...]:
        """Set the chunks of a content (idempotent). Returns chunk hashes no longer used anywhere.

        Identical chunk texts are stored once; each occurrence gets its own location.
        """
        for chunk in chunks:
            if sha256_hex(chunk.text) != chunk.metadata.content_sha256:
                raise ValueError(f"Chunk {chunk.metadata.chunk_index}: text does not match its SHA-256.")
        created_at = _now()
        with self._transaction() as db:
            if db.execute("SELECT 1 FROM contents WHERE file_sha256 = ?", (file_sha256,)).fetchone() is None:
                raise CatalogError(f"Unknown content {file_sha256}.")
            previous = [r[0] for r in db.execute(
                "SELECT DISTINCT chunk_sha256 FROM chunk_locations WHERE file_sha256 = ?", (file_sha256,)
            )]
            db.execute("DELETE FROM chunk_locations WHERE file_sha256 = ?", (file_sha256,))
            db.executemany(
                "INSERT OR IGNORE INTO chunks (chunk_sha256, text, created_at) VALUES (?, ?, ?)",
                [(c.metadata.content_sha256, c.text, created_at) for c in chunks],
            )
            db.executemany(
                "INSERT INTO chunk_locations (file_sha256, chunk_index, chunk_sha256, page_number, start_char, end_char) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(file_sha256, c.metadata.chunk_index, c.metadata.content_sha256, c.metadata.page_number,
                  c.metadata.start_char, c.metadata.end_char) for c in chunks],
            )
            return tuple(self._remove_unreferenced_chunks(db, previous))

    def get_chunk_texts(self, chunk_shas: Iterable[str]) -> dict[str, str]:
        shas = list(dict.fromkeys(chunk_shas))
        out: dict[str, str] = {}
        for batch in _batches(shas):
            marks = ",".join("?" * len(batch))
            for r in self._query(f"SELECT chunk_sha256, text FROM chunks WHERE chunk_sha256 IN ({marks})", batch):
                out[r["chunk_sha256"]] = r["text"]
        return out

    def chunk_sources(self, chunk_shas: Iterable[str]) -> dict[str, list[ChunkSource]]:
        """Every document and place in which each chunk occurs."""
        shas = list(dict.fromkeys(chunk_shas))
        out: dict[str, list[ChunkSource]] = {sha: [] for sha in shas}
        for batch in _batches(shas):
            marks = ",".join("?" * len(batch))
            rows = self._query(
                "SELECT l.chunk_sha256, d.document_id, d.filename, l.file_sha256, l.chunk_index, l.page_number, "
                "l.start_char, l.end_char FROM chunk_locations l JOIN documents d ON d.file_sha256 = l.file_sha256 "
                f"WHERE l.chunk_sha256 IN ({marks}) ORDER BY d.uploaded_at, l.chunk_index",
                batch,
            )
            for r in rows:
                out[r["chunk_sha256"]].append(ChunkSource(**dict(r)))
        return out

    def required_chunk_shas(self) -> set[str]:
        """Unique chunks that must have a vector: those used by at least one stored content."""
        return {r[0] for r in self._query("SELECT DISTINCT chunk_sha256 FROM chunk_locations")}

    def all_chunk_texts(self) -> list[tuple[str, str]]:
        """(chunk SHA-256, text) of every required chunk, e.g. to rebuild BM25 or vectors."""
        rows = self._query(
            "SELECT c.chunk_sha256, c.text FROM chunks c "
            "WHERE EXISTS (SELECT 1 FROM chunk_locations l WHERE l.chunk_sha256 = c.chunk_sha256) "
            "ORDER BY c.chunk_sha256"
        )
        return [(r[0], r[1]) for r in rows]

    @staticmethod
    def _remove_unreferenced_chunks(db: sqlite3.Connection, candidates: Iterable[str]) -> list[str]:
        removed = []
        for sha in candidates:
            if db.execute("SELECT 1 FROM chunk_locations WHERE chunk_sha256 = ? LIMIT 1", (sha,)).fetchone() is None:
                db.execute("DELETE FROM index_entries WHERE chunk_sha256 = ?", (sha,))
                db.execute("DELETE FROM chunks WHERE chunk_sha256 = ?", (sha,))
                removed.append(sha)
        return removed

    # --- Index registry ----------------------------------------------------------

    def register_index(self, spec: IndexSpec) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO index_registry (index_id, spec_json, collection_name, state, created_at) "
                "VALUES (?, ?, ?, 'building', ?)",
                (spec.index_id, spec.to_json(), spec.collection_name, _now()),
            )

    def activate_index(self, index_id: str) -> None:
        """Make an index the active one; the previous active index is retired in the same transaction."""
        with self._transaction() as db:
            if db.execute("SELECT 1 FROM index_registry WHERE index_id = ?", (index_id,)).fetchone() is None:
                raise CatalogError(f"Unknown index {index_id}.")
            db.execute("UPDATE index_registry SET state = 'retired' WHERE state = 'active' AND index_id != ?", (index_id,))
            db.execute(
                "UPDATE index_registry SET state = 'active', activated_at = COALESCE(activated_at, ?) WHERE index_id = ?",
                (_now(), index_id),
            )

    def active_index(self) -> IndexSpec | None:
        rows = self._query("SELECT spec_json FROM index_registry WHERE state = 'active'")
        return IndexSpec.from_json(rows[0]["spec_json"]) if rows else None

    def index_state(self, index_id: str) -> str | None:
        rows = self._query("SELECT state FROM index_registry WHERE index_id = ?", (index_id,))
        return rows[0]["state"] if rows else None

    def mark_indexed(self, index_id: str, chunk_shas: Iterable[str]) -> int:
        """Record that vectors exist; ignores chunks that are no longer required."""
        shas = list(dict.fromkeys(chunk_shas))
        with self._transaction() as db:
            before = db.total_changes
            db.executemany(
                "INSERT OR IGNORE INTO index_entries (index_id, chunk_sha256) "
                "SELECT ?, chunk_sha256 FROM chunks WHERE chunk_sha256 = ? "
                "AND EXISTS (SELECT 1 FROM chunk_locations l WHERE l.chunk_sha256 = chunks.chunk_sha256)",
                [(index_id, sha) for sha in shas],
            )
            return db.total_changes - before

    def unmark_indexed(self, index_id: str, chunk_shas: Iterable[str]) -> int:
        """Forget vector entries (e.g. when reconciliation finds the vector is absent)."""
        shas = list(dict.fromkeys(chunk_shas))
        with self._transaction() as db:
            before = db.total_changes
            db.executemany("DELETE FROM index_entries WHERE index_id = ? AND chunk_sha256 = ?",
                           [(index_id, sha) for sha in shas])
            return db.total_changes - before

    def list_indexes(self) -> list[tuple[str, str, str]]:
        """(index_id, collection_name, state) of every registered index."""
        rows = self._query("SELECT index_id, collection_name, state FROM index_registry ORDER BY created_at")
        return [(r[0], r[1], r[2]) for r in rows]

    def forget_index(self, index_id: str) -> None:
        """Remove a non-active index from the registry together with its entries."""
        with self._transaction() as db:
            state = db.execute("SELECT state FROM index_registry WHERE index_id = ?", (index_id,)).fetchone()
            if state is not None and state[0] == "active":
                raise CatalogError("The active index cannot be forgotten.")
            db.execute("DELETE FROM index_registry WHERE index_id = ?", (index_id,))  # cascades to entries

    def get_index(self, index_id: str) -> IndexSpec | None:
        rows = self._query("SELECT spec_json FROM index_registry WHERE index_id = ?", (index_id,))
        return IndexSpec.from_json(rows[0]["spec_json"]) if rows else None

    def chunks_missing_from_index(self, index_id: str) -> list[str]:
        rows = self._query(
            "SELECT DISTINCT l.chunk_sha256 FROM chunk_locations l "
            "WHERE NOT EXISTS (SELECT 1 FROM index_entries e WHERE e.index_id = ? AND e.chunk_sha256 = l.chunk_sha256) "
            "ORDER BY l.chunk_sha256",
            (index_id,),
        )
        return [r[0] for r in rows]

    def indexed_chunk_shas(self, index_id: str) -> set[str]:
        return {r[0] for r in self._query("SELECT chunk_sha256 FROM index_entries WHERE index_id = ?", (index_id,))}

    def searchable_chunk_shas(self, index_id: str) -> set[str]:
        """Chunks with a recorded vector that some stored content still uses (one consistent read)."""
        return {r[0] for r in self._query(
            "SELECT e.chunk_sha256 FROM index_entries e WHERE e.index_id = ? AND EXISTS "
            "(SELECT 1 FROM chunk_locations l WHERE l.chunk_sha256 = e.chunk_sha256)",
            (index_id,),
        )}

    def documents_not_searchable(self, index_id: str) -> int:
        """Documents whose text is not fully indexed yet (not chunked, or chunks without a vector)."""
        return self._query(
            "SELECT COUNT(*) FROM documents d WHERE NOT EXISTS "
            "(SELECT 1 FROM chunk_locations l WHERE l.file_sha256 = d.file_sha256) OR EXISTS "
            "(SELECT 1 FROM chunk_locations l WHERE l.file_sha256 = d.file_sha256 AND NOT EXISTS "
            "(SELECT 1 FROM index_entries e WHERE e.index_id = ? AND e.chunk_sha256 = l.chunk_sha256))",
            (index_id,),
        )[0][0]

    def chunk_shas_of_contents(self, file_shas: Iterable[str]) -> set[str]:
        """Unique chunks used by the given contents (a document scope of a search)."""
        out: set[str] = set()
        for batch in _batches(list(dict.fromkeys(file_shas))):
            marks = ",".join("?" * len(batch))
            out |= {r[0] for r in self._query(
                f"SELECT DISTINCT chunk_sha256 FROM chunk_locations WHERE file_sha256 IN ({marks})", batch)}
        return out

    def documents_not_searchable_among(self, index_id: str, document_ids: Iterable[str]) -> int:
        """Like ``documents_not_searchable``, restricted to the given documents."""
        count = 0
        for batch in _batches(list(dict.fromkeys(document_ids))):
            marks = ",".join("?" * len(batch))
            count += self._query(
                f"SELECT COUNT(*) FROM documents d WHERE d.document_id IN ({marks}) AND (NOT EXISTS "
                "(SELECT 1 FROM chunk_locations l WHERE l.file_sha256 = d.file_sha256) OR EXISTS "
                "(SELECT 1 FROM chunk_locations l WHERE l.file_sha256 = d.file_sha256 AND NOT EXISTS "
                "(SELECT 1 FROM index_entries e WHERE e.index_id = ? AND e.chunk_sha256 = l.chunk_sha256)))",
                (*batch, index_id),
            )[0][0]
        return count

    def content_exists(self, file_sha256: str) -> bool:
        return bool(self._query("SELECT 1 FROM contents WHERE file_sha256 = ?", (file_sha256,)))

    def chunks_missing_for_content(self, index_id: str, file_sha256: str) -> list[str]:
        rows = self._query(
            "SELECT DISTINCT l.chunk_sha256 FROM chunk_locations l WHERE l.file_sha256 = ? AND NOT EXISTS "
            "(SELECT 1 FROM index_entries e WHERE e.index_id = ? AND e.chunk_sha256 = l.chunk_sha256) "
            "ORDER BY l.chunk_sha256",
            (file_sha256, index_id),
        )
        return [r[0] for r in rows]

    def content_has_chunks(self, file_sha256: str) -> bool:
        return bool(self._query("SELECT 1 FROM chunk_locations WHERE file_sha256 = ? LIMIT 1", (file_sha256,)))

    def still_required(self, chunk_shas: Iterable[str]) -> set[str]:
        """Subset of the given chunks that is still used by at least one stored content."""
        shas = list(dict.fromkeys(chunk_shas))
        found: set[str] = set()
        for batch in _batches(shas):
            marks = ",".join("?" * len(batch))
            found |= {r[0] for r in self._query(
                f"SELECT DISTINCT chunk_sha256 FROM chunk_locations WHERE chunk_sha256 IN ({marks})", batch)}
        return found

    # --- Jobs (persistent queue) -------------------------------------------------

    def enqueue_job(self, kind: str, *, index_id: str, file_sha256: str = GLOBAL_TARGET,
                    max_attempts: int = 3) -> tuple[Job, bool]:
        """Queue a job unless an open (queued/processing) one exists for the same target.

        Returns (job, created). Deduplicated through the unique partial index, so two
        concurrent uploads of the same file produce one job.
        """
        if kind not in JOB_KINDS:
            raise ValueError(f"Unknown job kind {kind!r}.")
        with self._transaction() as db:
            before = db.total_changes
            job_id = self._enqueue(db, kind, file_sha256, index_id, max_attempts)
            created = db.total_changes > before
            row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _job(row), created

    @staticmethod
    def _enqueue(db: sqlite3.Connection, kind: str, file_sha256: str, index_id: str, max_attempts: int) -> str:
        """Insert a queued job unless an open one exists for the target; returns the open job's id."""
        now = _now()
        db.execute(
            "INSERT INTO jobs (job_id, kind, file_sha256, index_id, state, attempts, max_attempts, "
            "created_at, updated_at) VALUES (?, ?, ?, ?, 'queued', 0, ?, ?, ?) "
            "ON CONFLICT DO NOTHING",
            (str(uuid.uuid4()), kind, file_sha256, index_id, max_attempts, now, now),
        )
        return db.execute(
            "SELECT job_id FROM jobs WHERE kind = ? AND file_sha256 = ? AND index_id = ? "
            "AND state IN ('queued', 'processing') ORDER BY created_at DESC LIMIT 1",
            (kind, file_sha256, index_id),
        ).fetchone()[0]

    def job_note(self, job_id: str) -> str | None:
        rows = self._query("SELECT note FROM jobs WHERE job_id = ?", (job_id,))
        return rows[0][0] if rows else None

    def complete_unclaimed_job(self, job_id: str, note: str, *, expected_note: str | None) -> bool:
        """Finish a queued job whose work was done elsewhere, if no new request came meanwhile.

        False when a worker holds it or when ``note`` changed since the work started (a
        newer deletion asked for another pass).
        """
        now = _now()
        with self._transaction() as db:
            return db.execute(
                "UPDATE jobs SET state = 'completed', started_at = COALESCE(started_at, ?), finished_at = ?, "
                "updated_at = ?, next_attempt_at = NULL, note = ? WHERE job_id = ? AND state = 'queued' "
                "AND note IS ?",
                (now, now, now, note, job_id, expected_note),
            ).rowcount == 1

    def complete_job_if_note(self, job_id: str, owner: str, expected_note: str | None, note: str) -> bool:
        """Like complete_job, but only if no new request changed the job's note meanwhile."""
        now = _now()
        with self._transaction() as db:
            return db.execute(
                "UPDATE jobs SET state = 'completed', finished_at = ?, updated_at = ?, lease_owner = NULL, "
                "lease_until = NULL, note = ? WHERE job_id = ? AND lease_owner = ? AND state = 'processing' "
                "AND note IS ?",
                (now, now, note, job_id, owner, expected_note),
            ).rowcount == 1

    def prune_finished_jobs(self, kind: str, keep_latest: int = 1) -> int:
        """Delete all but the newest ``keep_latest`` completed jobs of ``kind`` (bounded history)."""
        with self._transaction() as db:
            return db.execute(
                "DELETE FROM jobs WHERE kind = ? AND state = 'completed' AND job_id NOT IN "
                "(SELECT job_id FROM jobs WHERE kind = ? AND state = 'completed' ORDER BY finished_at DESC, rowid DESC "
                "LIMIT ?)",
                (kind, kind, keep_latest),
            ).rowcount

    def claim_next_job(self, owner: str, lease_seconds: float, now: datetime | None = None) -> Job | None:
        """Atomically take the next ready job and lease it to ``owner``.

        Repair jobs (rebuild, then reconcile) go first, then the oldest indexing job.
        """
        moment = now or datetime.now(timezone.utc)
        stamp = moment.isoformat(timespec="microseconds")
        lease = _shift(moment, lease_seconds)
        with self._transaction() as db:
            row = db.execute(
                "UPDATE jobs SET state = 'processing', lease_owner = ?, lease_until = ?, attempts = attempts + 1, "
                "started_at = COALESCE(started_at, ?), updated_at = ? "
                "WHERE job_id = (SELECT job_id FROM jobs WHERE state = 'queued' "
                "AND (next_attempt_at IS NULL OR next_attempt_at <= ?) "
                "ORDER BY CASE kind WHEN 'rebuild' THEN 0 WHEN 'reconcile' THEN 1 ELSE 2 END, created_at "
                "LIMIT 1) RETURNING *",
                (owner, lease, stamp, stamp, stamp),
            ).fetchone()
        return _job(row) if row else None

    def renew_lease(self, job_id: str, owner: str, lease_seconds: float) -> None:
        with self._transaction() as db:
            changed = db.execute(
                "UPDATE jobs SET lease_until = ?, updated_at = ? WHERE job_id = ? AND lease_owner = ? "
                "AND state = 'processing'",
                (_shift(datetime.now(timezone.utc), lease_seconds), _now(), job_id, owner),
            ).rowcount
        if changed != 1:
            raise JobNotOwnedError(job_id)

    def complete_job(self, job_id: str, owner: str, note: str | None = None) -> None:
        now = _now()
        self._finish(job_id, owner, "UPDATE jobs SET state = 'completed', finished_at = ?, updated_at = ?, "
                     "lease_owner = NULL, lease_until = NULL, note = ? WHERE job_id = ? AND lease_owner = ? "
                     "AND state = 'processing'", (now, now, note, job_id, owner))

    def fail_job(self, job_id: str, owner: str, error: str, *, permanent: bool, retry_delay_seconds: float) -> Job:
        """Record an error: retry later if the error is transient and attempts remain, else fail."""
        now = datetime.now(timezone.utc)
        stamp = now.isoformat(timespec="microseconds")
        with self._transaction() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id = ? AND lease_owner = ? AND state = 'processing'",
                             (job_id, owner)).fetchone()
            if row is None:
                raise JobNotOwnedError(job_id)
            exhausted = row["attempts"] >= row["max_attempts"]
            if permanent or exhausted:
                db.execute(
                    "UPDATE jobs SET state = 'failed', last_error = ?, error_kind = ?, finished_at = ?, updated_at = ?, "
                    "lease_owner = NULL, lease_until = NULL, next_attempt_at = NULL WHERE job_id = ?",
                    (error, "permanent" if permanent else "transient", stamp, stamp, job_id),
                )
            else:
                db.execute(
                    "UPDATE jobs SET state = 'queued', last_error = ?, error_kind = 'transient', updated_at = ?, "
                    "lease_owner = NULL, lease_until = NULL, next_attempt_at = ? WHERE job_id = ?",
                    (error, stamp, _shift(now, retry_delay_seconds), job_id),
                )
            return _job(db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone())

    def release_job(self, job_id: str, owner: str) -> None:
        """Give a job back unfinished (graceful shutdown); the interrupted attempt is not counted."""
        self._finish(job_id, owner, "UPDATE jobs SET state = 'queued', attempts = MAX(attempts - 1, 0), "
                     "lease_owner = NULL, lease_until = NULL, updated_at = ? WHERE job_id = ? AND lease_owner = ? "
                     "AND state = 'processing'", (_now(), job_id, owner))

    def recover_interrupted_jobs(self) -> tuple[list[str], list[str]]:
        """After a crash: re-queue jobs left in 'processing'; fail those out of attempts.

        Safe only while no worker runs, which the data-directory lock guarantees at startup.
        Returns (requeued_ids, failed_ids).
        """
        now = _now()
        with self._transaction() as db:
            rows = db.execute("SELECT job_id, attempts, max_attempts FROM jobs WHERE state = 'processing'").fetchall()
            requeued, failed = [], []
            for r in rows:
                if r["attempts"] >= r["max_attempts"]:
                    db.execute(
                        "UPDATE jobs SET state = 'failed', error_kind = 'transient', finished_at = ?, updated_at = ?, "
                        "last_error = COALESCE(last_error, 'Przerwane przez awarię procesu.'), lease_owner = NULL, "
                        "lease_until = NULL WHERE job_id = ?", (now, now, r["job_id"]))
                    failed.append(r["job_id"])
                else:
                    db.execute(
                        "UPDATE jobs SET state = 'queued', lease_owner = NULL, lease_until = NULL, updated_at = ?, "
                        "note = 'odzyskane po przerwaniu' WHERE job_id = ?", (now, r["job_id"]))
                    requeued.append(r["job_id"])
        return requeued, failed

    def get_job(self, job_id: str) -> Job:
        rows = self._query("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if not rows:
            raise CatalogError(f"Unknown job {job_id}.")
        return _job(rows[0])

    def jobs_for_content(self, file_sha256: str) -> list[Job]:
        return [_job(r) for r in self._query(
            "SELECT * FROM jobs WHERE file_sha256 = ? ORDER BY created_at", (file_sha256,))]

    def list_jobs(self, state: str | None = None) -> list[Job]:
        if state:
            return [_job(r) for r in self._query("SELECT * FROM jobs WHERE state = ? ORDER BY created_at", (state,))]
        return [_job(r) for r in self._query("SELECT * FROM jobs ORDER BY created_at")]

    def latest_finished_at(self, kind: str) -> str | None:
        return self._query("SELECT MAX(finished_at) FROM jobs WHERE kind = ? AND state = 'completed'", (kind,))[0][0]

    def latest_job(self, kind: str, index_id: str, file_sha256: str = GLOBAL_TARGET) -> Job | None:
        rows = self._query(
            "SELECT * FROM jobs WHERE kind = ? AND index_id = ? AND file_sha256 = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (kind, index_id, file_sha256),
        )
        return _job(rows[0]) if rows else None

    def _finish(self, job_id: str, owner: str, sql: str, params: Sequence) -> None:
        with self._transaction() as db:
            if db.execute(sql, params).rowcount != 1:
                raise JobNotOwnedError(job_id)

    # --- Consistency -------------------------------------------------------------

    def consistency_report(self) -> ConsistencyReport:
        def one(sql: str, params: Sequence = ()) -> int:
            return self._query(sql, params)[0][0]

        active = self._query("SELECT index_id FROM index_registry WHERE state = 'active'")
        active_id = active[0][0] if active else None
        required = one("SELECT COUNT(DISTINCT chunk_sha256) FROM chunk_locations")
        entries = one("SELECT COUNT(*) FROM index_entries WHERE index_id = ?", (active_id,)) if active_id else 0
        missing = len(self.chunks_missing_from_index(active_id)) if active_id else required
        extra = one(
            "SELECT COUNT(*) FROM index_entries e WHERE e.index_id = ? AND NOT EXISTS "
            "(SELECT 1 FROM chunk_locations l WHERE l.chunk_sha256 = e.chunk_sha256)",
            (active_id,),
        ) if active_id else 0
        return ConsistencyReport(
            documents=one("SELECT COUNT(*) FROM documents"),
            contents=one("SELECT COUNT(*) FROM contents"),
            contents_without_documents=one(
                "SELECT COUNT(*) FROM contents c WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.file_sha256 = c.file_sha256)"
            ),
            chunks=one("SELECT COUNT(*) FROM chunks"),
            chunks_without_locations=one(
                "SELECT COUNT(*) FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM chunk_locations l WHERE l.chunk_sha256 = c.chunk_sha256)"
            ),
            locations=one("SELECT COUNT(*) FROM chunk_locations"),
            required_unique_chunks=required,
            active_index_entries=entries,
            active_index_missing=missing,
            active_index_extra=extra,
        )


def _job(row: sqlite3.Row) -> Job:
    return Job(**{field: row[field] for field in Job.__dataclass_fields__})


def _shift(moment: datetime, seconds: float) -> str:
    from datetime import timedelta

    return (moment + timedelta(seconds=seconds)).isoformat(timespec="microseconds")


def _document(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(row["document_id"], row["file_sha256"], row["filename"], row["uploaded_at"])


def _batches(items: list[str], size: int = 500) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
