"""Background indexing worker: one thread, persistent queue, leases, retries.

Job kinds:

* ``index_content``  chunk a stored content and compute missing vectors;
* ``reconcile``      compare SQLite and ChromaDB by chunk hash and repair differences;
* ``rebuild``        rebuild the active index from the catalog (e.g. ChromaDB lost);
* ``purge``          clean up after deletions: SQLite journal, job history, memory
                     (``app/indexing/cleanup.py``); retried until it succeeds.

Race with deletion: embeddings are computed without holding any lock; the vectors
are then written under the shared ``write_lock`` only for chunks the catalog still
requires at that moment (also during reconciliation and rebuilds, batch by batch). Document deletion takes the same lock, so a vector can
never be written for a chunk whose last document was just deleted.

Idempotence: chunking replaces a content's chunk list (same result), only chunks
without an index entry are embedded, and upsert ids are deterministic.
"""

import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from app.chunking import ChunkingConfig, chunk_document
from app.index_spec import IndexSpec
from app.indexing.errors import JobInterrupted, describe, is_permanent
from app.storage.catalog import Catalog, Job, JobNotOwnedError
from app.storage.sync import PassageEmbedder, rebuild_index, reconcile
from app.storage.vector_index import VectorCollection, VectorStore
from app.text_extraction import ExtractedText, PageText

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerSettings:
    lease_seconds: float = 120.0
    poll_seconds: float = 1.0
    retry_base_seconds: float = 5.0  # 5 s, 10 s, ... between attempts
    retry_max_seconds: float = 300.0  # cap: long-retried jobs (purge) are tried at most every 5 min
    batch_size: int = 64


_COMPLETED = object()  # handler result: the job is already marked completed


class IndexingWorker:
    def __init__(
        self,
        catalog: Catalog,
        store: VectorStore,
        spec: IndexSpec,
        embedder_factory: Callable[[], PassageEmbedder],
        write_lock: threading.RLock,
        settings: WorkerSettings | None = None,
        cleanup=None,
    ) -> None:
        self.catalog = catalog
        self.store = store
        self.spec = spec
        self.settings = settings or WorkerSettings()
        self.write_lock = write_lock
        self.cleanup = cleanup  # CleanupService, or None (purge jobs are then skipped)
        self._embedder_factory = embedder_factory
        self._embedder: PassageEmbedder | None = None
        self.owner = f"worker-{uuid.uuid4()}"
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self.idle = threading.Event()  # set while there is nothing to do (useful for tests and status)
        self.current_job: str | None = None

    # --- Lifecycle ----------------------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="indexing-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 30.0) -> bool:
        """Ask the worker to stop after the current batch; returns True if it stopped in time."""
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True

    def wake(self) -> None:
        self._wake.set()

    def wait_until_idle(self, timeout: float) -> bool:
        """Wait until the queue holds no ready job and nothing is processing."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.idle.wait(0.05) and not self._has_ready_work():
                return True
        return False

    # --- Loop -----------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self.catalog.claim_next_job(self.owner, self.settings.lease_seconds)
            except Exception:  # noqa: BLE001 - the loop must survive; logged, then retried
                logger.exception("Could not claim a job")
                job = None
            if job is None:
                self.idle.set()
                self._wake.wait(self.settings.poll_seconds)
                self._wake.clear()
                continue
            self.idle.clear()
            self.current_job = job.job_id
            try:
                self._process(job)
            finally:
                self.current_job = None
        self.idle.set()

    def _process(self, job: Job) -> None:
        started = time.monotonic()
        try:
            note = self._handlers[job.kind](self, job)
            if note is not _COMPLETED:  # the purge handler completes its job itself (conditionally)
                self.catalog.complete_job(job.job_id, self.owner, note)
            self._after_completion(job)
            logger.info("Job %s (%s) completed in %.1fs", job.job_id[:8], job.kind, time.monotonic() - started)
        except JobInterrupted:
            self._release(job)
        except JobNotOwnedError:
            logger.warning("Job %s is no longer leased by this worker; result discarded", job.job_id[:8])
        except Exception as error:  # noqa: BLE001 - every failure is recorded on the job
            permanent = is_permanent(error)
            delay = min(self.settings.retry_base_seconds * (2 ** (job.attempts - 1)), self.settings.retry_max_seconds)
            try:
                updated = self.catalog.fail_job(job.job_id, self.owner, describe(error),
                                                permanent=permanent, retry_delay_seconds=delay)
                logger.warning("Job %s (%s) attempt %d failed (%s): %s -> %s", job.job_id[:8], job.kind,
                               job.attempts, "permanent" if permanent else "transient", type(error).__name__,
                               updated.state)
            except JobNotOwnedError:
                logger.warning("Job %s lost its lease before the failure was recorded", job.job_id[:8])

    def _after_completion(self, job: Job) -> None:
        if job.kind == "purge":
            self.catalog.prune_finished_jobs("purge", keep_latest=1)  # bounded history
        elif job.kind == "index_content" and not self.catalog.content_exists(job.file_sha256):
            self.catalog.redact_finished_jobs()  # the content was deleted meanwhile (R2)

    def _release(self, job: Job) -> None:
        try:
            self.catalog.release_job(job.job_id, self.owner)
        except JobNotOwnedError:
            pass

    def _has_ready_work(self) -> bool:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        return any(j.state == "processing" or (j.next_attempt_at is None or j.next_attempt_at <= now)
                   for j in self.catalog.list_jobs("queued") + self.catalog.list_jobs("processing"))

    # --- Helpers ----------------------------------------------------------------------

    @property
    def embedder(self) -> PassageEmbedder:
        if self._embedder is None:  # the model is loaded only when work needs it (RAM)
            self._embedder = self._embedder_factory()
        return self._embedder

    def _collection(self, job: Job) -> VectorCollection:
        if job.index_id != self.spec.index_id:
            from app.indexing.errors import PermanentJobError

            raise PermanentJobError(f"Job targets index {job.index_id[:16]}, worker serves {self.spec.index_id[:16]}.")
        return self.store.open(self.spec, create=False)

    def _checkpoint(self, job: Job) -> None:
        if self._stop.is_set():
            raise JobInterrupted
        self.catalog.renew_lease(job.job_id, self.owner, self.settings.lease_seconds)

    # --- Handlers ---------------------------------------------------------------------

    def _index_content(self, job: Job) -> str:
        if not self.catalog.content_exists(job.file_sha256):
            return "pominięte: dokument usunięty przed indeksowaniem"
        collection = self._collection(job)
        chunking = self.spec.vector["chunking"]
        config = ChunkingConfig(chunking["chunk_size"], chunking["chunk_overlap"])
        pages = self.catalog.get_pages(job.file_sha256)
        if len(pages) == 1 and pages[0].page_number is None:
            extracted = ExtractedText(text=pages[0].text, page_count=None, pages=(), empty_pages=())
        else:
            texts = tuple(PageText(p.page_number, p.text) for p in pages)
            extracted = ExtractedText(text="\n\n".join(p.text for p in texts if p.text), page_count=len(texts),
                                      pages=texts, empty_pages=tuple(p.page_number for p in texts if not p.text))
        chunks = chunk_document(extracted, document_id=job.file_sha256, filename=job.file_sha256, config=config)

        with self.write_lock:
            if not self.catalog.content_exists(job.file_sha256):
                return "pominięte: dokument usunięty przed indeksowaniem"
            orphaned = self.catalog.store_chunks(job.file_sha256, chunks)  # idempotent
            collection.delete(orphaned)

        missing = self.catalog.chunks_missing_for_content(self.spec.index_id, job.file_sha256)
        # Vectors may already exist (e.g. a crash after upsert, before the catalog entry):
        # adopt them instead of recomputing.
        with self.write_lock:
            adopted = sorted(collection.existing(missing) & self.catalog.still_required(missing))
            self.catalog.mark_indexed(self.spec.index_id, adopted)
        missing = [sha for sha in missing if sha not in set(adopted)]
        written = 0
        for start in range(0, len(missing), self.settings.batch_size):
            self._checkpoint(job)
            batch = missing[start : start + self.settings.batch_size]
            texts = self.catalog.get_chunk_texts(batch)
            batch = [sha for sha in batch if sha in texts]
            if not batch:
                continue
            vectors = self.embedder.embed_passages([texts[sha] for sha in batch])  # no lock: slow part
            with self.write_lock:
                keep = self.catalog.still_required(batch)  # re-check: a delete may have happened meanwhile
                rows = [i for i, sha in enumerate(batch) if sha in keep]
                if rows:
                    shas = [batch[i] for i in rows]
                    collection.upsert(shas, vectors[rows])
                    self.catalog.mark_indexed(self.spec.index_id, shas)
                    written += len(shas)
        if not self.catalog.content_exists(job.file_sha256):
            return f"pominięte w trakcie: dokument usunięty (zapisano {written} wektorów przed usunięciem)"
        unique = len({c.metadata.content_sha256 for c in chunks})
        return (f"fragmenty: {len(chunks)} (unikalne: {unique}), nowe wektory: {written}, "
                f"przejęte istniejące: {len(adopted)}, już zaindeksowane: {unique - written - len(adopted)}")

    def _reconcile(self, job: Job) -> str:
        collection = self._collection(job)
        embedder = self.embedder if self._needs_embedder(collection) else None
        report = reconcile(self.catalog, collection, embedder, lock=self.write_lock,
                           checkpoint=lambda: self._checkpoint(job))
        return (f"usunięte osierocone: {len(report.orphan_vectors_deleted)}, dopisane wektory: "
                f"{len(report.missing_vectors_embedded)}, poprawione wpisy: "
                f"{len(report.entries_added) + len(report.entries_removed)}")

    def _rebuild(self, job: Job) -> str:
        collection = rebuild_index(self.catalog, self.store, self.spec, self.embedder, lock=self.write_lock,
                                   checkpoint=lambda: self._checkpoint(job))
        return f"odbudowano {collection.count()} wektorów z katalogu"

    def _purge(self, job: Job) -> str:
        from app.indexing.cleanup import DONE_NOTE
        from app.indexing.errors import TransientJobError

        if self.cleanup is None:
            return "pominięte: brak usługi oczyszczania"
        for _ in range(3):  # a deletion committed during the pass asks for one more
            token = self.catalog.job_note(job.job_id)
            result = self.cleanup.run()
            if not result.ok:
                raise TransientJobError(result.detail)
            if self.catalog.complete_job_if_note(job.job_id, self.owner, token, f"{DONE_NOTE}; {result.elapsed_ms} ms"):
                return _COMPLETED
            self._checkpoint(job)  # still ours? (raises JobNotOwnedError / JobInterrupted otherwise)
        raise TransientJobError("ciągle nowe usunięcia w trakcie oczyszczania; ponowienie")

    def _needs_embedder(self, collection: VectorCollection) -> bool:
        return bool(self.catalog.required_chunk_shas() - collection.chunk_shas())

    _handlers = {"index_content": _index_content, "reconcile": _reconcile, "rebuild": _rebuild, "purge": _purge}
