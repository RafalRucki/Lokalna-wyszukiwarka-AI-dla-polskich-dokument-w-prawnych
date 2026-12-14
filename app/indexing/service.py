"""Indexing service: owns the data directory, the catalog, ChromaDB and the worker.

Startup (``start``):
1. take the exclusive data-directory lock (one process, hence one worker);
2. open the catalog and the vector store;
3. open the active index (created on first start); if its collection is missing,
   queue a rebuild; if the configured spec differs, refuse to index (rebuild needed);
4. re-queue jobs interrupted by a crash (expired leases) and queue a reconciliation;
5. start the background worker.

Shutdown (``stop``): the worker finishes its current batch, hands an unfinished job
back without counting the attempt, then everything is closed and the lock released.

Deletion (``delete_document``, audit R1–R3): the catalog removes the document and, in
the same transaction, queues a ``purge`` job; vectors no document uses are deleted;
search memory (BM25, vector snapshot) drops them at once; then a cleanup is tried
(at most ~0.25 s). If it cannot finish, the job stays open and the worker retries it.
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Sequence

from app.config import StorageSettings
from app.index_spec import IndexSpec, current_spec
from app.indexing.cleanup import PURGE_MAX_ATTEMPTS, CleanupService
from app.indexing.worker import IndexingWorker, WorkerSettings
from app.storage.catalog import AddDocumentResult, Catalog, DeleteDocumentResult, Job, PageText
from app.storage.process_lock import DataDirLock
from app.storage.sync import PassageEmbedder, ensure_active_index
from app.storage.vector_index import IncompatibleIndexError, VectorIndexMissingError, VectorStore

logger = logging.getLogger(__name__)

STATE_QUEUED, STATE_PROCESSING, STATE_COMPLETED, STATE_FAILED = "queued", "processing", "completed", "failed"


@dataclass(frozen=True)
class IndexingStatus:
    state: str  # queued / processing / completed / failed
    job_id: str | None
    error: str | None = None


@dataclass(frozen=True)
class StartupReport:
    requeued_jobs: list[str]
    failed_jobs: list[str]
    index_state: str  # ready / rebuild_queued / incompatible
    detail: str = ""


def _default_embedder() -> PassageEmbedder:
    from app.embeddings import E5Embedder, EmbeddingConfig

    return E5Embedder(EmbeddingConfig.from_env())


class IndexingService:
    def __init__(
        self,
        settings: StorageSettings,
        *,
        spec: IndexSpec | None = None,
        embedder_factory: Callable[[], PassageEmbedder] = _default_embedder,
        worker_settings: WorkerSettings | None = None,
    ) -> None:
        self.settings = settings
        self.spec = spec or current_spec()
        self._embedder_factory = embedder_factory
        self._worker_settings = worker_settings
        self.write_lock = threading.RLock()  # shared by indexing writes and document deletion
        self._embedder = None  # one E5 instance for the worker and for search (RAM on 8 GB)
        self._embedder_lock = threading.Lock()
        self._lock: DataDirLock | None = None
        self.catalog: Catalog | None = None
        self.store: VectorStore | None = None
        self.worker: IndexingWorker | None = None
        self.cleanup: CleanupService | None = None
        self.startup: StartupReport | None = None
        self._delete_hooks: list = []  # called with the orphaned chunk SHA-256s after a deletion
        self._cleanup_hooks: list = []  # run by every cleanup pass (e.g. snapshot compaction)

    # --- Lifecycle ----------------------------------------------------------------

    def start(self) -> StartupReport:
        self._lock = DataDirLock(self.settings.data_dir).acquire()
        try:
            self.catalog = Catalog(self.settings.catalog_path)
            self.store = VectorStore(self.settings.vector_dir)
            index_state, detail = self._open_index()
            requeued, failed = self.catalog.recover_interrupted_jobs()
            if index_state == "ready":
                self.catalog.enqueue_job("reconcile", index_id=self.spec.index_id)
            self.cleanup = CleanupService(self.catalog, self._cleanup_hooks)
            self._startup_cleanup()
            self.worker = IndexingWorker(self.catalog, self.store, self.spec, self.shared_embedder,
                                         self.write_lock, self._worker_settings, cleanup=self.cleanup)
            if index_state != "incompatible":
                self.worker.start()
            self.startup = StartupReport(requeued, failed, index_state, detail)
            logger.info("Indexing service started: index %s, requeued %d, failed %d",
                        index_state, len(requeued), len(failed))
            return self.startup
        except BaseException:
            self._close_resources()
            raise

    def stop(self, timeout: float = 30.0) -> bool:
        stopped = self.worker.stop(timeout) if self.worker else True
        if not stopped:
            logger.warning("Worker did not stop within %.0fs; its job will be recovered at next start", timeout)
        self._close_resources()
        return stopped

    def _startup_cleanup(self) -> None:
        """Clear what a crash may have left in the journal; a busy journal becomes a purge job."""
        result = self.cleanup.attempt_now(None)
        if result is None or not result.ok:
            self.catalog.enqueue_job("purge", index_id=self.spec.index_id, max_attempts=PURGE_MAX_ATTEMPTS)

    def _close_resources(self) -> None:
        if self.cleanup is not None:
            self.cleanup.close()  # waits for a running attempt (bounded by the busy timeout)
            self.cleanup = None
        if self.store is not None:
            self.store.close()
            self.store = None
        if self.catalog is not None:
            self.catalog.close()
            self.catalog = None
        if self._lock is not None:
            self._lock.release()
            self._lock = None

    def _open_index(self) -> tuple[str, str]:
        try:
            ensure_active_index(self.catalog, self.store, self.spec)
            return "ready", ""
        except VectorIndexMissingError as error:
            self.catalog.enqueue_job("rebuild", index_id=self.spec.index_id)
            return "rebuild_queued", str(error)
        except IncompatibleIndexError as error:
            logger.error("Index incompatible with configuration: %s", error)
            return "incompatible", str(error)

    def shared_embedder(self):
        """The service's E5 model, loaded on first use and shared by indexing and search."""
        with self._embedder_lock:
            if self._embedder is None:
                self._embedder = self._embedder_factory()
            return self._embedder

    def create_search_service(self, *, reranker_factory=None):
        """A SearchService over this service's catalog and vector store, sharing its E5 model."""
        from app.retrieval.search import SearchService, _default_reranker

        if self.catalog is None:
            raise RuntimeError("Start the indexing service first.")
        search = SearchService(self.catalog, self.store, self.spec, query_embedder_factory=self.shared_embedder,
                               reranker_factory=reranker_factory or _default_reranker)
        self._delete_hooks.append(search.forget_deleted)
        self._cleanup_hooks.append(search.compact_memory)
        return search

    # --- Documents ------------------------------------------------------------------

    def add_document(self, *, document_id: str, filename: str, file_sha256: str, document_type: str,
                     size_bytes: int, pages: Sequence[PageText]) -> tuple[AddDocumentResult, IndexingStatus]:
        """Store the document's text and queue its indexing; returns at once (no embeddings here)."""
        result = self.catalog.add_document(document_id=document_id, filename=filename, file_sha256=file_sha256,
                                           document_type=document_type, size_bytes=size_bytes, pages=pages)
        status = self.content_status(file_sha256)
        if status.state not in (STATE_COMPLETED, STATE_QUEUED, STATE_PROCESSING) or status.job_id is None:
            job, _ = self.catalog.enqueue_job("index_content", index_id=self.spec.index_id, file_sha256=file_sha256)
            status = IndexingStatus(job.state, job.job_id)
        if self.worker:
            self.worker.wake()
        return result, status

    def delete_document(self, document_id: str) -> DeleteDocumentResult:
        """Remove a document; vectors of chunks nothing else uses are deleted under the write lock.

        Then: search memory forgets those chunks, and a cleanup of the SQLite journal is
        tried (bounded wait); its persistent job was queued together with the deletion.
        """
        with self.write_lock:
            result = self.catalog.delete_document(document_id, purge_index_id=self.spec.index_id,
                                                  purge_max_attempts=PURGE_MAX_ATTEMPTS)
            if result.orphaned_chunks:
                try:
                    collection = self.store.open(self.spec, create=False)
                    collection.delete(result.orphaned_chunks)
                    self.catalog.unmark_indexed(self.spec.index_id, result.orphaned_chunks)
                except Exception:  # noqa: BLE001 - the catalog is already correct; repair later
                    logger.exception("Vector deletion failed; reconciliation queued")
                    self.catalog.enqueue_job("reconcile", index_id=self.spec.index_id)
                    if self.worker:
                        self.worker.wake()
        for hook in self._delete_hooks:
            try:
                hook(result.orphaned_chunks)
            except Exception:  # noqa: BLE001 - memory is resynchronised at the next search anyway
                logger.exception("Post-delete hook failed")
        if self.cleanup is not None:
            outcome = self.cleanup.attempt_now(result.purge_job_id)
            if (outcome is None or not outcome.ok) and self.worker:
                self.worker.wake()
        return result

    def cleanup_status(self) -> dict:
        return self.cleanup.status(self.spec.index_id)

    def content_status(self, file_sha256: str) -> IndexingStatus:
        jobs = [j for j in self.catalog.jobs_for_content(file_sha256) if j.kind == "index_content"]
        latest: Job | None = jobs[-1] if jobs else None
        open_job = next((j for j in reversed(jobs) if j.state in (STATE_QUEUED, STATE_PROCESSING)), None)
        if open_job:
            return IndexingStatus(open_job.state, open_job.job_id, open_job.last_error)
        indexed = (self.catalog.content_has_chunks(file_sha256)
                   and not self.catalog.chunks_missing_for_content(self.spec.index_id, file_sha256))
        if indexed:
            return IndexingStatus(STATE_COMPLETED, latest.job_id if latest else None)
        if latest and latest.state == STATE_FAILED:
            return IndexingStatus(STATE_FAILED, latest.job_id, latest.last_error)
        return IndexingStatus("not_indexed", latest.job_id if latest else None)

    def document_status(self, document_id: str) -> IndexingStatus:
        return self.content_status(self.catalog.get_document(document_id).file_sha256)

    def request_rebuild(self) -> tuple[Job, bool]:
        """Queue a rebuild of the configured index; at most one is open at any time.

        Returns (job, created): a second request while one is queued or running gets
        the existing job instead of a new one. For an incompatible active index the
        rebuild builds the configured spec in a separate collection and activates it
        only when complete; the worker, idle until then, is started for it.
        """
        job, created = self.catalog.enqueue_job("rebuild", index_id=self.spec.index_id)
        if self.worker:
            self.worker.start()  # no-op when already running
            self.worker.wake()
        return job, created

    def retry_failed(self, file_sha256: str) -> Job:
        job, _ = self.catalog.enqueue_job("index_content", index_id=self.spec.index_id, file_sha256=file_sha256)
        if self.worker:
            self.worker.wake()
        return job
