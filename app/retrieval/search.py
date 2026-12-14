"""Hybrid search over the active index: E5-small + BM25, RRF, MMARCO reranker (C3.4, K2 in C4.4).

Pipeline (parameters from ``app.index_spec``; profile ``k2`` by default, ``c3`` for rollback):

1. query embedding (E5-small, "query: " prefix)  ->  exact cosine top 200 over an in-memory
   snapshot of the stored vectors (``app.retrieval.dense``; ChromaDB is the vector store,
   its HNSW graph is not used for queries: decision 15, C3.6);
2. BM25 over the same unique chunks                ->  top 200; in ``k2`` the indexed text is
   the chunk with its context header (``app.retrieval.context``);
3. reciprocal rank fusion (k = 60, depth 200; dense ranking first);
4. 20 reranker candidates: in ``k2`` the 2 best BM25 and the 2 best dense chunks are
   guaranteed a place, the rest come in fused order (``c3``: the 20 best fused); each is
   scored by the cross-encoder, one pair per call; in ``k2`` the reranker sees the chunk
   with its context header (shortened if the pair would exceed 512 tokens);
5. the 5 best are returned with the original chunk text and every place it occurs.

Document scope (K6): an optional list of document ids. Only chunks of those documents
compete in both rankings (the filter comes before the depth cut, so before the candidate
selection) and only their locations are returned; a chunk shared with a document outside
the scope is returned with the in-scope locations only. Context headers of a chunk come
from its first location (the earliest uploaded document; within the scope when one is
given). Scope errors (``ScopeError.reason``): ``scope_empty``, ``scope_too_large``,
``scope_unknown_documents`` (not stored, e.g. deleted). Documents of the scope that are not
fully indexed yet are counted in ``pending_documents``; their indexed chunks are searched.

What is searchable: unique chunks that the catalog (SQLite, the source of truth) has
recorded as indexed in the active index and that some stored document still uses.
Both rankings use exactly that set, so a chunk is either fully searchable or not at
all; documents not yet fully indexed are counted as ``pending_documents``.

When search is refused (``SearchUnavailableError.reason``):

* ``no_active_index``        the catalog has no active index;
* ``incompatible``           the active index (or its collection) was built for another spec;
* ``rebuilding``             a rebuild of the active index is queued or running;
* ``rebuild_failed``         the last rebuild failed; vectors may be partial;
* ``vector_index_missing``   the ChromaDB collection is gone (a rebuild is needed);
* ``vector_index_unavailable`` ChromaDB failed while answering;
* ``vector_index_inconsistent`` an indexed chunk has no valid vector in ChromaDB (a
  reconciliation is queued; search resumes once it has repaired the store);
* ``model_missing``          E5 or reranker files are missing or fail their SHA-256 check;
* ``index_changed``          a rebuild started or finished during the search, twice in a row.

The rebuild state comes from the persistent job queue: a rebuild job is enqueued before
any vector is touched and completed only after the last one is written, so an
unfinished or failed rebuild is visible after a crash too. The state is read before
and after each search; if it changed, the search is repeated once.
"""

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from app.embeddings import EmbeddingInputTooLongError, EmbeddingModelNotFoundError
from app.index_spec import DEFAULT_RETRIEVAL_PROFILE, RETRIEVAL_PROFILES, IndexSpec, current_spec, profile_of
from app.retrieval.context import FIELDS, DocumentContext, document_context, header_lines, shortened, with_header
from app.retrieval.dense import WARNING_THRESHOLD, DenseIndex, SnapshotError

COMPACT_IN_CLEANUP_MAX_ROWS = 10_000  # about 17 ms of copying on an M1; above it, regular compaction
from app.retrieval.fusion import RRF_DEPTH, fused_scores
from app.retrieval.lexical import BM25Index
from app.retrieval.reranker import (
    CANDIDATES,
    MAX_TOKENS,
    RESULTS,
    RerankerInputTooLongError,
    RerankerModelNotFoundError,
)
from app.storage.catalog import Catalog, ChunkSource
from app.storage.vector_index import (
    IncompatibleIndexError,
    InvalidVectorError,
    VectorIndexMissingError,
    VectorStore,
)


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def scores(self, query: str, passages: Sequence[str]) -> np.ndarray: ...


class SearchUnavailableError(RuntimeError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"Search unavailable ({reason}){': ' + detail if detail else ''}")
        self.reason = reason
        self.detail = detail


class InvalidQueryError(ValueError):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason  # "empty" or "too_long"


class RetrievalConfigError(ValueError):
    """The spec asks for retrieval settings this code does not implement."""


SCOPE_MAX_DOCUMENTS = 50


class ScopeError(ValueError):
    """The requested document scope cannot be searched."""

    def __init__(self, reason: str, detail: str, document_ids: Sequence[str] = ()) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail
        self.document_ids = tuple(document_ids)


@dataclass(frozen=True)
class SearchHit:
    rank: int
    chunk_sha256: str
    text: str
    rerank_score: float
    fusion_score: float
    dense_rank: int | None  # position in the dense top 200 (None: not there)
    lexical_rank: int | None  # position in the BM25 top 200
    locations: tuple[ChunkSource, ...]  # every document and place containing this chunk


@dataclass(frozen=True)
class SearchResponse:
    query: str
    results: tuple[SearchHit, ...]
    index_id: str
    retrieval_config_id: str
    searched_chunks: int
    pending_documents: int  # uploaded, but not (fully) searchable yet (within the scope, if any)
    timings_ms: dict[str, float] = field(default_factory=dict)
    scope_document_ids: tuple[str, ...] | None = None  # None: every document


@dataclass(frozen=True)
class Ranking:
    """Full order used for evaluation: reranked candidates, then the rest of the fused list."""

    response: SearchResponse
    order: list[str]


def _default_query_embedder() -> QueryEmbedder:
    from app.embeddings import E5Embedder, EmbeddingConfig

    return E5Embedder(EmbeddingConfig.from_env())


def _default_reranker() -> Reranker:
    from app.retrieval.reranker import CrossEncoderReranker, RerankerConfig

    return CrossEncoderReranker(RerankerConfig.from_env())


class SearchService:
    def __init__(
        self,
        catalog: Catalog,
        store: VectorStore,
        spec: IndexSpec | None = None,
        *,
        query_embedder_factory: Callable[[], QueryEmbedder] = _default_query_embedder,
        reranker_factory: Callable[[], Reranker] = _default_reranker,
    ) -> None:
        self.catalog = catalog
        self.store = store
        self.spec = spec or current_spec()
        self.profile = profile_of(self.spec.retrieval)
        if self.profile is None:
            implemented = current_spec(retrieval_profile=DEFAULT_RETRIEVAL_PROFILE).retrieval
            changed = ", ".join(IndexSpec(self.spec.vector, implemented).differences(self.spec)["retrieval"])
            raise RetrievalConfigError(f"Retrieval settings differ from the implemented ones: {changed}.")
        settings = RETRIEVAL_PROFILES[self.profile]
        guards = settings.get("candidate_guards", {})
        self._guard_bm25, self._guard_dense = guards.get("bm25", 0), guards.get("dense", 0)
        header = settings.get("context_header") or {}
        self._header_fields = tuple(f for f in FIELDS if f in header.get("fields", ()))
        self._header_targets = frozenset(header.get("targets", ())) if self._header_fields else frozenset()
        self._contexts: dict[str, DocumentContext] = {}  # file SHA-256 -> header data (content is immutable)
        self._contexts_lock = threading.Lock()
        self._bm25_sources: dict[str, tuple[str, int]] = {}  # chunk -> (file SHA-256, chunk index) of its BM25 header
        self._bm25_documents: tuple | None = None  # documents the BM25 headers were computed for
        self._embedder_factory = query_embedder_factory
        self._reranker_factory = reranker_factory
        self._embedder: QueryEmbedder | None = None
        self._reranker: Reranker | None = None
        self._models_lock = threading.Lock()
        self._bm25 = BM25Index()
        self._bm25_lock = threading.Lock()
        self._dense = DenseIndex()

    # --- Public API -------------------------------------------------------------------

    def load_models(self) -> None:
        """Load both models now (otherwise the first non-empty search does it)."""
        self._models()

    def readiness(self) -> str:
        """``ready`` or the reason search would be refused."""
        try:
            self._check_index()
            self.store.open(self.spec, create=False)
        except SearchUnavailableError as error:
            return error.reason
        except VectorIndexMissingError:
            return "vector_index_missing"
        except IncompatibleIndexError:
            return "incompatible"
        return "ready"

    def load_snapshot(self) -> int:
        """Load the vector snapshot now (at start-up); returns its size. Raises like a search."""
        generation = self._check_index()
        try:
            collection = self.store.open(self.spec, create=False)
        except VectorIndexMissingError as error:
            raise SearchUnavailableError("vector_index_missing", str(error)) from None
        except IncompatibleIndexError as error:
            raise SearchUnavailableError("incompatible", str(error)) from None
        searchable = self.catalog.searchable_chunk_shas(self.spec.index_id)
        return len(self._sync_dense(collection, generation, searchable))

    def forget_deleted(self, chunk_shas) -> None:
        """After a deletion: stop using chunks the catalog no longer has (BM25 and vectors).

        Only chunks that are no longer searchable are dropped, so a chunk still used by
        another document stays. Queries already running keep the snapshot they started
        with and skip results without locations. Memory is freed by Python later (not
        overwritten); dead snapshot rows go at the next compaction (cleanup pass).
        """
        if not chunk_shas:
            return
        gone = set(chunk_shas) - self.catalog.still_required(chunk_shas)  # re-added meanwhile: keep
        if not gone:
            return
        with self._bm25_lock:
            self._bm25.update(remove=gone)
            for sha in gone:
                self._bm25_sources.pop(sha, None)
        self._dense.drop(gone)

    def compact_memory(self) -> None:
        """Cleanup pass: drop dead rows from a small vector snapshot at once.

        Bigger snapshots (more than COMPACT_IN_CLEANUP_MAX_ROWS) are compacted by the
        regular threshold of the snapshot or at the next start, to keep DELETE fast:
        the rows are already unreachable; only the memory is released later.
        """
        snapshot = self._dense.snapshot
        if snapshot is not None and len(snapshot.base_shas) + len(snapshot.delta_shas) <= COMPACT_IN_CLEANUP_MAX_ROWS:
            self._dense.compact()

    def vector_search_status(self) -> dict:
        snapshot = self._dense.snapshot
        indexed = len(self.catalog.searchable_chunk_shas(self.spec.index_id))
        size = len(snapshot) if snapshot is not None else None
        over = max(indexed, size or 0) > WARNING_THRESHOLD
        return {
            "method": "exact_cosine",
            "snapshot_loaded": snapshot is not None,
            "snapshot_vectors": size,
            "snapshot_version": snapshot.version if snapshot is not None else None,
            "matrix_mb": round(snapshot.matrix_bytes / 2**20, 2) if snapshot is not None else None,
            "warning_threshold": WARNING_THRESHOLD,
            "warning": (f"Indeks ma {max(indexed, size or 0)} wektorów, powyżej progu {WARNING_THRESHOLD}: "
                        "wyszukiwanie dokładne nadal działa, ale czas i pamięć rosną liniowo.") if over else None,
        }

    def search(self, query: str, limit: int = RESULTS, document_ids: Sequence[str] | None = None) -> SearchResponse:
        if not 1 <= limit <= CANDIDATES:
            raise ValueError(f"limit must be between 1 and {CANDIDATES}")
        response = self.rank(query, document_ids).response
        return replace(response, results=response.results[:limit])

    def rank(self, query: str, document_ids: Sequence[str] | None = None) -> Ranking:
        if not query or not query.strip():
            raise InvalidQueryError("empty", "The query is empty.")
        scope = None if document_ids is None else tuple(dict.fromkeys(document_ids))
        if scope is not None and not scope:
            raise ScopeError("scope_empty", "The document scope is empty; omit it to search every document.")
        if scope is not None and len(scope) > SCOPE_MAX_DOCUMENTS:
            raise ScopeError("scope_too_large", f"At most {SCOPE_MAX_DOCUMENTS} documents can be selected.")
        for _ in range(2):
            before = self._check_index()
            ranking = self._run(query, before, scope)
            if self._check_index() == before:
                return ranking
        raise SearchUnavailableError("index_changed", "The index was being rebuilt during the search.")

    # --- Index state ------------------------------------------------------------------

    def _check_index(self) -> tuple:
        active = self.catalog.active_index()
        if active is None:
            raise SearchUnavailableError("no_active_index", "No active index in the catalog.")
        if active.index_id != self.spec.index_id:
            changed = ", ".join(active.differences(self.spec)["vector"]) or "spec"
            raise SearchUnavailableError(
                "incompatible", f"Active index {active.index_id[:16]} differs from the configured one ({changed})."
            )
        job = self.catalog.latest_job("rebuild", self.spec.index_id)
        if job is not None and job.state in ("queued", "processing"):
            raise SearchUnavailableError("rebuilding", f"Rebuild job {job.job_id[:8]} is {job.state}.")
        if job is not None and job.state == "failed":
            raise SearchUnavailableError("rebuild_failed", job.last_error or "")
        return active.index_id, job.job_id if job else None, job.state if job else None

    # --- Pipeline ---------------------------------------------------------------------

    def _run(self, query: str, generation: tuple, scope: tuple[str, ...] | None = None) -> Ranking:
        timings: dict[str, float] = {}
        t_start = time.perf_counter()
        try:
            collection = self.store.open(self.spec, create=False)
        except VectorIndexMissingError as error:
            raise SearchUnavailableError("vector_index_missing", str(error)) from None
        except IncompatibleIndexError as error:
            raise SearchUnavailableError("incompatible", str(error)) from None

        searchable = self.catalog.searchable_chunk_shas(self.spec.index_id)
        documents = self.catalog.list_documents() if (scope is not None or self._header_targets) else []
        allowed = None
        if scope is not None:
            stored = {d.document_id: d for d in documents}
            unknown = [d for d in scope if d not in stored]
            if unknown:
                raise ScopeError("scope_unknown_documents", f"{len(unknown)} selected document(s) do not exist.", unknown)
            allowed = searchable & self.catalog.chunk_shas_of_contents({stored[d].file_sha256 for d in scope})
            pending = self.catalog.documents_not_searchable_among(self.spec.index_id, scope)
        else:
            pending = self.catalog.documents_not_searchable(self.spec.index_id)
        timings["catalog"] = _ms(t_start)

        def response(hits: tuple[SearchHit, ...]) -> SearchResponse:
            timings["total"] = _ms(t_start)
            return SearchResponse(query, hits, self.spec.index_id, self.spec.retrieval_config_id,
                                  len(searchable if allowed is None else allowed), pending, timings, scope)

        if not searchable or (allowed is not None and not allowed):
            return Ranking(response(()), [])
        embedder, reranker = self._models()

        t = time.perf_counter()
        try:
            vector = embedder.embed_query(query)
        except EmbeddingInputTooLongError as error:
            raise InvalidQueryError("too_long", str(error)) from None
        timings["query_embedding"] = _ms(t)

        t = time.perf_counter()
        snapshot = self._sync_dense(collection, generation, searchable)
        timings["snapshot_sync"] = _ms(t)

        t = time.perf_counter()
        dense = [sha for sha, _ in snapshot.top_k(vector, RRF_DEPTH, allowed)]  # exact; live set = ``searchable``
        timings["vector_search"] = _ms(t)

        t = time.perf_counter()
        with self._bm25_lock:
            self._sync_bm25(searchable, documents)
            lexical = self._bm25.rank(query, RRF_DEPTH, allowed)
        timings["bm25"] = _ms(t)

        t = time.perf_counter()
        fused = fused_scores(dense, lexical)  # dense first: ties keep the benchmark's order
        order = [sha for sha, _ in fused]
        fusion = dict(fused)
        timings["fusion"] = _ms(t)

        pool = self._candidate_pool(order, dense, lexical)
        t = time.perf_counter()
        texts = self.catalog.get_chunk_texts(pool)
        sources = self.catalog.chunk_sources([sha for sha in pool if sha in texts])
        if scope is not None:
            sources = {sha: [s for s in found if s.document_id in scope] for sha, found in sources.items()}
        # A delete may have happened since the snapshot: chunks without (in-scope) locations are skipped.
        candidates = [sha for sha in pool if sha in texts and sources.get(sha)]
        timings["locations"] = _ms(t)

        t = time.perf_counter()
        passages = [self._rerank_text(query, texts[sha], sources[sha][0], reranker) for sha in candidates]
        try:
            scores = reranker.scores(query, passages)
        except RerankerInputTooLongError as error:
            raise InvalidQueryError("too_long", str(error)) from None
        positions = np.argsort(-np.asarray(scores), kind="stable")
        reranked = [candidates[i] for i in positions]
        timings["rerank"] = _ms(t)

        # Locations are read again after reranking (R1-R5): a document deleted while the reranker ran
        # must not appear in the results; the locations read before only chose the headers.
        t = time.perf_counter()
        final = self.catalog.chunk_sources(reranked)
        if scope is not None:
            final = {sha: [s for s in found if s.document_id in scope] for sha, found in final.items()}
        dense_rank = {sha: i for i, sha in enumerate(dense, start=1)}
        lexical_rank = {sha: i for i, sha in enumerate(lexical, start=1)}
        hits = []
        for i in positions:
            sha = candidates[i]
            if not final.get(sha):
                continue  # its last (in-scope) document was deleted meanwhile
            hits.append(SearchHit(len(hits) + 1, sha, texts[sha], float(scores[i]), fusion[sha], dense_rank.get(sha),
                                  lexical_rank.get(sha), tuple(final[sha])))
        results = tuple(hits)
        timings["locations"] = round(timings["locations"] + _ms(t), 2)
        in_pool = set(pool)
        return Ranking(response(results), reranked + [sha for sha in order if sha not in in_pool])

    def _candidate_pool(self, order: list[str], dense: list[str], lexical: list[str]) -> list[str]:
        """Reranker candidates: the guaranteed BM25 and dense tops first (``k2``), then the fused order."""
        pool: list[str] = []
        for sha in lexical[:self._guard_bm25] + dense[:self._guard_dense]:
            if sha not in pool:
                pool.append(sha)
        for sha in order:
            if len(pool) >= CANDIDATES:
                break
            if sha not in pool:
                pool.append(sha)
        return pool

    def _context(self, file_sha256: str) -> DocumentContext:
        with self._contexts_lock:
            context = self._contexts.get(file_sha256)
        if context is None:
            context = document_context(self.catalog.get_pages(file_sha256))
            with self._contexts_lock:
                self._contexts[file_sha256] = context
        return context

    def _header(self, text: str, source: ChunkSource, fields: Sequence[str]) -> list[str]:
        return header_lines(self._context(source.file_sha256), text, source.page_number, source.start_char, fields)

    def _rerank_text(self, query: str, text: str, source: ChunkSource, reranker: Reranker) -> str:
        """The reranker input: the chunk with its header (``k2``), shortened to fit 512 tokens."""
        if "reranker" not in self._header_targets:
            return text
        count = getattr(reranker, "pair_tokens", None)
        for fields in shortened(self._header_fields):
            passage = with_header(text, self._header(text, source, fields))
            if count is None or not fields or count(query, passage) <= MAX_TOKENS:
                return passage
        return text

    def _sync_dense(self, collection, generation: tuple, searchable: set[str]):
        def still_searchable(shas: list[str]) -> set[str]:
            return self.catalog.searchable_chunk_shas(self.spec.index_id) & set(shas)

        try:
            return self._dense.sync(self.spec.index_id, generation, searchable, collection.get_vectors, still_searchable)
        except SnapshotError as error:
            self.catalog.enqueue_job("reconcile", index_id=self.spec.index_id)  # the worker repairs the store
            raise SearchUnavailableError(error.reason, str(error)) from None
        except InvalidVectorError:
            raise
        except Exception as error:  # noqa: BLE001 - any ChromaDB failure makes search unavailable
            raise SearchUnavailableError("vector_index_unavailable", f"{type(error).__name__}: {error}") from None

    def _sync_bm25(self, searchable: set[str], documents) -> None:
        current = self._bm25.chunk_shas
        removed = current - searchable
        added = set(searchable - current)
        if "bm25" not in self._header_targets:
            if removed or added:
                texts = self.catalog.get_chunk_texts(sorted(added)) if added else {}
                self._bm25.update(add=sorted(texts.items()), remove=removed)
            return
        # Headers come from a chunk's first location; adding or deleting a document can change it
        # for a chunk that stays (a chunk shared by several documents), so all are re-checked then.
        signature = tuple(sorted((d.document_id, d.file_sha256, d.uploaded_at) for d in documents))
        recheck = added | ((current - removed) if signature != self._bm25_documents else set())
        if not (removed or recheck):
            return
        texts = self.catalog.get_chunk_texts(sorted(recheck))
        sources = self.catalog.chunk_sources(sorted(texts))
        add, update = [], set()
        for sha in sorted(texts):
            if not sources.get(sha):
                continue  # deleted meanwhile: the next sync removes it
            first = sources[sha][0]
            key = (first.file_sha256, first.chunk_index)
            if sha in current and self._bm25_sources.get(sha) == key:
                continue
            add.append((sha, with_header(texts[sha], self._header(texts[sha], first, self._header_fields))))
            self._bm25_sources[sha] = key
            if sha in current:
                update.add(sha)
        self._bm25.update(add=add, remove=removed | update)
        for sha in removed:
            self._bm25_sources.pop(sha, None)
        if signature != self._bm25_documents:
            live = {d.file_sha256 for d in documents}
            with self._contexts_lock:
                for file_sha256 in [f for f in self._contexts if f not in live]:
                    del self._contexts[file_sha256]
            self._bm25_documents = signature

    def _models(self) -> tuple[QueryEmbedder, Reranker]:
        with self._models_lock:
            try:
                if self._embedder is None:
                    self._embedder = self._embedder_factory()
                if self._reranker is None:
                    self._reranker = self._reranker_factory()
            except (EmbeddingModelNotFoundError, RerankerModelNotFoundError) as error:
                raise SearchUnavailableError("model_missing", str(error)) from None
            return self._embedder, self._reranker


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
