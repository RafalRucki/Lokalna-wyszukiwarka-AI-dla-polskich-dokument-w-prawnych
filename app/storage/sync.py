"""Keeping the ChromaDB index in step with the SQLite catalog (the source of truth).

Write order, chosen so that any crash is repaired by ``reconcile``:

* indexing:  catalog chunks (committed)  ->  vectors upserted  ->  index entries marked;
* deleting:  catalog links removed (committed)  ->  orphaned vectors deleted.

``reconcile`` compares concrete chunk hashes, never just counts: vectors without a
required chunk are deleted, required chunks without a vector are embedded, and the
catalog's index entries are corrected to match what is really stored.

Embedding happens in small batches, so memory stays flat however large the catalog
is (important on an 8 GB machine that also runs the LLM later).

Locking (``lock``, the service's write lock): embeddings are computed without it; each
batch is written under it after re-checking which chunks the catalog still requires.
A document deletion therefore waits for one batch at most, never for a whole rebuild,
and a vector is never written for a chunk deleted meanwhile. ``checkpoint`` is called
before every batch (the worker renews its lease there, or stops).
"""

from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.index_spec import IndexSpec
from app.storage.catalog import Catalog
from app.storage.vector_index import IncompatibleIndexError, VectorCollection, VectorStore

EMBED_BATCH_SIZE = 64


class PassageEmbedder(Protocol):
    """What indexing needs from an embedding model (E5Embedder satisfies it)."""

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass
class ReconcileReport:
    required: int
    vectors_before: int
    orphan_vectors_deleted: list[str] = field(default_factory=list)
    missing_vectors_embedded: list[str] = field(default_factory=list)
    entries_added: list[str] = field(default_factory=list)  # vector existed, entry was missing
    entries_removed: list[str] = field(default_factory=list)  # entry existed, vector was missing
    vectors_after: int = 0

    @property
    def was_consistent(self) -> bool:
        return not (self.orphan_vectors_deleted or self.missing_vectors_embedded
                    or self.entries_added or self.entries_removed)


def ensure_active_index(catalog: Catalog, store: VectorStore, spec: IndexSpec) -> VectorCollection:
    """Open the active index for ``spec``; on a fresh catalog, create and activate it.

    Raises IncompatibleIndexError if the active index was built with a different
    embedding/chunking spec: such vectors must not be mixed with new ones.
    """
    active = catalog.active_index()
    if active is None:
        catalog.register_index(spec)
        collection = store.open(spec)
        catalog.activate_index(spec.index_id)
        return collection
    if active.index_id != spec.index_id:
        changed = ", ".join(active.differences(spec)["vector"]) or "spec"
        raise IncompatibleIndexError(
            f"Active index {active.index_id[:16]} differs from the configured one ({changed}); rebuild required."
        )
    return store.open(spec, create=False)


def index_missing_chunks(catalog: Catalog, collection: VectorCollection, embedder: PassageEmbedder) -> list[str]:
    """Embed and store every required chunk that has no vector entry yet."""
    missing = catalog.chunks_missing_from_index(collection.index_id)
    _embed_and_store(catalog, collection, embedder, missing)
    return missing


def remove_vectors(catalog: Catalog, collection: VectorCollection, chunk_shas: Iterable[str]) -> list[str]:
    """Delete vectors of chunks the catalog no longer requires (e.g. after deleting a document)."""
    required = catalog.required_chunk_shas()
    doomed = [sha for sha in dict.fromkeys(chunk_shas) if sha not in required]
    collection.delete(doomed)
    catalog.unmark_indexed(collection.index_id, doomed)
    return doomed


def reconcile(catalog: Catalog, collection: VectorCollection, embedder: PassageEmbedder | None, *,
              lock: AbstractContextManager | None = None,
              checkpoint: Callable[[], None] | None = None) -> ReconcileReport:
    """Bring vectors and index entries in line with the catalog, comparing chunk hashes."""
    with lock or nullcontext():  # the comparison and the quick repairs see one stable state
        required = catalog.required_chunk_shas()
        present = collection.chunk_shas()
        entries = catalog.indexed_chunk_shas(collection.index_id)
        report = ReconcileReport(required=len(required), vectors_before=len(present))

        orphans = sorted(present - required)
        collection.delete(orphans)
        report.orphan_vectors_deleted = orphans

        stale_entries = sorted(entries - present)
        catalog.unmark_indexed(collection.index_id, stale_entries)
        report.entries_removed = stale_entries

        unrecorded = sorted((present & required) - entries)
        catalog.mark_indexed(collection.index_id, unrecorded)
        report.entries_added = unrecorded

        missing = sorted(required - present)
    if missing:
        if embedder is None:
            raise ValueError("Missing vectors found, but no embedder was provided to recompute them.")
        _embed_and_store(catalog, collection, embedder, missing, lock, checkpoint)
    report.missing_vectors_embedded = missing
    report.vectors_after = collection.count()
    return report


def rebuild_index(catalog: Catalog, store: VectorStore, spec: IndexSpec, embedder: PassageEmbedder,
                  *, drop_previous: bool = True, lock: AbstractContextManager | None = None,
                  checkpoint: Callable[[], None] | None = None) -> VectorCollection:
    """Build the index for ``spec`` from catalog text only.

    * Same spec as the active index (e.g. ChromaDB lost or damaged): rebuilt in place.
    * Different spec (new model or chunking): built as a separate collection while the
      old one stays active; only a complete index is activated, then the old one is dropped.
    """
    with lock or nullcontext():
        previous = catalog.active_index()
        in_place = previous is not None and previous.index_id == spec.index_id
        store.drop(spec.collection_name)  # the result must depend on the catalog alone
        if in_place:
            catalog.unmark_indexed(spec.index_id, catalog.indexed_chunk_shas(spec.index_id))
        else:
            if catalog.index_state(spec.index_id) is not None:
                catalog.forget_index(spec.index_id)  # leftover of an interrupted build
            catalog.register_index(spec)
        collection = store.open(spec)
        required = sorted(catalog.required_chunk_shas())
    # Chunks are added only by the (single) worker running this rebuild, so ``required``
    # cannot grow meanwhile; chunks deleted meanwhile are skipped by the per-batch re-check.
    _embed_and_store(catalog, collection, embedder, required, lock, checkpoint)
    with lock or nullcontext():
        if not in_place:
            catalog.activate_index(spec.index_id)
            if drop_previous and previous is not None:
                store.drop(previous.collection_name)
                catalog.forget_index(previous.index_id)
    return collection


def _embed_and_store(catalog: Catalog, collection: VectorCollection, embedder: PassageEmbedder,
                     chunk_shas: Sequence[str], lock: AbstractContextManager | None = None,
                     checkpoint: Callable[[], None] | None = None) -> None:
    for start in range(0, len(chunk_shas), EMBED_BATCH_SIZE):
        if checkpoint is not None:
            checkpoint()
        batch = list(chunk_shas[start : start + EMBED_BATCH_SIZE])
        texts = catalog.get_chunk_texts(batch)
        batch = [sha for sha in batch if sha in texts]  # a chunk may have been removed meanwhile
        if not batch:
            continue
        vectors = embedder.embed_passages([texts[sha] for sha in batch])  # slow part, no lock
        with lock or nullcontext():
            keep = catalog.still_required(batch)  # re-check: a delete may have happened meanwhile
            rows = [i for i, sha in enumerate(batch) if sha in keep]
            if rows:
                shas = [batch[i] for i in rows]
                collection.upsert(shas, vectors[rows])  # 1. vector stored (idempotent)
                catalog.mark_indexed(collection.index_id, shas)  # 2. only then recorded in the catalog
