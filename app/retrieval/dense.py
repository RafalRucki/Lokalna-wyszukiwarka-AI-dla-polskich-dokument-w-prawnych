"""Exact cosine top-K over an in-memory matrix of the indexed vectors (decision 15, C3.6).

ChromaDB stores the vectors (and stays rebuildable from SQLite); queries never use
its HNSW graph, whose results were shown in C3.6 to miss chunks, to change between
builds and after a restart, and to contain unreachable vectors.

Snapshots
---------
A ``VectorSnapshot`` is immutable: readers keep using the one they started with,
while an update builds a new snapshot aside and publishes it by swapping a single
reference. To avoid copying the whole matrix for every upload, a snapshot is a
``base`` matrix (sorted by chunk SHA-256) plus a small sorted ``delta`` of added
rows and a list of ``dead`` base rows. An update copies only the delta and the
dead list; when they grow past ``COMPACT_ROWS`` or a quarter of the base, the next
publish compacts everything into a new base (one full copy, during which the old
and the new matrix exist together).

Determinism
-----------
Scores use ``np.einsum`` (one fixed reduction per row) instead of a BLAS
matrix-vector product, whose rounding depends on the matrix shape: with BLAS the
same row can get a different last bit in a base+delta layout than after a fresh
load. Equal scores are ordered by chunk SHA-256.
"""

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from app.embeddings import EMBEDDING_DIMENSION

NORM_TOLERANCE = 1e-3  # same tolerance as VectorCollection.upsert
COMPACT_ROWS = 2048
WARNING_THRESHOLD = 50_000  # vectors; measured limit for exact search on an M1 8 GB (RAPORT 6.11)
_LOAD_PAGE = 1000

_EMPTY = np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)


class SnapshotError(RuntimeError):
    """Vectors needed by the catalog are missing or invalid in the vector store."""

    def __init__(self, reason: str, detail: str, chunk_shas: Iterable[str] = ()) -> None:
        super().__init__(detail)
        self.reason = reason
        self.chunk_shas = tuple(chunk_shas)


def _frozen(matrix: np.ndarray) -> np.ndarray:
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True)
class VectorSnapshot:
    index_id: str
    generation: tuple  # changes when the index is rebuilt: forces a full reload
    version: int
    base_shas: tuple[str, ...] = ()
    base: np.ndarray = field(default_factory=lambda: _EMPTY)
    dead: frozenset[int] = frozenset()  # base rows no longer searchable
    delta_shas: tuple[str, ...] = ()
    delta: np.ndarray = field(default_factory=lambda: _EMPTY)
    live: frozenset[str] = frozenset()

    def __len__(self) -> int:
        return len(self.live)

    @property
    def matrix_bytes(self) -> int:
        return self.base.nbytes + self.delta.nbytes

    def top_k(self, query: np.ndarray, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        """The ``k`` most similar live chunks: highest cosine first, ties by SHA-256. With ``allowed``
        (a document scope), only those chunks compete: the cut to ``k`` happens after the filter."""
        q = np.ascontiguousarray(query, dtype=np.float32)
        hits = (_best(self.base, self.base_shas, q, k, self.dead, allowed)
                + _best(self.delta, self.delta_shas, q, k, frozenset(), allowed))
        hits.sort(key=lambda hit: (-hit[1], hit[0]))
        return hits[:k]


def _best(matrix: np.ndarray, shas: tuple[str, ...], q: np.ndarray, k: int,
          dead: frozenset[int], allowed: set[str] | None = None) -> list[tuple[str, float]]:
    if not len(shas) or k <= 0:
        return []
    scores = np.einsum("ij,j->i", matrix, q)  # vectors are unit length: dot product = cosine
    if dead:
        scores[np.fromiter(dead, dtype=np.int64, count=len(dead))] = -np.inf
    if allowed is not None:
        scores[~np.fromiter((sha in allowed for sha in shas), dtype=bool, count=len(shas))] = -np.inf
    if len(scores) > k:
        threshold = scores[np.argpartition(-scores, k - 1)[:k]].min()
        rows = np.flatnonzero(scores >= threshold)  # every row tied with the k-th is kept
    else:
        rows = np.arange(len(scores))
    rows = rows[np.isfinite(scores[rows])]
    return [(shas[i], float(scores[i])) for i in rows]


def validate(vectors: dict[str, np.ndarray], expected: Iterable[str]) -> list[str]:
    """Chunks of ``expected`` whose vector is absent, of the wrong size, not finite or not unit length."""
    bad = []
    for sha in expected:
        vector = vectors.get(sha)
        if (vector is None or vector.shape != (EMBEDDING_DIMENSION,) or not np.all(np.isfinite(vector))
                or abs(float(np.linalg.norm(vector)) - 1.0) > NORM_TOLERANCE):
            bad.append(sha)
    return bad


class DenseIndex:
    """Holds the published snapshot and turns catalog changes into new snapshots."""

    def __init__(self) -> None:
        self._snapshot: VectorSnapshot | None = None
        self._lock = threading.Lock()  # one writer; readers never wait
        self.stats = {"publishes": 0, "compactions": 0, "full_loads": 0}

    @property
    def snapshot(self) -> VectorSnapshot | None:
        return self._snapshot

    def sync(self, index_id: str, generation: tuple, searchable: set[str],
             fetch: Callable[[list[str]], dict[str, np.ndarray]],
             still_searchable: Callable[[list[str]], set[str]]) -> VectorSnapshot:
        """Return a snapshot whose live set equals ``searchable`` (the catalog's view).

        ``fetch`` reads vectors from ChromaDB. A required vector that is missing or
        invalid raises SnapshotError, unless the catalog dropped its chunk meanwhile.
        """
        with self._lock:
            current = self._snapshot
            full = current is None or current.index_id != index_id or current.generation != generation
            if not full and current.live == searchable:
                return current
            if full:
                snapshot = self._load(index_id, generation, searchable, fetch, still_searchable,
                                      version=(current.version + 1) if current else 1)
                self.stats["full_loads"] += 1
            else:
                added = sorted(searchable - current.live)
                removed = current.live - searchable
                vectors = self._fetch(added, fetch, still_searchable)
                snapshot = self._apply(current, {s: vectors[s] for s in added if s in vectors}, removed)
            self._snapshot = snapshot  # atomic publish: one reference assignment
            self.stats["publishes"] += 1
            return snapshot

    def drop(self, chunk_shas: set[str]) -> VectorSnapshot | None:
        """Publish a snapshot without these chunks (logical removal; rows freed at compaction)."""
        with self._lock:
            current = self._snapshot
            removed = set(chunk_shas) & current.live if current is not None else set()
            if not removed:
                return current
            self._snapshot = self._apply(current, {}, removed)
            self.stats["publishes"] += 1
            return self._snapshot

    def compact(self) -> VectorSnapshot | None:
        """Rebuild the base without dead rows or delta, if there are any (one full copy)."""
        with self._lock:
            current = self._snapshot
            if current is None or (not current.dead and not current.delta_shas):
                return current
            delta_rows = [current.delta] if current.delta_shas else []
            self._snapshot = self._compact(current, set(current.dead), list(current.delta_shas), delta_rows,
                                           current.live)
            self.stats["publishes"] += 1
            self.stats["compactions"] += 1
            return self._snapshot

    def clear(self) -> None:
        with self._lock:
            self._snapshot = None

    # --- building snapshots -------------------------------------------------------------

    def _fetch(self, shas: list[str], fetch, still_searchable) -> dict[str, np.ndarray]:
        vectors: dict[str, np.ndarray] = {}
        for start in range(0, len(shas), _LOAD_PAGE):
            vectors.update(fetch(shas[start : start + _LOAD_PAGE]))
        bad = validate(vectors, shas)
        if bad:
            really_bad = still_searchable(bad)  # deleted meanwhile: not an inconsistency
            if really_bad:
                raise SnapshotError("vector_index_inconsistent",
                                    f"{len(really_bad)} indexed chunk(s) have no valid vector in ChromaDB.",
                                    sorted(really_bad))
            for sha in bad:
                vectors.pop(sha, None)
        return vectors

    def _load(self, index_id, generation, searchable, fetch, still_searchable, *, version) -> VectorSnapshot:
        """Full load, page by page into one preallocated matrix (no intermediate copy of all vectors)."""
        shas = sorted(searchable)
        base = np.empty((len(shas), EMBEDDING_DIMENSION), dtype=np.float32)
        valid = np.ones(len(shas), dtype=bool)
        for start in range(0, len(shas), _LOAD_PAGE):
            page = shas[start : start + _LOAD_PAGE]
            vectors = self._fetch(page, fetch, still_searchable)  # raises on a real inconsistency
            for offset, sha in enumerate(page):
                if sha in vectors:
                    base[start + offset] = vectors[sha]
                else:
                    valid[start + offset] = False  # its chunk was deleted while loading
        if not valid.all():
            base, shas = base[valid], [s for s, ok in zip(shas, valid) if ok]
        return VectorSnapshot(index_id, generation, version, tuple(shas), _frozen(base), frozenset(),
                              (), _EMPTY, frozenset(shas))

    def _apply(self, current: VectorSnapshot, added: dict[str, np.ndarray], removed: set[str]) -> VectorSnapshot:
        base_row = {sha: i for i, sha in enumerate(current.base_shas)} if removed else {}
        dead = set(current.dead) | {base_row[s] for s in removed if s in base_row}
        keep = [i for i, s in enumerate(current.delta_shas) if s not in removed]
        delta_shas = [current.delta_shas[i] for i in keep] + list(added)
        delta_rows = [current.delta[keep]] if keep else []
        if added:
            delta_rows.append(np.stack(list(added.values())).astype(np.float32))
        live = frozenset((current.live - removed) | set(added))
        if len(delta_shas) + len(dead) > max(COMPACT_ROWS, len(current.base_shas) // 4):
            self.stats["compactions"] += 1
            return self._compact(current, dead, delta_shas, delta_rows, live)
        delta = np.concatenate(delta_rows) if delta_rows else _EMPTY
        order = np.argsort(np.array(delta_shas, dtype=object), kind="stable") if delta_shas else np.arange(0)
        return VectorSnapshot(current.index_id, current.generation, current.version + 1, current.base_shas,
                              current.base, frozenset(dead), tuple(delta_shas[i] for i in order),
                              _frozen(delta[order]) if len(order) else _EMPTY, live)

    def _compact(self, current, dead, delta_shas, delta_rows, live) -> VectorSnapshot:
        rows = [(sha, ("base", i)) for i, sha in enumerate(current.base_shas) if i not in dead]
        delta = np.concatenate(delta_rows) if delta_rows else _EMPTY
        rows += [(sha, ("delta", i)) for i, sha in enumerate(delta_shas)]
        rows.sort(key=lambda row: row[0])
        base = np.empty((len(rows), EMBEDDING_DIMENSION), dtype=np.float32)
        for target, (_, (where, i)) in enumerate(rows):
            base[target] = current.base[i] if where == "base" else delta[i]
        shas = tuple(sha for sha, _ in rows)
        return VectorSnapshot(current.index_id, current.generation, current.version + 1, shas, _frozen(base),
                              frozenset(), (), _EMPTY, live)
