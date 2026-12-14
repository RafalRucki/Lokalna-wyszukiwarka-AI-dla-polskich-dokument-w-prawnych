"""Local ChromaDB vector index, derived from the SQLite catalog.

One collection per ``index_id``. Every vector id is ``"{index_id}:{chunk_sha256}"``,
so ids are deterministic, a vector can never be attributed to another index, and
upserting or deleting the same chunk twice is harmless. Vectors carry no document
data: all locations and document links live in the catalog.

ChromaDB's ``get_or_create_collection`` silently returns an existing collection with
its old metadata, so compatibility is checked here, not delegated to ChromaDB.
"""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.index_spec import IndexSpec

COLLECTION_FORMAT = 1
_PAGE_SIZE = 1000
_NORM_TOLERANCE = 1e-3


class VectorIndexError(Exception):
    pass


class IncompatibleIndexError(VectorIndexError):
    """A collection exists but belongs to another model, version or chunking setup."""


class InvalidVectorError(VectorIndexError):
    pass


class VectorIndexMissingError(VectorIndexError):
    """The catalog has an active index but its collection is gone; rebuild it from the catalog."""


@dataclass(frozen=True)
class VectorHit:
    chunk_sha256: str
    distance: float  # cosine distance: 0 = identical direction


def vector_id(index_id: str, chunk_sha256: str) -> str:
    return f"{index_id}:{chunk_sha256}"


def chunk_sha_from_id(index_id: str, identifier: str) -> str:
    prefix, _, sha = identifier.partition(":")
    if prefix != index_id or len(sha) != 64:
        raise IncompatibleIndexError(f"Vector id {identifier!r} does not belong to index {index_id[:16]}.")
    return sha


class VectorStore:
    """Owns the local ChromaDB client; telemetry is disabled and nothing is downloaded."""

    def __init__(self, path: Path) -> None:
        import chromadb
        from chromadb.config import Settings

        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.path), settings=Settings(anonymized_telemetry=False, allow_reset=False)
        )

    def open(self, spec: IndexSpec, *, create: bool = True) -> "VectorCollection":
        """Open the collection of ``spec``; refuses a collection created for anything else."""
        name = spec.collection_name
        existing = {c.name for c in self._client.list_collections()}
        if name not in existing:
            if not create:
                raise VectorIndexMissingError(f"Collection {name} does not exist; rebuild it from the catalog.")
            collection = self._client.create_collection(
                name,
                embedding_function=None,
                metadata={"index_id": spec.index_id, "format": COLLECTION_FORMAT, "spec_json": spec.to_json()},
                configuration={"hnsw": {"space": spec.vector["distance"]}},
            )
        else:
            collection = self._client.get_collection(name, embedding_function=None)
        metadata = collection.metadata or {}
        if metadata.get("index_id") != spec.index_id or metadata.get("format") != COLLECTION_FORMAT:
            raise IncompatibleIndexError(
                f"Collection {name} was created for index {str(metadata.get('index_id'))[:16]}, "
                f"not {spec.index_id[:16]}; rebuild the index instead of mixing vectors."
            )
        return VectorCollection(collection, spec)

    def close(self) -> None:
        """Release the client. ChromaDB shares one connection per path within a process,
        so the store must be closed before its directory is removed or rebuilt."""
        self._client.close()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def collection_names(self) -> set[str]:
        return {c.name for c in self._client.list_collections()}

    def drop(self, collection_name: str) -> bool:
        """Delete a collection; returns False if it did not exist (idempotent)."""
        if collection_name not in self.collection_names():
            return False
        self._client.delete_collection(collection_name)
        return True


class VectorCollection:
    def __init__(self, collection, spec: IndexSpec) -> None:
        self._collection = collection
        self.spec = spec
        self.index_id = spec.index_id
        self.dimension = int(spec.vector["embedding"]["dimension"])
        self._normalized = spec.vector["embedding"]["normalization"] == "l2"

    def upsert(self, chunk_shas: Sequence[str], vectors: np.ndarray) -> None:
        """Insert or replace vectors (idempotent: same chunk -> same id)."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(chunk_shas) != len(vectors):
            raise InvalidVectorError("Number of chunk hashes and vectors differ.")
        if len(chunk_shas) == 0:
            return
        self._validate(vectors)
        if len(set(chunk_shas)) != len(chunk_shas):
            raise InvalidVectorError("Duplicate chunk hashes in one upsert.")
        self._collection.upsert(
            ids=[vector_id(self.index_id, sha) for sha in chunk_shas],
            embeddings=vectors.tolist(),
            metadatas=[{"chunk_sha256": sha} for sha in chunk_shas],
        )

    def delete(self, chunk_shas: Iterable[str]) -> None:
        """Delete vectors; ids that do not exist are ignored (idempotent)."""
        ids = [vector_id(self.index_id, sha) for sha in dict.fromkeys(chunk_shas)]
        for start in range(0, len(ids), _PAGE_SIZE):
            self._collection.delete(ids=ids[start : start + _PAGE_SIZE])

    def chunk_shas(self) -> set[str]:
        """Every chunk hash that has a vector here (all ids are checked to belong to this index)."""
        return {chunk_sha_from_id(self.index_id, identifier) for identifier in self._ids()}

    def count(self) -> int:
        return self._collection.count()

    def query(self, vector: np.ndarray, n_results: int) -> list[VectorHit]:
        vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        self._validate(vector)
        total = self.count()
        if total == 0 or n_results <= 0:
            return []
        result = self._collection.query(
            query_embeddings=vector.tolist(), n_results=min(n_results, total), include=["distances"]
        )
        return [VectorHit(chunk_sha_from_id(self.index_id, i), float(d))
                for i, d in zip(result["ids"][0], result["distances"][0])]

    def existing(self, chunk_shas: Sequence[str]) -> set[str]:
        """Which of the given chunks already have a vector here."""
        found: set[str] = set()
        shas = list(dict.fromkeys(chunk_shas))
        for start in range(0, len(shas), _PAGE_SIZE):
            ids = [vector_id(self.index_id, s) for s in shas[start : start + _PAGE_SIZE]]
            found |= {chunk_sha_from_id(self.index_id, i) for i in self._collection.get(ids=ids, include=[])["ids"]}
        return found

    def get_vectors(self, chunk_shas: Sequence[str]) -> dict[str, np.ndarray]:
        result = self._collection.get(ids=[vector_id(self.index_id, s) for s in chunk_shas], include=["embeddings"])
        return {chunk_sha_from_id(self.index_id, i): np.asarray(e, dtype=np.float32)
                for i, e in zip(result["ids"], result["embeddings"])}

    def _ids(self) -> Iterator[str]:
        offset = 0
        while True:
            page = self._collection.get(include=[], limit=_PAGE_SIZE, offset=offset)["ids"]
            yield from page
            if len(page) < _PAGE_SIZE:
                return
            offset += len(page)

    def _validate(self, vectors: np.ndarray) -> None:
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise InvalidVectorError(f"Expected vectors of dimension {self.dimension}, got shape {vectors.shape}.")
        if not np.isfinite(vectors).all():
            raise InvalidVectorError("Vectors contain NaN or infinite values.")
        if self._normalized:
            norms = np.linalg.norm(vectors, axis=1)
            if np.abs(norms - 1.0).max() > _NORM_TOLERANCE:
                raise InvalidVectorError(
                    f"Vectors are not L2-normalised as the index spec requires (norm {float(norms.min()):.4f}"
                    f"–{float(norms.max()):.4f})."
                )

