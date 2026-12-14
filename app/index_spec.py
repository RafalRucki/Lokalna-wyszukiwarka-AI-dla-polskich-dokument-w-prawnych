"""Specification of a search index, used to keep stored vectors consistent.

Two parts:

* ``vector`` — everything the stored vectors depend on (embedding model, its exact
  files, pooling, normalisation, prefixes, distance, chunking). Its hash is the
  ``index_id``. Vectors from different ``index_id`` values must never be mixed;
  changing any of these settings requires rebuilding the vector index.
* ``retrieval`` — query-time settings (BM25, fusion, reranker). Identified by
  ``retrieval_config_id``; not part of ``index_id``, so changing them does not
  require recomputing embeddings.

Retrieval profiles (C4.4, approved by the owner on 2026-11-26 after C4.3):

* ``k2`` (default) — the validated configuration K2: the C3 pipeline plus 2 guaranteed
  reranker candidates from the BM25 top and 2 from the dense top (``guard_both_2``) and a
  context header (document title, parties, paragraph heading) added to the text indexed by
  BM25 and to the reranker input (``ctx_all@bm25+ctx_all@rerank``). With a document scope in
  the request it is K6. E5 vectors are unchanged.
* ``c3`` — the previous configuration (stage C3), kept for a controlled rollback; its settings
  are byte-for-byte those of C3, so its ``retrieval_config_id`` is the C3 one.

The profile is chosen with the environment variable ``RETRIEVAL_PROFILE``.
"""

import copy
import os
from collections.abc import Mapping

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from app import chunking, embeddings

SPEC_FORMAT_VERSION = 1

# Query-time retrieval settings fixed in stage C2 (see RAPORT_POSTEPU.md, section 6.5).
BM25_SETTINGS = {"k1": 1.5, "b": 0.75, "terms": "lowercase-prefix", "prefix_length": 6}
FUSION_SETTINGS = {"method": "reciprocal_rank_fusion", "k": 60, "depth": 200}
RERANKER_SETTINGS = {
    "repo": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "revision": "1427fd652930e4ba29e8149678df786c240d8825",
    "file": "onnx/model_qint8_arm64.onnx",
    "file_sha256": "1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4",
    "scoring": "one pair per inference call",
    "candidates": 20,
    "results": 5,
}
C3_RETRIEVAL = {"bm25": BM25_SETTINGS, "fusion": FUSION_SETTINGS, "reranker": RERANKER_SETTINGS}
# Frozen in tests/fixtures/retrieval_c4/c43_frozen.json (variant guard_both_2+ctx_all@bm25+ctx_all@rerank).
K2_RETRIEVAL = {
    **C3_RETRIEVAL,
    "profile": "k2",
    "candidate_guards": {"bm25": 2, "dense": 2},
    "context_header": {"fields": ["title", "parties", "section"], "targets": ["bm25", "reranker"],
                       "rules_version": 1},
    "scope": "optional document_ids, applied before the dense and BM25 depth cut",
}
RETRIEVAL_PROFILES = {"c3": C3_RETRIEVAL, "k2": K2_RETRIEVAL}
DEFAULT_RETRIEVAL_PROFILE = "k2"
RETRIEVAL_PROFILE_ENV = "RETRIEVAL_PROFILE"


def retrieval_profile_from_env(environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    name = environ.get(RETRIEVAL_PROFILE_ENV, "").strip().lower() or DEFAULT_RETRIEVAL_PROFILE
    if name not in RETRIEVAL_PROFILES:
        raise ValueError(f"{RETRIEVAL_PROFILE_ENV}={name!r}: expected one of {sorted(RETRIEVAL_PROFILES)}")
    return name


def profile_of(retrieval: Mapping[str, Any]) -> str | None:
    """Name of the profile whose settings are exactly ``retrieval``, or None."""
    return next((name for name, settings in RETRIEVAL_PROFILES.items() if settings == retrieval), None)


@dataclass(frozen=True)
class IndexSpec:
    vector: dict[str, Any]
    retrieval: dict[str, Any]

    @property
    def index_id(self) -> str:
        return hashlib.sha256(_canonical(self.vector).encode("utf-8")).hexdigest()

    @property
    def retrieval_config_id(self) -> str:
        return hashlib.sha256(_canonical(self.retrieval).encode("utf-8")).hexdigest()

    @property
    def collection_name(self) -> str:
        return f"chunks_{self.index_id[:16]}"

    def to_json(self) -> str:
        return _canonical({"format": SPEC_FORMAT_VERSION, "vector": self.vector, "retrieval": self.retrieval})

    @classmethod
    def from_json(cls, text: str) -> "IndexSpec":
        data = json.loads(text)
        if data.get("format") != SPEC_FORMAT_VERSION:
            raise ValueError(f"Unsupported index spec format: {data.get('format')!r}")
        return cls(vector=data["vector"], retrieval=data["retrieval"])

    def differences(self, other: "IndexSpec") -> dict[str, list[str]]:
        """Changed keys, split into those that invalidate vectors and those that do not."""
        return {
            "vector": _changed_keys(self.vector, other.vector),
            "retrieval": _changed_keys(self.retrieval, other.retrieval),
        }

    def vectors_compatible_with(self, other: "IndexSpec") -> bool:
        return self.index_id == other.index_id


def current_spec(chunking_config: chunking.ChunkingConfig | None = None, retrieval_profile: str | None = None) -> IndexSpec:
    """Specification implied by the code and configuration currently in use."""
    config = chunking_config or chunking.ChunkingConfig()
    vector = {
        "embedding": {
            "repo": embeddings.MODEL_REPO,
            "revision": embeddings.MODEL_REVISION,
            "files_sha256": dict(sorted(embeddings.MODEL_FILES.items())),
            "dimension": embeddings.EMBEDDING_DIMENSION,
            "pooling": "mean",
            "normalization": "l2",
            "query_prefix": embeddings.QUERY_PREFIX,
            "passage_prefix": embeddings.PASSAGE_PREFIX,
            "max_tokens": embeddings.MAX_TOKENS,
            "truncation": "never",
        },
        "distance": "cosine",
        "chunking": {
            "algorithm_version": chunking.CHUNKER_VERSION,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "unit": "characters",
            "crosses_pages": False,
        },
    }
    profile = retrieval_profile or retrieval_profile_from_env()
    if profile not in RETRIEVAL_PROFILES:
        raise ValueError(f"Unknown retrieval profile {profile!r}")
    return IndexSpec(vector=vector, retrieval=copy.deepcopy(RETRIEVAL_PROFILES[profile]))


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _changed_keys(left: dict[str, Any], right: dict[str, Any], prefix: str = "") -> list[str]:
    changed = []
    for key in sorted(set(left) | set(right)):
        path = f"{prefix}{key}"
        a, b = left.get(key), right.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            changed += _changed_keys(a, b, f"{path}.")
        elif a != b:
            changed.append(path)
    return changed
