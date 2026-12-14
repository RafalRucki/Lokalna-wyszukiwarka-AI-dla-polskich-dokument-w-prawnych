"""Cross-encoder reranker (MMARCO mMiniLMv2 L12, INT8 ONNX for ARM64), fully offline.

Moved from ``tests/retrieval_rerank_experiment.CrossEncoderReranker`` unchanged in
behaviour: no truncation, no padding, and exactly one query-passage pair per
inference call. Padded batches change the scores depending on what else is in the
batch (measured in C2), so a result must not depend on its neighbours.

Licence: see RAPORT_POSTEPU.md section 12 (MS MARCO terms: status NIEJASNE for
commercial use).
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.embeddings import DEFAULT_CACHE_DIR, EmbeddingConfig
from app.index_spec import RERANKER_SETTINGS

REPO: str = RERANKER_SETTINGS["repo"]
REVISION: str = RERANKER_SETTINGS["revision"]
MODEL_FILE: str = RERANKER_SETTINGS["file"]
CANDIDATES: int = RERANKER_SETTINGS["candidates"]
RESULTS: int = RERANKER_SETTINGS["results"]
MAX_TOKENS = 512  # max_position_embeddings of the model, special tokens included

FILES: Mapping[str, str] = {
    MODEL_FILE: RERANKER_SETTINGS["file_sha256"],
    # SHA-256 published by the Hub (LFS) for the tokenizer of the same revision.
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
}


class RerankerModelNotFoundError(RuntimeError):
    """Reranker files are missing locally or do not match their pinned SHA-256."""


class RerankerInputTooLongError(ValueError):
    def __init__(self, token_count: int) -> None:
        super().__init__(f"Query-passage pair has {token_count} tokens; the reranker accepts {MAX_TOKENS}.")
        self.token_count = token_count


@dataclass(frozen=True)
class RerankerConfig:
    cache_dir: Path = DEFAULT_CACHE_DIR

    @property
    def model_dir(self) -> Path:
        return self.cache_dir / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "RerankerConfig":
        return cls(cache_dir=EmbeddingConfig.from_env(environ).cache_dir)  # one model cache for both


def verify_reranker_files(config: RerankerConfig) -> None:
    for filename, expected in FILES.items():
        path = config.model_dir / filename
        if not path.is_file():
            raise RerankerModelNotFoundError(f"Missing reranker file {path}.")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RerankerModelNotFoundError(f"Reranker file {path} does not match its pinned SHA-256.")


class CrossEncoderReranker:
    def __init__(self, config: RerankerConfig | None = None, *, verify: bool = True) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.config = config or RerankerConfig()
        if verify:
            verify_reranker_files(self.config)
        self.tokenizer = Tokenizer.from_file(str(self.config.model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.session = ort.InferenceSession(str(self.config.model_dir / MODEL_FILE), providers=["CPUExecutionProvider"])

    def pair_tokens(self, query: str, passage: str) -> int:
        return len(self.tokenizer.encode(query, passage).ids)

    def scores(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """Relevance score of each passage; every pair is checked before any inference."""
        encoded = [self.tokenizer.encode(query, passage).ids for passage in passages]
        for ids in encoded:
            if len(ids) > MAX_TOKENS:
                raise RerankerInputTooLongError(len(ids))
        out = np.empty(len(passages), dtype=np.float32)
        for i, ids in enumerate(encoded):
            input_ids = np.array([ids], dtype=np.int64)
            out[i] = self.session.run(None, {"input_ids": input_ids, "attention_mask": np.ones_like(input_ids)})[0][0, 0]
        return out
