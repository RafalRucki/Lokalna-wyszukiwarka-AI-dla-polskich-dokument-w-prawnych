"""Local text embeddings with intfloat/multilingual-e5-small on ONNX Runtime.

Runs fully offline: model files are downloaded once, at a pinned revision and
verified by SHA-256, by ``download_model``; loading never touches the network.
Document text therefore never leaves the machine.

E5 requirements (model card): every input starts with "query: " or "passage: ",
token embeddings are mean-pooled over the attention mask, then L2-normalised.
Inputs longer than the model limit are rejected, never silently truncated.
"""

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from app.chunking import Chunk

MODEL_REPO = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"  # pinned commit, checked 2026-11-22
MODEL_LICENSE = "MIT"
EMBEDDING_DIMENSION = 384
MAX_TOKENS = 512  # max_position_embeddings / max_seq_length of the model, special tokens included

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# fp32 ONNX export published in the model repository; the O4 variant targets GPU (fp16)
# and the qint8 variant is quantised for Intel AVX-512 VNNI, which Apple M1 does not have.
MODEL_FILES: Mapping[str, str] = {
    "onnx/model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "onnx/tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}

DEFAULT_CACHE_DIR = Path("data/models")  # excluded from Git by .gitignore (data/*)
DEFAULT_BATCH_SIZE = 16

EMBEDDING_CACHE_DIR_ENV = "EMBEDDING_CACHE_DIR"
EMBEDDING_BATCH_SIZE_ENV = "EMBEDDING_BATCH_SIZE"
EMBEDDING_THREADS_ENV = "EMBEDDING_THREADS"


class EmbeddingModelNotFoundError(RuntimeError):
    """Model files are missing locally; run ``download_model`` first."""


class EmbeddingInputTooLongError(ValueError):
    """An input exceeds the model's token limit and would otherwise be truncated."""

    def __init__(self, index: int, token_count: int, limit: int) -> None:
        super().__init__(
            f"Input {index} has {token_count} tokens (with prefix and special tokens); "
            f"the model accepts at most {limit}."
        )
        self.index = index
        self.token_count = token_count
        self.limit = limit


@dataclass(frozen=True)
class EmbeddingConfig:
    cache_dir: Path = DEFAULT_CACHE_DIR
    batch_size: int = DEFAULT_BATCH_SIZE
    num_threads: int | None = None  # None: ONNX Runtime default (all cores)

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError("num_threads must be at least 1")

    @property
    def model_dir(self) -> Path:
        return snapshot_dir(self.cache_dir)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "EmbeddingConfig":
        environ = os.environ if environ is None else environ
        cache_dir = environ.get(EMBEDDING_CACHE_DIR_ENV, "").strip()
        threads = _read_int(environ, EMBEDDING_THREADS_ENV)
        return cls(
            cache_dir=Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR,
            batch_size=_read_int(environ, EMBEDDING_BATCH_SIZE_ENV) or DEFAULT_BATCH_SIZE,
            num_threads=threads,
        )


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: Chunk
    embedding: np.ndarray  # float32, shape (EMBEDDING_DIMENSION,), unit length


def snapshot_dir(cache_dir: Path) -> Path:
    """Directory of the pinned model revision inside a Hugging Face cache."""
    return cache_dir / f"models--{MODEL_REPO.replace('/', '--')}" / "snapshots" / MODEL_REVISION


def download_model(cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    """Download the pinned model files once and verify their SHA-256. Needs network access."""
    from huggingface_hub import hf_hub_download

    for filename in MODEL_FILES:
        hf_hub_download(MODEL_REPO, filename, revision=MODEL_REVISION, cache_dir=str(cache_dir))
    verify_model_files(cache_dir)
    return snapshot_dir(cache_dir)


def verify_model_files(cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
    """Check that every model file exists and matches its pinned SHA-256."""
    base = snapshot_dir(cache_dir)
    for filename, expected in MODEL_FILES.items():
        path = base / filename
        if not path.is_file():
            raise EmbeddingModelNotFoundError(
                f"Missing model file {path}. Run app.embeddings.download_model() once."
            )
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise EmbeddingModelNotFoundError(f"Model file {path} does not match its pinned SHA-256.")


class E5Embedder:
    """Embeds passages and queries; load once and reuse (loading takes about a second)."""

    def __init__(self, config: EmbeddingConfig | None = None, *, verify: bool = True) -> None:
        self.config = config or EmbeddingConfig()
        if verify:
            verify_model_files(self.config.cache_dir)
        model_dir = self.config.model_dir

        self._tokenizer = Tokenizer.from_file(str(model_dir / "onnx" / "tokenizer.json"))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        pad_id = self._tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise EmbeddingModelNotFoundError("Tokenizer has no <pad> token.")
        self._pad_id = pad_id

        options = ort.SessionOptions()
        if self.config.num_threads is not None:
            options.intra_op_num_threads = self.config.num_threads
        self._session = ort.InferenceSession(
            str(model_dir / "onnx" / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def count_tokens(self, text: str, *, query: bool = False) -> int:
        """Tokens the model will see for ``text``: prefix and special tokens included."""
        prefix = QUERY_PREFIX if query else PASSAGE_PREFIX
        return len(self._tokenizer.encode(prefix + text).ids)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Embeddings of document passages, shape ``(len(texts), EMBEDDING_DIMENSION)``."""
        _reject_empty(texts)
        return self._embed([PASSAGE_PREFIX + text for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        """Embedding of a search query, shape ``(EMBEDDING_DIMENSION,)``."""
        _reject_empty([text])
        return self._embed([QUERY_PREFIX + text])[0]

    def embed_chunks(self, chunks: Sequence[Chunk]) -> list[EmbeddedChunk]:
        """Embed C1 chunks; metadata is kept unchanged alongside each vector."""
        vectors = self.embed_passages([chunk.text for chunk in chunks])
        return [EmbeddedChunk(chunk=chunk, embedding=vector) for chunk, vector in zip(chunks, vectors)]

    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

        encodings = self._tokenizer.encode_batch(texts)
        # Validate everything before any work, so a too-long input fails fast and nothing is cut.
        for index, encoding in enumerate(encodings):
            if len(encoding.ids) > MAX_TOKENS:
                raise EmbeddingInputTooLongError(index, len(encoding.ids), MAX_TOKENS)

        output = np.empty((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
        # Batching similar lengths together keeps padding (wasted computation) low.
        order = sorted(range(len(encodings)), key=lambda i: len(encodings[i].ids))
        for batch_start in range(0, len(order), self.config.batch_size):
            batch = order[batch_start : batch_start + self.config.batch_size]
            output[batch] = self._run_batch([encodings[i].ids for i in batch])
        return output

    def _run_batch(self, token_ids: list[list[int]]) -> np.ndarray:
        width = max(len(ids) for ids in token_ids)
        input_ids = np.full((len(token_ids), width), self._pad_id, dtype=np.int64)
        attention_mask = np.zeros((len(token_ids), width), dtype=np.int64)
        for row, ids in enumerate(token_ids):
            input_ids[row, : len(ids)] = ids
            attention_mask[row, : len(ids)] = 1

        (hidden,) = self._session.run(
            ["last_hidden_state"],
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": np.zeros_like(input_ids),
            },
        )
        # Mean pooling over real tokens only (padding excluded), then L2 normalisation.
        mask = attention_mask[:, :, None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norms, 1e-12, None)).astype(np.float32)


def _reject_empty(texts: Sequence[str]) -> None:
    # Checked before the prefix is added, which would otherwise make any input non-empty.
    for index, text in enumerate(texts):
        if not text.strip():
            raise ValueError(f"Input {index} is empty; there is nothing to embed.")


def _read_int(environ: Mapping[str, str], name: str) -> int | None:
    raw = environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
