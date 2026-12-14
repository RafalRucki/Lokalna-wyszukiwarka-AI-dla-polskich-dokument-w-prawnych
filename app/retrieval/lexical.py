"""BM25 over unique chunks, moved from the C2 benchmark tools with unchanged parameters.

Same formula and terms as ``tests/retrieval_model_comparison.BM25`` (k1 = 1.5, b = 0.75,
terms = lowercase 6-character prefixes of the same word pattern). Differences, all
without effect on scores:

* an inverted index (term -> chunk -> frequency), so a query touches only chunks that
  contain one of its terms, and chunks can be added or removed without a full rebuild
  (IDF and the average length are derived from the current counts at query time);
* chunks are keyed by their SHA-256, not by a list position;
* only chunks with a positive score are ranked (score 0 = no query term at all).
  The benchmark ranked every chunk, so zero-score chunks in arbitrary order could fill
  RRF ranks up to the depth of 200; see RAPORT_POSTEPU.md section 6.9 for the effect.
"""

import collections
import math
import re
from collections.abc import Iterable

from app.index_spec import BM25_SETTINGS

K1: float = BM25_SETTINGS["k1"]
B: float = BM25_SETTINGS["b"]
PREFIX_LENGTH: int = BM25_SETTINGS["prefix_length"]

_WORD = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[^\W\d_]+", re.UNICODE)


def terms(text: str) -> list[str]:
    """Lowercase prefixes of words and numbers (a crude, language-agnostic stemmer)."""
    return [word.lower()[:PREFIX_LENGTH] for word in _WORD.findall(text)]


class BM25Index:
    def __init__(self) -> None:
        self._postings: dict[str, dict[str, int]] = {}
        self._terms_of: dict[str, tuple[str, ...]] = {}  # chunk -> its distinct terms (for removal)
        self._length: dict[str, int] = {}
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._length)

    def __contains__(self, chunk_sha256: str) -> bool:
        return chunk_sha256 in self._length

    @property
    def chunk_shas(self) -> set[str]:
        return set(self._length)

    def add(self, chunk_sha256: str, text: str) -> None:
        if chunk_sha256 in self._length:
            return
        counts = collections.Counter(terms(text))
        for term, count in counts.items():
            self._postings.setdefault(term, {})[chunk_sha256] = count
        self._terms_of[chunk_sha256] = tuple(counts)
        length = sum(counts.values())
        self._length[chunk_sha256] = length
        self._total_length += length

    def remove(self, chunk_sha256: str) -> None:
        if chunk_sha256 not in self._length:
            return
        for term in self._terms_of.pop(chunk_sha256):
            posting = self._postings[term]
            del posting[chunk_sha256]
            if not posting:
                del self._postings[term]
        self._total_length -= self._length.pop(chunk_sha256)

    def update(self, add: Iterable[tuple[str, str]] = (), remove: Iterable[str] = ()) -> None:
        for sha in remove:
            self.remove(sha)
        for sha, text in add:
            self.add(sha, text)

    def scores(self, query: str) -> dict[str, float]:
        """BM25 score of every chunk containing at least one query term."""
        n = len(self._length)
        if n == 0:
            return {}
        average = self._total_length / n
        out: dict[str, float] = collections.defaultdict(float)
        for term in sorted(set(terms(query))):  # fixed order: identical sums on every run
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for sha, tf in posting.items():
                norm = K1 * (1 - B + B * self._length[sha] / average)
                out[sha] += idf * tf * (K1 + 1) / (tf + norm)
        return dict(out)

    def rank(self, query: str, depth: int, allowed: set[str] | None = None) -> list[str]:
        """Best ``depth`` chunks, highest score first; equal scores ordered by chunk hash. With
        ``allowed`` (a document scope), other chunks are dropped before the cut to ``depth``."""
        scored = self.scores(query)
        if allowed is not None:
            scored = {sha: score for sha, score in scored.items() if sha in allowed}
        return sorted(scored, key=lambda sha: (-scored[sha], sha))[:depth]
