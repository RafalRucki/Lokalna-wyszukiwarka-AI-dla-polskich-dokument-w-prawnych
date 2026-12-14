"""Reciprocal rank fusion, moved from the C2 benchmark tools with unchanged parameters.

Identical to ``tests/retrieval_model_comparison.reciprocal_rank_fusion`` (k = 60,
depth = 200). Ties keep the order in which keys were first seen, so the argument
order matters: the dense ranking is passed first, as in the benchmark.
"""

import collections
from collections.abc import Hashable, Sequence

from app.index_spec import FUSION_SETTINGS

RRF_K: int = FUSION_SETTINGS["k"]
RRF_DEPTH: int = FUSION_SETTINGS["depth"]


def reciprocal_rank_fusion(*rankings: Sequence[Hashable], k: int = RRF_K, depth: int = RRF_DEPTH) -> list:
    return [key for key, _ in fused_scores(*rankings, k=k, depth=depth)]


def fused_scores(*rankings: Sequence[Hashable], k: int = RRF_K, depth: int = RRF_DEPTH) -> list[tuple]:
    """(key, RRF score) pairs, best first."""
    score: dict = collections.defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking[:depth], start=1):
            score[key] += 1 / (k + rank)
    return [(key, score[key]) for key in sorted(score, key=lambda key: -score[key])]
