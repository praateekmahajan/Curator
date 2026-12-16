# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Forge's sequential weighted pruning ("soft" SemDedup), replayed over a stored neighbour graph.

Forge (Poolside's ``removals_sequential_weighted``), per cluster:
  1. an edge joins two docs whose cosine is above the lowest band threshold; its weight is the weight of the
     highest band it clears (strict ``>``), one band per edge;
  2. a doc's score is the sum of the weights of all its edges;
  3. docs are visited in order; a doc whose current score is >= ``drop_score`` is removed, and its weight is
     subtracted from each neighbour visited after it.

``weighted_removals`` applies exactly this rule to any edge list and visit order (``ordered_graph``, built once),
so one neighbour graph (``PairwiseStage(top_k=...)``) can be replayed for many band settings. Forge compares all pairs of a cluster (or
of its random 50k shards); the A4 worker keeps each doc's top-M neighbours, which is the edge list given here.
"""

from dataclasses import dataclass

import numba
import numpy as np


@dataclass(frozen=True)
class WeightedPruningConfig:
    """Bands as descending ``(threshold, weight)`` pairs, e.g. Forge's ``((0.98, 10), (0.95, 7), (0.92, 3))``.

    Weights are integers, as in Forge's worker; scale fractional weights and ``drop_score`` together (A4's
    10 / 7 / 1.5 with drop 10 is ``((t1, 20), (t2, 14), (t3, 3))`` with drop 20).
    ``max_weak_edges`` (not in Forge or A4; None = off): count at most this many edges of the lowest band per doc,
    so weak edges alone cannot reach ``drop_score``.
    """

    rules: tuple[tuple[float, int], ...] = ((0.98, 10), (0.95, 7), (0.92, 3))
    drop_score: int = 10
    max_weak_edges: int | None = None

    def __post_init__(self) -> None:
        thresholds = [t for t, _ in self.rules]
        if not self.rules or any(a <= b for a, b in zip(thresholds, thresholds[1:])):
            msg = "rules must be non-empty with strictly descending thresholds"
            raise ValueError(msg)
        if any(isinstance(w, bool) or not isinstance(w, int) or w <= 0 for _, w in self.rules):
            msg = "rule weights must be positive integers"
            raise ValueError(msg)
        if isinstance(self.drop_score, bool) or not isinstance(self.drop_score, int) or self.drop_score <= 0:
            msg = "drop_score must be a positive integer"
            raise ValueError(msg)
        if self.max_weak_edges is not None and self.max_weak_edges < 0:
            msg = "max_weak_edges must be None or >= 0"
            raise ValueError(msg)


def unique_edges(
    a: np.ndarray, b: np.ndarray, similarity: np.ndarray, num_nodes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One row per unordered pair (``a < b``), keeping its highest similarity; self-pairs are dropped.

    Top-k lists hold an edge once per direction (and once per cluster that compares the pair); Forge counts it once.
    """
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = lo != hi
    key = lo[keep] * num_nodes + hi[keep]
    similarity = np.asarray(similarity, np.float32)[keep]
    order = np.lexsort((-similarity, key))
    key, similarity = key[order], similarity[order]
    first = np.ones(len(key), dtype=bool)
    first[1:] = key[1:] != key[:-1]
    key, similarity = key[first], similarity[first]
    return key // num_nodes, key % num_nodes, similarity


def edge_weights(similarity: np.ndarray, config: WeightedPruningConfig) -> np.ndarray:
    """Weight of the highest band each similarity clears (strict ``>``), 0 below the lowest band."""
    weights = np.zeros(len(similarity), dtype=np.int32)
    for threshold, weight in reversed(config.rules):  # low to high: the highest band cleared wins
        weights[similarity > threshold] = weight
    return weights


@numba.njit(cache=True)
def _decide(visit, offsets, late, weight, weak, score, weak_count, max_weak, weak_weight, drop_score):  # noqa: ANN001, ANN202, PLR0913
    removed = np.zeros(len(score), dtype=np.bool_)
    for i in visit:
        current = score[i]
        if max_weak >= 0:
            current += min(weak_count[i], max_weak) * weak_weight
        if current < drop_score:
            continue
        removed[i] = True
        for e in range(offsets[i], offsets[i + 1]):
            if max_weak >= 0 and weak[e]:
                weak_count[late[e]] -= 1
            else:
                score[late[e]] -= weight[e]
    return removed


@dataclass(frozen=True)
class OrderedGraph:
    """Edges grouped by their earlier-visited end, built once per edge set and visit order (see ``ordered_graph``)."""

    visit: np.ndarray  # nodes in visit order
    offsets: np.ndarray  # edges of node i: [offsets[i], offsets[i + 1])
    early: np.ndarray  # the end visited first (grouped)
    late: np.ndarray  # the other end
    similarity: np.ndarray


def ordered_graph(a: np.ndarray, b: np.ndarray, similarity: np.ndarray, visit_rank: np.ndarray) -> OrderedGraph:
    """``a, b, similarity``: unique undirected edges (see ``unique_edges``). ``visit_rank[i]``: node i's position in
    the visit order (all distinct). The node visited first is the first candidate for removal, so put the copies
    to keep last; Forge's row order is ``visit_rank = arange(n)``.
    """
    num_nodes = len(visit_rank)
    a, b = np.asarray(a), np.asarray(b)
    a_first = visit_rank[a] < visit_rank[b]
    early, late = np.where(a_first, a, b), np.where(a_first, b, a)
    order = np.argsort(early, kind="stable")
    offsets = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(early, minlength=num_nodes), out=offsets[1:])
    return OrderedGraph(
        np.argsort(visit_rank, kind="stable"), offsets, early[order], late[order], np.asarray(similarity)[order]
    )


def weighted_removals(graph: OrderedGraph, config: WeightedPruningConfig) -> np.ndarray:
    """Removal mask over the graph's nodes under Forge's sequential weighted rule with ``config``'s bands."""
    num_nodes = len(graph.visit)
    weights = edge_weights(graph.similarity, config)
    weak_weight = config.rules[-1][1]
    if config.max_weak_edges is None:
        weak = np.zeros(len(weights), dtype=bool)
    elif weak_weight in [w for _, w in config.rules[:-1]]:
        msg = "max_weak_edges needs the lowest band's weight to differ from the other bands'"
        raise ValueError(msg)
    else:
        weak = weights == weak_weight
    strong = np.where(weak, 0, weights)  # weak edges are counted separately when capped
    score = np.bincount(graph.early, weights=strong, minlength=num_nodes)
    score += np.bincount(graph.late, weights=strong, minlength=num_nodes)
    weak_count = np.bincount(graph.early[weak], minlength=num_nodes) + np.bincount(graph.late[weak], minlength=num_nodes)
    return _decide(
        graph.visit,
        graph.offsets,
        graph.late,
        weights,
        weak,
        score.astype(np.int64),
        weak_count.astype(np.int64),
        -1 if config.max_weak_edges is None else config.max_weak_edges,
        weak_weight,
        config.drop_score,
    )
