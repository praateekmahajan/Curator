# modality: text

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

import numpy as np
import pytest

from nemo_curator.stages.deduplication.semantic.weighted import (
    WeightedPruningConfig,
    ordered_graph,
    unique_edges,
    weighted_removals,
)


def replay(a, b, s, rank, config):  # noqa: ANN001, ANN201
    return weighted_removals(ordered_graph(a, b, s, rank), config)

FORGE = WeightedPruningConfig()  # 0.98 / 0.95 / 0.92 -> 10 / 7 / 3, drop 10
A4_USER = WeightedPruningConfig(rules=((0.942, 20), (0.902, 14), (0.882, 3)), drop_score=20)  # flags_user, d=-0.038


def forge_reference(emb: np.ndarray, rules: list[tuple[float, int]], drop_score: int) -> np.ndarray:
    """Forge's removals_sequential_weighted (dedup_distributed_asset.py), dense and on the CPU."""
    x = emb.astype(np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    sim = x @ x.T
    np.fill_diagonal(sim, 0.0)
    n = len(x)
    rows, cols = np.nonzero(np.triu(sim > rules[-1][0], k=1))
    vals = sim[rows, cols]
    w = np.full(len(rows), rules[-1][1], dtype=np.int32)
    for thr, wt in reversed(rules[:-1]):
        w[vals > thr] = wt
    scores = (np.bincount(rows, weights=w, minlength=n) + np.bincount(cols, weights=w, minlength=n)).astype(np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n), out=offsets[1:])
    removed = np.zeros(n, dtype=bool)
    for i in range(n):
        if scores[i] < drop_score:
            continue
        removed[i] = True
        scores[cols[offsets[i] : offsets[i + 1]]] -= w[offsets[i] : offsets[i + 1]]
        scores[i] = 0
    return removed


def a4_reference(  # noqa: PLR0913
    ids: np.ndarray, emb: np.ndarray, top_m: int, sim_min: float, bands: list[tuple[float, int]], drop: int, d: float
) -> np.ndarray:
    """Jianxiao's A4 worker (a4_dedup_worker.py v5: neighbours + rule) for one cluster, on the CPU."""
    c = len(emb)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1)
    j = np.argsort(-sim, axis=1, kind="stable")[:, : min(top_m, c - 1)]
    v = np.take_along_axis(sim, j, 1)
    keep = v > sim_min
    a, b, s = np.repeat(np.arange(c), keep.sum(1)), j[keep], v[keep]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * c + hi
    o = np.lexsort((-s, key))
    key, s = key[o], s[o]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    key, s = key[first], s[first]
    a, b = key // c, key % c
    rank = (ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(0xA4A4A4A4)
    w = np.zeros(len(s), np.int64)
    for thr, wt in bands:
        w[s > thr + d] = wt
    m = w > 0
    a, b, w = a[m], b[m], w[m]
    rem = np.zeros(c, bool)
    scores = np.bincount(a, weights=w, minlength=c) + np.bincount(b, weights=w, minlength=c)
    early, late = np.where(rank[a] < rank[b], a, b), np.where(rank[a] < rank[b], b, a)
    o = np.argsort(early, kind="stable")
    early, late, w = early[o], late[o], w[o]
    offs = np.zeros(c + 1, np.int64)
    np.cumsum(np.bincount(early, minlength=c), out=offs[1:])
    cand = np.nonzero(scores >= drop)[0]
    for i in cand[np.argsort(rank[cand])]:
        if scores[i] < drop:
            continue
        rem[i] = True
        np.subtract.at(scores, late[offs[i] : offs[i + 1]], w[offs[i] : offs[i + 1]])
        scores[i] = 0
    return rem


def clustered_embeddings(n: int, dim: int, seed: int) -> np.ndarray:
    """Groups of near-duplicates at assorted distances, so every band is populated."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n // 10, dim))
    x = centres[rng.integers(0, len(centres), n)] + rng.uniform(0.05, 0.35, (n, 1)) * rng.standard_normal((n, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def all_pairs(emb: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)  # exactly as forge_reference
    sim = x @ x.T
    a, b = np.nonzero(np.triu(sim > floor, k=1))
    return a, b, sim[a, b]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("config", [FORGE, A4_USER, WeightedPruningConfig(((0.97, 10), (0.94, 5)), 10)])
def test_matches_forge_on_all_pairs(seed: int, config: WeightedPruningConfig) -> None:
    emb = clustered_embeddings(400, 24, seed)
    expected = forge_reference(emb, list(config.rules), config.drop_score)
    assert 0 < expected.sum() < len(emb)  # the case exercises removal and survival
    a, b, s = all_pairs(emb, config.rules[-1][0])
    got = replay(a, b, s, np.arange(len(emb)), config)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("top_m", [3, 64])
def test_matches_a4_worker(seed: int, top_m: int) -> None:
    emb = clustered_embeddings(300, 16, seed)
    ids = np.random.default_rng(seed).permutation(10**6)[: len(emb)]
    bands, drop, d, sim_min = [(0.92, 3), (0.94, 14), (0.98, 20)], 20, -0.038, 0.86
    expected = a4_reference(ids, emb, top_m, sim_min, bands, drop, d)
    assert 0 < expected.sum() < len(emb)

    # our path: per-row top-M (both directions) -> unique edges -> replay in the worker's hashed order
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1)
    j = np.argsort(-sim, axis=1, kind="stable")[:, :top_m]
    v = np.take_along_axis(sim, j, 1)
    keep = v > sim_min
    a, b, s = unique_edges(np.repeat(np.arange(len(emb)), keep.sum(1)), j[keep], v[keep], len(emb))
    key = (ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(0xA4A4A4A4)
    config = WeightedPruningConfig(tuple((t + d, w) for t, w in reversed(bands)), drop)
    got = replay(a, b, s, np.argsort(np.argsort(key)), config)
    np.testing.assert_array_equal(got, expected)


def test_design_doc_example_order_decides_survivors() -> None:
    # A-B 0.960 (7), A-C 0.958 (7), B-C 0.940 (3): scores A=14, B=10, C=10
    a, b, s = np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([0.960, 0.958, 0.940], dtype=np.float32)
    assert replay(a, b, s, np.array([0, 1, 2]), FORGE).tolist() == [True, False, False]
    assert replay(a, b, s, np.array([1, 0, 2]), FORGE).tolist() == [False, True, False]  # B, A, C


def test_weak_edge_cap() -> None:
    # node 0 has seven weak edges (7 x 3 = 21 >= 20); node 8 has one mid edge and two weak (14 + 3 + 3 = 20)
    a = np.array([0] * 7 + [8, 8, 8])
    b = np.array([1, 2, 3, 4, 5, 6, 7, 9, 10, 11])
    s = np.array([0.89] * 7 + [0.91, 0.89, 0.89], dtype=np.float32)
    rank = np.arange(12)
    assert replay(a, b, s, rank, A4_USER)[[0, 8]].tolist() == [True, True]
    capped = WeightedPruningConfig(A4_USER.rules, A4_USER.drop_score, max_weak_edges=2)
    assert replay(a, b, s, rank, capped)[[0, 8]].tolist() == [False, True]


def test_unique_edges_counts_each_pair_once() -> None:
    a, b, s = unique_edges(np.array([0, 1, 0, 2, 3]), np.array([1, 0, 1, 2, 4]), np.array([0.9, 0.91, 0.9, 1, 0.5]), 5)
    assert list(zip(a.tolist(), b.tolist())) == [(0, 1), (3, 4)]
    np.testing.assert_allclose(s, [0.91, 0.5])


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="descending"):
        WeightedPruningConfig(((0.9, 3), (0.95, 7)))
    with pytest.raises(ValueError, match="positive integers"):
        WeightedPruningConfig(((0.98, 10), (0.95, 1.5)))
