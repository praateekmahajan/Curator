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

"""Soft SemDedup, step 2 (CPU): replay Forge's weighted rule over soft_edges.py's graph for every band config.

Arms (same edges file, same rule, see nemo_curator/stages/deduplication/semantic/weighted.py):
  a3  home-cluster edges only (via_probe False), hashed visit order as the A4 worker
      (rank = (id * 0x9E3779B97F4A7C15) ^ 0xA4A4A4A4, lowest rank visited, i.e. removable, first; same hash on our
      ids, so the same kind of pseudo-random order, not doc-for-doc the A4 run's)
  a4  all edges (home + 3-probe clusters), visited in reverse of A1's keep order
      (ldec, snapshot, char_len descending, id ascending is kept first, so it is visited last)

Clusters are replayed independently (one edge file each, in parallel), each in the global visit order restricted to
its docs. A3: a doc's home edges all lie in its one home cluster, so this equals one replay of the whole graph. A4: a
doc compared in several clusters (home + probes) is removed if any of them removes it, as A1 treats probe copies.

Writes <out>/<arm>/sweep.csv (one row per config: docs and token shares removed, removed-token share of long docs,
token share removed per quality bucket) and, for each --write config, <out>/<arm>/<config>/removed_ids/
(id, doc_id, quality_bucket).

    python soft_replay.py --sample <sample> [--arms a3 a4] [--configs soft_configs.json] [--write r0.400 ...]
"""

import argparse
import glob
import json
import multiprocessing
import os

import numpy as np
import pandas as pd
from pick_threshold import NAMES, read_columns, write_parts

from nemo_curator.stages.deduplication.semantic.weighted import (
    WeightedPruningConfig,
    ordered_graph,
    unique_edges,
    weighted_removals,
)


def visit_rank(arm: str, docs: dict[str, np.ndarray]) -> np.ndarray:
    """Position of each doc (row = id) in the arm's visit order."""
    ids = docs["id"]
    if arm == "a3":
        key = (ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(0xA4A4A4A4)
        order = np.argsort(key, kind="stable")
    else:
        order = np.lexsort((-ids, docs["char_len"], docs["snapshot"], docs["ldec"]))
    rank = np.empty(len(ids), dtype=np.int64)
    rank[order] = np.arange(len(ids))
    return rank


RANK: dict[str, np.ndarray] = {}  # arm -> visit_rank; set before the worker pool forks (shared, read-only)
CONFIGS: dict[str, WeightedPruningConfig] = {}


def replay_cluster(path: str) -> dict[str, dict[str, np.ndarray]]:
    """Removed ids (int32) of one cluster's edge file, per arm and config."""
    edges = read_columns([path], ["id", "neighbor_id", "cosine_sim_score", "via_probe"])
    for c in ("id", "neighbor_id"):
        edges[c] = edges[c].astype(np.int32)  # ids < 2**31 (checked in main)
    local = np.empty(len(next(iter(RANK.values()))), dtype=np.int32)  # id -> the cluster's node 0..n-1
    out = {}
    for arm, rank in RANK.items():
        keep = ~edges["via_probe"] if arm == "a3" else slice(None)
        a, b = edges["id"][keep], edges["neighbor_id"][keep]
        nodes = np.unique(np.concatenate([a, b]))
        nodes = nodes[np.argsort(rank[nodes])]  # numbered in visit order: the replay streams through its arrays
        local[nodes] = np.arange(len(nodes), dtype=np.int32)
        a, b, sim = unique_edges(local[a], local[b], edges["cosine_sim_score"][keep], len(nodes))
        graph = ordered_graph(a.astype(np.int32), b.astype(np.int32), sim, np.arange(len(nodes)))
        del a, b, sim
        out[arm] = {name: nodes[weighted_removals(graph, c)].astype(np.int32) for name, c in CONFIGS.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--edges", help="default <sample>/soft/edges")
    parser.add_argument("--out", help="default <sample>/soft")
    parser.add_argument("--configs", default=os.path.join(os.path.dirname(__file__), "soft_configs.json"))
    parser.add_argument("--arms", nargs="+", default=["a3", "a4"], choices=["a3", "a4"])
    parser.add_argument("--write", nargs="*", default=[], help="configs whose removed ids to write")
    parser.add_argument("--floor", type=float, default=0.93, help="soft_edges.py --floor the edges were built with")
    parser.add_argument(
        "--workers", type=int, default=8, help="clusters replayed at once; the largest (~1B edges) peak at ~100 GB each"
    )
    args = parser.parse_args()
    out = args.out or f"{args.sample}/soft"
    with open(args.configs) as f:
        configs = {
            c["name"]: WeightedPruningConfig(
                tuple(map(tuple, c["rules"])), c["drop_score"], c["max_weak_edges"]
            )
            for c in json.load(f)["configs"]
        }
    if low := [n for n, c in configs.items() if c.rules[-1][0] < args.floor]:
        msg = f"configs with a band below the edge floor {args.floor} would miss edges: {low}"
        raise ValueError(msg)
    if unknown := set(args.write) - set(configs):
        msg = f"unknown --write configs: {sorted(unknown)}"
        raise ValueError(msg)

    docs = read_columns(
        sorted(glob.glob(f"{args.sample}/curator_input/*.parquet")),
        ["id", "quality_bucket", "char_len", "ldec", "snapshot"],
    )
    order = np.argsort(docs["id"], kind="stable")
    docs = {c: v[order] for c, v in docs.items()}
    if not np.array_equal(docs["id"], np.arange(len(order))):  # build_subset ids are 0..N-1, so id == row index
        msg = "ids are not 0..N-1"
        raise ValueError(msg)
    num_docs = len(order)
    if num_docs >= 2**31:  # removed ids travel as int32
        msg = f"{num_docs} docs: ids do not fit int32"
        raise ValueError(msg)
    chars = docs["char_len"].astype(np.float64)  # token shares = char shares (fixed chars_per_token)
    bucket = docs["quality_bucket"]
    bucket_chars = np.bincount(bucket, weights=chars, minlength=len(NAMES))

    RANK.update({arm: visit_rank(arm, docs) for arm in args.arms})
    CONFIGS.update(configs)
    files = glob.glob(f"{args.edges or f'{args.sample}/soft/edges'}/**/*.parquet", recursive=True)
    removed = {arm: {name: [] for name in configs} for arm in args.arms}
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:  # largest clusters first: no long tail
        for done, got in enumerate(pool.imap_unordered(replay_cluster, sorted(files, key=os.path.getsize)[::-1]), 1):
            for arm, by_config in got.items():
                for name, ids in by_config.items():
                    removed[arm][name].append(ids)
            if done % 50 == 0 or done == len(files):
                print(f"replayed {done}/{len(files)} clusters", flush=True)
    if args.write:
        doc_id = read_columns(sorted(glob.glob(f"{args.sample}/curator_input/*.parquet")), ["doc_id"])["doc_id"][order]
    for arm in args.arms:
        os.makedirs(f"{out}/{arm}", exist_ok=True)
        rows = []
        for name in configs:
            gone = np.zeros(num_docs, dtype=bool)
            gone[np.concatenate(removed[arm].pop(name))] = True
            removed_chars = chars[gone].sum()
            by_bucket = np.bincount(bucket[gone], weights=chars[gone], minlength=len(NAMES)) / bucket_chars
            rows.append(
                {
                    "config": name,
                    "removed_docs": int(gone.sum()),
                    "removed_doc_share": gone.mean(),
                    "removed_token_share": removed_chars / chars.sum(),
                    "long16k_share_of_removed": chars[gone & (chars > 16_000)].sum() / max(removed_chars, 1),
                    "long50k_share_of_removed": chars[gone & (chars > 50_000)].sum() / max(removed_chars, 1),
                    **{f"{n}_removed_token_share": by_bucket[i] for i, n in enumerate(NAMES)},
                }
            )
            print(json.dumps(rows[-1]), flush=True)
            if name in args.write:
                write_parts(
                    {"id": docs["id"][gone], "doc_id": doc_id[gone], "quality_bucket": bucket[gone]},
                    f"{out}/{arm}/{name}/removed_ids",
                )
        pd.DataFrame(rows).to_csv(f"{out}/{arm}/sweep.csv", index=False)


if __name__ == "__main__":
    main()
