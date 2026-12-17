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
token share removed per quality bucket) and, for each --write config, <out>/<arm>/<config>/ in the layout of the A1
lists (pick_threshold.py): kept_ids/ (id, doc_id, quality_bucket), removed_ids/ (id, doc_id, quality_bucket, max_id,
score: the removed doc's most similar kept neighbour and their cosine, else its most similar neighbour; the pair the
removal audit judges) and summary.json; the lists are checked against curator_input before the script returns.

    python soft_replay.py --sample <sample> [--arms a3 a4] [--configs soft_configs.json] [--write r0.400 ...]

On several nodes: run `--shard I N` on node I = 0..N-1 (every N-th cluster by size; removed ids per arm and config
go to <out>/shards/I/), then once `--merge N` (no replay) for sweep.csv and --write.
"""

import argparse
import glob
import itertools
import json
import multiprocessing
import os

import numpy as np
import pandas as pd
from pick_threshold import NAMES, check, read_columns, write_parts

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
WRITE: set[str] = set()


def closest_kept(a: np.ndarray, b: np.ndarray, sim: np.ndarray, gone: np.ndarray) -> tuple[np.ndarray, ...]:
    """Per removed node of undirected edges a-b: its most similar kept neighbour (else most similar one), cosine."""
    src, dst, sim = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([sim, sim])
    m = gone[src]
    src, dst, sim = src[m], dst[m], sim[m]
    order = np.lexsort((dst, -sim, gone[dst], src))  # per removed node: kept first, most similar, lowest id on ties
    src, dst, sim = src[order], dst[order], sim[order]
    first = np.ones(len(src), dtype=bool)
    first[1:] = src[1:] != src[:-1]
    return src[first], dst[first], sim[first]


def replay_cluster(path: str) -> tuple[dict, dict]:
    """Removed ids (int32) of one cluster's edge file per arm and config; and per arm and --write config, (removed
    id, closest kept neighbour id, cosine) from this cluster's edges."""
    edges = read_columns([path], ["id", "neighbor_id", "cosine_sim_score", "via_probe"])
    for c in ("id", "neighbor_id"):
        edges[c] = edges[c].astype(np.int32)  # ids < 2**31 (checked in main)
    local = np.empty(len(next(iter(RANK.values()))), dtype=np.int32)  # id -> the cluster's node 0..n-1
    out, pairs = {}, {}
    for arm, rank in RANK.items():
        keep = ~edges["via_probe"] if arm == "a3" else slice(None)
        a, b = edges["id"][keep], edges["neighbor_id"][keep]
        nodes = np.unique(np.concatenate([a, b]))
        nodes = nodes[np.argsort(rank[nodes])]  # numbered in visit order: the replay streams through its arrays
        local[nodes] = np.arange(len(nodes), dtype=np.int32)
        a, b, sim = unique_edges(local[a], local[b], edges["cosine_sim_score"][keep], len(nodes))
        graph = ordered_graph(a.astype(np.int32), b.astype(np.int32), sim, np.arange(len(nodes)))
        out[arm], pairs[arm] = {}, {}
        for name, config in CONFIGS.items():
            gone = weighted_removals(graph, config)
            out[arm][name] = nodes[gone].astype(np.int32)
            if name in WRITE:
                src, dst, cos = closest_kept(a, b, sim, gone)
                pairs[arm][name] = (nodes[src], nodes[dst], cos)
        del a, b, sim
    return out, pairs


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
    parser.add_argument("--shard", type=int, nargs=2, metavar=("I", "N"), help="replay only shard I of N")
    parser.add_argument("--merge", type=int, metavar="N", help="combine the N shards' removals instead of replaying")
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
    WRITE.update(args.write)
    files = glob.glob(f"{args.edges or f'{args.sample}/soft/edges'}/**/*.parquet", recursive=True)
    files = sorted(files, key=os.path.getsize)[::-1]  # largest clusters first: no long tail
    if args.shard:
        files = files[args.shard[0] :: args.shard[1]]
    removed = {arm: {name: [] for name in configs} for arm in args.arms}
    pairs = {arm: {name: [] for name in args.write} for arm in args.arms}
    if args.merge:
        for arm, name, i in itertools.product(args.arms, configs, range(args.merge)):
            removed[arm][name].append(np.load(f"{out}/shards/{i}/{arm}/{name}.npy"))
            if name in WRITE:
                with np.load(f"{out}/shards/{i}/{arm}/{name}.pairs.npz") as z:
                    pairs[arm][name].append(tuple(z[k] for k in ("id", "max_id", "score")))
    else:
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            for done, (got, got_pairs) in enumerate(pool.imap_unordered(replay_cluster, files), 1):
                for arm, by_config in got.items():
                    for name, ids in by_config.items():
                        removed[arm][name].append(ids)
                    for name, triple in got_pairs[arm].items():
                        pairs[arm][name].append(triple)
                if done % 50 == 0 or done == len(files):
                    print(f"replayed {done}/{len(files)} clusters", flush=True)
    if args.shard:
        for arm, by_config in removed.items():
            os.makedirs(f"{out}/shards/{args.shard[0]}/{arm}", exist_ok=True)
            for name, ids in by_config.items():
                np.save(f"{out}/shards/{args.shard[0]}/{arm}/{name}.npy", np.concatenate([np.empty(0, np.int32), *ids]))
            for name, triples in pairs[arm].items():
                cols = [np.concatenate([np.empty(0, dt), *(t[k] for t in triples)])
                        for k, dt in enumerate((np.int64, np.int64, np.float32))]
                np.savez(f"{out}/shards/{args.shard[0]}/{arm}/{name}.pairs.npz", id=cols[0], max_id=cols[1], score=cols[2])
        return
    if args.write:
        doc_id = read_columns(sorted(glob.glob(f"{args.sample}/curator_input/*.parquet")), ["doc_id"])["doc_id"][order]
    for arm in args.arms:
        os.makedirs(f"{out}/{arm}", exist_ok=True)
        rows = []
        for name in configs:
            gone = np.zeros(num_docs, dtype=bool)
            gone[np.concatenate([np.empty(0, np.int32), *removed[arm].pop(name)])] = True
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
                write_lists(f"{out}/{arm}/{name}", gone, pairs[arm].pop(name), docs, doc_id, rows[-1], configs[name])
        pd.DataFrame(rows).to_csv(f"{out}/{arm}/sweep.csv", index=False)


def write_lists(  # noqa: PLR0913
    path: str, gone: np.ndarray, triples: list, docs: dict, doc_id: np.ndarray, row: dict, config: WeightedPruningConfig
) -> None:
    """kept_ids/, removed_ids/ (with each removed doc's closest kept neighbour) and summary.json, then check them."""
    ids, partner, score = (np.concatenate([np.empty(0, dt), *(t[k] for t in triples)])
                           for k, dt in enumerate((np.int64, np.int64, np.float32)))
    first = np.lexsort((partner, -score, gone[partner], ids))  # removed in several clusters: kept, most similar, lowest id
    ids, partner, score = ids[first], partner[first], score[first]
    one = np.ones(len(ids), dtype=bool)
    one[1:] = ids[1:] != ids[:-1]
    ids, partner, score = ids[one], partner[one], score[one]
    if not np.array_equal(ids, np.flatnonzero(gone)):
        msg = f"{path}: removed docs and their neighbour pairs disagree"
        raise ValueError(msg)
    bucket = docs["quality_bucket"]
    write_parts({"id": docs["id"][~gone], "doc_id": doc_id[~gone], "quality_bucket": bucket[~gone]}, f"{path}/kept_ids")
    write_parts(
        {"id": ids, "doc_id": doc_id[ids], "quality_bucket": bucket[ids], "max_id": partner.astype(np.int64),
         "score": score.astype(np.float32)},
        f"{path}/removed_ids",
    )
    check(path, doc_id, bucket, gone)
    with open(f"{path}/summary.json", "w") as f:
        json.dump({**row, "rules": config.rules, "drop_score": config.drop_score,
                   "max_weak_edges": config.max_weak_edges, "kept_docs": int((~gone).sum()),
                   "removed_with_kept_neighbour": float((~gone[partner]).mean())}, f, indent=1)


if __name__ == "__main__":
    main()
