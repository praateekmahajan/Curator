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

Writes <out>/<arm>/sweep.csv (one row per config: docs and token shares removed, removed-token share of long docs,
token share removed per quality bucket) and, for each --write config, <out>/<arm>/<config>/removed_ids/
(id, doc_id, quality_bucket).

    python soft_replay.py --sample <sample> [--arms a3 a4] [--configs soft_configs.json] [--write r0.400 ...]
"""

import argparse
import glob
import json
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--edges", help="default <sample>/soft/edges")
    parser.add_argument("--out", help="default <sample>/soft")
    parser.add_argument("--configs", default=os.path.join(os.path.dirname(__file__), "soft_configs.json"))
    parser.add_argument("--arms", nargs="+", default=["a3", "a4"], choices=["a3", "a4"])
    parser.add_argument("--write", nargs="*", default=[], help="configs whose removed ids to write")
    parser.add_argument("--floor", type=float, default=0.93, help="soft_edges.py --floor the edges were built with")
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
        ["id", "doc_id", "quality_bucket", "char_len", "ldec", "snapshot"],
    )
    order = np.argsort(docs["id"], kind="stable")
    docs = {c: v[order] for c, v in docs.items()}
    if not np.array_equal(docs["id"], np.arange(len(order))):  # build_subset ids are 0..N-1, so id == row index
        msg = "ids are not 0..N-1"
        raise ValueError(msg)
    num_docs = len(order)
    chars = docs["char_len"].astype(np.float64)  # token shares = char shares (fixed chars_per_token)
    bucket = docs["quality_bucket"]
    bucket_chars = np.bincount(bucket, weights=chars, minlength=len(NAMES))

    # ponytail: all edges in memory (21 B/row); per-file dedup first if the full graph outgrows a CPU node.
    edges = read_columns(
        sorted(glob.glob(f"{args.edges or f'{args.sample}/soft/edges'}/**/*.parquet", recursive=True)),
        ["id", "neighbor_id", "cosine_sim_score", "via_probe"],
    )
    for arm in args.arms:
        keep = ~edges["via_probe"] if arm == "a3" else slice(None)
        a, b, sim = unique_edges(edges["id"][keep], edges["neighbor_id"][keep], edges["cosine_sim_score"][keep], num_docs)
        graph = ordered_graph(a, b, sim, visit_rank(arm, docs))
        print(f"{arm}: {len(a)} unique edges, {len(a) / num_docs:.3f} per doc", flush=True)
        os.makedirs(f"{out}/{arm}", exist_ok=True)
        rows = []
        for name, config in configs.items():
            gone = weighted_removals(graph, config)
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
                cols = ["id", "doc_id", "quality_bucket"]
                write_parts({c: docs[c][gone] for c in cols}, f"{out}/{arm}/{name}/removed_ids")
        pd.DataFrame(rows).to_csv(f"{out}/{arm}/sweep.csv", index=False)


if __name__ == "__main__":
    main()
