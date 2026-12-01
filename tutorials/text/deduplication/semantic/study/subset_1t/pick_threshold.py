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

"""Pick the SemDedup threshold that removes ~--target of the sample's tokens; write kept/removed ids and new splits.

A doc is removed at threshold t iff its best match ahead of it in the keep order (max cosine_sim_score over its probe
clusters in pairwise_results) is >= t; that keeps one doc of every near-duplicate group, as Curator's
IdentifyDuplicatesStage does. Tokens are characters / chars_per_token (summary.json).

Writes <sample>/semdedup/
  threshold.json         chosen t; removal curve (docs, tokens) on a 0.0005 grid; tokens and shares per quality bucket
                         before and after removal (the shifted high/mid/low split); new score cutoffs for a 40/30/30
                         split (top 40% / next 30% / last 30% of tokens), within the deduped sample and estimated for
                         the full corpus after dedup (each doc weighted by 1 / its bucket's sampling rate)
  kept_ids/part-*.parquet     id, doc_id, quality_bucket   (docs that stay)
  removed_ids/part-*.parquet  id, doc_id, quality_bucket, score (best match cosine)

    python pick_threshold.py --sample <dir> [--target 0.15]
"""

import argparse
import glob
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

NAMES = ["high", "mid", "low"]


def write_parts(table: pa.Table, path: str, rows: int = 50_000_000) -> None:
    os.makedirs(path, exist_ok=True)
    for i, start in enumerate(range(0, table.num_rows, rows)):
        pq.write_table(table.slice(start, rows), f"{path}/part-{i:05d}.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--target", type=float, default=0.15, help="share of tokens to remove")
    args = parser.parse_args()
    out = f"{args.sample}/semdedup"
    with open(f"{args.sample}/summary.json") as f:
        sample_summary = json.load(f)
    chars_per_token = sample_summary["chars_per_token"]
    rates = np.array([b["rate"] for b in sample_summary["buckets"].values()])

    docs = ds.dataset(f"{args.sample}/curator_input", format="parquet").to_table(
        columns=["id", "doc_id", "quality_bucket", "char_len", "score"]
    )
    order = np.argsort(docs["id"].to_numpy(), kind="stable")
    docs = docs.take(order)
    ids = docs["id"].to_numpy()
    if not np.array_equal(ids, np.arange(len(ids))):  # build_subset ids are 0..N-1, so id == row index
        msg = "ids are not 0..N-1"
        raise ValueError(msg)

    pairs = ds.dataset(glob.glob(f"{out}/pairwise_results/**/*.parquet", recursive=True), format="parquet")
    pairs = pairs.to_table(columns=["id", "cosine_sim_score"])
    pid, psc = pairs["id"].to_numpy(), pairs["cosine_sim_score"].to_numpy().astype(np.float32)
    best = np.zeros(len(ids), dtype=np.float32)  # no match ahead of it -> never removed
    np.maximum.at(best, pid, psc)

    tokens = docs["char_len"].to_numpy().astype(np.float64) / chars_per_token
    bucket = docs["quality_bucket"].to_numpy()
    grid = np.round(0.90 + 0.0005 * np.arange(201), 4)
    order = np.argsort(best)
    cum_tok = np.concatenate([[0.0], np.cumsum(tokens[order])])
    at = np.searchsorted(best[order], grid, side="left")
    removed_tok = (cum_tok[-1] - cum_tok[at]) / cum_tok[-1]
    removed_doc = (len(ids) - at) / len(ids)
    t = float(grid[np.abs(removed_tok - args.target).argmin()])

    gone = best >= t
    before = np.bincount(bucket, weights=tokens, minlength=3)
    after = np.bincount(bucket[~gone], weights=tokens[~gone], minlength=3)
    score = docs["score"].to_numpy().astype(np.float64)

    def cutoffs(keep: np.ndarray, weight: np.ndarray) -> dict:
        """Scores at which the top 40% / 70% of the (weighted) tokens of `keep` start."""
        o = np.argsort(-score[keep], kind="stable")
        share = np.cumsum((tokens * weight)[keep][o]) / (tokens * weight)[keep].sum()
        top = score[keep][o]
        return {"high": float(top[np.searchsorted(share, 0.4)]), "mid": float(top[np.searchsorted(share, 0.7)])}

    full_weight = 1 / rates[bucket]
    summary = {
        "threshold": t,
        "removed_docs": int(gone.sum()),
        "removed_doc_share": float(gone.mean()),
        "removed_token_share": float(tokens[gone].sum() / tokens.sum()),
        "kept_docs": int((~gone).sum()),
        "kept_tokens": float(tokens[~gone].sum()),
        "split_before": {n: {"tokens": before[i], "share": before[i] / before.sum()} for i, n in enumerate(NAMES)},
        "split_after": {
            n: {"tokens": after[i], "share": after[i] / after.sum(), "removed_share": 1 - after[i] / before[i]}
            for i, n in enumerate(NAMES)
        },
        "cutoffs_40_30_30": {
            "sample_before_dedup": cutoffs(np.ones_like(gone), np.ones(len(ids))),
            "sample_after_dedup": cutoffs(~gone, np.ones(len(ids))),
            "full_corpus_before_dedup_est": cutoffs(np.ones_like(gone), full_weight),
            "full_corpus_after_dedup_est": cutoffs(~gone, full_weight),
            "rule": "high: score >= high; mid: mid <= score < high; low: score < mid",
        },
        "curve": [
            {"threshold": float(g), "removed_docs": float(d), "removed_tokens": float(k)}
            for g, d, k in zip(grid, removed_doc, removed_tok, strict=True)
        ],
    }
    with open(f"{out}/threshold.json", "w") as f:
        json.dump(summary, f, indent=1)
    keep_cols = docs.select(["id", "doc_id", "quality_bucket"])
    write_parts(keep_cols.filter(pa.array(~gone)), f"{out}/kept_ids")
    write_parts(keep_cols.filter(pa.array(gone)).append_column("score", pa.array(best[gone])), f"{out}/removed_ids")
    print(json.dumps({k: v for k, v in summary.items() if k != "curve"}, indent=1))


if __name__ == "__main__":
    main()
