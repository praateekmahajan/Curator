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

Reads <sample>/curator_input and <sample>/semdedup/pairwise_results; writes <sample>/semdedup_ids/ (--out):
  threshold.json         chosen t; removal curve (docs, tokens) on a 0.0005 grid; tokens and shares per quality bucket
                         before and after removal (the shifted high/mid/low split); new score cutoffs for a 40/30/30
                         split (top 40% / next 30% / last 30% of tokens), within the deduped sample and estimated for
                         the full corpus after dedup (each doc weighted by 1 / its bucket's sampling rate)
  kept_ids/part-*.parquet     id, doc_id, quality_bucket   (docs that stay)
  removed_ids/part-*.parquet  id, doc_id, quality_bucket, score (best match cosine)

    python pick_threshold.py --sample <dir> [--target 0.15] [--out <dir>]

All columns are handled as numpy arrays and written in 50M-row slices. (pyarrow Table.take/filter on the 1.36B-row
id column wrapped int64 values at 2^29 rows (4 GiB), so the first export had id and doc_id = true value mod 2^29.)
The written lists are checked against curator_input before the script returns.
"""

import argparse
import glob
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

NAMES = ["high", "mid", "low"]


def read_columns(files: list[str], columns: list[str]) -> dict[str, np.ndarray]:
    """Columns of all files as numpy arrays, file by file (no multi-GiB arrow arrays)."""
    parts = {c: [] for c in columns}
    for f in files:
        t = pq.read_table(f, columns=columns)
        for c in columns:
            parts[c].append(t[c].to_numpy())
    return {c: np.concatenate(v) for c, v in parts.items()}


def write_parts(cols: dict[str, np.ndarray], path: str, rows: int = 50_000_000) -> None:
    os.makedirs(path, exist_ok=True)
    n = len(next(iter(cols.values())))
    for i, start in enumerate(range(0, n, rows)):
        table = pa.table({c: pa.array(v[start : start + rows]) for c, v in cols.items()})
        pq.write_table(table, f"{path}/part-{i:05d}.parquet")


def check(out: str, doc_id: np.ndarray, bucket: np.ndarray, gone: np.ndarray) -> None:
    """kept + removed ids are exactly 0..N-1 with the right status, doc_id and quality_bucket."""
    seen = np.zeros(len(doc_id), dtype=np.int8)
    for name, removed in (("kept_ids", False), ("removed_ids", True)):
        got = read_columns(sorted(glob.glob(f"{out}/{name}/*.parquet")), ["id", "doc_id", "quality_bucket"])
        i = got["id"]
        assert (gone[i] == removed).all(), f"{name}: wrong status"
        assert np.array_equal(got["doc_id"], doc_id[i]), f"{name}: doc_id mismatch"
        assert np.array_equal(got["quality_bucket"], bucket[i]), f"{name}: quality_bucket mismatch"
        np.add.at(seen, i, 1)
    assert (seen == 1).all(), "ids are not each listed exactly once"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--target", type=float, default=0.15, help="share of tokens to remove")
    parser.add_argument("--out", help="output dir (default <sample>/semdedup_ids)")
    args = parser.parse_args()
    out = args.out or f"{args.sample}/semdedup_ids"
    os.makedirs(out, exist_ok=True)
    with open(f"{args.sample}/summary.json") as f:
        sample_summary = json.load(f)
    chars_per_token = sample_summary["chars_per_token"]
    rates = np.array([b["rate"] for b in sample_summary["buckets"].values()])

    docs = read_columns(
        sorted(glob.glob(f"{args.sample}/curator_input/*.parquet")), ["id", "doc_id", "quality_bucket", "char_len", "score"]
    )
    order = np.argsort(docs["id"], kind="stable")
    docs = {c: v[order] for c, v in docs.items()}
    ids = docs["id"]
    if not np.array_equal(ids, np.arange(len(ids))):  # build_subset ids are 0..N-1, so id == row index
        msg = "ids are not 0..N-1"
        raise ValueError(msg)

    pairs = read_columns(
        sorted(glob.glob(f"{args.sample}/semdedup/pairwise_results/**/*.parquet", recursive=True)),
        ["id", "cosine_sim_score"],
    )
    pid, psc = pairs["id"], pairs["cosine_sim_score"].astype(np.float32)
    del pairs
    best = np.zeros(len(ids), dtype=np.float32)  # no match ahead of it -> never removed
    np.maximum.at(best, pid, psc)

    tokens = docs["char_len"].astype(np.float64) / chars_per_token
    bucket = docs["quality_bucket"]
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
    score = docs["score"].astype(np.float64)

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
    cols = ["id", "doc_id", "quality_bucket"]
    write_parts({c: docs[c][~gone] for c in cols}, f"{out}/kept_ids")
    write_parts({**{c: docs[c][gone] for c in cols}, "score": best[gone]}, f"{out}/removed_ids")
    check(out, docs["doc_id"], bucket, gone)
    print(json.dumps({k: v for k, v in summary.items() if k != "curve"}, indent=1))


if __name__ == "__main__":
    main()
