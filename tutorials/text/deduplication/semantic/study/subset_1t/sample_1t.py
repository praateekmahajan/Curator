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

"""Stratified ~1T-token sample of the 26 English snapshots with a 40/30/30 high/mid/low token mix.

Buckets on the quality score: high >= 0.312, mid >= 0.114, low below. Within each bucket a doc is kept iff
study.hash_sample_mask(doc_id, rate) (same deterministic id hash as the SemDedup study), with
  rate = target tokens of the bucket / tokens of the bucket.
Tokens are estimated from characters, with chars-per-token set so the corpus total is 6.89T tokens.

Reads  datasets/semdedup/26-snapshot-analysis/en-extract/docs (doc_id, snapshot, domain, score, char_len; 9.06B docs)
Writes <out>/{high,mid,low}/part-*.parquet   doc_id, score, char_len, snapshot, domain (one row per sampled doc)
       <out>/summary.json                    corpus and sample docs/chars/tokens per bucket, rates, thresholds

    python sample_1t.py --out <dir>
"""

import argparse
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from study import hash_sample_mask

DOCS = "/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_pre/users/praateekm/datasets/semdedup/26-snapshot-analysis/en-extract/docs"
CORPUS_TOKENS = 6.89e12
BUCKETS = {"high": 0.312, "mid": 0.114, "low": -np.inf}  # lower score bound, checked in order
TARGET = {"high": 0.40e12, "mid": 0.30e12, "low": 0.30e12}
COLUMNS = ["doc_id", "score", "char_len", "snapshot", "domain"]


def bucket_of(score: np.ndarray) -> np.ndarray:
    return np.where(score >= BUCKETS["high"], 0, np.where(score >= BUCKETS["mid"], 1, 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows-per-file", type=int, default=20_000_000)
    args = parser.parse_args()
    names = list(BUCKETS)
    dataset = ds.dataset(DOCS, format="parquet", partitioning=None)  # domain=/hm= dirs would clash with columns

    # pass 1: docs and characters per bucket
    docs, chars = np.zeros(3, np.int64), np.zeros(3, np.float64)
    for batch in dataset.to_batches(columns=["score", "char_len"], batch_size=1 << 22):
        b = bucket_of(batch["score"].to_numpy(zero_copy_only=False).astype(np.float64))
        docs += np.bincount(b, minlength=3)
        chars += np.bincount(b, weights=batch["char_len"].to_numpy(zero_copy_only=False), minlength=3)
    chars_per_token = chars.sum() / CORPUS_TOKENS
    tokens = chars / chars_per_token
    rate = np.array([TARGET[n] / tokens[i] for i, n in enumerate(names)])
    print(
        {
            n: f"{docs[i] / 1e9:.2f}B docs, {tokens[i] / 1e12:.2f}T tokens, rate {rate[i]:.4f}"
            for i, n in enumerate(names)
        }
    )

    # pass 2: keep each doc with its bucket's rate
    buffers, parts = {n: [] for n in names}, dict.fromkeys(names, 0)
    kept_docs, kept_chars = np.zeros(3, np.int64), np.zeros(3, np.float64)

    def flush(name: str) -> None:
        if buffers[name]:
            os.makedirs(f"{args.out}/{name}", exist_ok=True)
            pq.write_table(pa.concat_tables(buffers[name]), f"{args.out}/{name}/part-{parts[name]:05d}.parquet")
            parts[name] += 1
            buffers[name] = []

    for batch in dataset.to_batches(columns=COLUMNS, batch_size=1 << 22):
        score = batch["score"].to_numpy(zero_copy_only=False).astype(np.float64)
        b = bucket_of(score)
        ids = batch["doc_id"].to_numpy()
        keep = np.zeros(len(ids), dtype=bool)
        for i in range(3):
            keep |= (b == i) & hash_sample_mask(ids, rate[i])
        table = pa.Table.from_batches([batch]).filter(pa.array(keep))
        kb = b[keep]
        kept_docs += np.bincount(kb, minlength=3)
        kept_chars += np.bincount(kb, weights=table["char_len"].to_numpy(), minlength=3)
        for i, name in enumerate(names):
            part = table.filter(pa.array(kb == i))
            if part.num_rows:
                buffers[name].append(part)
                if sum(t.num_rows for t in buffers[name]) >= args.rows_per_file:
                    flush(name)
    for name in names:
        flush(name)

    kept_tokens = kept_chars / chars_per_token
    summary = {
        "thresholds": {"high": ">= 0.312", "mid": ">= 0.114 and < 0.312", "low": "< 0.114"},
        "chars_per_token": chars_per_token,
        "corpus_tokens_assumed": CORPUS_TOKENS,
        "buckets": {
            n: {
                "corpus_docs": int(docs[i]),
                "corpus_tokens": tokens[i],
                "rate": rate[i],
                "sample_docs": int(kept_docs[i]),
                "sample_tokens": kept_tokens[i],
                "sample_token_share": kept_tokens[i] / kept_tokens.sum(),
            }
            for i, n in enumerate(names)
        },
        "sample_docs": int(kept_docs.sum()),
        "sample_tokens": kept_tokens.sum(),
        "selection": "within each bucket, study.hash_sample_mask(doc_id, rate) (semdedup-pipeline study.py)",
    }
    with open(f"{args.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
