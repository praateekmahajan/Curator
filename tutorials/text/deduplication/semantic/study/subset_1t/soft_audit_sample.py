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

"""Removal audit of a soft SemDedup list: a step-3-like sample of its removed docs for step 4 --confirm 0.

Each removed doc is paired with its closest kept neighbour (soft_replay.py --write: removed_ids max_id, score), so
step4_audit_pairs.py --runs <out> --confirm 0 judges a uniform draw of the list's removals and step 6 reports their
precision. With --only-soft, only docs the A1 hard threshold keeps (the removals soft dedup adds).

Writes <out>/global-pre/sample.parquet: id, max_id, score (cosine to max_id), domain, hm, char_len.

    python soft_audit_sample.py --sample <sample> --list <soft>/a3/<config> --out <study>/runs_a3 [--only-soft]
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from pick_threshold import read_columns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--list", required=True, help="soft_replay.py --write output dir (holds removed_ids/)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--only-soft", action="store_true", help="only docs not in <sample>/semdedup_ids/removed_ids")
    parser.add_argument("--n", type=int, default=200_000, help="removed docs to keep in the sample (uniform)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    removed = read_columns(sorted(glob.glob(f"{args.list}/removed_ids/*.parquet")), ["id", "max_id", "score"])
    if args.only_soft:
        a1 = read_columns(sorted(glob.glob(f"{args.sample}/semdedup_ids/removed_ids/*.parquet")), ["id"])["id"]
        keep = ~np.isin(removed["id"], a1)
        removed = {c: v[keep] for c, v in removed.items()}
    total = len(removed["id"])
    pick = np.random.default_rng(args.seed).choice(total, size=min(args.n, total), replace=False)
    out = pd.DataFrame({c: v[pick] for c, v in removed.items()})

    docs = read_columns(sorted(glob.glob(f"{args.sample}/study/input/*.parquet")), ["id", "domain", "hm", "char_len"])
    order = np.argsort(docs["id"])
    at = order[np.searchsorted(docs["id"], out["id"].to_numpy(), sorter=order)]
    if not np.array_equal(docs["id"][at], out["id"].to_numpy()):
        msg = "removed ids missing from study/input"
        raise ValueError(msg)
    for c in ("domain", "hm", "char_len"):
        out[c] = docs[c][at]

    os.makedirs(f"{args.out}/global-pre", exist_ok=True)
    out.to_parquet(f"{args.out}/global-pre/sample.parquet", index=False)
    print(f"{args.out}: {len(out):,} of {total:,} removed docs{' (soft only)' if args.only_soft else ''}")


if __name__ == "__main__":
    main()
