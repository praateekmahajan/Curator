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

"""Step 3: one small table per variant that steps 4 and 6 work from.

Why: step 2 writes one row per doc per probe cluster (~20B rows for all 26 snapshots). Removal shares and audit
draws only need a random sample of docs, so this step takes the same ~0.1% of docs from the input and from the
variant's pairwise results. The docs are picked by hashing the id (study.hash_sample_filter), so a sampled doc
keeps all its rows and every variant samples the same docs.

For each sampled doc the table says what dedup would do to it:
  id, domain, hm, char_len   from the input
  score                      cosine to its most similar doc that ranks ahead of it in the keep order
                             (the best over its probe clusters; NaN if it ranks first everywhere)
  max_id                     that doc: the copy that is kept if this doc is removed
  keeper_hm                  quality of the kept copy (a pre-filter variant can keep a low-quality copy)
  cluster                    the doc's own k-means cluster (not a probe copy); step 4 spreads its draws over them

A doc is removed at threshold t iff score >= t. So the share removed at any t is a filter on this table
(step 6), and the pairs to judge are (id, max_id) rows of it (step 4). Docs with a missing domain (255) are
left out, since no per-domain run sees them.

Writes <runs>/<variant>/sample.parquet.

    python step3_sample.py --input $OUT/input --runs $OUT/runs --variant global-post
"""

import argparse
import glob

import pandas as pd
import pyarrow.dataset as ds
from study import QUALITY_DIRS, VARIANTS, hash_sample_filter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="step 1 output")
    parser.add_argument("--runs", required=True, help="step 2 --out")
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--rate", type=float, default=1e-3, help="share of docs sampled")
    args = parser.parse_args()

    keep = hash_sample_filter(args.rate)
    input_path = args.input if args.variant.endswith("-pre") else f"{args.input}/{QUALITY_DIRS[1]}"
    docs = (
        ds.dataset(input_path, format="parquet")
        .to_table(
            columns=["id", "domain", "hm", "char_len"],
            filter=keep & (ds.field("domain") != 255),  # noqa: PLR2004
        )
        .to_pandas()
    )

    pairwise = glob.glob(f"{args.runs}/{args.variant}/**/pairwise_results/*.parquet", recursive=True)
    if not pairwise:
        msg = f"no pairwise_results under {args.runs}/{args.variant}"
        raise FileNotFoundError(msg)
    matches = (
        ds.dataset(pairwise, format="parquet")
        .to_table(columns=["id", "max_id", "cosine_sim_score"], filter=keep)
        .to_pandas()
    )
    best = (
        matches.sort_values("cosine_sim_score", ascending=False, kind="stable")
        .drop_duplicates("id")
        .rename(columns={"cosine_sim_score": "score"})
    )

    sample = docs.merge(best, on="id", how="left")

    # Home cluster: k-means writes <run>/kmeans_results/centroid=<c>/, probe copies flagged with is_probe.
    homes = [
        ds.dataset(path, format="parquet", partitioning="hive")
        .to_table(columns=["id", "centroid"], filter=keep & ~ds.field("is_probe"))
        .to_pandas()
        for path in glob.glob(f"{args.runs}/{args.variant}/**/kmeans_results", recursive=True)
    ]
    sample["cluster"] = sample["id"].map(pd.concat(homes).drop_duplicates("id").set_index("id")["centroid"])

    # Quality of the kept doc: in a pre-filter variant a high+mid doc can lose to a low-quality one.
    keepers = (
        ds.dataset(args.input, format="parquet")
        .to_table(columns=["id", "hm"], filter=ds.field("id").isin(sample["max_id"].dropna().astype("int64").unique()))
        .to_pandas()
        .drop_duplicates("id")
    )
    sample["keeper_hm"] = sample["max_id"].map(keepers.set_index("id")["hm"])

    out = f"{args.runs}/{args.variant}/sample.parquet"
    sample.to_parquet(out, index=False)
    print(f"{out}: {len(sample):,} docs, {sample['score'].notna().mean():.1%} with a match")


if __name__ == "__main__":
    main()
