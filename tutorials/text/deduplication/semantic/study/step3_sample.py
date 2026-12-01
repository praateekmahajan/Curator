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

"""Step 3: a uniform doc sample of one variant, with each doc's best match.

Takes the same ~`rate` of ids (study.hash_sample_filter) from the step 1 input and from the variant's
pairwise_results, then keeps, per doc, the row with the highest cosine (with probes a doc is scored in up to
n_probes clusters; Curator's IdentifyDuplicates also counts it once).

Writes <runs>/<variant>/sample.parquet:
  id, domain, hm, char_len   from the input
  score                      cosine to the most similar doc that ranks ahead of it (NaN: none in its clusters)
  max_id                     that doc: the one kept if this doc is removed
  keeper_hm                  hm of max_id (pre-filter variants can keep a low-quality copy)

A doc is removed at threshold t iff score >= t, so this one table gives removal at every threshold (step 6)
and the pairs to judge (step 4). Docs with a missing domain (255) are dropped, since no per-domain run sees them.

    python step3_sample.py --input $OUT/26snap/input --runs $OUT/26snap/runs --variant global-post
"""

import argparse
import glob

import pyarrow.dataset as ds
from study import VARIANTS, hash_sample_filter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="step 1 output")
    parser.add_argument("--runs", required=True, help="step 2 --out")
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--rate", type=float, default=1e-3, help="share of docs sampled")
    args = parser.parse_args()

    keep = hash_sample_filter(args.rate)
    input_path = args.input if args.variant.endswith("-pre") else f"{args.input}/hm=1"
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
