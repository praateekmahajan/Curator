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

"""Step 4: draw the pairs to judge, for one of the two audits, across variants.

Both audits draw from all docs of the variant: high+mid and, in the pre-filter variants, low quality too.
Step 6 reports precision for all docs and for each quality bucket.

Pooled audit (--audit pooled): picks the threshold. Per variant x domain x quality x cosine band
  (study.BAND_EDGES), draw --per-band docs from step 3's sample. weight = docs in that cell of the sample / docs
  drawn, so precision at any band edge is a weighted mean (step 6).
Removal audit (--audit removed --threshold t): checks the chosen threshold. A uniform draw of --per-variant
  docs with score >= t per variant, weight 1.

Each drawn doc is judged against its max_id: the doc that would be kept. A pair drawn by several variants is
judged once. Documents are cut to --max-chars (head 3/4 + tail 1/4); the 100k default is ~25k tokens per
document, so serve the judge with a context of at least 128k tokens (README, step 5).

Writes <out>/<audit>/:
  draws.parquet          variant, domain, hm, band, weight, id, max_id, score, char_len   (one row per draw)
  judge_input/*.parquet  pair_id, text_1 (removed doc), text_2 (kept doc), len_1, len_2   (one row per pair)

    python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/audit --audit pooled
    python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/audit --audit removed --threshold 0.97
"""

import argparse
import os

import numpy as np
import pandas as pd
from study import VARIANTS, band_of, load_corpus


def truncate(text: str, max_chars: int) -> str:
    """Head (3/4) + tail (1/4) with an omission marker; the judge prompt explains the marker."""
    if len(text) <= max_chars:
        return text
    head, tail = max_chars * 3 // 4, max_chars // 4
    return f"{text[:head]}\n[... {len(text) - head - tail} characters omitted ...]\n{text[-tail:]}"


def draw(sample: pd.DataFrame, audit: str, n: int, threshold: float | None, seed: int) -> pd.DataFrame:
    if audit == "removed":
        removed = sample[sample["score"] >= threshold]
        drawn = removed.sample(min(n, len(removed)), random_state=seed)
        return drawn.assign(band=-1, weight=1.0)

    sample = sample.assign(band=band_of(sample["score"].fillna(-1).to_numpy()))
    parts = []
    for _, cell in sample[sample["band"] >= 0].groupby(["domain", "hm", "band"]):
        k = min(n, len(cell))
        parts.append(cell.sample(k, random_state=seed).assign(weight=len(cell) / k))
    return pd.concat(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, help="adapter name: corpus_<name>.py (for the texts)")
    parser.add_argument("--runs", required=True, help="step 2 --out (holds <variant>/sample.parquet)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit", required=True, choices=["pooled", "removed"])
    parser.add_argument("--threshold", type=float, help="removed audit: the threshold to check")
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--per-band", type=int, default=100, help="pooled: docs per variant x domain x quality x band")
    parser.add_argument("--per-variant", type=int, default=1000, help="removed: docs per variant")
    parser.add_argument("--max-chars", type=int, default=100_000, help="per document in the judge prompt")
    parser.add_argument("--rows-per-file", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (args.audit == "removed") != (args.threshold is not None):
        parser.error("--threshold is required for, and only for, --audit removed")

    n = args.per_variant if args.audit == "removed" else args.per_band
    draws = pd.concat(
        [
            draw(pd.read_parquet(f"{args.runs}/{v}/sample.parquet"), args.audit, n, args.threshold, args.seed).assign(
                variant=v
            )
            for v in args.variants
        ],
        ignore_index=True,
    )
    draws["max_id"] = draws["max_id"].astype(np.int64)
    draws["pair_id"] = draws["id"].astype(str) + "-" + draws["max_id"].astype(str)

    out = f"{args.out}/{args.audit}" + (f"-{args.threshold}" if args.threshold is not None else "")
    os.makedirs(f"{out}/judge_input", exist_ok=True)
    draws[["variant", "domain", "hm", "band", "weight", "pair_id", "id", "max_id", "score", "char_len"]].to_parquet(
        f"{out}/draws.parquet", index=False
    )

    pairs = draws.drop_duplicates("pair_id")[["pair_id", "id", "max_id"]]
    texts = load_corpus(args.corpus).fetch_texts(np.concatenate([pairs["id"], pairs["max_id"]]))
    texts = texts.set_index("id")["text"]
    pairs = pairs.assign(text_1=pairs["id"].map(texts), text_2=pairs["max_id"].map(texts))
    if pairs[["text_1", "text_2"]].isna().any().any():
        msg = "fetch_texts returned no text for some ids"
        raise ValueError(msg)
    pairs["len_1"], pairs["len_2"] = pairs["text_1"].str.len(), pairs["text_2"].str.len()
    for column in ("text_1", "text_2"):
        pairs[column] = pairs[column].map(lambda t: truncate(t, args.max_chars))

    pairs = pairs.sample(frac=1, random_state=args.seed)  # mix variants/bands across judge files
    for i, start in enumerate(range(0, len(pairs), args.rows_per_file)):
        pairs.iloc[start : start + args.rows_per_file].drop(columns=["id", "max_id"]).to_parquet(
            f"{out}/judge_input/part-{i:05d}.parquet", index=False
        )
    print(f"{out}: {len(draws):,} draws, {len(pairs):,} unique pairs")


if __name__ == "__main__":
    main()
