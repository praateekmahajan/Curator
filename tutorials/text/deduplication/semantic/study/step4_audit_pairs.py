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

"""Step 4: draw the pairs to judge for both audits, across variants, in one judge input.

Both audits draw from all docs of the variant: high+mid and, in the pre-filter variants, low quality too.

Pooled audit: picks the threshold. Per variant x domain x quality x cosine band (study.BAND_EDGES), draw
  --per-band docs from step 3's sample. weight = docs in that cell of the sample / docs drawn, so precision and
  recall at any threshold are weighted sums (step 6).
Removal audit: checks thresholds. At each of --thresholds, a uniform draw of --per-threshold docs with
  score >= t per variant, weight 1.

Every draw is spread over the k-means clusters (spread_sample): still uniform, but no large cluster is missed.

Each drawn doc is judged against its max_id: the doc that would be kept. A pair drawn more than once (by both
audits, several thresholds or several variants) is judged once. Documents are cut to --max-chars (head 3/4 +
tail 1/4); the 100k default is ~25k tokens per document, so serve the judge with a context of at least 128k
tokens (README, step 5).

Writes <out>/:
  draws.parquet          audit, threshold, variant, domain, hm, band, weight, pair_id, id, max_id, score, char_len
  judge_input/*.parquet  pair_id, text_1 (removed doc), text_2 (kept doc), len_1, len_2   (one row per pair)

    python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/audit
"""

import argparse
import os

import numpy as np
import pandas as pd
from study import AUDIT_THRESHOLDS, VARIANTS, band_of, load_corpus


def truncate(text: str, max_chars: int) -> str:
    """Head (3/4) + tail (1/4) with an omission marker; the judge prompt explains the marker."""
    if len(text) <= max_chars:
        return text
    head, tail = max_chars * 3 // 4, max_chars // 4
    return f"{text[:head]}\n[... {len(text) - head - tail} characters omitted ...]\n{text[-tail:]}"


def spread_sample(frame: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """k rows, each with probability k/len(frame), spread over clusters.

    Systematic sampling over the rows sorted by (domain, cluster): every row keeps the same chance, so the draw
    stays uniform and the weights hold, but the draws land evenly across clusters, and any cluster with at least
    len(frame)/k rows is drawn at least once.
    """
    if k >= len(frame):
        return frame
    rng = np.random.default_rng(seed)
    ordered = frame.sample(frac=1, random_state=seed).sort_values(["domain", "cluster"], kind="stable")
    step = len(frame) / k
    return ordered.iloc[(rng.uniform(0, step) + step * np.arange(k)).astype(int)]


def draw_pooled(sample: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    sample = sample.assign(band=band_of(sample["score"].fillna(-1).to_numpy()))
    parts = []
    for _, cell in sample[sample["band"] >= 0].groupby(["domain", "hm", "band"]):
        k = min(n, len(cell))
        parts.append(spread_sample(cell, k, seed).assign(weight=len(cell) / k))
    return pd.concat(parts).assign(audit="pooled", threshold=np.nan)


def draw_removed(sample: pd.DataFrame, thresholds: list[float], n: int, seed: int) -> pd.DataFrame:
    parts = []
    for t in thresholds:
        removed = sample[sample["score"] >= t]
        parts.append(spread_sample(removed, min(n, len(removed)), seed).assign(threshold=t))
    return pd.concat(parts).assign(audit="removed", band=-1, weight=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, help="adapter name: corpus_<name>.py (for the texts)")
    parser.add_argument("--runs", required=True, help="step 2 --out (holds <variant>/sample.parquet)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=AUDIT_THRESHOLDS, help="removal audit")
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--per-band", type=int, default=100, help="pooled: docs per variant x domain x quality x band")
    parser.add_argument("--per-threshold", type=int, default=300, help="removal audit: docs per variant x threshold")
    parser.add_argument("--max-chars", type=int, default=100_000, help="per document in the judge prompt")
    parser.add_argument("--rows-per-file", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    parts = []
    for v in args.variants:
        sample = pd.read_parquet(f"{args.runs}/{v}/sample.parquet")
        parts += [
            draw_pooled(sample, args.per_band, args.seed).assign(variant=v),
            draw_removed(sample, args.thresholds, args.per_threshold, args.seed).assign(variant=v),
        ]
    draws = pd.concat(parts, ignore_index=True)
    draws["max_id"] = draws["max_id"].astype(np.int64)
    draws["pair_id"] = draws["id"].astype(str) + "-" + draws["max_id"].astype(str)

    out = args.out
    os.makedirs(f"{out}/judge_input", exist_ok=True)
    draws[
        [
            "audit",
            "threshold",
            "variant",
            "domain",
            "hm",
            "band",
            "weight",
            "pair_id",
            "id",
            "max_id",
            "score",
            "char_len",
        ]
    ].to_parquet(f"{out}/draws.parquet", index=False)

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
