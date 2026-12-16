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

"""Step 4: draw the pairs to judge.

Main audit (default). Per variant, from the docs that would be removed at 0.95 (score >= 0.95 in step 3's sample):
  one doc (--per-cell) per cell = k-means cluster x cosine band (study.BAND_EDGES), x quality in the pre-filter
  variants (x domain in the per-domain variants, whose cluster ids restart per domain).
  weight = docs in the cell / docs drawn from it. Every cluster and band is represented, and step 6 gets
  precision, recall and removal at any threshold >= 0.95 from this one audit; per-domain and per-quality numbers
  come from cells.parquet (post-stratification).
  A random --rejudge share (5%) of the pairs also goes to rejudge_input/, to be judged with thinking on every pair
  (judge/think.yaml); step 6 reports the non-thinking minus thinking gap.
Confirmation audit (--confirm t [t ...] [--per-domain]): per variant and threshold, a uniform draw of --per-confirm
  removed docs (score >= t), overall and (with --per-domain) per domain too. Step 6 reports plain precision with a
  Wilson 95% interval for it: the number to quote for a chosen threshold. Write it to its own --out.

Each drawn doc is judged against its max_id: the doc that would be kept. A pair drawn more than once is judged
once. Documents are cut to --max-chars (head 3/4 + tail 1/4); the 100k default is ~25k tokens per document, so
serve the judge with a context of at least 128k tokens (README, step 5).

Writes <out>/:
  draws.parquet          audit, variant, cell, stratum (confirmation: domain or "all"), domain, hm, band, threshold,
                         weight, pair_id, id, max_id, score, char_len
  cells.parquet          main audit: variant, cell, domain, hm, docs, drawn  (docs of each domain x quality per cell)
  judge_input/*.parquet  pair_id, text_1 (removed doc), text_2 (kept doc), len_1, len_2   (one row per pair)
  rejudge_input/         main audit: the --rejudge share of judge_input

    python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/audit
    python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/confirm --confirm 0.97 --per-domain
    python step4_audit_pairs.py ... --out $OUT/audit_094 --band-edges 0.94 0.945 --max-score 0.95   (a lower range)
    python step4_audit_pairs.py ... --out $OUT/audit_long --min-chars 16000   (long removed docs only)
"""

import argparse
import os

import numpy as np
import pandas as pd
from study import BAND_EDGES, VARIANTS, band_of, load_corpus


def truncate(text: str, max_chars: int) -> str:
    """Head (3/4) + tail (1/4) with an omission marker; the judge prompt explains the marker."""
    if len(text) <= max_chars:
        return text
    head, tail = max_chars * 3 // 4, max_chars // 4
    return f"{text[:head]}\n[... {len(text) - head - tail} characters omitted ...]\n{text[-tail:]}"


def cell_keys(variant: str) -> list[str]:
    keys = ["cluster", "band"]
    if variant.startswith("domain-"):
        keys.insert(0, "domain")  # cluster ids restart in every per-domain run
    if variant.endswith("-pre"):
        keys.append("hm")
    return keys


def draw_main(  # noqa: PLR0913
    sample: pd.DataFrame,
    variant: str,
    per_cell: int,
    seed: int,
    edges: list[float] = BAND_EDGES,
    max_score: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """--per-cell random docs per cell, weighted to the cell size; and each cell's docs per domain x quality.

    Docs with score in [edges[0], max_score) are drawn (no upper bound by default). A lower range audited later
    (e.g. edges 0.93 .. 0.945, max_score 0.95) is disjoint from the default audit, and step 6 combines the two.
    """
    score = sample["score"]
    flagged = sample[(score >= edges[0]) & (score < (np.inf if max_score is None else max_score))]
    flagged = flagged.assign(band=band_of(flagged["score"].to_numpy(), edges))
    flagged["cell"] = flagged.groupby(cell_keys(variant)).ngroup()
    draws = flagged.sample(frac=1, random_state=seed).groupby("cell").head(per_cell)
    drawn, size = draws.groupby("cell").size(), flagged.groupby("cell").size()
    draws = draws.assign(drawn=draws["cell"].map(drawn), weight=draws["cell"].map(size / drawn))
    cells = flagged.groupby(["cell", "domain", "hm"]).size().rename("docs").reset_index()
    cells["drawn"] = cells["cell"].map(drawn)
    return draws.assign(audit="main", threshold=np.nan), cells


def draw_confirm(sample: pd.DataFrame, thresholds: list[float], per_domain: bool, n: int, seed: int) -> pd.DataFrame:
    """A uniform draw of n removed docs per threshold, overall and (with per_domain) per domain."""
    parts = []
    for t in thresholds:
        removed = sample[sample["score"] >= t]
        for domain, group in [("all", removed), *(removed.groupby("domain") if per_domain else [])]:
            parts.append(group.sample(min(n, len(group)), random_state=seed).assign(threshold=t, stratum=str(domain)))
    return pd.concat(parts).assign(audit="confirm", cell=-1, band=-1, weight=1.0)


def write_judge_input(pairs: pd.DataFrame, path: str, rows_per_file: int, seed: int) -> None:
    os.makedirs(path, exist_ok=True)
    pairs = pairs.sample(frac=1, random_state=seed)  # mix variants and bands across files
    for i, start in enumerate(range(0, len(pairs), rows_per_file)):
        pairs.iloc[start : start + rows_per_file].to_parquet(f"{path}/part-{i:05d}.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, help="adapter name: corpus_<name>.py (for the texts)")
    parser.add_argument("--runs", required=True, help="step 2 --out (holds <variant>/sample.parquet)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--per-cell", type=int, default=1, help="main audit: docs per cluster x band (x quality)")
    parser.add_argument("--band-edges", type=float, nargs="+", default=BAND_EDGES, help="main audit: cosine bands")
    parser.add_argument("--max-score", type=float, help="main audit: draw only scores below this (a lower range)")
    parser.add_argument("--min-chars", type=int, help="main audit: draw only removed docs longer than this (long-doc audit)")
    parser.add_argument("--rejudge", type=float, default=0.05, help="main audit: share of pairs re-judged thinking")
    parser.add_argument("--confirm", type=float, nargs="+", help="confirmation audit at these thresholds")
    parser.add_argument("--per-domain", action="store_true", help="confirmation audit: draw per domain too")
    parser.add_argument("--per-confirm", type=int, default=300, help="confirmation audit: docs per draw")
    parser.add_argument("--max-chars", type=int, default=100_000, help="per document in the judge prompt")
    parser.add_argument("--rows-per-file", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if sorted(set(args.band_edges)) != args.band_edges:
        parser.error("--band-edges must be strictly increasing")

    draws, cells = [], []
    for v in args.variants:
        sample = pd.read_parquet(f"{args.runs}/{v}/sample.parquet")
        if args.min_chars:
            sample = sample[sample["char_len"] > args.min_chars]  # the audit then covers this sub-population
        if args.confirm:
            draws.append(
                draw_confirm(sample, args.confirm, args.per_domain, args.per_confirm, args.seed).assign(variant=v)
            )
        else:
            d, c = draw_main(sample, v, args.per_cell, args.seed, args.band_edges, args.max_score)
            draws.append(d.assign(variant=v, stratum="all"))
            cells.append(c.assign(variant=v))
    draws = pd.concat(draws, ignore_index=True)
    draws["max_id"] = draws["max_id"].astype(np.int64)
    draws["pair_id"] = draws["id"].astype(str) + "-" + draws["max_id"].astype(str)

    os.makedirs(args.out, exist_ok=True)
    columns = ["audit", "variant", "cell", "stratum", "domain", "hm", "band", "threshold", "weight", "pair_id", "id"]
    draws[[*columns, "max_id", "score", "char_len"]].to_parquet(f"{args.out}/draws.parquet", index=False)
    if cells:
        pd.concat(cells, ignore_index=True).to_parquet(f"{args.out}/cells.parquet", index=False)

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
    pairs = pairs.drop(columns=["id", "max_id"])

    write_judge_input(pairs, f"{args.out}/judge_input", args.rows_per_file, args.seed)
    if not args.confirm and args.rejudge > 0:
        rejudge = pairs.sample(frac=args.rejudge, random_state=args.seed)
        write_judge_input(rejudge, f"{args.out}/rejudge_input", args.rows_per_file, args.seed)
    print(f"{args.out}: {len(draws):,} draws, {len(pairs):,} unique pairs")


if __name__ == "__main__":
    main()
