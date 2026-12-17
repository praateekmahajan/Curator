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

"""Step 6: resolve the judge labels and write one report comparing the variants.

Label of a pair: the no-thinking type if both document orders agree, else the thinking tie-break's type if its
two orders agree, else unresolved. Unresolved and `unsure` pairs are left out.

A removal is correct under (study.DEFINITIONS):
  strict         exact, near_exact
  template       + template
  lenient        + subset, when the removed doc is not longer than the kept one
  very_lenient   + revision

Measures, from the main audit, for a slice of a variant (quality all / hm / low, domain all / each) and any t >= 0.95
(--grid-start; set it to the lowest band edge when an extra --audit dir covers a lower range):
  removed_docs, removed_chars  share of the slice's docs / characters with score >= t (step 3 sample)
  precision                    weighted share correct among the draws with score >= t; false-removal rate =
                               1 - precision
  recall                       correct removals at t / correct removals at 0.95: of the true duplicates flagged at
                               0.95, the share a stricter threshold still removes
  keeper_low                   share of the removals whose kept copy is low quality (pre-filter variants)
A slice's draw weights come from cells.parquet: each drawn doc stands for its cell's docs in that slice
(post-stratification; it assumes precision within a cluster x band cell does not depend on the domain).

<audit>/report.md, for --definition (default template):
  1. Summary: per variant and quality, for each --target-removal (default 15% and 20% of tokens) the threshold
     that removes it (with its precision and recall), and for each --max-false-removal (default 10% and 15%) the
     lowest threshold whose false-removal rate stays within it there and at every higher threshold (with its
     removal and recall). Pre- vs post-filter thresholds sit side by side.
  2. Per-domain recommendation, per rate: that threshold per domain, or "skip" when it removes < --min-removal of
     the domain's tokens or the rate is never met.
  3. Data shift: share of tokens per domain (and high+mid) before and after removal at each rate, with the
     per-domain recommendation and with the single summary threshold.
  4. Confirmation audit (--confirm <dir> ...): plain precision with a Wilson 95% interval per variant, threshold
     (and domain), next to the main-audit estimate. The number to quote.
  5. Judge: pairs, resolution, relation types, and the non-thinking minus thinking gap per definition on the
     re-judged share (<audit>/judged_rejudge/).
CSV files next to it hold every definition: curves.csv (each measure on a 0.0005 threshold grid for every slice),
operating_points.csv, recommendations.csv, shift.csv, confirmation.csv, judge_gap.csv.

When some pairs still need the tie-break, they are written to <dir>/tiebreak_input/ (judge them with
judge/think.yaml into <dir>/judged_think/ and rerun this step).

    python step6_report.py --runs $OUT/runs --audit $OUT/audit [--confirm $OUT/confirm]
    # with a lower range audited by step 4 --band-edges 0.93 0.935 0.94 0.945 --max-score 0.95 --out $OUT/audit_093:
    python step6_report.py --runs $OUT/runs --audit $OUT/audit $OUT/audit_093 --grid-start 0.93
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from study import BAND_EDGES, DEFINITIONS, DOMAINS



def grid(start: float = BAND_EDGES[0]) -> np.ndarray:
    """Thresholds every 0.0005 from start (default 0.95) to 0.9995."""
    return np.round(start + 0.0005 * np.arange(round((1 - start) / 0.0005)), 4)

QUALITY = {"all": None, "hm": 1, "low": 0}


# --------------------------------------------------------------------------- labels
def resolve(judged: pd.DataFrame) -> pd.Series:
    """pair_id -> type where both orders agree (NaN otherwise)."""
    ab = judged["relation_ab"].map(lambda r: r["type"]["score"])
    ba = judged["relation_ba"].map(lambda r: r["type"]["score"])
    return pd.Series(np.where(ab == ba, ab, None), index=judged["pair_id"]).dropna()


def correct(types: pd.Series, len_1: pd.Series, len_2: pd.Series, definition: str) -> pd.Series:
    ok = types.isin(DEFINITIONS[definition])
    if "subset" in DEFINITIONS[definition]:  # a subset only counts when the shorter doc is the one removed
        ok &= (types != "subset") | (len_1 <= len_2)
    return ok


def read_dir(path: str) -> pd.DataFrame | None:
    """All judge output under `path` (run_llm_judge.py --output-format parquet), or None."""
    files = glob.glob(f"{path}/**/*.parquet", recursive=True)
    return pd.concat(map(pd.read_parquet, files), ignore_index=True) if files else None


def labels(audit: str) -> pd.DataFrame:
    """pair_id, type, len_1, len_2 for every judged pair; writes tiebreak_input/ when needed."""
    nothink = read_dir(f"{audit}/judged_nothink")
    if nothink is None:
        msg = f"no judge output in {audit}/judged_nothink (step 5)"
        raise FileNotFoundError(msg)
    types = resolve(nothink)
    think = read_dir(f"{audit}/judged_think")
    if think is not None:
        types = pd.concat([types, resolve(think).drop(types.index, errors="ignore")])

    pending = nothink[~nothink["pair_id"].isin(types.index)]
    if think is None and len(pending):
        os.makedirs(f"{audit}/tiebreak_input", exist_ok=True)
        pending[["pair_id", "text_1", "text_2", "len_1", "len_2"]].to_parquet(
            f"{audit}/tiebreak_input/part-00000.parquet", index=False
        )
        print(f"{len(pending):,} of {len(nothink):,} pairs disagree: judge {audit}/tiebreak_input with think.yaml")
    return nothink[["pair_id", "len_1", "len_2"]].assign(type=nothink["pair_id"].map(types))


# --------------------------------------------------------------------------- measures
def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def tail_sum(scores: np.ndarray, values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Sum of `values` over scores >= t, for every t."""
    order = np.argsort(scores, kind="stable")
    prefix = np.concatenate([[0.0], np.cumsum(np.asarray(values, dtype=float)[order])])
    return prefix[-1] - prefix[np.searchsorted(scores[order], thresholds, side="left")]


def judged_only(draws: pd.DataFrame) -> pd.DataFrame:
    return draws[draws["type"].notna() & (draws["type"] != "unsure")]


def curve(draws: pd.DataFrame, sample: pd.DataFrame, thresholds: np.ndarray) -> pd.DataFrame:
    """Every measure on `thresholds` for one slice: main-audit draws (weighted for the slice) and step 3 sample."""
    score = sample["score"].fillna(-1).to_numpy()
    removed = tail_sum(score, np.ones(len(score)), thresholds)
    out = pd.DataFrame(
        {
            "threshold": thresholds,
            "removed_docs": removed / max(len(score), 1),
            "removed_chars": tail_sum(score, sample["char_len"], thresholds) / max(sample["char_len"].sum(), 1),
            "keeper_low": tail_sum(score, sample["keeper_hm"] == 0, thresholds) / np.maximum(removed, 1),
        }
    )
    judged = judged_only(draws)
    drawn, weight = judged["score"].to_numpy(), judged["weight"].to_numpy()
    out["n_judged"] = tail_sum(drawn, np.ones(len(drawn)), thresholds)
    weighted = tail_sum(drawn, weight, thresholds)
    for definition in DEFINITIONS:
        ok = correct(judged["type"], judged["len_1"], judged["len_2"], definition).to_numpy()
        hits = tail_sum(drawn, weight * ok, thresholds)
        out[f"precision_{definition}"] = np.where(out["n_judged"] > 0, hits / np.maximum(weighted, 1e-12), np.nan)
        out[f"recall_{definition}"] = hits / max((weight * ok).sum(), 1e-12)
    return out


def at_removal(curve_: pd.DataFrame, target: float, column: str = "removed_chars") -> pd.Series:
    """The grid row whose removal is closest to `target`; NaN when even the lowest edge removes less."""
    if curve_[column].iloc[0] < target:
        return pd.Series(np.nan, index=curve_.columns)
    return curve_.iloc[(curve_[column] - target).abs().argmin()]


def at_precision(curve_: pd.DataFrame, definition: str, min_precision: float, min_judged: int) -> pd.Series:
    """The lowest threshold whose precision, and that of every higher threshold, is >= min_precision."""
    precision = curve_[f"precision_{definition}"].where(curve_["n_judged"] >= min_judged)  # too few judged: NaN
    worst_above = precision[::-1].cummin()[::-1]  # NaN thresholds are skipped, not counted as failing
    ok = (worst_above >= min_precision) & precision.notna()
    return curve_[ok].iloc[0] if ok.any() else pd.Series(np.nan, index=curve_.columns)


# --------------------------------------------------------------------------- report helpers
def pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.1f}%"


def thr(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.4f}"


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "(none)\n"
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def slice_draws(draws: pd.DataFrame, cells: pd.DataFrame, quality: str, domain: str | int) -> pd.DataFrame:
    """One variant's main-audit draws, weighted for the slice: the cell's docs in the slice / docs drawn."""
    in_slice = slice_frame(cells, quality, domain)
    per_cell = in_slice.groupby("cell")["docs"].sum() / in_slice.groupby("cell")["drawn"].first()
    return draws.assign(weight=draws["cell"].map(per_cell)).dropna(subset=["weight"])


def slice_frame(frame: pd.DataFrame, quality: str, domain: str | int) -> pd.DataFrame:
    if QUALITY[quality] is not None:
        frame = frame[frame["hm"] == QUALITY[quality]]
    return frame if domain == "all" else frame[frame["domain"] == domain]


# --------------------------------------------------------------------------- sections
def all_curves(
    draws: pd.DataFrame, cells: pd.DataFrame, samples: dict, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """curves.csv and operating_points.csv for every variant x quality x domain slice."""
    curves, points = [], []
    for variant, sample in samples.items():
        mine, my_cells = draws[draws["variant"] == variant], cells[cells["variant"] == variant]
        for quality in QUALITY:
            if quality == "low" and variant.endswith("-post"):
                continue
            for domain in ["all", *sorted(sample["domain"].unique())]:
                c = curve(
                    slice_draws(mine, my_cells, quality, domain),
                    slice_frame(sample, quality, domain),
                    grid(args.grid_start),
                )
                key = {"variant": variant, "quality": quality, "domain": domain}
                curves.append(c.assign(**key))
                named = [
                    (f"fixed_{unit}@{t}", at_removal(c, t, f"removed_{unit}"))
                    for t in args.target_removal
                    for unit in ("chars", "docs")
                ] + [
                    (f"max_false_{x}@{r}", at_precision(c, x, 1 - r, args.min_judged))
                    for r in args.max_false_removal
                    for x in DEFINITIONS
                ]
                points += [{**key, "point": name, **row.to_dict()} for name, row in named]
    return pd.concat(curves, ignore_index=True), pd.DataFrame(points)


def lookup(points: pd.DataFrame, variant: str, quality: str, domain: str | int, name: str) -> pd.Series:
    hit = points[
        (points["variant"] == variant)
        & (points["quality"] == quality)
        & (points["domain"].astype(str) == str(domain))
        & (points["point"] == name)
    ]
    return hit.iloc[0]


def fixed_removal_rows(points: pd.DataFrame, samples: dict, d: str, targets: list[float]) -> list[dict]:
    """Per variant x quality x target: the threshold that removes that share of tokens, and what it gets."""
    rows = []
    for variant in samples:
        for quality in ("all", "hm"):
            for t in targets:
                p = lookup(points, variant, quality, "all", f"fixed_chars@{t}")
                rows.append(
                    {
                        "variant": variant,
                        "quality": quality,
                        "tokens removed (target)": pct(t),
                        "threshold": thr(p["threshold"]),
                        "precision": pct(p[f"precision_{d}"]),
                        "recall": pct(p[f"recall_{d}"]),
                        "docs removed": pct(p["removed_docs"]),
                    }
                )
    return rows


def fixed_false_rows(points: pd.DataFrame, samples: dict, d: str, rates: list[float]) -> list[dict]:
    """Per variant x quality x rate: the lowest threshold with at most that share of wrong removals."""
    rows = []
    for variant in samples:
        for quality in ("all", "hm"):
            for r in rates:
                p = lookup(points, variant, quality, "all", f"max_false_{d}@{r}")
                rows.append(
                    {
                        "variant": variant,
                        "quality": quality,
                        "max wrong removals": pct(r),
                        "threshold": thr(p["threshold"]),
                        "tokens removed": pct(p["removed_chars"]),
                        "docs removed": pct(p["removed_docs"]),
                        "recall": pct(p[f"recall_{d}"]),
                        "kept copy low-quality": pct(p["keeper_low"]),
                    }
                )
    return rows


def recommendation_rows(points: pd.DataFrame, samples: dict, d: str, args: argparse.Namespace) -> pd.DataFrame:
    """Per variant x rate x domain (quality all: what a production run removes); `threshold_used` NaN = skip."""
    rows = []
    for variant, sample in samples.items():
        for r in args.max_false_removal:
            for domain in sorted(sample["domain"].unique()):
                safe = lookup(points, variant, "all", domain, f"max_false_{d}@{r}")
                if pd.isna(safe["threshold"]):
                    verdict = "skip: false-removal target not met"
                elif safe["removed_chars"] < args.min_removal:
                    verdict = f"skip: removes < {pct(args.min_removal)}"
                else:
                    verdict = f"dedup at {thr(safe['threshold'])}"
                share = sample.loc[sample["domain"] == domain, "char_len"].sum() / sample["char_len"].sum()
                rows.append(
                    {
                        "variant": variant,
                        "max wrong removals": pct(r),
                        "domain": DOMAINS[domain],
                        "token share": pct(share),
                        "threshold": thr(safe["threshold"]),
                        "tokens removed": pct(safe["removed_chars"]),
                        "recall": pct(safe[f"recall_{d}"]),
                        "verdict": verdict,
                        "rate": r,
                        "domain_code": domain,
                        "threshold_used": safe["threshold"] if verdict.startswith("dedup") else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def shift_rows(
    points: pd.DataFrame, recommendations: pd.DataFrame, samples: dict, d: str, rates: list[float]
) -> list[dict]:
    """Token share per domain (and high+mid, tokens kept) before and after removal, for every false-removal rate."""
    rows = []
    for variant, sample in samples.items():
        chars, score = sample["char_len"], sample["score"].fillna(-1)
        keep = {"before": pd.Series(True, index=sample.index)}
        for r in rates:
            mine = recommendations[(recommendations["variant"] == variant) & (recommendations["rate"] == r)]
            per_domain = mine.set_index("domain_code")["threshold_used"]
            one = lookup(points, variant, "all", "all", f"max_false_{d}@{r}")["threshold"]
            keep[f"per-domain, <={pct(r)}"] = score < sample["domain"].map(per_domain).fillna(np.inf)
            keep[f"one threshold, <={pct(r)}"] = score < (one if pd.notna(one) else np.inf)
        shares = {name: chars[m].groupby(sample["domain"][m]).sum() / chars[m].sum() for name, m in keep.items()}
        for domain in sorted(sample["domain"].unique()):
            rows.append(
                {"variant": variant, "": DOMAINS[domain], **{k: pct(v.get(domain, 0)) for k, v in shares.items()}}
            )
        rows.append(
            {
                "variant": variant,
                "": "high+mid",
                **{k: pct(chars[m & (sample["hm"] == 1)].sum() / chars[m].sum()) for k, m in keep.items()},
            }
        )
        rows.append(
            {"variant": variant, "": "tokens kept", **{k: pct(chars[m].sum() / chars.sum()) for k, m in keep.items()}}
        )
    return rows


def confirmation_rows(confirm: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    """Plain precision of each uniform confirmation draw, next to the main-audit estimate at the same threshold."""
    rows = []
    for (variant, t, stratum), group in confirm.groupby(["variant", "threshold", "stratum"]):
        domain = "all" if stratum == "all" else int(stratum)
        for quality in ("all", "hm") if variant.endswith("-pre") else ("all",):
            judged = judged_only(slice_frame(group, quality, "all"))
            main = curves[
                (curves["variant"] == variant)
                & (curves["quality"] == quality)
                & (curves["domain"].astype(str) == str(domain))
            ]
            nearest = main.iloc[np.abs(main["threshold"].to_numpy() - t).argmin()] if len(main) else None
            row = {"variant": variant, "quality": quality, "domain": domain, "threshold": t, "n": len(judged)}
            for definition in DEFINITIONS:
                k = correct(judged["type"], judged["len_1"], judged["len_2"], definition).sum()
                low, high = wilson(k, len(judged))
                row[f"precision_{definition}"] = k / max(len(judged), 1)
                row[f"low_{definition}"], row[f"high_{definition}"] = low, high
                row[f"main_{definition}"] = np.nan if nearest is None else nearest[f"precision_{definition}"]
            rows.append(row)
    return pd.DataFrame(rows)


def judge_gap_rows(audit: str, draws: pd.DataFrame) -> pd.DataFrame:
    """Per definition: weighted precision with the study's labels minus with thinking on every pair."""
    think = read_dir(f"{audit}/judged_rejudge")
    if think is None:
        return pd.DataFrame()
    both = draws.assign(think=draws["pair_id"].map(resolve(think)))
    both = both[
        both["type"].notna() & both["think"].notna() & (both["type"] != "unsure") & (both["think"] != "unsure")
    ]
    rows = []
    for definition in DEFINITIONS:
        ours = correct(both["type"], both["len_1"], both["len_2"], definition)
        theirs = correct(both["think"], both["len_1"], both["len_2"], definition)
        w = both["weight"]
        rows.append(
            {
                "definition": definition,
                "pairs": both["pair_id"].nunique(),
                "study labels": (w * ours).sum() / w.sum(),
                "thinking": (w * theirs).sum() / w.sum(),
                "gap": (w * (ours.astype(float) - theirs)).sum() / w.sum(),
                "label agreement": (both["type"] == both["think"]).mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="step 2 --out (holds <variant>/sample.parquet)")
    parser.add_argument(
        "--audit",
        nargs="+",
        required=True,
        help="step 4 --out of the main audit; more dirs add disjoint score ranges (step 4 --max-score). "
        "Outputs go to the first.",
    )
    parser.add_argument("--grid-start", type=float, default=BAND_EDGES[0], help="lowest threshold reported")
    parser.add_argument("--confirm", nargs="*", default=[], help="step 4 --out of confirmation audits")
    parser.add_argument("--out", help="where the report and CSVs go (default: the first --audit dir)")
    parser.add_argument("--definition", default="template", choices=list(DEFINITIONS), help="for report.md")
    parser.add_argument(
        "--target-removal", type=float, nargs="+", default=[0.15, 0.20], help="token shares for fixed-removal points"
    )
    parser.add_argument(
        "--max-false-removal", type=float, nargs="+", default=[0.10, 0.15], help="false-removal rates to meet"
    )
    parser.add_argument("--min-removal", type=float, default=0.01, help="skip a domain that would lose less")
    parser.add_argument("--min-judged", type=int, default=30, help="judged pairs needed above a threshold")
    args = parser.parse_args()
    d, out = args.definition, args.out or args.audit[0]

    # Cell ids restart in every audit dir: offset them so the dirs' cells stay distinct.
    draws, cells, offset = [], [], 0
    for path in args.audit:
        draws.append(pd.read_parquet(f"{path}/draws.parquet").merge(labels(path), on="pair_id"))
        cells.append(pd.read_parquet(f"{path}/cells.parquet"))
        draws[-1]["cell"] += offset
        cells[-1]["cell"] += offset
        offset = int(cells[-1]["cell"].max()) + 1
    draws, cells = pd.concat(draws, ignore_index=True), pd.concat(cells, ignore_index=True)
    samples = {v: pd.read_parquet(f"{args.runs}/{v}/sample.parquet") for v in sorted(draws["variant"].unique())}
    confirm = [pd.read_parquet(f"{c}/draws.parquet").merge(labels(c), on="pair_id") for c in args.confirm]

    curves, points = all_curves(draws, cells, samples, args)
    fixed_removal = fixed_removal_rows(points, samples, d, args.target_removal)
    fixed_false = fixed_false_rows(points, samples, d, args.max_false_removal)
    recommendations = recommendation_rows(points, samples, d, args)
    shift = shift_rows(points, recommendations, samples, d, args.max_false_removal)
    confirmation = confirmation_rows(pd.concat(confirm), curves) if confirm else pd.DataFrame()
    gap = judge_gap_rows(out, draws)
    pairs = draws.drop_duplicates("pair_id")

    curves.to_csv(f"{out}/curves.csv", index=False)
    points.to_csv(f"{out}/operating_points.csv", index=False)
    recommendations.to_csv(f"{out}/recommendations.csv", index=False)
    pd.DataFrame(shift).to_csv(f"{out}/shift.csv", index=False)
    confirmation.to_csv(f"{out}/confirmation.csv", index=False)
    gap.to_csv(f"{out}/judge_gap.csv", index=False)

    rates, targets = ", ".join(map(pct, args.max_false_removal)), ", ".join(map(pct, args.target_removal))
    confirm_table = [
        {
            "variant": r["variant"],
            "quality": r["quality"],
            "domain": r["domain"] if r["domain"] == "all" else DOMAINS[r["domain"]],
            "threshold": thr(r["threshold"]),
            "n": r["n"],
            "precision [95% CI]": f"{pct(r[f'precision_{d}'])} [{pct(r[f'low_{d}'])}, {pct(r[f'high_{d}'])}]",
            "main-audit estimate": pct(r[f"main_{d}"]),
        }
        for r in confirmation.to_dict("records")
    ]
    gap_table = [
        {
            "definition": r["definition"],
            "pairs": r["pairs"],
            "study labels": pct(r["study labels"]),
            "thinking": pct(r["thinking"]),
            "gap": f"{100 * r['gap']:+.1f} pp",
            "same type": pct(r["label agreement"]),
        }
        for r in gap.to_dict("records")
    ]
    report = [
        f"# SemDedup report: {os.path.basename(os.path.normpath(os.path.join(args.runs, '..')))}\n",
        (
            f"A removal counts as correct under **{d}**: {', '.join(sorted(DEFINITIONS[d]))}. The other definitions are "
            "in the CSV files. Recall at t: of the true duplicates flagged at 0.95, the share removed at t.\n"
        ),
        "## 1. Summary\n",
        (
            f"**Fixed removal** ({targets} of tokens): the threshold that removes that share, with its precision and "
            "recall. Compare `-pre` and `-post` rows for the thresholds before vs after quality filtering.\n"
        ),
        md_table(fixed_removal),
        (
            f"**Fixed wrong removals** (at most {rates}): the lowest threshold that meets the rate there and at every "
            f"higher threshold (with {args.min_judged}+ judged pairs above it), with what it removes.\n"
        ),
        md_table(fixed_false),
        "## 2. Per-domain recommendation\n",
        (
            f"Per domain and rate ({rates}): the lowest threshold that meets the rate in that domain. Skip a domain "
            f"where that removes less than {pct(args.min_removal)} of its tokens.\n"
        ),
        md_table(recommendations.drop(columns=["rate", "domain_code", "threshold_used"]).to_dict("records")),
        "## 3. Data shift (share of tokens)\n",
        (
            "Before removal, and after removal at each rate: with the per-domain thresholds above (skipped domains "
            "untouched) and with the single threshold from the summary.\n"
        ),
        md_table(shift),
        "## 4. Confirmation audit\n",
        (
            f"Uniform draws of the docs removed at each chosen threshold: precision ({d}) with a Wilson 95% interval, "
            "next to the main-audit estimate at the same threshold. Quote these numbers.\n"
            if confirm
            else "Not run yet: draw it with `step4_audit_pairs.py --confirm <thresholds>` and pass `--confirm <dir>`.\n"
        ),
        md_table(confirm_table),
        "## 5. Judge\n",
        f"{len(pairs):,} pairs, {pct(pairs['type'].notna().mean())} resolved. Types: "
        + ", ".join(f"{t} {pct(v)}" for t, v in pairs["type"].value_counts(normalize=True).items())
        + "\n",
        (
            "Study labels (no thinking, tie-break on disagreement) vs thinking on every pair, on the re-judged share; "
            "a positive gap means the study labels overstate precision.\n"
            if len(gap)
            else "Thinking re-judge not run yet: judge `rejudge_input/` with judge/think.yaml into `judged_rejudge/`.\n"
        ),
        md_table(gap_table),
    ]
    with open(f"{out}/report.md", "w") as f:
        f.write("\n".join(report))
    print(f"wrote {out}/report.md")


if __name__ == "__main__":
    main()
