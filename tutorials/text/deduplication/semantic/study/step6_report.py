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

"""Step 6: resolve the judge labels and report precision and removal.

Label of a pair: the no-thinking type if both document orders agree, else the thinking tie-break's type if its
two orders agree, else unresolved. Unresolved and `unsure` pairs are left out of precision.

A removal is correct under (study.DEFINITIONS):
  strict     exact, near_exact
  template   + template
  lenient        + subset, when the removed doc is not longer than the kept one
  very_lenient   + revision

Every result is reported for quality = all, hm (high+mid) and low (pre-filter variants only).

Pooled audit (<audit_dir> = <out>/pooled): per variant x quality, and per variant x quality x domain, at every
band edge t:
  removed_docs, removed_chars   share of docs / characters with score >= t (step 3 sample)
  keeper_low                    share of those removals whose kept doc is low quality (pre-filter only)
  precision_<def>, n            weighted by the pooled draw weights over bands >= t
  -> <audit_dir>/precision.csv. Pick the threshold here.
Removal audit (<audit_dir> = <out>/removed-<t>): per variant x quality, precision with a Wilson 95% interval.
  -> <audit_dir>/precision.csv

When some pairs still need the tie-break, they are written to <audit_dir>/tiebreak_input/ (judge them with
judge/think.yaml into <audit_dir>/judged_think/ and rerun this step).

    python step6_report.py --runs $OUT/runs --audit-dir $OUT/audit/pooled
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from study import BAND_EDGES, DEFINITIONS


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


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def read_dir(path: str) -> pd.DataFrame | None:
    """All judge output under `path` (run_llm_judge.py --output-format parquet), or None."""
    files = glob.glob(f"{path}/**/*.parquet", recursive=True)
    return pd.concat(map(pd.read_parquet, files), ignore_index=True) if files else None


def labels(audit_dir: str) -> pd.DataFrame:
    """pair_id, type, len_1, len_2 for every judged pair; writes tiebreak_input/ when needed."""
    nothink = read_dir(f"{audit_dir}/judged_nothink")
    if nothink is None:
        msg = f"no judge output in {audit_dir}/judged_nothink (step 5)"
        raise FileNotFoundError(msg)
    types = resolve(nothink)
    think = read_dir(f"{audit_dir}/judged_think")
    if think is not None:
        types = pd.concat([types, resolve(think).drop(types.index, errors="ignore")])

    pending = nothink[~nothink["pair_id"].isin(types.index)]
    if think is None and len(pending):
        os.makedirs(f"{audit_dir}/tiebreak_input", exist_ok=True)
        pending[["pair_id", "text_1", "text_2", "len_1", "len_2"]].to_parquet(
            f"{audit_dir}/tiebreak_input/part-00000.parquet", index=False
        )
        print(f"{len(pending):,} of {len(nothink):,} pairs disagree: judge {audit_dir}/tiebreak_input with think.yaml")
    out = nothink[["pair_id", "len_1", "len_2"]].assign(type=nothink["pair_id"].map(types))
    print(f"resolved {out['type'].notna().mean():.1%} of {len(out):,} pairs")
    return out


QUALITY = {"all": None, "hm": 1, "low": 0}


def pooled_rows(draws: pd.DataFrame, sample: pd.DataFrame) -> list[dict]:
    rows = []
    for i, t in enumerate(BAND_EDGES):
        removed = sample["score"] >= t
        row = {
            "threshold": t,
            "removed_docs": removed.mean(),
            "removed_chars": sample.loc[removed, "char_len"].sum() / sample["char_len"].sum(),
            "keeper_low": (sample.loc[removed, "keeper_hm"] == 0).mean(),
        }
        above = draws[(draws["band"] >= i) & draws["type"].notna() & (draws["type"] != "unsure")]
        row["n"] = len(above)
        for definition in DEFINITIONS:
            ok = correct(above["type"], above["len_1"], above["len_2"], definition)
            row[f"precision_{definition}"] = (above["weight"] * ok).sum() / above["weight"].sum()
        rows.append(row)
    return rows


def quality_slices(draws: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    """(variant, quality, draws) for quality all/hm/low; post-filter variants have no low-quality docs."""
    return [
        (variant, quality, group if hm is None else group[group["hm"] == hm])
        for variant, group in draws.groupby("variant")
        for quality, hm in QUALITY.items()
        if not (hm == 0 and variant.endswith("-post"))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="step 2 --out (holds <variant>/sample.parquet)")
    parser.add_argument("--audit-dir", required=True, help="step 4 output: <out>/pooled or <out>/removed-<t>")
    args = parser.parse_args()

    draws = pd.read_parquet(f"{args.audit_dir}/draws.parquet").merge(labels(args.audit_dir), on="pair_id")
    rows = []
    pooled = os.path.basename(args.audit_dir.rstrip("/")) == "pooled"
    for variant, quality, group in quality_slices(draws):
        if pooled:
            sample = pd.read_parquet(f"{args.runs}/{variant}/sample.parquet")
            if QUALITY[quality] is not None:
                sample = sample[sample["hm"] == QUALITY[quality]]
            for domain, cell in [("all", group), *group.groupby("domain")]:
                cell_sample = sample if domain == "all" else sample[sample["domain"] == domain]
                rows += [
                    {"variant": variant, "quality": quality, "domain": domain, **r}
                    for r in pooled_rows(cell, cell_sample)
                ]
        else:
            judged = group[group["type"].notna() & (group["type"] != "unsure")]
            row = {"variant": variant, "quality": quality, "n": len(judged)}
            for definition in DEFINITIONS:
                k = correct(judged["type"], judged["len_1"], judged["len_2"], definition).sum()
                low, high = wilson(k, len(judged))
                row |= {
                    f"precision_{definition}": k / max(len(judged), 1),
                    f"low_{definition}": low,
                    f"high_{definition}": high,
                }
            rows.append(row)

    report = pd.DataFrame(rows)
    report.to_csv(f"{args.audit_dir}/precision.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.float_format", "{:.3f}".format):
        print(report)


if __name__ == "__main__":
    main()
