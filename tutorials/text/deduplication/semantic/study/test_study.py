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

# ruff: noqa: S101, PLR2004, PT018
"""CPU checks for the study's own logic. Run from this directory: python -m pytest test_study.py"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from corpus_26snap import _read_rows, decode_rank_key
from step1_prepare import add_derived, compute_cutoffs
from step4_audit_pairs import draw_pooled, draw_removed, spread_sample, truncate
from step6_report import at_precision, at_removal, correct, curve, resolve, wilson
from study import BAND_EDGES, band_of, hash_sample_filter, hash_sample_mask


def test_hash_sample_is_stable_and_about_the_rate() -> None:
    ids = np.arange(200_000, dtype=np.int64) * 7919 + (5 << 32)
    table = pa.table({"id": ids})
    kept = ds.dataset(table).to_table(filter=hash_sample_filter(0.1))["id"].to_numpy()
    expected = ids[(((ids * np.int64(-7046029254386353131)) >> 32) & 0xFFFFFFFF) < int(0.1 * 2**32)]
    np.testing.assert_array_equal(kept, expected)
    np.testing.assert_array_equal(ids[hash_sample_mask(ids, 0.1)], expected)
    assert 0.095 < len(kept) / len(ids) < 0.105


def test_decode_rank_key() -> None:
    key = np.array([(7 << 40) | (3 << 36) | (25 << 31) | 1234], dtype=np.int64)
    assert {k: int(v[0]) for k, v in decode_rank_key(key).items()} == {
        "char_len": 1234,
        "snapshot": 25,
        "ldec": 3,
        "qdec": 7,
    }


def test_cutoffs_split_characters_and_deciles() -> None:
    # 10 docs, scores 0.0..0.9; the 4 best hold 400 of 1000 chars, the 5 best 500 -> hm_cut is the 5th best (0.5)
    score = np.arange(10, dtype=np.float32) / 10
    char_len = np.full(10, 100)
    cutoffs = compute_cutoffs(score, char_len)
    assert cutoffs["hm_cut"] == np.float32(0.5)
    assert cutoffs["high_cut"] == np.float32(0.8)

    lengths = np.arange(10) * 10
    cutoffs["ldec_edges"] = compute_cutoffs(score, lengths)["ldec_edges"]
    table = add_derived(pa.table({"score": score, "char_len": lengths}), cutoffs)
    assert table["hm"].to_pylist() == [0] * 5 + [1] * 5
    assert table["qdec"].to_pylist() == list(range(10))
    assert table["ldec"].to_pylist() == list(range(10))


def test_spread_sample_covers_every_cluster() -> None:
    # 10 clusters of 100 rows: a draw of 10 takes exactly one row from each
    frame = pd.DataFrame({"domain": 0, "cluster": np.repeat(np.arange(10), 100), "row": np.arange(1000)})
    for seed in range(5):
        drawn = spread_sample(frame, 10, seed)
        assert sorted(drawn["cluster"]) == list(range(10))
        assert drawn["row"].is_unique


def test_band_of() -> None:
    assert band_of(np.array([0.9, 0.95, 0.9699, 0.97, 1.0])).tolist() == [-1, 0, 2, 3, len(BAND_EDGES) - 1]


def test_truncate_keeps_head_and_tail() -> None:
    text = "a" * 300 + "b" * 100
    out = truncate(text, 100)
    assert out.startswith("a" * 75) and out.endswith("b" * 25) and "[... 300 characters omitted ...]" in out
    assert truncate("short", 100) == "short"


def test_pooled_draw_weights_scale_back_to_the_sample() -> None:
    sample = pd.DataFrame({"hm": 1, "domain": 0, "cluster": np.arange(35) % 4, "score": [0.951] * 30 + [0.999] * 5})
    drawn = draw_pooled(sample, 10, seed=0)
    assert drawn.groupby("band")["weight"].sum().round(6).to_dict() == {0: 30.0, 9: 5.0}

    removed = draw_removed(sample, [0.95, 0.999], 10, seed=0)
    assert removed.groupby("threshold").size().to_dict() == {0.95: 10, 0.999: 5}
    assert (removed.loc[removed["threshold"] == 0.999, "score"] >= 0.999).all()


def test_resolve_and_correct() -> None:
    def judged(ab: str, ba: str) -> dict:
        return {"relation_ab": {"type": {"score": ab}}, "relation_ba": {"type": {"score": ba}}}

    rows = pd.DataFrame(
        [{"pair_id": "p1", **judged("template", "template")}, {"pair_id": "p2", **judged("exact", "subset")}]
    )
    assert resolve(rows).to_dict() == {"p1": "template"}

    types = pd.Series(["exact", "template", "subset", "subset"])
    len_1, len_2 = pd.Series([1, 1, 5, 50]), pd.Series([1, 1, 10, 10])
    assert correct(types, len_1, len_2, "strict").tolist() == [True, False, False, False]
    assert correct(types, len_1, len_2, "template").tolist() == [True, True, False, False]
    assert correct(types, len_1, len_2, "lenient").tolist() == [True, True, True, False]
    revision = pd.Series(["revision", "subset"])
    assert correct(revision, pd.Series([9, 50]), pd.Series([1, 10]), "lenient").tolist() == [False, False]
    assert correct(revision, pd.Series([9, 50]), pd.Series([1, 10]), "very_lenient").tolist() == [True, False]


def test_curve_weights_precision_recall_and_removal() -> None:
    # band 0 holds 90 docs (judged wrong), band 9 holds 10 (judged right); 2 draws each, weighted to the cell size
    draws = pd.DataFrame(
        {
            "score": [0.951, 0.951, 0.9995, 0.9995],
            "weight": [45, 45, 5, 5],
            "type": ["distinct"] * 2 + ["exact"] * 2,
            "len_1": 1,
            "len_2": 1,
        }
    )
    sample = pd.DataFrame({"score": [0.951] * 90 + [0.9995] * 10, "char_len": 1, "keeper_hm": 1})
    c = curve(draws, sample).set_index("threshold")
    assert abs(c.loc[0.95, "precision_strict"] - 0.1) < 1e-9
    assert c.loc[0.999, "precision_strict"] == 1.0
    assert c.loc[0.95, "recall_strict"] == 1.0
    assert c.loc[0.95, "removed_docs"] == 1.0
    assert abs(c.loc[0.999, "removed_chars"] - 0.1) < 1e-9

    c = c.reset_index()
    assert at_precision(c, "strict", 0.9, min_judged=1)["threshold"] == 0.9515  # first grid point above 0.951
    assert np.isnan(at_precision(c, "strict", 0.9, min_judged=3)["threshold"])  # too few judged above 0.951
    assert at_removal(c, 0.1)["threshold"] == 0.9515
    assert np.isnan(at_removal(c[c["threshold"] > 0.99].reset_index(drop=True), 0.5)["threshold"])


def test_wilson() -> None:
    low, high = wilson(90, 100)
    assert 0.82 < low < 0.83 and 0.94 < high < 0.95


def test_read_rows_any_order(tmp_path) -> None:  # noqa: ANN001
    path = str(tmp_path / "f.parquet")
    pq.write_table(pa.table({"t": [f"r{i}" for i in range(100)]}), path, row_group_size=7)
    assert _read_rows(path, np.array([93, 2, 50]), "t") == ["r93", "r2", "r50"]


def test_report_end_to_end(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import sys

    import step6_report

    rng = np.random.default_rng(0)
    runs, audit = tmp_path / "corpus" / "runs", tmp_path / "corpus" / "audit"
    draws = []
    for variant in ("global-pre", "global-post"):
        n = 4000
        sample = pd.DataFrame(
            {
                "id": np.arange(n),
                "domain": rng.integers(0, 3, n).astype(np.uint8),
                "hm": rng.integers(0, 2, n).astype(np.int8) if variant.endswith("pre") else np.int8(1),
                "char_len": rng.integers(100, 5000, n),
                "score": np.where(rng.random(n) < 0.7, rng.uniform(0.95, 1.0, n), np.nan),
                "max_id": rng.integers(0, n, n),
                "keeper_hm": rng.integers(0, 2, n),
                "cluster": rng.integers(0, 50, n),
            }
        )
        (runs / variant).mkdir(parents=True)
        sample.to_parquet(runs / variant / "sample.parquet")
        sample = sample.dropna(subset=["score"])
        sample["max_id"] = sample["max_id"].astype(np.int64)
        draws += [
            draw_pooled(sample, 20, seed=0).assign(variant=variant),
            draw_removed(sample, [0.97, 0.99], 50, seed=0).assign(variant=variant),
        ]
    draws = pd.concat(draws, ignore_index=True)
    draws["pair_id"] = draws["id"].astype(str) + "-" + draws["max_id"].astype(str)
    (audit / "judged_nothink").mkdir(parents=True)
    draws.to_parquet(audit / "draws.parquet")

    pairs = draws.drop_duplicates("pair_id")
    # higher cosine -> more often a duplicate; a few pairs where the two orders disagree
    kind = np.where(rng.random(len(pairs)) < (pairs["score"].to_numpy() - 0.95) * 18, "template", "distinct")
    other = np.where(rng.random(len(pairs)) < 0.05, "revision", kind)
    pd.DataFrame(
        {
            "pair_id": pairs["pair_id"],
            "text_1": "a",
            "text_2": "b",
            "len_1": 1,
            "len_2": 1,
            "relation_ab": [{"type": {"score": k, "reasoning": ""}} for k in kind],
            "relation_ba": [{"type": {"score": k, "reasoning": ""}} for k in other],
        }
    ).to_parquet(audit / "judged_nothink" / "part.parquet")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "step6",
            "--runs",
            str(runs),
            "--audit",
            str(audit),
            "--min-judged",
            "5",
            "--target-removal",
            "0.1",
            "0.2",
            "--max-false-removal",
            "0.1",
            "0.2",
        ],
    )
    step6_report.main()
    report = (audit / "report.md").read_text()
    for heading in ("## 1. Summary", "## 2. Per-domain", "## 3. Data shift", "## 4. Removal audit", "## 5. Judge"):
        assert heading in report
    assert "| 20.0% |" in report  # one row per target and rate
    assert "per-domain, <=20.0%" in report
    assert (audit / "tiebreak_input").exists()
    for name in ("curves", "operating_points", "recommendations", "shift", "removal_audit"):
        assert len(pd.read_csv(audit / f"{name}.csv"))
