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
from step4_audit_pairs import draw_confirm, draw_main, truncate
from step6_report import at_precision, at_removal, correct, curve, grid, resolve, slice_draws, wilson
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
    # token weights: the top doc alone holds half the tokens -> hm_cut is the top score
    tokens = np.array([1] * 9 + [9])
    assert compute_cutoffs(score, char_len, tokens)["hm_cut"] == np.float32(0.9)
    assert compute_cutoffs(score, char_len, tokens)["weighted_by"] == "tokens"

    lengths = np.arange(10) * 10
    cutoffs["ldec_edges"] = compute_cutoffs(score, lengths)["ldec_edges"]
    table = add_derived(pa.table({"score": score, "char_len": lengths}), cutoffs)
    assert table["hm"].to_pylist() == [0] * 5 + [1] * 5
    assert table["qdec"].to_pylist() == list(range(10))
    assert table["ldec"].to_pylist() == list(range(10))


def test_band_of() -> None:
    assert band_of(np.array([0.9, 0.95, 0.9699, 0.97, 1.0])).tolist() == [-1, 0, 2, 3, len(BAND_EDGES) - 1]


def test_truncate_keeps_head_and_tail() -> None:
    text = "a" * 300 + "b" * 100
    out = truncate(text, 100)
    assert out.startswith("a" * 75) and out.endswith("b" * 25) and "[... 300 characters omitted ...]" in out
    assert truncate("short", 100) == "short"


def test_main_audit_draws_one_doc_per_cluster_band_quality() -> None:
    # 10 clusters x 2 bands x 2 quality buckets, 5 docs each, plus docs below 0.95 that must not be drawn
    sample = pd.DataFrame(
        {
            "cluster": np.repeat(np.arange(10), 20),
            "score": np.tile(np.repeat([0.951, 0.9995], 10), 10),
            "hm": np.tile(np.repeat([0, 1], 5), 20),
            "domain": np.tile([0, 1], 100),
        }
    )
    sample = pd.concat([sample, sample.assign(score=0.5)], ignore_index=True)
    draws, cells = draw_main(sample, "global-pre", per_cell=1, seed=0)
    assert len(draws) == 40  # every cluster x band x quality, once
    assert (draws["weight"] == 5).all()
    assert draws.groupby(["cluster", "band", "hm"]).size().eq(1).all()
    assert cells["docs"].sum() == 200 and (cells["drawn"] == 1).all()

    post, _ = draw_main(sample[sample["hm"] == 1], "global-post", per_cell=1, seed=0)
    assert len(post) == 20  # no quality split after filtering

    # a lower range: only [0.93, 0.95) is drawn, disjoint from the default audit above
    low = pd.concat([sample, sample.assign(score=0.94)], ignore_index=True)
    lower, _ = draw_main(low, "global-pre", per_cell=1, seed=0, edges=[0.93, 0.945], max_score=0.95)
    assert len(lower) == 20 and (lower["score"] == 0.94).all() and (lower["band"] == 0).all()


def test_slice_weights_are_post_stratified() -> None:
    # cell 0 holds 3 docs of domain 0 and 1 of domain 1; one doc was drawn from it
    draws = pd.DataFrame({"cell": [0, 1], "weight": [4.0, 2.0]})
    cells = pd.DataFrame({"cell": [0, 0, 1], "domain": [0, 1, 1], "hm": 1, "docs": [3, 1, 2], "drawn": [1, 1, 1]})
    assert slice_draws(draws, cells, "all", "all")["weight"].tolist() == [4.0, 2.0]
    assert slice_draws(draws, cells, "all", 0)["weight"].tolist() == [3.0]
    assert slice_draws(draws, cells, "all", 1)["weight"].tolist() == [1.0, 2.0]


def test_confirm_draws_are_uniform_per_threshold_and_domain() -> None:
    sample = pd.DataFrame({"domain": np.repeat([0, 1], 500), "score": np.tile(np.linspace(0.9, 1.0, 500), 2)})
    drawn = draw_confirm(sample, [0.97, 0.99], per_domain=True, n=10, seed=0)
    assert drawn.groupby(["threshold", "stratum"]).size().eq(10).all()
    assert (drawn["score"] >= drawn["threshold"]).all()
    assert set(drawn["stratum"]) == {"all", "0", "1"}
    assert set(draw_confirm(sample, [0.97], per_domain=False, n=10, seed=0)["stratum"]) == {"all"}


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
    c = curve(draws, sample, grid()).set_index("threshold")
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


def test_recall_is_relative_to_the_duplicates_flagged_at_095() -> None:
    # correct removals: weight 30 at 0.951 and 10 at 0.9995 -> recall 1 at 0.95, 10/40 at 0.9995
    draws = pd.DataFrame(
        {
            "score": [0.951, 0.9995, 0.9995],
            "weight": [30, 10, 5],
            "type": ["exact", "exact", "distinct"],
            "len_1": 1,
            "len_2": 1,
        }
    )
    sample = pd.DataFrame({"score": [0.951, 0.9995], "char_len": 1, "keeper_hm": 1})
    c = curve(draws, sample, grid()).set_index("threshold")
    assert c.loc[0.95, "recall_strict"] == 1.0
    assert abs(c.loc[0.9995, "recall_strict"] - 0.25) < 1e-9
    assert abs(c.loc[0.9995, "precision_strict"] - 10 / 15) < 1e-9


def test_wilson() -> None:
    low, high = wilson(90, 100)
    assert 0.82 < low < 0.83 and 0.94 < high < 0.95


def test_read_rows_any_order(tmp_path) -> None:  # noqa: ANN001
    path = str(tmp_path / "f.parquet")
    pq.write_table(pa.table({"t": [f"r{i}" for i in range(100)]}), path, row_group_size=7)
    assert _read_rows(path, np.array([93, 2, 50]), "t") == ["r93", "r2", "r50"]


def _judged(pairs: pd.DataFrame, rng: np.random.Generator, flip: float) -> pd.DataFrame:
    """Fake judge output: higher cosine -> more often a duplicate; `flip` of the BA orders disagree."""
    kind = np.where(rng.random(len(pairs)) < (pairs["score"].to_numpy() - 0.95) * 18, "template", "distinct")
    other = np.where(rng.random(len(pairs)) < flip, "revision", kind)
    return pd.DataFrame(
        {
            "pair_id": pairs["pair_id"].to_numpy(),
            "text_1": "a",
            "text_2": "b",
            "len_1": 1,
            "len_2": 1,
            "relation_ab": [{"type": {"score": k, "reasoning": ""}} for k in kind],
            "relation_ba": [{"type": {"score": k, "reasoning": ""}} for k in other],
        }
    )


def test_report_end_to_end(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import sys

    import step6_report

    rng = np.random.default_rng(0)
    runs, audit, confirm = (tmp_path / "corpus" / x for x in ("runs", "audit", "confirm"))
    draws, cells, confirm_draws = [], [], []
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
                "cluster": rng.integers(0, 20, n),
            }
        )
        (runs / variant).mkdir(parents=True)
        sample.to_parquet(runs / variant / "sample.parquet")
        sample = sample.dropna(subset=["score"]).astype({"max_id": np.int64})
        d, c = draw_main(sample, variant, per_cell=1, seed=0)
        draws.append(d.assign(variant=variant, stratum="all"))
        cells.append(c.assign(variant=variant))
        confirm_draws.append(draw_confirm(sample, [0.97], per_domain=True, n=40, seed=0).assign(variant=variant))
    for path, frames in ((audit, draws), (confirm, confirm_draws)):
        frame = pd.concat(frames, ignore_index=True)
        frame["pair_id"] = frame["id"].astype(str) + "-" + frame["max_id"].astype(str)
        (path / "judged_nothink").mkdir(parents=True)
        frame.to_parquet(path / "draws.parquet")
        _judged(frame.drop_duplicates("pair_id"), rng, 0.05).to_parquet(path / "judged_nothink" / "part.parquet")
    pd.concat(cells, ignore_index=True).to_parquet(audit / "cells.parquet")
    main_draws = pd.read_parquet(audit / "draws.parquet").drop_duplicates("pair_id")
    (audit / "judged_rejudge").mkdir()
    _judged(main_draws.sample(frac=0.2, random_state=0), rng, 0.0).to_parquet(
        audit / "judged_rejudge" / "part.parquet"
    )

    argv = ["step6", "--runs", str(runs), "--audit", str(audit), "--confirm", str(confirm), "--min-judged", "5"]
    argv += ["--target-removal", "0.1", "0.2", "--max-false-removal", "0.1", "0.2"]
    monkeypatch.setattr(sys, "argv", argv)
    step6_report.main()
    report = (audit / "report.md").read_text()
    for heading in ("## 1. Summary", "## 2. Per-domain", "## 3. Data shift", "## 4. Confirmation", "## 5. Judge"):
        assert heading in report
    assert "| 20.0% |" in report  # one row per target and rate
    assert "per-domain, <=20.0%" in report
    assert (audit / "tiebreak_input").exists()
    for name in ("curves", "operating_points", "recommendations", "shift", "confirmation", "judge_gap"):
        assert len(pd.read_csv(audit / f"{name}.csv"))
    confirmation = pd.read_csv(audit / "confirmation.csv")
    assert set(confirmation["domain"].astype(str)) == {"all", "0", "1", "2"}  # overall + per domain


def test_fetch_texts_maps_ids_to_rows_of_their_source_file(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import corpus_26snap

    paths = {}
    for file_idx in (7, 9):
        paths[file_idx] = str(tmp_path / f"{file_idx}.parquet")
        pq.write_table(pa.table({"markdown": [f"f{file_idx}r{i}" for i in range(20)]}), paths[file_idx])
    monkeypatch.setattr(corpus_26snap, "_manifest", lambda: pd.Series(paths))
    ids = np.array([(9 << 32) | 3, (7 << 32) | 15, (9 << 32) | 3], dtype=np.int64)
    texts = corpus_26snap.fetch_texts(ids).set_index("id")["text"]
    assert texts.to_dict() == {(7 << 32) | 15: "f7r15", (9 << 32) | 3: "f9r3"}


def test_corpus_2snap_read_and_fetch(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import corpus_2snap

    for snap, rows in (("CC-2013-20", 3), ("CC-2025-26", 2)):
        (tmp_path / snap / "eng_Latn").mkdir(parents=True)
        emb = pa.array([[float(r)] * 8 for r in range(rows)], type=pa.list_(pa.float16()))
        pq.write_table(
            pa.table(
                {
                    "quality_score": pa.array([0.1 * r for r in range(rows)], pa.float32()),
                    "quality_domain": ["mathematics", "sports", "unknown"][:rows],
                    "quality_n_tokens": pa.array([10 * (r + 1) for r in range(rows)], pa.int32()),
                    "markdown": [f"{snap}-{r}" * (r + 1) for r in range(rows)],
                    corpus_2snap.EMBEDDING: emb,
                }
            ),
            tmp_path / snap / "eng_Latn" / "a.parquet",
        )
    monkeypatch.setattr(corpus_2snap, "ROOT", str(tmp_path))
    corpus_2snap.embedding_files.cache_clear()
    corpus_2snap._file_idx.cache_clear()
    old, new = corpus_2snap.embedding_files()

    t = corpus_2snap.read(old, dims=4)
    assert t["id"].to_pylist() == [0, 1, 2]
    assert t["domain"].to_pylist() == [5, 6, 255]  # mathematics, sports, unknown label
    assert t["snapshot"].to_pylist() == [0, 0, 0]
    assert t["char_len"].to_pylist() == [12, 24, 36]
    assert t["n_tokens"].to_pylist() == [10, 20, 30]
    assert t["embedding"].type.list_size == 4 and t["embedding"][2].as_py() == [2.0] * 4
    assert corpus_2snap.read(new, dims=None)["snapshot"].to_pylist() == [15, 15]
    assert "embedding" not in corpus_2snap.read(new, dims=None).column_names

    texts = corpus_2snap.fetch_texts(np.array([(1 << 32) | 1, 2])).set_index("id")["text"].to_dict()
    assert texts == {2: "CC-2013-20-2" * 3, (1 << 32) | 1: "CC-2025-26-1" * 2}


def test_soft_replay_visit_rank() -> None:
    """A4 arm visits in reverse of the A1 keep order (keeper last); A3 in the A4 worker's hashed order."""
    from soft_replay import visit_rank  # subset_1t/ on PYTHONPATH

    docs = {
        "id": np.arange(5),
        "ldec": np.array([9, 9, 9, 9, 0], dtype=np.int8),
        "snapshot": np.array([25, 25, 25, 3, 25], dtype=np.int8),
        "char_len": np.array([100, 500, 500, 900, 900]),
    }
    # A1 keeps first: ldec, snapshot, char_len descending, id ascending -> 1, 2, 0, 3, 4
    np.testing.assert_array_equal(np.argsort(visit_rank("a4", docs)), [4, 3, 0, 2, 1])
    key = (docs["id"].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(0xA4A4A4A4)
    np.testing.assert_array_equal(np.argsort(visit_rank("a3", docs)), np.argsort(key))
