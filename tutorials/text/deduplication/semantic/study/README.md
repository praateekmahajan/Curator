# SemDedup study: where to dedup, and at which threshold

This tutorial runs one fixed SemDedup pipeline on any corpus that has embeddings, a quality score and domain labels. It
compares four variants and measures precision with an LLM judge. Every step is one script, built on Curator's own
stages and workflows, and writes files you can inspect before running the next step.

| Variant | k-means over | Clusters |
|---|---|---|
| `global-pre` | all docs | 2000 |
| `global-post` | high+mid docs (top 50% of tokens by quality score) | 1000 |
| `domain-pre` | all docs, one run per domain | scaled down by the domain's size (below) |
| `domain-post` | high+mid docs, one run per domain | same rule |

A per-domain run gets `ceil(k x docs in the domain / docs in the variant)` clusters, with k = 2000 before and 1000
after quality filtering, so every domain run has the same mean cluster size as its global run. For example, before
filtering a domain that holds 5% of the docs gets 100 clusters, and a domain with 0.5% gets 10.

All variants use 3 probes (a doc is compared in its 3 nearest clusters) and the same keep order. The first doc in
this order is the one kept:

1. Longer length decile.
2. Newer snapshot.
3. Higher quality decile.
4. Longer doc.
5. Lower id.

Quality is the third key, so a pre-filter variant can keep a low-quality copy and drop the high+mid one. Step 6
reports how often this happens (`keeper_low`).

## Audits

- **Main audit (picks the threshold).** Per variant, from the docs that would be removed at 0.95, one doc per
  k-means cluster x cosine band (x quality before filtering), weighted by its cell's size. Every cluster and band is
  represented. From this one audit step 6 gets, at any threshold t >= 0.95:
  - **precision**: the weighted share of removals that are correct; false-removal rate = 1 - precision;
  - **recall**: of the true duplicates flagged at 0.95, the share still removed at t;
  - **removal**: the share of docs and tokens removed, from the step 3 sample.

  Per-domain and per-quality numbers re-weight the same draws by each cell's docs in that slice
  (post-stratification).
- **Confirmation audit (the number to quote).** Once thresholds are chosen, ~300 uniform removed docs per variant
  (and per domain, with `--per-domain`) at each of them, reported as plain precision with a Wilson 95% interval.
- **Thinking re-judge (judge bias).** A random 5% of the main audit's pairs is also judged with thinking on every
  pair; step 6 reports how far the study's labels (no thinking, tie-break on disagreement) differ, per definition.

All audits judge a removed doc against the doc that caused its removal (`max_id`, the doc that is kept). The judge
labels a relation type, and step 6 turns the type into a verdict under four definitions. Every result is given for
all docs, for high+mid docs and for low-quality docs.

| Definition | Counts as a correct removal |
|---|---|
| strict | `exact`, `near_exact` |
| template | strict + `template` |
| lenient | template + `subset`, when the removed doc is not longer than the kept one |
| very_lenient | lenient + `revision` |

## Running

Run each step from this directory with `PYTHONPATH` pointing at it, so that Ray workers can import `study.py` and
the corpus adapters. The Curator steps (1, 2, 7) start Ray with `SlurmRayClient`: run them on one node, or with
`srun --ntasks-per-node=1` across several nodes of an allocation (see `tutorials/slurm/`).

```bash
cd tutorials/text/deduplication/semantic/study && export PYTHONPATH=$PWD:$PYTHONPATH
OUT=/path/to/study/26snap   # one directory per corpus
```

1. Prepare the input (CPU). This first computes `$OUT/cutoffs.json` from a 1% sample of the docs: the high+mid score
   cutoff (top 50% of characters) and the length and quality decile edges. It then writes `$OUT/input/{low,high_mid}/domain_<d>/`.
   Check `cutoffs.json` before going on: for the 26 snapshots `hm_cut` should be close to 0.235.
   ```bash
   python step1_prepare.py --corpus 26snap --out $OUT
   ```
2. Run k-means and pairwise for each variant (GPU). This writes `$OUT/runs/<variant>[/domain_<d>]/`. No threshold
   is applied yet.
   ```bash
   for v in global-pre global-post domain-pre domain-post; do
     python step2_semdedup.py --input $OUT/input --out $OUT/runs --variant $v
   done
   ```
3. Sample each variant (CPU). This writes `$OUT/runs/<variant>/sample.parquet`: about 0.1% of docs, each with its
   best match and cosine.
   ```bash
   for v in global-pre global-post domain-pre domain-post; do
     python step3_sample.py --input $OUT/input --runs $OUT/runs --variant $v
   done
   ```
4. Draw the main audit (CPU). This writes `$OUT/audit/{draws.parquet,cells.parquet,judge_input/,rejudge_input/}`.
   ```bash
   python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/audit
   ```
5. Judge the pairs (GPU). Serve the judge model with any OpenAI-compatible server. DeepSeek-V4.1-Flash needs its own
   vLLM container, so start it yourself and pass `--endpoint`. The two orders of each pair are two judge columns.
   Step 4 keeps up to 100k characters per document (~25k tokens), so serve with `--max-model-len 131072` or lower
   step 4's `--max-chars`.
   ```bash
   python ../../../../eval/llm_judge/run_llm_judge.py --judge-config judge/nothink.yaml \
     --endpoint http://localhost:8000/v1 --input-path $OUT/audit/judge_input --input-format parquet \
     --output-path $OUT/audit/judged_nothink --output-format parquet
   ```
   Judge `rejudge_input/` the same way with `judge/think.yaml` into `judged_rejudge/`.
6. Report (CPU). This writes `$OUT/audit/report.md` and CSV files.
   ```bash
   python step6_report.py --runs $OUT/runs --audit $OUT/audit
   ```
   The first time, this writes `tiebreak_input/` for the pairs whose two orders disagree. Judge those with
   `judge/think.yaml` into `judged_think/`, then rerun step 6. The report has five sections:
   1. **Summary**, per variant, for all docs and for high+mid:
      - the threshold that removes 15% (and 20%) of tokens, with its precision and recall;
      - the lowest threshold with at most 10% (and 15%) wrong removals, with the tokens and docs it removes, its recall, and
        how often the kept copy is low quality.

      The `-pre` rows give the thresholds for dedup before quality filtering.
   2. **Per-domain recommendation**: that threshold per domain, or "skip" when a domain would lose less than 1% of
      its tokens (wasted compute) or never reaches the precision target.
   3. **Data shift**: each domain's share of tokens, and the high+mid share, before and after removal. It is shown
      twice: with the per-domain thresholds, and with one threshold for everything.
   4. **Confirmation audit**: plain precision with a 95% interval at the chosen thresholds, next to the main-audit
      estimate (empty until step 7 below).
   5. **Judge**: pairs, share resolved, relation types, and the gap to thinking on every pair.

   Each target takes a list, e.g. `--target-removal 0.1 0.15 0.2 --max-false-removal 0.05 0.1 0.15`; the report
   gets one row per value, and the per-domain verdicts and data shift are given for every false-removal rate.
   Other flags: `--min-removal` and `--definition`
   (template by default). `curves.csv` has every measure for every definition on a 0.0005 threshold grid.
7. Confirm the chosen thresholds: draw them, judge them with step 5's commands on `$OUT/confirm`, and add them to the report.
   ```bash
   python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/confirm --confirm 0.97 --per-domain
   python step6_report.py --runs $OUT/runs --audit $OUT/audit --confirm $OUT/confirm
   ```
8. Write the removal list:
   ```bash
   python step7_remove.py --runs $OUT/runs --variant global-post --threshold 0.97
   ```

For a smoke test, add `--max-files 20` to step 1 and point every later step at that output.

## Input schema

Step 1 writes, and every later step reads, one row per doc. The adapter supplies the raw columns; step 1 derives the
rest the same way for every corpus.

| Column | Type | From | Meaning |
|---|---|---|---|
| `id` | int64 | adapter | Unique doc id. It must also be the key that `fetch_texts` understands. |
| `embedding` | float32[dims] | adapter | Normalisation is not needed; KMeans normalises. |
| `domain` | uint8 | adapter | Index into `study.DOMAINS`; 255 = missing (left out of all variants). |
| `score` | float32 | adapter | Quality score; higher = better. |
| `char_len` | int32 | adapter | Characters in the doc. |
| `snapshot` | int8 | adapter | Larger = newer. |
| `hm` | int8 | step 1 | 1 = high+mid (`score >= hm_cut`), 0 = low. |
| `ldec`, `qdec` | int8 | step 1 | Length and quality decile, 0..9. |

## Adding a corpus (e.g. the 2-snapshot data)

Write `corpus_<name>.py` next to `corpus_26snap.py` with three functions, then pass `--corpus <name>` to steps 1
and 4. Nothing else changes.

```python
def embedding_files() -> list[str]: ...  # the files step 1 maps over
def read(path: str, dims: int | None) -> pyarrow.Table: ...  # one file -> the adapter columns; no embedding if dims is None
def fetch_texts(ids: numpy.ndarray) -> pandas.DataFrame: ...  # columns id, text (the field that was embedded)
```

Step 1 computes the corpus's own cutoffs by default, weighting by characters, so high+mid is the top 50% of that corpus's characters. `established_cutoffs.json` holds the production cutoffs of this quality classifier (high >= 0.484, mid >= 0.235, set on tokens; characters give 0.497 / 0.255) and the study runs both corpora with it: `--cutoffs established_cutoffs.json`. To put a
second corpus on the first one's scale instead, pass `--cutoffs <first corpus>/cutoffs.json`.

## Files

| File | What it does |
|---|---|
| `study.py` | Variants, cosine bands, duplicate definitions, quality share, hash sampling, corpus loading |
| `corpus_26snap.py` | Adapter for the 26 English snapshots (600M embeddings, first 512 dims) |
| `step1_prepare.py` ... `step7_remove.py` | The steps above |
| `judge/` | `system.jinja` (relation-type prompt v2), A/B and B/A templates, no-thinking and thinking configs |
| `test_study.py` | CPU tests for sampling, cutoffs, decoding, weighting, label resolution and precision |
