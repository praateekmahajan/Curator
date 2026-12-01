# SemDedup study: where to dedup, and at which threshold

This tutorial runs one fixed SemDedup pipeline on any corpus that has embeddings, a quality score and domain labels. It
compares four variants and measures precision with an LLM judge. Every step is one script, built on Curator's own
stages and workflows, and writes files you can inspect before running the next step.

| Variant | k-means over | Clusters |
|---|---|---|
| `global-pre` | all docs | 2000 |
| `global-post` | high+mid docs (top 50% of tokens by quality score) | 2000 |
| `domain-pre` | all docs, one run per domain | 2000 x domain's share of docs |
| `domain-post` | high+mid docs, one run per domain | same rule |

All variants use 3 probes (a doc is compared in its 3 nearest clusters) and the same keep order. The first doc in
this order is the one kept:

1. Longer length decile.
2. Newer snapshot.
3. Higher quality decile.
4. Longer doc.
5. Lower id.

Quality is the third key, so a pre-filter variant can keep a low-quality copy and drop the high+mid one. Step 6
reports how often this happens (`keeper_low`).

## Two audits

- **Pooled audit (picks the threshold).** It draws docs per variant x domain x quality x cosine band and weights each
  cell by its size. This gives a precision at every band edge in one judging pass.
- **Removal audit (checks the threshold).** It draws a uniform sample of the docs actually removed at the chosen
  threshold. This gives a plain precision with a 95% interval.

Both judge a removed doc against the doc that caused its removal (`max_id`, the doc that is kept). The judge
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
   cutoff (top 50% of characters) and the length and quality decile edges. It then writes `$OUT/input/hm={0,1}/`.
   Check `cutoffs.json` before going on: for the 26 snapshots `hm_cut` should be close to 0.235.
   ```bash
   python step1_prepare.py --corpus 26snap --out $OUT
   ```
2. Run k-means and pairwise for each variant (GPU). This writes `$OUT/runs/<variant>[/domain=<d>]/`. No threshold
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
4. Draw the pooled-audit pairs (CPU). This writes `$OUT/audit/pooled/{draws.parquet,judge_input/}`.
   ```bash
   python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/audit --audit pooled
   ```
5. Judge the pairs (GPU). Serve the judge model with any OpenAI-compatible server. DeepSeek-V4.1-Flash needs its own
   vLLM container, so start it yourself and pass `--endpoint`. The two orders of each pair are two judge columns.
   Step 4 keeps up to 100k characters per document (~25k tokens), so serve with `--max-model-len 131072` or lower
   step 4's `--max-chars`.
   ```bash
   python ../../../../eval/llm_judge/run_llm_judge.py --judge-config judge/nothink.yaml \
     --endpoint http://localhost:8000/v1 --input-path $OUT/audit/pooled/judge_input --input-format parquet \
     --output-path $OUT/audit/pooled/judged_nothink --output-format parquet
   ```
6. Report (CPU).
   ```bash
   python step6_report.py --runs $OUT/runs --audit-dir $OUT/audit/pooled
   ```
   The first time, this writes `tiebreak_input/` for the pairs whose two orders disagree. Judge those with
   `judge/think.yaml` into `judged_think/`, then rerun step 6. Pick the threshold from `precision.csv`.
7. Check the chosen threshold with a removal audit by repeating steps 4-6 with these flags:
   ```bash
   python step4_audit_pairs.py --corpus 26snap --runs $OUT/runs --out $OUT/audit --audit removed --threshold 0.97
   ```
   This writes `$OUT/audit/removed-0.97/`; judge it and report on it the same way as the pooled audit.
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

Step 1 computes the corpus's own cutoffs by default, so high+mid is the top 50% of that corpus's tokens. To put a
second corpus on the first one's scale instead, pass `--cutoffs <first corpus>/cutoffs.json`.

## Files

| File | What it does |
|---|---|
| `study.py` | Variants, cosine bands, duplicate definitions, quality share, hash sampling, corpus loading |
| `corpus_26snap.py` | Adapter for the 26 English snapshots (600M embeddings, first 512 dims) |
| `step1_prepare.py` ... `step7_remove.py` | The steps above |
| `judge/` | `system.jinja` (relation-type prompt v2), A/B and B/A templates, no-thinking and thinking configs |
| `test_study.py` | CPU tests for sampling, cutoffs, decoding, weighting, label resolution and precision |
