# 1T-token 40/30/30 sample of the 26 English snapshots, and SemDedup on it

A stratified ~1T-token sample (40% high / 30% mid / 30% low quality tokens), written as one Curator-ready input with
the 512-d 600M embedding, a text copy, and SemDedup (global, before quality filtering, no quality in the keep order)
with the threshold set to remove ~15% of tokens. Run from this directory with `study/` and this directory on
`PYTHONPATH`.

| script | what it does |
|---|---|
| `sample_1t.py` | Draws the sample from `en-extract/docs`: quality bucket from the score (>= 0.312 high, >= 0.114 mid), then a deterministic doc-id hash at a per-bucket rate so the token mix is 40/30/30. Writes the manifest and `summary.json`. |
| `build_subset.py` | Curator pipeline over the 600M embedding files: applies the same rule and writes `curator_input/` (`id`, `doc_id`, `quality_bucket`, `score`, `char_len`, `ldec`, `snapshot`, `domain`, `embedding` float32[512]); ids from Curator's id generator. |
| `verify_subset.py` | Checks `curator_input` against `summary.json`: rows per bucket, ids contiguous per file and disjoint. |
| `build_text.py` | Curator pipeline: the same rows (and ids, same order) with the source `text` and `markdown`. Restartable. |
| `semdedup_subset.py` | Curator `SemanticDeduplicationWorkflow` on `curator_input`: 1000 clusters, 3 probes; keep order length decile, snapshot, length, id. |
| `pick_threshold.py` | Threshold for ~15% token removal from the pairwise results; kept/removed ids; the shifted split and new 40/30/30 score cutoffs. |

Paths, sizes and results: `tmp_ai_agent/semdedup-1t-subset/notes/HANDOFF.md`.
