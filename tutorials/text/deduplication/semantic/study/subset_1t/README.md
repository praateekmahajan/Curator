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
| `soft_edges.py` | Soft SemDedup, GPU: Curator `PairwiseStage(top_k=64, min_similarity=0.93)` over the same k-means output; each doc's top-64 neighbours per cluster, home-cluster and probe edges kept separately (`via_probe`), one row per pair and cluster. |
| `soft_replay.py` | Soft SemDedup, CPU: Forge's sequential weighted rule (`weighted.py`) for every band config in `soft_configs.json`, for arm A3 (home cluster only, hashed order, as Jianxiao's A4 worker) and A4 (3 probes, reverse of the A1 keep order); `sweep.csv` per arm and kept/removed ids (with each removed doc's closest kept neighbour) for `--write` configs. Clusters are replayed independently in parallel: A3 equals one global replay; A4 removes a doc if any cluster holding it (home or probe) removes it. |
| `soft_configs.json` | Band configs: A4 weights 10/7/1.5 (x2, drop 20); iso-risk triplets r = 0.25..0.55 from the 1T audit and the r = 0.2 triplet shifted by 0..-0.02, each with and without a cap of 2 weak edges. |
| `soft_configs_15.json` | The 15%-token matching sweep: uncapped weak band, 0.98 / 0.97 / 0.96 shifted by d = -0.025..+0.005 (step 0.001); each arm takes the d that removes ~15% of tokens. Run sharded over N CPU nodes (`--shard I N`, then `--merge N`). |
| `soft_audit_sample.py` | Removal audit of a soft list: a uniform sample of its removed docs, each paired with its closest kept neighbour, as a step-3 sample for `step4_audit_pairs.py --confirm 0`; `--only-soft` keeps only docs A1 keeps. |

Paths, sizes and results: `tmp_ai_agent/semdedup-1t-subset/notes/HANDOFF.md`.
