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

"""Step 1: write one corpus's embeddings + metadata as SemDedup input.

The corpus adapter (corpus_<name>.py) only reads raw columns: id, domain, quality score, char_len, snapshot and
the embedding. Everything derived is computed here, the same way for every corpus, in two passes:

1. Cutoffs (<out>/cutoffs.json), from a hash sample of the docs (--stats-rate, default 1%):
     hm_cut      quality score at which the docs above hold HIGH_MID_TOKEN_SHARE (50%) of the tokens:
                 high (top 20%) + mid (next 30%). Tokens come from the adapter's optional n_tokens column;
                 without it characters stand in for tokens.
     high_cut    the same at 20% (recorded, not used)
     qdec_edges  quality-score decile edges (by doc count)
     ldec_edges  char_len decile edges (by doc count)
   Skip it with --cutoffs <file> to reuse another corpus's cutoffs.
2. Write: adds hm (score >= hm_cut), qdec and ldec (0..9) and writes the rows split by quality:
     <out>/input/<low|high_mid>/domain_<d>/<name>.parquet   one file per task (--files-per-task input files)
   so the pre-filter variants read <out>/input, the post-filter ones <out>/input/high_mid, and a per-domain run
   its domain_<d> directories. (Curator's k-means takes whole files, so each slice needs its own files.)

    python step1_prepare.py --corpus 26snap --out $OUT
    python step1_prepare.py --corpus 2snap --out $OUT2 --cutoffs $OUT/cutoffs.json   # reuse 26-snapshot cutoffs
"""

import argparse
import hashlib
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from study import HIGH_MID_TOKEN_SHARE, QUALITY_DIRS, hash_sample_mask, load_corpus

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.core.client import SlurmRayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.tasks import FileGroupTask


def _name(path: str) -> str:
    return hashlib.sha1(path.encode()).hexdigest()[:16] + ".parquet"  # noqa: S324


class SampleStatsStage(ProcessingStage[FileGroupTask, FileGroupTask]):
    """Pass 1: the hash-sampled score and char_len of a task's files, one file per task in <out>/stats/."""

    name = "sample_stats"

    def __init__(self, corpus: str, output_path: str, rate: float):
        self.corpus, self.output_path, self.rate = corpus, output_path, rate

    def process(self, task: FileGroupTask) -> FileGroupTask:
        corpus = load_corpus(self.corpus)
        tables = [corpus.read(path, dims=None) for path in task.data]
        tables = [
            t.select([c for c in ("id", "score", "char_len", "n_tokens") if c in t.column_names]) for t in tables
        ]
        table = pa.concat_tables(tables)
        # one file per task: reading back one file per input file (524k for the 26 snapshots) is slow
        out = f"{self.output_path}/stats/{_name(''.join(task.data))}"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        pq.write_table(table.filter(hash_sample_mask(table["id"].to_numpy(), self.rate)), out)
        return FileGroupTask(
            dataset_name=task.dataset_name, data=[out], _metadata=task._metadata, _stage_perf=task._stage_perf
        )


class PrepareStage(ProcessingStage[FileGroupTask, FileGroupTask]):
    """Pass 2: raw columns + embedding -> the input schema (README), one file per task x quality x domain."""

    name = "prepare_semdedup_input"

    def __init__(self, corpus: str, output_path: str, dims: int, cutoffs: dict):
        self.corpus, self.output_path, self.dims, self.cutoffs = corpus, output_path, dims, cutoffs

    def process(self, task: FileGroupTask) -> FileGroupTask:
        corpus = load_corpus(self.corpus)
        table = pa.concat_tables([corpus.read(path, self.dims) for path in task.data])
        table = add_derived(table, self.cutoffs)
        name, outputs = _name("".join(task.data)), []
        slices = np.unique(np.stack([table["hm"].to_numpy(), table["domain"].to_numpy()], axis=1), axis=0)
        for hm, domain in slices:
            part = table.filter(pc.and_(pc.equal(table["hm"], hm), pc.equal(table["domain"], domain)))
            out = f"{self.output_path}/input/{QUALITY_DIRS[int(hm)]}/domain_{int(domain)}/{name}"
            os.makedirs(os.path.dirname(out), exist_ok=True)
            pq.write_table(part, out)
            outputs.append(out)
        return FileGroupTask(
            dataset_name=task.dataset_name, data=outputs, _metadata=task._metadata, _stage_perf=task._stage_perf
        )


def compute_cutoffs(score: np.ndarray, char_len: np.ndarray, n_tokens: np.ndarray | None = None) -> dict:
    """hm/high score cutoffs by token share from the top (characters when the corpus has no token counts),
    and decile edges by doc count."""
    weight = char_len if n_tokens is None else n_tokens
    order = np.argsort(-score, kind="stable")
    share = np.cumsum(weight[order], dtype=np.float64) / weight.sum()

    def cut(top_share: float) -> float:
        return float(score[order][np.searchsorted(share, top_share)])

    deciles = np.arange(1, 10) / 10
    return {
        "hm_cut": cut(HIGH_MID_TOKEN_SHARE),
        "high_cut": cut(0.2),
        "qdec_edges": np.quantile(score, deciles).tolist(),
        "ldec_edges": np.quantile(char_len, deciles).tolist(),
        "sampled_docs": len(score),
        "weighted_by": "characters" if n_tokens is None else "tokens",
    }


def add_derived(table: pa.Table, cutoffs: dict) -> pa.Table:
    score, char_len = table["score"].to_numpy(), table["char_len"].to_numpy()
    return (
        table.append_column("hm", pa.array((score >= cutoffs["hm_cut"]).astype(np.int8)))
        .append_column("qdec", pa.array(np.searchsorted(cutoffs["qdec_edges"], score).astype(np.int8)))
        .append_column("ldec", pa.array(np.searchsorted(cutoffs["ldec_edges"], char_len).astype(np.int8)))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, help="adapter name: corpus_<name>.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cutoffs", help="reuse this cutoffs.json instead of computing one")
    parser.add_argument("--stats-rate", type=float, default=0.01, help="share of docs sampled for the cutoffs")
    parser.add_argument(
        "--dims", type=int, default=512, help="Matryoshka prefix of the embedding; the 0.97 audits used 512"
    )
    parser.add_argument(
        "--files-per-task",
        type=int,
        default=20,
        help="input files per task: 1 is too slow to schedule; 50 ran x86 nodes (76 tasks each) out of memory",
    )
    parser.add_argument("--max-files", type=int, help="evenly spaced subset of the files, for a smoke test")
    args = parser.parse_args()

    files = load_corpus(args.corpus).embedding_files()
    if args.max_files:
        files = files[:: max(len(files) // args.max_files, 1)][: args.max_files]

    def run(stage: ProcessingStage, files_per_task: int = 1) -> None:
        partition = FilePartitioningStage(file_paths=files, files_per_partition=files_per_task)
        Pipeline(name=stage.name, stages=[partition, stage]).run(RayDataExecutor())

    os.makedirs(args.out, exist_ok=True)
    client = SlurmRayClient()
    client.start()
    try:
        if args.cutoffs:
            with open(args.cutoffs) as f:
                cutoffs = json.load(f)
        else:
            run(SampleStatsStage(args.corpus, args.out, args.stats_rate), args.files_per_task)
            sample = ds.dataset(f"{args.out}/stats", format="parquet").to_table()
            n_tokens = sample["n_tokens"].to_numpy() if "n_tokens" in sample.column_names else None
            cutoffs = compute_cutoffs(sample["score"].to_numpy(), sample["char_len"].to_numpy(), n_tokens)
        with open(f"{args.out}/cutoffs.json", "w") as f:
            json.dump({**cutoffs, "source": args.cutoffs or "computed"}, f, indent=1)
        print(f"cutoffs: hm_cut={cutoffs['hm_cut']:.4f} high_cut={cutoffs['high_cut']:.4f}")
        run(PrepareStage(args.corpus, args.out, args.dims, cutoffs), args.files_per_task)
    finally:
        client.stop()


if __name__ == "__main__":
    main()
