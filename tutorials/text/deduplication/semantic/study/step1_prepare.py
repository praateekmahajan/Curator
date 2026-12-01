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

The corpus adapter (corpus_<name>.py) turns each of its embedding files into the input schema (README, "Input
schema"). This step only runs it over the files with Curator and writes the rows split by quality:

    <out>/hm=0/<name>.parquet   low quality
    <out>/hm=1/<name>.parquet   high+mid

so the pre-filter variants read <out> and the post-filter ones <out>/hm=1.

    python step1_prepare.py --corpus 26snap --out $OUT/26snap/input
    python step1_prepare.py --corpus 26snap --out $OUT/smoke/input --max-files 20
"""

import argparse
import hashlib
import os

import pyarrow.compute as pc
import pyarrow.parquet as pq
from study import load_corpus

from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.core.client import RayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.tasks import FileGroupTask


class PrepareStage(ProcessingStage[FileGroupTask, FileGroupTask]):
    name = "prepare_semdedup_input"

    def __init__(self, corpus: str, output_path: str, dims: int):
        self.corpus = corpus
        self.output_path = output_path
        self.dims = dims

    def process(self, task: FileGroupTask) -> FileGroupTask:
        corpus = load_corpus(self.corpus)
        outputs = []
        for path in task.data:
            table = corpus.prepare(path, self.dims)
            name = hashlib.sha1(path.encode()).hexdigest()[:16] + ".parquet"  # noqa: S324
            for hm in (0, 1):
                part = table.filter(pc.equal(table["hm"], hm))
                if part.num_rows:
                    out = f"{self.output_path}/hm={hm}/{name}"
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    pq.write_table(part, out)
                    outputs.append(out)
        return FileGroupTask(
            dataset_name=task.dataset_name, data=outputs, _metadata=task._metadata, _stage_perf=task._stage_perf
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, help="adapter name: corpus_<name>.py")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--dims", type=int, default=512, help="Matryoshka prefix of the embedding; the 0.97 audits used 512"
    )
    parser.add_argument("--max-files", type=int, help="evenly spaced subset of the files, for a smoke test")
    args = parser.parse_args()

    files = load_corpus(args.corpus).embedding_files()
    if args.max_files:
        files = files[:: max(len(files) // args.max_files, 1)][: args.max_files]

    pipeline = Pipeline(
        name="prepare_semdedup_input",
        stages=[
            FilePartitioningStage(file_paths=files, files_per_partition=1),
            PrepareStage(args.corpus, args.out, args.dims),
        ],
    )
    client = RayClient()
    client.start()
    try:
        pipeline.run(XennaExecutor())
    finally:
        client.stop()


if __name__ == "__main__":
    main()
