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

"""The 1T sample as one clean Curator input: ids, metadata and the 512-d 600M embedding.

One Curator pipeline over the 600M embedding files (50 per task). Each task reads its files with the study's corpus
adapter (corpus_26snap.read: doc_id, domain, score, char_len, snapshot, embedding), keeps the sampled docs (the
same rule as sample_1t.py: quality bucket from the score, then study.hash_sample_mask(doc_id, rate of that bucket),
rates from <sample>/summary.json), and writes one file with
    id              int64          Curator id generator: contiguous per file, increasing in registration order
    doc_id          int64          file_idx << 32 | row: the key back to the source text (en-extract/manifest)
    quality_bucket  int8           0 high (score >= 0.312), 1 mid (>= 0.114), 2 low
    score           float32
    char_len        int32
    ldec            int8           length decile 0..9 (full-corpus edges, study-26snap/cutoffs.json)
    snapshot        int8           0 = CC-MAIN-2013-20 ... 25 = newest
    domain          uint8          index into study.DOMAINS, 255 missing
    embedding       float32[512]   first 512 dims of the 600M embedding (KMeans re-normalises)
to <sample>/curator_input/<name>.parquet, plus <sample>/id_generator.json (file -> id range).

    python build_subset.py --sample <dir>
"""

import argparse
import hashlib
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from sample_1t import bucket_of
from study import hash_sample_mask, load_corpus

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.core.client import SlurmRayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.deduplication.id_generator import (
    create_id_generator_actor,
    get_id_generator_actor,
    kill_id_generator_actor,
    write_id_generator_to_disk,
)
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import FileGroupTask

CUTOFFS = "/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_pre/users/praateekm/datasets/semdedup/study-26snap/cutoffs.json"
DIMS = 512


class SubsetStage(ProcessingStage[FileGroupTask, FileGroupTask]):
    name = "build_subset"

    def __init__(self, output_path: str, rates: list[float], ldec_edges: list[float]):
        self.output_path, self.rates, self.ldec_edges = output_path, rates, ldec_edges

    def process(self, task: FileGroupTask) -> FileGroupTask:
        corpus = load_corpus("26snap")
        table = pa.concat_tables([corpus.read(path, DIMS) for path in task.data])
        ids, score = table["id"].to_numpy(), table["score"].to_numpy().astype(np.float64)
        bucket = bucket_of(score)
        keep = np.zeros(len(ids), dtype=bool)
        for b, rate in enumerate(self.rates):
            keep |= (bucket == b) & hash_sample_mask(ids, rate)
        table = table.filter(pa.array(keep))
        name = hashlib.sha1("".join(task.data).encode()).hexdigest()[:16] + ".parquet"  # noqa: S324
        out = f"{self.output_path}/{name}"
        start = ray.get(get_id_generator_actor().register_batch.remote(out, table.num_rows))
        char_len = table["char_len"].to_numpy()
        pq.write_table(
            pa.table(
                {
                    "id": np.arange(start, start + table.num_rows, dtype=np.int64),
                    "doc_id": table["id"],
                    "quality_bucket": pa.array(bucket[keep].astype(np.int8)),
                    "score": table["score"],
                    "char_len": table["char_len"],
                    "ldec": pa.array(np.searchsorted(self.ldec_edges, char_len).astype(np.int8)),
                    "snapshot": table["snapshot"],
                    "domain": table["domain"],
                    "embedding": table["embedding"],
                }
            ),
            out,
        )
        return FileGroupTask(
            dataset_name=task.dataset_name, data=[out], _metadata=task._metadata, _stage_perf=task._stage_perf
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--files-per-task", type=int, default=50)
    parser.add_argument(
        "--cpus-per-task", type=float, default=2, help="~10 GB per 50-file task; bounds tasks per node"
    )
    parser.add_argument("--max-files", type=int, help="first N embedding files, for a smoke test")
    args = parser.parse_args()
    with open(f"{args.sample}/summary.json") as f:
        rates = [b["rate"] for b in json.load(f)["buckets"].values()]  # high, mid, low
    with open(CUTOFFS) as f:
        ldec_edges = json.load(f)["ldec_edges"]
    files = load_corpus("26snap").embedding_files()[: args.max_files]
    out = f"{args.sample}/curator_input"
    os.makedirs(out, exist_ok=True)

    client = SlurmRayClient()
    client.start()
    try:
        create_id_generator_actor()
        Pipeline(
            name="build_subset",
            stages=[
                FilePartitioningStage(file_paths=files, files_per_partition=args.files_per_task),
                SubsetStage(out, rates, ldec_edges).with_(resources=Resources(cpus=args.cpus_per_task)),
            ],
        ).run(RayDataExecutor())
        write_id_generator_to_disk(f"{args.sample}/id_generator.json")
    finally:
        kill_id_generator_actor()
        client.stop()


if __name__ == "__main__":
    main()
