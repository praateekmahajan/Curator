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

"""Text copy of the 1T sample: one file per curator_input file, same rows and ids, with the source documents' text.

Each task reads one curator_input file's ids/metadata (no embedding), then the `text` and `markdown` columns of the
sampled rows from the 26-snapshot source files (en-extract/manifest paths; only the row groups that hold them), and
writes <sample>/text/<same name>.parquet:
    id, doc_id, quality_bucket, score, char_len, ldec, snapshot, domain, text, markdown   (curator_input row order)
(`markdown` is the field the 600M embedded; `text` is the plain-text extraction from the same source row.)

    python build_text.py --sample <dir>
"""

import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from corpus_26snap import _manifest

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.core.client import SlurmRayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import FileGroupTask

META = ["id", "doc_id", "quality_bucket", "score", "char_len", "ldec", "snapshot", "domain"]
TEXT = ["text", "markdown"]


def read_rows(path: str, rows: np.ndarray) -> pa.Table:
    """TEXT columns at `rows` (sorted) of one source file, reading only the row groups that hold them."""
    f = pq.ParquetFile(path)
    starts = np.cumsum([0] + [f.metadata.row_group(g).num_rows for g in range(f.metadata.num_row_groups)])
    groups = np.unique(np.searchsorted(starts, rows, side="right") - 1)
    table = f.read_row_groups(groups.tolist(), columns=TEXT)
    local = np.concatenate([np.arange(starts[g], starts[g + 1]) for g in groups])
    return table.take(np.searchsorted(local, rows))


class TextStage(ProcessingStage[FileGroupTask, FileGroupTask]):
    name = "build_text"

    def __init__(self, output_path: str, threads: int):
        self.output_path, self.threads = output_path, threads

    def process(self, task: FileGroupTask) -> FileGroupTask:
        outputs, manifest = [], _manifest()
        for path in task.data:
            out = f"{self.output_path}/{os.path.basename(path)}"
            if os.path.exists(out):  # restartable: written files are complete (write is the last step)
                outputs.append(out)
                continue
            meta = pq.read_table(path, columns=META)
            order = np.argsort(meta["doc_id"].to_numpy(), kind="stable")
            meta = meta.take(order)
            doc_id = meta["doc_id"].to_numpy()
            file_idx = doc_id >> 32
            bounds = np.flatnonzero(np.diff(file_idx)) + 1
            pieces = np.split(np.arange(len(doc_id)), bounds)

            def read_piece(p: np.ndarray, file_idx: np.ndarray = file_idx, doc_id: np.ndarray = doc_id) -> pa.Table:
                return read_rows(manifest[int(file_idx[p[0]])], doc_id[p] & 0xFFFFFFFF)

            with ThreadPoolExecutor(self.threads) as pool:
                texts = list(pool.map(read_piece, pieces))
            text = pa.concat_tables(texts)
            table = pa.Table.from_arrays([*meta.columns, *text.columns], names=[*META, *TEXT])
            pq.write_table(table.take(np.argsort(order)), out + ".tmp")  # back to the curator_input row order
            os.replace(out + ".tmp", out)
            outputs.append(out)
        return FileGroupTask(
            dataset_name=task.dataset_name, data=outputs, _metadata=task._metadata, _stage_perf=task._stage_perf
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--cpus-per-task", type=float, default=4, help="~19 tasks per 128-core node (memory bound)")
    parser.add_argument("--threads", type=int, default=4, help="source files read in parallel per task")
    parser.add_argument("--max-files", type=int, help="first N curator_input files, for a smoke test")
    args = parser.parse_args()
    out = f"{args.sample}/text"
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(f"{args.sample}/curator_input/*.parquet"))[: args.max_files]
    client = SlurmRayClient()
    client.start()
    try:
        Pipeline(
            name="build_text",
            stages=[
                FilePartitioningStage(file_paths=files, files_per_partition=1),
                TextStage(out, args.threads).with_(resources=Resources(cpus=args.cpus_per_task)),
            ],
        ).run(RayDataExecutor())
    finally:
        client.stop()


if __name__ == "__main__":
    main()
