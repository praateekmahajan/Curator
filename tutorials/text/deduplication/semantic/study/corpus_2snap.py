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

"""Corpus adapter: CC-2013-20 + CC-2025-26, English, 1.15B docs after cross-snapshot dedup, 600M embeddings.

Source: s3://multimodal-crawl/n5-2013-20-2025-26-deduped-embedded-data-with-classification-labels/
{CC-2013-20,CC-2025-26}/eng_Latn/<hash>.parquet (10,222 files), copied locally with Data Mover to $STUDY_2SNAP_ROOT.
  ft600m_11_13_023135_embedding   first 512 dims of the 600M embedding, unit length, fp16 (what the study uses)
  quality_score, quality_domain   the same classifier as the 26 snapshots (en_261013_octen_embedding_0.6b)
  quality_n_tokens                its token count: step 1 weights the high/mid cutoffs by it
Ids are our own, file_idx << 32 | row, over the sorted file list (_curator_dedup_id restarts in every file).
Snapshots use the 26-snapshot numbering (CC-MAIN-2013-20 = 0, CC-MAIN-2025-26 = 15) so the keep order compares.
"""

import glob
import os
from functools import cache

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from corpus_26snap import _read_rows
from study import DOMAINS

ROOT = os.environ.get(
    "STUDY_2SNAP_ROOT",
    "/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_pre/users/praateekm/datasets/semdedup/n5-2snap",
)
SNAPSHOTS = {"CC-2013-20": 0, "CC-2025-26": 15}
EMBEDDING = "ft600m_11_13_023135_embedding"
TEXT_FIELD = "markdown"  # what the 600M embedded on the 26 snapshots; confirm with the embedding README


@cache
def embedding_files() -> list[str]:
    return sorted(f for snap in SNAPSHOTS for f in glob.glob(f"{ROOT}/{snap}/eng_Latn/*.parquet"))


@cache
def _file_idx() -> dict[str, int]:
    return {path: i for i, path in enumerate(embedding_files())}


def read(path: str, dims: int | None) -> pa.Table:
    """One source file -> id, domain, score, char_len, snapshot (+ embedding when `dims` is set), same rows."""
    columns = ["quality_score", "quality_domain", "quality_n_tokens", TEXT_FIELD] + (
        [EMBEDDING] if dims is not None else []
    )
    table = pq.read_table(path, columns=columns)
    n = table.num_rows
    domain = pd.Categorical(table["quality_domain"].to_pandas(), categories=DOMAINS).codes
    out = {
        "id": (np.int64(_file_idx()[path]) << 32) | np.arange(n, dtype=np.int64),
        "domain": np.where(domain < 0, 255, domain).astype(np.uint8),
        "score": table["quality_score"].to_numpy(zero_copy_only=False).astype(np.float32),
        "char_len": pc.utf8_length(table[TEXT_FIELD]).to_numpy(zero_copy_only=False).astype(np.int32),
        "snapshot": np.full(n, SNAPSHOTS[path.split("/")[-3]], dtype=np.int8),
        "n_tokens": table["quality_n_tokens"].to_numpy(zero_copy_only=False).astype(np.int32),  # cutoff weights
    }
    if dims is not None:
        values = pc.list_flatten(table[EMBEDDING]).to_numpy(zero_copy_only=False).reshape(n, -1)
        embeddings = np.ascontiguousarray(values[:, :dims], dtype=np.float32)
        out["embedding"] = pa.FixedSizeListArray.from_arrays(pa.array(embeddings.ravel()), dims)
    return pa.table(out)


def fetch_texts(ids: np.ndarray) -> pd.DataFrame:
    """id -> text (the embedded field)."""
    from concurrent.futures import ThreadPoolExecutor

    files = embedding_files()
    unique = np.unique(np.asarray(ids, dtype=np.int64))
    wanted = pd.DataFrame({"id": unique, "file_idx": unique >> 32})

    def read_file(item: tuple[int, pd.DataFrame]) -> pd.DataFrame:
        file_idx, group = item
        text = _read_rows(files[file_idx], group["id"].to_numpy() & 0xFFFFFFFF, TEXT_FIELD)
        return pd.DataFrame({"id": group["id"].to_numpy(), "text": text})

    with ThreadPoolExecutor(64) as pool:
        return pd.concat(pool.map(read_file, wanted.groupby("file_idx")), ignore_index=True)
