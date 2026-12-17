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

"""Corpus adapter: 26 Common Crawl snapshots, English, 9.06B docs, 600M embeddings.

An adapter is a module named corpus_<name>.py with the three functions below (see the README, "Adding a corpus").
Everything else in the study only sees the prepared input and the texts these functions return.
"""

import os
from functools import cache

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA = (
    "/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_pre/users/praateekm/datasets/semdedup/26-snapshot-analysis"
)
EMBEDDINGS = f"{DATA}/reembed/gm600m_fp8"  # hm<h>/<group>/<file_idx>.parquet: doc_id, embedding fp16[2048]
RANK = f"{DATA}/en-extract/rank"  # dense arrays in doc_id order
MANIFEST = f"{DATA}/en-extract/manifest/manifest.parquet"  # file_idx -> source path
TEXT_FIELD = "markdown"  # what the 600M embedded
SCORE_FIELD = "en_261013_octen_embedding_0.6b__score"  # quality score in the source files


def embedding_files() -> list[str]:
    import glob

    return sorted(glob.glob(f"{EMBEDDINGS}/hm[01]/*/*.parquet"))


def read(path: str, dims: int | None) -> pa.Table:
    """One embedding file -> id, domain, score, char_len, snapshot (+ embedding when `dims` is set), same rows."""
    rank_key, docinfo, offsets = _rank_arrays()
    table = pq.read_table(path, columns=["doc_id"] if dims is None else ["doc_id", "embedding"])
    ids = table["doc_id"].to_numpy()
    rows = ids & 0xFFFFFFFF
    index = offsets[_file_idx(path)] + rows
    info = np.asarray(docinfo[index])  # domain << 1 | hm, 255 = missing domain
    key = decode_rank_key(np.asarray(rank_key[index]))

    columns = {
        "id": ids,
        "domain": np.where(info == 255, 255, info >> 1).astype(np.uint8),  # noqa: PLR2004
        "score": np.asarray(_read_rows(_manifest()[_file_idx(path)], rows, SCORE_FIELD), dtype=np.float32),
        "char_len": key["char_len"],
        "snapshot": key["snapshot"],
    }
    if dims is not None:
        width = table["embedding"].type.list_size
        embeddings = table["embedding"].combine_chunks().flatten().to_numpy().reshape(-1, width)
        embeddings = np.ascontiguousarray(embeddings[:, :dims], dtype=np.float32)
        columns["embedding"] = pa.FixedSizeListArray.from_arrays(pa.array(embeddings.ravel()), dims)
    return pa.table(columns)


def fetch_texts(ids: np.ndarray) -> pd.DataFrame:
    """id -> text (the embedded field), read from the source files."""
    from concurrent.futures import ThreadPoolExecutor

    manifest = _manifest()
    unique = np.unique(np.asarray(ids, dtype=np.int64))
    wanted = pd.DataFrame({"id": unique, "file_idx": unique >> 32})

    def read_file(item: tuple[int, pd.DataFrame]) -> pd.DataFrame:
        file_idx, group = item
        rows = group["id"].to_numpy() & 0xFFFFFFFF
        text = _read_rows(manifest[file_idx], rows, TEXT_FIELD)
        return pd.DataFrame({"id": group["id"].to_numpy(), "text": text})

    with ThreadPoolExecutor(64) as pool:
        return pd.concat(pool.map(read_file, wanted.groupby("file_idx")), ignore_index=True)


# --------------------------------------------------------------------------- helpers
def decode_rank_key(key: np.ndarray) -> dict[str, np.ndarray]:
    """rank_key = qdec << 40 | ldec << 36 | snapshot << 31 | min(char_len, 2^31 - 1) (rank/deciles.json).

    Only char_len and snapshot are used: step 1 recomputes the deciles the same way for every corpus.
    """
    return {
        "char_len": (key & (2**31 - 1)).astype(np.int32),
        "snapshot": ((key >> 31) & 0x1F).astype(np.int8),
        "ldec": ((key >> 36) & 0xF).astype(np.int8),
        "qdec": (key >> 40).astype(np.int8),
    }


@cache
def _rank_arrays() -> tuple[np.memmap, np.memmap, dict[int, int]]:
    rank_key = np.memmap(f"{RANK}/rank_key.i64", dtype="<i8", mode="r")
    docinfo = np.memmap(f"{RANK}/docinfo.u8", dtype=np.uint8, mode="r")
    offsets = pq.read_table(f"{RANK}/file_offsets.parquet", columns=["file_idx", "offset"])
    return rank_key, docinfo, dict(zip(offsets["file_idx"].to_pylist(), offsets["offset"].to_pylist(), strict=True))


@cache
def _manifest() -> pd.Series:
    return pq.read_table(MANIFEST, columns=["file_idx", "path"]).to_pandas().set_index("file_idx")["path"]


def _file_idx(path: str) -> int:
    return int(os.path.basename(path).removesuffix(".parquet"))


def _read_rows(path: str, rows: np.ndarray, column: str) -> list:
    """Read `column` at `rows` (any order) touching only the row groups that hold them."""
    meta = pq.ParquetFile(path).metadata
    starts = np.cumsum([0] + [meta.row_group(g).num_rows for g in range(meta.num_row_groups)])
    groups = np.unique(np.searchsorted(starts, rows, side="right") - 1)
    table = pq.ParquetFile(path).read_row_groups(groups.tolist(), columns=[column])
    local = np.concatenate([np.arange(starts[g], starts[g + 1]) for g in groups])
    return table[column].take(np.searchsorted(local, rows)).to_pylist()
