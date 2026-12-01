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

"""Full check of curator_input: rows per bucket vs summary.json; ids unique, contiguous per file, ranges disjoint."""

import glob
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

sample = sys.argv[1]
with open(f"{sample}/summary.json") as fh:
    s = json.load(fh)
files = sorted(glob.glob(f"{sample}/curator_input/*.parquet"))


def stats(f: str) -> tuple:
    t = pq.read_table(f, columns=["id", "quality_bucket"])
    i = t["id"].to_numpy()
    return (
        f,
        len(i),
        int(i.min()) if len(i) else -1,
        int(i.max()) if len(i) else -1,
        bool(len(i) == 0 or (np.diff(i) == 1).all()),
        np.bincount(t["quality_bucket"].to_numpy(), minlength=3),
    )


with ThreadPoolExecutor(64) as p:
    res = list(p.map(stats, files))
rows = sum(r[1] for r in res)
buckets = sum(r[5] for r in res)
ranges = sorted((r[2], r[3]) for r in res if r[1])
disjoint = all(a[1] < b[0] for a, b in itertools.pairwise(ranges))
want = [b["sample_docs"] for b in s["buckets"].values()]
print("files", len(files), "rows", rows, "expected", s["sample_docs"])
print("per bucket", buckets.tolist(), "expected", want)
print(
    "contiguous per file:",
    all(r[4] for r in res),
    "ranges disjoint:",
    disjoint,
    "id span",
    ranges[0][0],
    ranges[-1][1],
)
print("empty files:", sum(1 for r in res if r[1] == 0))
print(pq.read_schema(files[0]))
