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

"""Lay the 1T subset's SemDedup run out as a study corpus directory, so steps 3, 4 and 6 (and the judge job) run
on it unchanged:

  <out>/input/<file>.parquet       id, domain, hm, char_len, score, quality_bucket (no embedding; one per input file)
  <out>/runs/global-pre/{kmeans_results,pairwise_results} -> symlinks to the subset's semdedup/ outputs

hm = score >= --hm-cut (default 0.235, the cutoff of the 26-snapshot study), so the per-quality audit numbers
are on the same scale as that study's. The subset run is global and pre-filter, so it is the global-pre variant.

    python audit_input.py --subset $D --out $D/study
"""

import argparse
import glob
import os
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COLUMNS = ["id", "domain", "char_len", "score", "quality_bucket"]


def convert(job: tuple[str, str, float]) -> None:
    src, dst, hm_cut = job
    table = pq.read_table(src, columns=COLUMNS)
    hm = pc.cast(pc.greater_equal(table["score"], hm_cut), pa.int8())
    pq.write_table(table.append_column("hm", hm), dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", required=True, help="subset root (holds curator_input/ and semdedup/)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--hm-cut", type=float, default=0.235)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    os.makedirs(f"{args.out}/input", exist_ok=True)
    jobs = [
        (src, f"{args.out}/input/{os.path.basename(src)}", args.hm_cut)
        for src in sorted(glob.glob(f"{args.subset}/curator_input/*.parquet"))
    ]
    with Pool(args.workers) as pool:
        pool.map(convert, [j for j in jobs if not os.path.exists(j[1])], chunksize=16)

    run = f"{args.out}/runs/global-pre"
    os.makedirs(run, exist_ok=True)
    for name in ("kmeans_results", "pairwise_results"):
        if not os.path.lexists(f"{run}/{name}"):
            os.symlink(f"{args.subset}/semdedup/{name}", f"{run}/{name}")
    print(f"{args.out}: {len(jobs)} input files, runs/global-pre linked")


if __name__ == "__main__":
    main()
