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

"""Step 2: Curator SemDedup (k-means + pairwise) for one variant.

  global-pre    all docs                          n_clusters = k (default 2000)
  global-post   high+mid docs (<input>/high_mid) n_clusters = k (default 1000: high+mid is ~1/4 of the docs)
  domain-pre    one run per domain, all docs      n_clusters = ceil(k * docs in domain / docs in variant)
  domain-post   one run per domain, high+mid      same rule, so a domain run has its global run's mean cluster size

Writes <out>/<variant>[/domain_<d>]/{kmeans_results,pairwise_results}.

No threshold is applied here (eps=None). pairwise_results holds, for every doc, its most similar doc that ranks
ahead of it (max_id, cosine_sim_score). Steps 3-6 read removal at any threshold from it; step 7 applies the
chosen one.

At scale, give each domain of a per-domain variant its own job (--domain): runs that share one Ray cluster keep the
previous runs' GPU memory pools, and later domains ran out of GPU memory on the 26 snapshots.

Run k-means and pairwise as separate jobs to size the pairwise job (see pairwise_plan):
    --stages kmeans    then    --stages plan    then    --stages pairwise   (resumes: skips finished clusters)

Keep order, first = kept: longer length decile, newer snapshot, higher quality decile, longer doc, lower id.

    python step2_semdedup.py --input $OUT/input --out $OUT/runs --variant global-post
    python step2_semdedup.py --input $OUT/input --out $OUT/runs --variant domain-pre --domain 5
"""

import argparse
import glob
import math
import os

import pyarrow.parquet as pq
from study import DOMAINS, QUALITY_DIRS, VARIANTS

# Keep order, first = kept (RankingStrategy.metadata_based). Curator's semantic imports need cuDF, so they are deferred
# to main(): --stages plan runs on CPU-only nodes.
RANKING_COLUMNS = ["ldec", "snapshot", "qdec", "char_len", "id"]
RANKING_ASCENDING = [False, False, False, False, True]


def domain_dirs(qualities: list[str], domain: int) -> list[str]:
    """The step 1 input directories of one domain (only those that exist)."""
    return [d for d in (f"{q}/domain_{domain}" for q in qualities) if os.path.isdir(d)]


def docs_under(paths: list[str]) -> int:
    """Rows in every Parquet file under `paths`, from the footers."""
    return sum(
        pq.ParquetFile(f).metadata.num_rows for p in paths for f in glob.glob(f"{p}/**/*.parquet", recursive=True)
    )


def pairwise_plan(run_dir: str, gpu_seconds_per_pair: float, gpus_per_node: int = 4) -> str:
    """Pairwise cost from the KMeans output: rows per cluster (probe copies included) from the Parquet footers.

    A cluster of n rows costs ~ c * n^2 GPU-seconds and runs on one GPU, largest first. With G GPUs the run takes
    ~ max(largest, total / G); above G = total / largest, extra GPUs only sit idle at the end.
    """
    rows = [
        sum(pq.ParquetFile(f).metadata.num_rows for f in glob.glob(f"{d}/*.parquet"))
        for d in glob.glob(f"{run_dir}/kmeans_results/centroid=*")
    ]
    cost = [gpu_seconds_per_pair * n * n for n in rows]
    total, largest = sum(cost), max(cost)
    useful = total / largest
    return (
        f"{run_dir}: {len(rows)} clusters, {sum(rows):,} rows (incl. probe copies), largest {max(rows):,}; "
        f"pairwise ~{total / 3600:.1f} GPU-h, largest cluster ~{largest / 60:.0f} min on one GPU; "
        f"no idle tail up to ~{useful:.0f} GPUs ({useful / gpus_per_node:.1f} nodes), "
        f"then ~{largest / 60:.0f} min wall"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="step 1 output")
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--domain", type=int, help="domain code (index into study.DOMAINS); default: all, one by one")
    parser.add_argument("--k", type=int, help="clusters for the global run (default: 2000 pre-, 1000 post-filter)")
    parser.add_argument("--n-probes", type=int, default=3)
    parser.add_argument(
        "--stages",
        default="all",
        choices=["all", "kmeans", "pairwise", "plan"],
        help="kmeans only (then plan the pairwise job), pairwise only (resumes), or plan: print the pairwise cost",
    )
    parser.add_argument(
        "--gpu-seconds-per-pair", type=float, default=1.7e-12, help="pairwise cost model for --stages plan"
    )
    args = parser.parse_args()

    scope, quality = args.variant.split("-")
    buckets = [f"{args.input}/{q}" for q in (QUALITY_DIRS.values() if quality == "pre" else [QUALITY_DIRS[1]])]

    k = args.k or (2000 if quality == "pre" else 1000)
    # a global run reads its buckets recursively; a per-domain run reads its domain_<d> directories
    runs = [(f"{args.out}/{args.variant}", k, args.input if quality == "pre" else buckets[0])]
    if scope == "domain":
        total = docs_under(buckets)
        domains = [args.domain] if args.domain is not None else range(len(DOMAINS))
        runs = [
            (f"{args.out}/{args.variant}/domain_{d}", math.ceil(k * docs_under(dirs) / total), dirs)
            for d in domains
            if (dirs := domain_dirs(buckets, d))
        ]

    if args.stages == "plan":
        for output_path, _, _ in runs:
            print(pairwise_plan(output_path, args.gpu_seconds_per_pair))
        return

    from nemo_curator.core.client import SlurmRayClient
    from nemo_curator.stages.deduplication.semantic.ranking import RankingStrategy
    from nemo_curator.stages.deduplication.semantic.workflow import SemanticDeduplicationWorkflow

    ranking = RankingStrategy.metadata_based(metadata_cols=RANKING_COLUMNS, ascending=RANKING_ASCENDING)
    client = SlurmRayClient()  # one node, or every node of the srun step
    client.start()
    try:
        for output_path, n_clusters, input_path in runs:
            SemanticDeduplicationWorkflow(
                input_path=input_path,
                output_path=output_path,
                n_clusters=n_clusters,
                id_field="id",
                embedding_field="embedding",
                metadata_fields=["ldec", "snapshot", "qdec", "char_len", "id", "domain", "hm"],
                ranking_strategy=ranking,
                distance_metric=None,  # the ranking above replaces distance-to-centroid keep order
                which_to_keep=None,
                n_probes=args.n_probes,
                eps=None,
                stages=args.stages,
            ).run()
    finally:
        client.stop()


if __name__ == "__main__":
    main()
