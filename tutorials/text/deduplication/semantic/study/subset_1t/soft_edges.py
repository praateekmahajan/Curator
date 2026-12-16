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

"""Soft SemDedup, step 1 (GPU): the neighbour graph of the 1T sample, from the A1 run's k-means output.

Each doc's top-k (or, with --top-k 0, all) most similar docs of every cluster it is compared in (its own, and with
3 probes those it is copied to or that are copied to it), with cosine > --floor: Curator
PairwiseStage(min_similarity=..., top_k=...). Edges carry `via_probe`, so one graph serves both soft arms (A3:
home-cluster edges only; A4: all). soft_replay.py applies the weighted rule.

    python soft_edges.py --sample <sample> [--top-k 64 --floor 0.93] [--input <dir of centroid=*>]
"""

import argparse

from semdedup_subset import RANKING

from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.core.client import SlurmRayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.deduplication.semantic.pairwise import PairwiseStage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--input", help="k-means output (default <sample>/semdedup/kmeans_results)")
    parser.add_argument("--out", help="default <sample>/soft/edges")
    parser.add_argument(
        "--top-k", type=int, default=64, help="per doc and cluster (A4: 64); 0 = all (Forge)"
    )
    parser.add_argument("--floor", type=float, default=0.93, help="edge floor, strict > (A4: SIM_MIN)")
    parser.add_argument("--n-probes", type=int, default=3, help="as the A1 k-means run")
    args = parser.parse_args()

    pipeline = Pipeline(name="soft_semdedup_edges", description="top-k neighbour edges per cluster")
    pipeline.add_stage(
        PairwiseStage(
            id_field="id",
            embedding_field="embedding",
            input_path=args.input or f"{args.sample}/semdedup/kmeans_results",
            output_path=args.out or f"{args.sample}/soft/edges",
            ranking_strategy=RANKING,
            n_probes=args.n_probes,
            compute_dtype="float16",  # as the A1 run and its audit: k-means stored fp16 embeddings, scores on the fp16 grid
            min_similarity=args.floor,
            top_k=args.top_k or None,
            resume=True,
        )
    )
    client = SlurmRayClient()
    client.start()
    try:
        pipeline.run(XennaExecutor())
    finally:
        client.stop()


if __name__ == "__main__":
    main()
