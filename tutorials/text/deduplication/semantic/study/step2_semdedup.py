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
  global-post   high+mid docs (<input>/hm=1)      n_clusters = k (default 1000: high+mid is ~1/4 of the docs)
  domain-pre    one run per domain, all docs      n_clusters = ceil(k * docs in domain / docs in variant)
  domain-post   one run per domain, high+mid      same rule, so a domain run has its global run's mean cluster size

Writes <out>/<variant>[/domain=<d>]/{kmeans_results,pairwise_results}.

No threshold is applied here (eps=None). pairwise_results holds, for every doc, its most similar doc that ranks
ahead of it (max_id, cosine_sim_score). Steps 3-6 read removal at any threshold from it; step 7 applies the
chosen one.

Keep order, first = kept: longer length decile, newer snapshot, higher quality decile, longer doc, lower id.

    python step2_semdedup.py --input $OUT/input --out $OUT/runs --variant global-post
    python step2_semdedup.py --input $OUT/input --out $OUT/runs --variant domain-pre --domain 5
"""

import argparse
import math

import numpy as np
import pyarrow.dataset as ds
from study import DOMAINS, VARIANTS

from nemo_curator.core.client import SlurmRayClient
from nemo_curator.stages.deduplication.semantic.ranking import RankingStrategy
from nemo_curator.stages.deduplication.semantic.workflow import SemanticDeduplicationWorkflow

RANKING = RankingStrategy.metadata_based(
    metadata_cols=["ldec", "snapshot", "qdec", "char_len", "id"],
    ascending=[False, False, False, False, True],
)


def domain_counts(path: str) -> np.ndarray:
    """Docs per domain code (0..255) under `path`."""
    counts = np.zeros(256, dtype=np.int64)
    for batch in ds.dataset(path, format="parquet").to_batches(columns=["domain"]):
        counts += np.bincount(batch["domain"].to_numpy(), minlength=256)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="step 1 output")
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--domain", type=int, help="domain code (index into study.DOMAINS); default: all, one by one")
    parser.add_argument("--k", type=int, help="clusters for the global run (default: 2000 pre-, 1000 post-filter)")
    parser.add_argument("--n-probes", type=int, default=3)
    args = parser.parse_args()

    scope, quality = args.variant.split("-")
    input_path = args.input if quality == "pre" else f"{args.input}/hm=1"

    k = args.k or (2000 if quality == "pre" else 1000)
    runs = [(f"{args.out}/{args.variant}", k, None)]
    if scope == "domain":
        counts = domain_counts(input_path)
        domains = [args.domain] if args.domain is not None else range(len(DOMAINS))
        runs = [(f"{args.out}/{args.variant}/domain={d}", math.ceil(k * counts[d] / counts.sum()), d) for d in domains]

    client = SlurmRayClient()  # one node, or every node of the srun step
    client.start()
    try:
        for output_path, n_clusters, domain in runs:
            SemanticDeduplicationWorkflow(
                input_path=input_path,
                output_path=output_path,
                n_clusters=n_clusters,
                id_field="id",
                embedding_field="embedding",
                metadata_fields=["ldec", "snapshot", "qdec", "char_len", "id", "domain", "hm"],
                read_kwargs={"filters": [("domain", "==", domain)]} if domain is not None else None,
                ranking_strategy=RANKING,
                distance_metric=None,  # the ranking above replaces distance-to-centroid keep order
                which_to_keep=None,
                n_probes=args.n_probes,
                eps=None,
            ).run()
    finally:
        client.stop()


if __name__ == "__main__":
    main()
