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

"""SemDedup on the 1T sample: Curator SemanticDeduplicationWorkflow, global, before any quality filtering.

Keep order (first = kept): longer length decile, newer snapshot, longer doc, lower id. No quality component.
No threshold here (eps=None): pairwise_results keep each doc's best match ahead of it in the keep order, so
removal_curve.py can pick the threshold that removes ~15% of tokens and step 7 of the study writes the ids.

Writes <out>/{kmeans_results,pairwise_results}.

    python semdedup_subset.py --input <sample>/curator_input --out <sample>/semdedup [--k 1000]
"""

import argparse

from nemo_curator.core.client import SlurmRayClient
from nemo_curator.stages.deduplication.semantic.ranking import RankingStrategy
from nemo_curator.stages.deduplication.semantic.workflow import SemanticDeduplicationWorkflow

RANKING = RankingStrategy.metadata_based(
    metadata_cols=["ldec", "snapshot", "char_len", "id"], ascending=[False, False, False, True]
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=1000, help="~1.4M docs per cluster; caps the largest clusters")
    parser.add_argument("--n-probes", type=int, default=3)
    args = parser.parse_args()

    client = SlurmRayClient()
    client.start()
    try:
        SemanticDeduplicationWorkflow(
            input_path=args.input,
            output_path=args.out,
            n_clusters=args.k,
            id_field="id",
            embedding_field="embedding",
            metadata_fields=["ldec", "snapshot", "char_len", "id", "doc_id", "quality_bucket"],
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
