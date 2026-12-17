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

"""Step 7: the ids to remove at the chosen threshold (Curator IdentifyDuplicatesStage on step 2's pairwise results).

Writes <runs>/<variant>[/domain_<d>]/removed-<t>/*.parquet (column id). With probes an id can appear in more than
one output file; drop duplicates when reading. Run once per domain (--domain) to use per-domain thresholds.

    python step7_remove.py --runs $OUT/26snap/runs --variant global-post --threshold 0.97
"""

import argparse
import glob

from study import VARIANTS

from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.core.client import SlurmRayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.deduplication.semantic.identify_duplicates import IdentifyDuplicatesStage, count_unique_ids
from nemo_curator.stages.file_partitioning import FilePartitioningStage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="step 2 --out")
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--threshold", type=float, required=True, help="remove a doc when its score >= this")
    parser.add_argument("--domain", type=int, help="domain variants: only this domain's run")
    args = parser.parse_args()

    run = f"{args.runs}/{args.variant}" + (f"/domain_{args.domain}" if args.domain is not None else "")
    output_path = f"{run}/removed-{args.threshold}"
    pairwise = sorted(glob.glob(f"{run}/**/pairwise_results/*.parquet", recursive=True))
    pipeline = Pipeline(
        name="semdedup_remove",
        stages=[
            FilePartitioningStage(file_paths=pairwise, files_per_partition=1),
            IdentifyDuplicatesStage(output_path=output_path, eps=1.0 - args.threshold),
        ],
    )

    client = SlurmRayClient()  # one node, or every node of the srun step
    client.start()
    try:
        pipeline.run(XennaExecutor())
    finally:
        client.stop()
    print(f"{output_path}: {count_unique_ids(output_path):,} ids to remove")


if __name__ == "__main__":
    main()
