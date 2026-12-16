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

"""Corpus adapter for the 1T subset (study step 4 --corpus subset1t): texts only.

Texts come from the subset's own text/ copy (build_text.py: same ids as curator_input, with the source `markdown`,
the field the 600M embedded). The 26-snapshot source files it was built from were replaced by a v2 regeneration
(2026-12-04), so they are not read. text/ files have one row group each: a draw of a few thousand docs reads most of
the markdown column (~2.4 TB), a few minutes. Steps 1 and 2 are not run on this corpus (build_subset.py and
semdedup_subset.py replace them), so only fetch_texts is defined.
"""

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

SUBSET = "/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_pre/users/praateekm/datasets/semdedup/subset-1t-40-30-30"


def fetch_texts(ids: np.ndarray) -> pd.DataFrame:
    """id -> text (the embedded field, markdown)."""
    unique = np.unique(np.asarray(ids, dtype=np.int64))
    table = ds.dataset(f"{SUBSET}/text", format="parquet").to_table(
        columns=["id", "markdown"], filter=ds.field("id").isin(unique)
    )
    return table.rename_columns(["id", "text"]).to_pandas()
