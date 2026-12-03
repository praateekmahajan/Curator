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

Subset ids map to the 26-snapshot doc_id through curator_input; the texts then come from the 26-snapshot source
files (corpus_26snap.fetch_texts reads only the row groups it needs; the subset's text/ files have one row group
each, so reading a few docs from them means reading whole files). Steps 1 and 2 are not run on this corpus
(build_subset.py and semdedup_subset.py replace them), so only fetch_texts is defined.
"""

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from corpus_26snap import fetch_texts as fetch_source_texts

SUBSET = "/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_pre/users/praateekm/datasets/semdedup/subset-1t-40-30-30"


def fetch_texts(ids: np.ndarray) -> pd.DataFrame:
    """id -> text (the embedded field, markdown)."""
    unique = np.unique(np.asarray(ids, dtype=np.int64))
    doc_ids = (
        ds.dataset(f"{SUBSET}/curator_input", format="parquet")
        .to_table(columns=["id", "doc_id"], filter=ds.field("id").isin(unique))
        .to_pandas()
    )
    texts = fetch_source_texts(doc_ids["doc_id"].to_numpy()).set_index("id")["text"]
    return pd.DataFrame({"id": doc_ids["id"], "text": doc_ids["doc_id"].map(texts)})
