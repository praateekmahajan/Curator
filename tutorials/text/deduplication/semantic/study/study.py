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

"""Settings and helpers shared by the study steps."""

import importlib

import numpy as np
import pyarrow.compute as pc


def load_corpus(name: str):  # noqa: ANN201
    """The corpus adapter module corpus_<name>.py (README, "Adding a corpus")."""
    return importlib.import_module(f"corpus_{name}")


# Order of the domain codes in the prepared data (en-extract/rank/docinfo.json). 255 = missing.
DOMAINS = [
    "humanities",
    "soft sciences",
    "hard sciences",
    "computer science",
    "biology",
    "mathematics",
    "sports",
    "lifestyle",
    "other",
]

# The four dedup variants: k-means over all docs (pre-filter) or high+mid only (post-filter),
# once globally or once per domain.
VARIANTS = ["global-pre", "global-post", "domain-pre", "domain-post"]

# Cosine bands for the pooled audit. Precision and removal are reported at each edge.
BAND_EDGES = [0.95, 0.96, 0.965, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995, 0.999]

# Duplicate definitions applied to the judge's relation type (prompt: judge/system.jinja).
DEFINITIONS = {
    "strict": {"exact", "near_exact"},
    "template": {"exact", "near_exact", "template"},
    "lenient": {"exact", "near_exact", "template", "subset"},
}

_GOLDEN = -7046029254386353131  # 0x9E3779B97F4A7C15 as int64 (Fibonacci hashing)


def hash_sample_filter(rate: float, field: str = "id") -> pc.Expression:
    """Keep about `rate` of the int64 ids, the same ids in every dataset.

    Every row of a sampled id is kept, so the pairwise rows of a sampled doc (one per probe) all survive.
    """
    mixed = pc.multiply(pc.field(field), _GOLDEN)  # wraps on overflow
    bucket = pc.bit_wise_and(pc.shift_right(mixed, 32), 0xFFFFFFFF)
    return pc.less(bucket, int(rate * 2**32))


def band_of(score: np.ndarray) -> np.ndarray:
    """Index of the band a cosine falls in (-1 below the first edge)."""
    return np.searchsorted(BAND_EDGES, score, side="right") - 1
