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

"""Check completed Parse 3.5 shards against the source manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage, selected_pages


def _expected_pages(manifest_path: str) -> tuple[set[tuple[str, int]], dict[str, int]]:
    pending = set()
    counts = {}
    for entry in PDFPartitioningStage(manifest_path).read_manifest(strict=True):
        name = entry["file_name"]
        count = entry.get("num_pages")
        if count is not None and counts.setdefault(name, count) != count:
            msg = f"Inconsistent page count for {name}"
            raise ValueError(msg)
        for index in selected_pages(entry):
            if (name, index) in pending:
                msg = f"Duplicate manifest page {name}#{index}"
                raise ValueError(msg)
            pending.add((name, index))

    return pending, counts


def validate_pdf_output(manifest_path: str, output_dir: str) -> dict[str, int]:
    """Require exactly one outcome per selected page across local Parquet shards.

    Use a counted manifest or explicit selections. A recorded failure accounts
    for a page, but a missing PDF, missing page or duplicate selection fails.
    """
    pending, counts = _expected_pages(manifest_path)
    summary = {"pages": len(pending), "blank": 0, "errors": 0, "partial": 0}
    columns = ["pdf_name", "page_number", "modality", "text_content", "materialize_error"]
    for path in Path(output_dir).glob("*.parquet"):
        selected, blank, partial, content, errors = set(), set(), set(), set(), set()
        for row in pq.read_table(path, columns=columns).to_pylist():
            name = row["pdf_name"]
            if row["modality"] != "metadata":
                target = errors if row["materialize_error"] else content
                target.add((name, row["page_number"]))
                continue
            info = json.loads(row["text_content"])
            count = info["source_page_count"]
            if not count or count != counts.setdefault(name, count) or len(info["page_numbers"]) != info["num_pages"]:
                msg = f"Invalid page count for {name} in {path}"
                raise ValueError(msg)
            for index in info["page_numbers"]:
                if (name, index) not in pending or not 0 <= index < count:
                    msg = f"Duplicate or unexpected page {name}#{index} in {path}"
                    raise ValueError(msg)
                pending.remove((name, index))
                selected.add((name, index))
            blank.update((name, i) for i in info["blank_pages"])
            partial.update((name, i) for i in info.get("partial_pages", []))
        if (
            selected != content | blank | errors
            or len(selected) != len(content) + len(blank) + len(errors)
            or not partial <= content
        ):
            msg = f"Missing or conflicting page outcomes in {path}"
            raise ValueError(msg)
        summary["blank"] += len(blank)
        summary["errors"] += len(errors)
        summary["partial"] += len(partial)

    if pending:
        msg = f"Missing {len(pending)} pages including {min(pending)}"
        raise ValueError(msg)
    return summary
