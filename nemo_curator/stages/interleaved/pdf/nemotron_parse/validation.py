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


def _validate_sample(rows: list[dict], path: Path) -> tuple[dict, int]:
    """Check one PDF selection independently of Parquet row order."""
    sample = rows[0]["sample_id"]
    headers = [r for r in rows if r["modality"] == "metadata"]
    if not sample or len(headers) != 1 or headers[0]["position"] != -1:
        msg = f"Missing or duplicate metadata for {sample} in {path}"
        raise ValueError(msg)
    info = json.loads(headers[0]["text_content"])
    size = len(rows) - 1
    if {r["position"] for r in rows} != set(range(-1, size)) or info.get("num_elements", size) != size:
        msg = f"Missing or duplicate element for {sample} in {path}"
        raise ValueError(msg)

    content, errors = set(), set()
    for row in rows:
        if row["materialize_error"]:
            errors.add(row["page_number"])
        elif row["modality"] != "metadata":
            if row["modality"] != "image" and not (row["text_content"] or "").strip():
                msg = f"Empty text for {sample} in {path}"
                raise ValueError(msg)
            content.add(row["page_number"])
    blank = set(info["blank_pages"])
    if (
        set(info["page_numbers"]) != content | blank | errors
        or info["num_pages"] != len(content) + len(blank) + len(errors)
        or not set(info.get("partial_pages", [])) <= content
        or (info["source_page_count"] == 0 and (content or blank))
    ):
        msg = f"Missing or conflicting page outcomes for {sample} in {path}"
        raise ValueError(msg)
    return info, len(errors)


def validate_pdf_output(manifest_path: str, output_dir: str) -> dict[str, int]:
    """Require exactly one outcome per selected page across local Parquet shards.

    Use a counted manifest or explicit selections. A recorded failure accounts
    for a page, but a missing PDF, missing page or duplicate selection fails.
    """
    pending, counts = _expected_pages(manifest_path)
    summary = {"pages": len(pending), "blank": 0, "errors": 0, "partial": 0}
    columns = ["pdf_name", "sample_id", "position", "page_number", "modality", "text_content", "materialize_error"]
    for path in Path(output_dir).glob("*.parquet"):
        samples: dict[tuple[str, str], list[dict]] = {}
        for row in pq.read_table(path, columns=columns).to_pylist():
            samples.setdefault((row["pdf_name"], row["sample_id"]), []).append(row)
        for (name, _), rows in samples.items():
            info, errors = _validate_sample(rows, path)
            count = info["source_page_count"]
            if (count and count != counts.setdefault(name, count)) or len(info["page_numbers"]) != info["num_pages"]:
                msg = f"Invalid page count for {name} in {path}"
                raise ValueError(msg)
            for index in info["page_numbers"]:
                if (name, index) not in pending or (count and not 0 <= index < count):
                    msg = f"Duplicate or unexpected page {name}#{index} in {path}"
                    raise ValueError(msg)
                pending.remove((name, index))
            summary["blank"] += len(info["blank_pages"])
            summary["errors"] += errors
            summary["partial"] += len(info.get("partial_pages", []))

    if pending:
        msg = f"Missing {len(pending)} pages including {min(pending)}"
        raise ValueError(msg)
    return summary
