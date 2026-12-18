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

"""Check Parse 3.5 page accounting across written shards."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.stages.interleaved.pdf.nemotron_parse import validate_pdf_output

if TYPE_CHECKING:
    from pathlib import Path


def test_validate_pdf_output(tmp_path: Path) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.write_text('{"file_name":"a.pdf","num_pages":3}')

    def check() -> dict[str, int]:
        return validate_pdf_output(str(manifest), str(tmp_path))

    def shard(name: str, pages: list[int], rows: list[tuple], **extra: list[int]) -> None:
        info = dict(source_page_count=3, num_pages=len(pages), page_numbers=pages, num_elements=len(rows), **extra)
        info.setdefault("blank_pages", [])
        header = ("metadata", None, json.dumps(info), None)
        data = [header, *rows]
        columns = ("modality", "page_number", "text_content", "materialize_error")
        table = pa.Table.from_pylist(
            [
                {"pdf_name": "a.pdf", "sample_id": name, "position": i, **dict(zip(columns, row, strict=True))}
                for i, row in enumerate(data, start=-1)
            ]
        )
        pq.write_table(table, tmp_path / name)

    shard("a.parquet", [0], [("text", 0, "one", None), ("text", 0, "two", None)], partial_pages=[0])
    with pytest.raises(ValueError, match="Missing 2 pages"):
        check()
    shard("b.parquet", [1, 2], [("text", 2, None, "failed")], blank_pages=[1])
    assert check() == {"pages": 3, "blank": 1, "errors": 1, "partial": 1}
    path = tmp_path / "a.parquet"
    header, first, last = pq.read_table(path).to_pylist()
    for tail in ([], [first], [dict(last, sample_id="other")], [dict(last, text_content=" ")]):
        pq.write_table(pa.Table.from_pylist([header, first, *tail]), path)
        with pytest.raises(ValueError, match=r"Missing|Empty"):
            check()
    pq.write_table(pa.Table.from_pylist([header, first, last]), path)
    shard("b.parquet", [1, 2], [], blank_pages=[1])
    with pytest.raises(ValueError, match="conflicting"):
        check()
    shard("b.parquet", [1, 2, 0], [("text", 2, None, "failed"), ("text", 0, "copy", None)], blank_pages=[1])
    with pytest.raises(ValueError, match="Duplicate"):
        check()
