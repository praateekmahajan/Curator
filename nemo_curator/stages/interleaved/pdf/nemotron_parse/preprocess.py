# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""CPU preprocess stage: extract PDFs and render pages to images."""

from __future__ import annotations

import json
import multiprocessing
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from loguru import logger

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import selected_pages
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import (
    extract_pdf_from_jsonl,
    extract_pdf_from_zip,
    extract_pdfs_from_jsonl_batch,
    image_to_bytes,
    render_page_png,
    render_pdf_pages,
)
from nemo_curator.stages.interleaved.utils.schema import align_interleaved_table
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import FileGroupTask, InterleavedBatch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@dataclass
class PDFPreprocessStage(ProcessingStage[FileGroupTask, InterleavedBatch]):
    """CPU stage: extract PDFs and render pages to images.

    Each entry in the input ``FileGroupTask.data`` is a JSON string with at
    minimum a ``file_name`` key and optionally a ``url`` key.

    PDF bytes are obtained in one of three ways:

    - **Zip archive mode** (``zip_base_dir`` is set): PDFs are extracted from
      CC-MAIN-style zip archives using :func:`extract_pdf_from_zip`.
    - **Directory mode** (``pdf_dir`` is set): PDFs are read directly from
      ``<pdf_dir>/<file_name>``.
    - **JSONL mode** (``jsonl_base_dir`` is set): PDFs are decoded from
      base64 ``content`` fields in JSONL files (e.g. GitHub PDF datasets).
      Entries must include ``jsonl_file`` and either ``byte_offset`` (preferred,
      O(1) seek) or ``line_idx`` (legacy, O(N) scan).

    Produces an :class:`InterleavedBatch` with one row per page, where
    ``binary_content`` holds the PNG-encoded page image and ``text_content``
    is empty (to be filled by the GPU inference stage).

    Parameters
    ----------
    zip_base_dir
        Root of CC-MAIN zip archive hierarchy.
    pdf_dir
        Directory containing loose PDF files.
    jsonl_base_dir
        Root directory for JSONL-based PDF datasets (e.g. GitHub PDFs).
    dpi
        Resolution for PDF page rendering.
    max_pages
        Maximum number of pages to render per PDF.
    parse_35
        Preserve failed pages and skip uniform pages before inference.
    page_timeout_s
        Maximum wait per Parse 3.5 page before restarting PDFium.
    """

    zip_base_dir: str | None = None
    pdf_dir: str | None = None
    jsonl_base_dir: str | None = None
    dpi: int = 300
    max_pages: int = 50
    parse_35: bool = field(default=False, kw_only=True)
    page_timeout_s: float = field(default=30, kw_only=True)
    name: str = "pdf_preprocess"
    resources: Resources = field(default_factory=lambda: Resources(cpus=2.0))

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def _get_pdf_bytes(self, file_name: str, entry: dict | None = None) -> bytes | None:
        if self.zip_base_dir is not None:
            return extract_pdf_from_zip(file_name, self.zip_base_dir)
        if self.jsonl_base_dir is not None and entry is not None:
            jsonl_file = os.path.join(self.jsonl_base_dir, entry["jsonl_file"])
            return extract_pdf_from_jsonl(
                jsonl_file,
                line_idx=entry.get("line_idx"),
                byte_offset=entry.get("byte_offset"),
            )
        if self.pdf_dir is not None:
            path = os.path.join(self.pdf_dir, file_name)
            try:
                with open(path, "rb") as f:
                    return f.read()
            except OSError:
                return None
        msg = "One of zip_base_dir, pdf_dir, or jsonl_base_dir must be set"
        raise ValueError(msg)

    def _batch_fetch_jsonl(self, entries: list[dict]) -> dict[str, bytes | None]:
        """Fetch PDF bytes for all JSONL-mode entries using one file open per JSONL.

        Groups entries by jsonl_file, then calls extract_pdfs_from_jsonl_batch so
        each source file is opened exactly once.  Entries without byte_offset fall
        back to the single-entry path.

        Returns a dict mapping entry index (position in `entries`) -> pdf_bytes.
        """
        # Separate entries that have byte_offset (fast path) from those that don't
        by_file: dict[str, list[tuple[int, int]]] = {}  # jsonl_path -> [(idx, offset)]
        fallback: list[int] = []  # indices needing line_idx scan

        for idx, entry in enumerate(entries):
            if "byte_offset" in entry:
                jsonl_path = os.path.join(self.jsonl_base_dir, entry["jsonl_file"])
                by_file.setdefault(jsonl_path, []).append((idx, entry["byte_offset"]))
            else:
                fallback.append(idx)

        results: dict[int, bytes | None] = {}

        # Batch path: one file open per JSONL file
        for jsonl_path, idx_offset_pairs in by_file.items():
            offsets = [offset for _, offset in idx_offset_pairs]
            fetched = extract_pdfs_from_jsonl_batch(jsonl_path, offsets)
            for idx, offset in idx_offset_pairs:
                results[idx] = fetched.get(offset)

        # Fallback: legacy line_idx scan (one open per entry)
        for idx in fallback:
            entry = entries[idx]
            jsonl_path = os.path.join(self.jsonl_base_dir, entry["jsonl_file"])
            results[idx] = extract_pdf_from_jsonl(jsonl_path, line_idx=entry.get("line_idx"))

        return results

    _RENDER_TIMEOUT_S: int = 60

    def _render_with_timeout(self, pdf_bytes: bytes, entry: dict, indices: list[int] | None) -> tuple[int, list]:
        """Isolate PDFium hangs in a child. Keep completed pages if the child dies."""
        file_name = entry["file_name"]
        pages: list = []
        count = size = 0
        # Skip a stalled page and restart on the next one, at most four times.
        for _ in range(5):
            try:
                with self._renderer(pdf_bytes, indices, len(pages)) as receive:
                    if not self.parse_35:
                        images = receive()
                        return len(images), images
                    count = receive()
                    if entry.get("num_pages") not in (None, count) or (indices and indices[-1] >= count):
                        msg = f"Manifest does not match {file_name} ({count} pages)"
                        raise ValueError(msg)
                    size = len(indices) if indices is not None else min(count, self.max_pages)
                    while len(pages) < size:
                        pages.append(receive())
            except (EOFError, OSError) as exc:
                if not count:
                    logger.warning(f"Could not open or render {file_name}: {type(exc).__name__}")
                    return 0, []
                index = indices[len(pages)] if indices is not None else len(pages)
                logger.warning(f"Render failed on page {index} of {file_name}: {type(exc).__name__}")
                pages.append(None)
            if len(pages) == size:
                break
        return count, pages + [None] * (size - len(pages))

    @contextmanager
    def _renderer(self, pdf_bytes: bytes, indices: list[int] | None, start: int) -> Iterator[Callable[[], Any]]:
        # A pipe keeps one encoded page in flight and reports EOF on a native crash.
        ctx = multiprocessing.get_context("fork")
        reader, writer = ctx.Pipe(duplex=False)

        def _worker() -> None:
            if not self.parse_35:
                writer.send(render_pdf_pages(pdf_bytes, dpi=self.dpi, max_pages=self.max_pages))
                return

            import pypdfium2 as pdfium

            with pdfium.PdfDocument(pdf_bytes) as doc:
                writer.send(len(doc))
                selected = indices if indices is not None else range(min(len(doc), self.max_pages))
                for index in selected[start:]:
                    writer.send(render_page_png(doc, index, self.dpi))

        def receive() -> Any:  # noqa: ANN401
            if not reader.poll(self.page_timeout_s if self.parse_35 else self._RENDER_TIMEOUT_S):
                raise TimeoutError
            return reader.recv()

        proc = ctx.Process(target=_worker)
        proc.start()
        writer.close()
        try:
            yield receive
        finally:
            reader.close()
            proc.join(timeout=1)
            if proc.is_alive():
                proc.kill()
                proc.join()

    def process(self, task: FileGroupTask) -> InterleavedBatch | None:
        rows: list[dict[str, Any]] = []

        parsed: list[dict] = [json.loads(e) for e in task.data]

        # Pre-fetch all JSONL PDFs in batch (one file open per source JSONL)
        jsonl_bytes: dict[int, bytes | None] | None = None
        if self.jsonl_base_dir is not None:
            jsonl_bytes = self._batch_fetch_jsonl(parsed)

        for idx, entry in enumerate(parsed):
            file_name = entry["file_name"]
            url = entry.get("url", "")
            sample_id = file_name.rsplit(".", 1)[0]
            indices = entry.get("selected_page_indices") if self.parse_35 else None
            if indices is not None and len(selected_pages(entry)) > self.max_pages:
                msg = f"Expected up to {self.max_pages} increasing nonnegative page indices for {file_name}"
                raise ValueError(msg)
            sample_id = f"{sample_id}#page={indices[0]}" if indices else sample_id

            pdf_bytes = (
                jsonl_bytes.get(idx) if jsonl_bytes is not None else self._get_pdf_bytes(file_name, entry=entry)
            )
            count, pages = self._render_with_timeout(pdf_bytes, entry, indices) if pdf_bytes else (0, [])
            if not pages:
                logger.warning(f"Could not read or render {file_name}")
                if not self.parse_35:
                    continue
                # A document error has position -1 only when no pages are known.
                indices = indices or list(range(min(entry.get("num_pages") or 0, self.max_pages))) or [-1]
                pages = [None] * len(indices)

            for page_num, page_img in enumerate(pages):
                details = {}
                if self.parse_35:
                    details["source_page_count"] = count
                    details["materialize_error"] = None
                    if page_img is None:
                        details["materialize_error"] = "Page render failed" if count else "PDF read or render failed"
                rows.append(
                    {
                        "sample_id": sample_id,
                        "position": indices[page_num] if indices else page_num,
                        "modality": "page_image",
                        "content_type": "image/png",
                        "text_content": "",
                        "binary_content": (page_img or b"") if self.parse_35 else image_to_bytes(page_img),
                        **details,
                        "source_ref": None,
                        "url": url,
                        "pdf_name": file_name,
                    }
                )

        if not rows:
            return None

        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=align_interleaved_table(pa.Table.from_pylist(rows)),
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )
