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

"""Tests for Nemotron-Parse pipeline stages (CPU-only, no GPU required)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import zipfile
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from nemo_curator.backends.utils import RayStageSpecKeys
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import set_nemotron_parse_attention_backend
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.tasks import EmptyTask

if TYPE_CHECKING:
    from pathlib import Path

    from nemo_curator.tasks import InterleavedBatch


def _empty_task() -> EmptyTask:
    return EmptyTask(dataset_name="test", data=None)


@pytest.mark.parametrize(
    ("capability", "vllm_version", "engine_kwargs", "expected_backend"),
    [
        ((8, 0), "0.23.0", {}, "TRITON_ATTN"),
        ((8, 6), "0.23.0", {}, "TRITON_ATTN"),
        ((9, 0), "0.22.0", {}, None),
        ((10, 0), "0.22.0", {}, "TRITON_ATTN"),
        ((10, 0), "0.23.0", {}, None),
        ((10, 0), "0.22.0", {"attention_backend": "FLASHINFER"}, "FLASHINFER"),
    ],
)
def test_nemotron_parse_attention_backend_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    vllm_version: str,
    engine_kwargs: dict,
    expected_backend: str | None,
) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda: capability)
    monkeypatch.setattr(
        "nemo_curator.stages.interleaved.pdf.nemotron_parse.inference.importlib.metadata.version",
        lambda _package: vllm_version,
    )

    set_nemotron_parse_attention_backend(engine_kwargs)

    assert engine_kwargs.get("attention_backend") == expected_backend


class TestPDFPartitioningStage:
    def test_page_budget(self, tmp_path: Path):
        manifest = tmp_path / "input.jsonl"
        manifest.write_text(
            '{"file_name":"a.pdf","num_pages":5,"url":"a"}\n{"file_name":"b.pdf","selected_page_indices":[2,7]}\n'
        )
        tasks = PDFPartitioningStage(str(manifest), pages_per_task=3).process(_empty_task())
        assert [[json.loads(x)["selected_page_indices"] for x in t.data] for t in tasks] == [
            [[0, 1, 2]],
            [[3, 4], [2]],
            [[7]],
        ]
        assert json.loads(tasks[1].data[0])["url"] == "a"
        assert tasks[1]._metadata["source_files"] == tasks[1].data
        manifest.write_text('{"file_name":"unknown.pdf"}')
        with pytest.raises(ValueError, match="num_pages"):
            PDFPartitioningStage(str(manifest), pages_per_task=3).process(_empty_task())

    def test_worker_defaults(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"file_name": "a.pdf"}) + "\n")

        stage = PDFPartitioningStage(manifest_path=str(manifest))

        assert stage.ray_stage_spec()[RayStageSpecKeys.IS_FANOUT_STAGE] is True
        assert stage.num_workers() == 1
        assert stage.xenna_stage_spec() == {}

    def test_simple_manifest(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps({"file_name": "a.pdf", "url": "http://a"})
            + "\n"
            + json.dumps({"file_name": "b.pdf", "url": "http://b"})
            + "\n"
        )

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=2,
        )
        tasks = stage.process(_empty_task())
        assert len(tasks) == 1
        assert len(tasks[0].data) == 2

    def test_cc_main_manifest_format(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"cc_pdf_file_names": ["001.pdf", "002.pdf"], "url": "http://x"}) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=5,
        )
        tasks = stage.process(_empty_task())
        assert len(tasks) == 1
        entries = [json.loads(e) for e in tasks[0].data]
        assert len(entries) == 2
        assert entries[0]["file_name"] == "001.pdf"

    def test_max_pdfs_limit(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        lines = [json.dumps({"file_name": f"{i}.pdf"}) for i in range(20)]
        manifest.write_text("\n".join(lines) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=5,
            max_pdfs=7,
        )
        tasks = stage.process(_empty_task())
        total_pdfs = sum(len(t.data) for t in tasks)
        assert total_pdfs == 7

    def test_multiple_tasks(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        lines = [json.dumps({"file_name": f"{i}.pdf"}) for i in range(5)]
        manifest.write_text("\n".join(lines) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=2,
        )
        tasks = stage.process(_empty_task())
        assert len(tasks) == 3
        assert len(tasks[0].data) == 2
        assert len(tasks[2].data) == 1

    def test_extra_fields_preserved_in_single_file_entry(self, tmp_path: Path):
        """Extra fields like jsonl_file and byte_offset must be forwarded downstream."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps({"file_name": "a.pdf", "url": "http://a", "jsonl_file": "x.jsonl", "byte_offset": 42}) + "\n"
        )
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(_empty_task())
        assert len(tasks) == 1
        entry = json.loads(tasks[0].data[0])
        assert entry["jsonl_file"] == "x.jsonl"
        assert entry["byte_offset"] == 42

    def test_unrecognized_line_is_skipped(self, tmp_path: Path):
        """Lines without file_name or cc_pdf_file_names should be skipped with a warning."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"unknown_key": "value"}) + "\n" + json.dumps({"file_name": "b.pdf"}) + "\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(_empty_task())
        total = sum(len(t.data) for t in tasks)
        assert total == 1
        assert json.loads(tasks[0].data[0])["file_name"] == "b.pdf"

    def test_duplicate_filenames_deduplicated(self, tmp_path: Path):
        """dict.fromkeys deduplication should collapse repeated filenames."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"cc_pdf_file_names": ["a.pdf", "a.pdf", "b.pdf"], "url": "http://x"}) + "\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(_empty_task())
        entries = [json.loads(e) for e in tasks[0].data]
        assert len(entries) == 2
        assert entries[0]["file_name"] == "a.pdf"
        assert entries[1]["file_name"] == "b.pdf"

    def test_blank_lines_ignored(self, tmp_path: Path):
        """Blank lines in the manifest should be silently skipped."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n" + json.dumps({"file_name": "a.pdf"}) + "\n\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(_empty_task())
        assert sum(len(t.data) for t in tasks) == 1


def _has_pypdfium2() -> bool:
    try:
        import pypdfium2  # noqa: F401
    except ImportError:
        return False
    else:
        return True


@pytest.mark.skipif(not _has_pypdfium2(), reason="pypdfium2 not installed")
class TestPDFPreprocessStage:
    @staticmethod
    def _make_minimal_pdf() -> bytes:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument.new()
        doc.new_page(width=100, height=100)
        pdf_bytes = io.BytesIO()
        doc.save(pdf_bytes)
        doc.close()
        return pdf_bytes.getvalue()

    def test_parse_35_keeps_faint_text(self):
        import ctypes

        import pypdfium2 as pdfium

        from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import render_page_png

        with pdfium.PdfDocument.new() as doc:
            page = doc.new_page(width=100, height=100)
            text = pdfium.raw.FPDFPageObj_NewTextObj(doc, b"Helvetica", 18)
            assert pdfium.raw.FPDFText_SetText(text, (ctypes.c_ushort * 2)(ord("A"), 0))
            assert pdfium.raw.FPDFPageObj_SetFillColor(text, 250, 250, 250, 255)
            pdfium.raw.FPDFPage_InsertObject(page, text)
            page.gen_content()
            page.close()
            assert render_page_png(doc, 0, 72)

    def test_parse_35_manifest_must_match_pdf(self, tmp_path: Path):
        from nemo_curator.tasks import FileGroupTask

        (tmp_path / "test.pdf").write_bytes(self._make_minimal_pdf())
        pre = PDFPreprocessStage(pdf_dir=str(tmp_path), parse_35=True)
        for entry in ({"num_pages": 2}, {"selected_page_indices": [1]}):
            task = FileGroupTask(dataset_name="test", data=[json.dumps({"file_name": "test.pdf", **entry})])
            with pytest.raises(ValueError, match="Manifest"):
                pre.process(task)

    def test_parse_35_page_accounting(self, tmp_path: Path):
        pytest.importorskip("nemotron_parse")
        import os

        from nemo_curator.stages.interleaved.io import InterleavedParquetWriterStage
        from nemo_curator.stages.interleaved.io.readers.parquet import InterleavedParquetReaderStage
        from nemo_curator.stages.interleaved.pdf.nemotron_parse import utils
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            PARSE_35_MODEL,
            NemotronParseHTTPClientStage,
        )
        from nemo_curator.tasks import FileGroupTask

        page = Image.new("RGB", (100, 100), "white")
        page.paste((210, 210, 210), (10, 10, 50, 50))
        blank_scan = Image.new("RGB", page.size, "white")
        blank_scan.putpixel((5, 5), (245, 245, 245))
        page.save(
            tmp_path / "test.pdf",
            save_all=True,
            append_images=[page, blank_scan, page, page],
        )
        (tmp_path / "blank.pdf").write_bytes(self._make_minimal_pdf())
        pre = PDFPreprocessStage(pdf_dir=str(tmp_path), parse_35=True, dpi=72, max_pages=4)
        client = NemotronParseHTTPClientStage(model_name=PARSE_35_MODEL, endpoint="http://localhost/v1")
        writer = InterleavedParquetWriterStage(
            path=str(tmp_path), materialize_on_write=False, on_materialize_error="warn"
        )

        def parse(name: str, indices: list[int] | None = None) -> InterleavedBatch:
            task = FileGroupTask(
                dataset_name="test", data=[json.dumps({"file_name": name, "selected_page_indices": indices})]
            )
            return NemotronParsePostprocessStage().process(client.process(pre.process(task)))

        render = utils._render_page

        def fail_second(doc: object, index: int, scale: float, size: tuple[int, int]) -> Image.Image | None:
            if index == 1:
                os._exit(1)  # Simulate a native crash inside the isolated PDFium process.
            return render(doc, index, scale, size)

        output = "<x_0><y_0>Label<x_0.5><y_1><class_Picture>"
        choice = SimpleNamespace(message=SimpleNamespace(content=output), finish_reason="stop")
        with (
            patch.object(utils, "_render_page", fail_second),
            patch(
                "nemo_curator.models.client.openai_client.AsyncOpenAIClient.query_model_response",
                return_value=SimpleNamespace(choices=[choice], usage=SimpleNamespace(completion_tokens=15)),
            ) as request,
        ):
            result = parse("test.pdf")
            missing = parse("missing.pdf")
            selected = parse("missing.pdf", [2, 7]).to_pyarrow().to_pylist()
            assert [row["page_number"] for row in selected if row["materialize_error"]] == [2, 7]
            blank = parse("blank.pdf")
            tail = parse("test.pdf", [2, 4])
            assert request.await_count == 3
        metadata, page_row = tail.to_pyarrow().to_pylist()
        assert json.loads(metadata["text_content"])["blank_pages"] == [2]
        assert page_row["page_number"] == json.loads(page_row["source_ref"])["page"] == 4
        header, picture, failure, last = result.to_pyarrow().to_pylist()
        info = json.loads(header["text_content"])
        assert (info["num_pages"], info["source_page_count"], info["blank_pages"]) == (4, 5, [2])
        assert Image.open(io.BytesIO(picture["binary_content"])).size == (50, 100)
        assert picture["text_content"] == "Label"
        assert failure["page_number"] == 1
        assert failure["materialize_error"] == "Page render failed"
        assert last["page_number"] == json.loads(last["source_ref"])["page"] == 3
        assert missing.to_pyarrow().to_pylist()[0]["materialize_error"] == "PDF read or render failed"

        assert json.loads(blank.to_pyarrow()["text_content"][0].as_py())["blank_pages"] == [0]
        files = writer.process(blank).data + writer.process(result).data + writer.process(missing).data
        batch = InterleavedParquetReaderStage().process(FileGroupTask(dataset_name="test", data=files))
        assert len(batch.to_pyarrow()) == 6
        assert batch.to_pyarrow()["materialize_error"].null_count == 4

    def test_pdf_dir_mode(self, tmp_path: Path):
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "test.pdf").write_bytes(self._make_minimal_pdf())

        entry = json.dumps({"file_name": "test.pdf", "url": "http://test"})
        from nemo_curator.tasks import FileGroupTask

        task = FileGroupTask(
            dataset_name="test",
            data=[entry],
        )

        stage = PDFPreprocessStage(pdf_dir=str(pdf_dir))
        result = stage.process(task)
        assert result is not None
        result_df = result.to_pandas()
        assert len(result_df) == 1
        assert result_df["sample_id"].iloc[0] == "test"
        assert result_df["modality"].iloc[0] == "page_image"
        assert len(result_df["binary_content"].iloc[0]) > 0

    def test_missing_pdf_returns_none(self, tmp_path: Path):
        pdf_dir = tmp_path / "empty"
        pdf_dir.mkdir()

        entry = json.dumps({"file_name": "missing.pdf"})
        from nemo_curator.tasks import FileGroupTask

        task = FileGroupTask(
            dataset_name="test",
            data=[entry],
        )

        stage = PDFPreprocessStage(pdf_dir=str(pdf_dir))
        result = stage.process(task)
        assert result is None

    def test_zip_mode(self, tmp_path: Path):
        """PDFs extracted from CC-MAIN zip archives."""
        zip_dir = tmp_path / "0000-0999"
        zip_dir.mkdir(parents=True)
        pdf_bytes = self._make_minimal_pdf()
        with zipfile.ZipFile(zip_dir / "0001.zip", "w") as zf:
            zf.writestr("0001234.pdf", pdf_bytes)

        entry = json.dumps({"file_name": "0001234.pdf", "url": "http://test"})
        from nemo_curator.tasks import FileGroupTask

        task = FileGroupTask(dataset_name="test", data=[entry])
        stage = PDFPreprocessStage(zip_base_dir=str(tmp_path))
        result = stage.process(task)
        assert result is not None
        assert len(result.to_pandas()) >= 1

    def test_jsonl_mode_with_byte_offset(self, tmp_path: Path):
        """PDFs decoded from base64 JSONL (GitHub-style) using byte_offset fast path."""
        pdf_bytes = self._make_minimal_pdf()
        content = base64.b64encode(pdf_bytes).decode()
        line = json.dumps({"content": content}) + "\n"

        jsonl_dir = tmp_path / "jsonl"
        jsonl_dir.mkdir()
        (jsonl_dir / "data.jsonl").write_bytes(line.encode())

        entry = json.dumps(
            {"file_name": "test.pdf", "url": "http://test", "jsonl_file": "data.jsonl", "byte_offset": 0}
        )
        from nemo_curator.tasks import FileGroupTask

        task = FileGroupTask(dataset_name="test", data=[entry])
        stage = PDFPreprocessStage(jsonl_base_dir=str(jsonl_dir))
        result = stage.process(task)
        assert result is not None
        assert len(result.to_pandas()) >= 1

    def test_jsonl_mode_with_line_idx(self, tmp_path: Path):
        """PDFs decoded from base64 JSONL using legacy line_idx fallback path."""
        pdf_bytes = self._make_minimal_pdf()
        content = base64.b64encode(pdf_bytes).decode()
        # Two lines; target is line 1
        line0 = json.dumps({"content": base64.b64encode(b"other").decode()}) + "\n"
        line1 = json.dumps({"content": content}) + "\n"

        jsonl_dir = tmp_path / "jsonl"
        jsonl_dir.mkdir()
        (jsonl_dir / "data.jsonl").write_bytes((line0 + line1).encode())

        # No byte_offset → falls back to line_idx scan
        entry = json.dumps({"file_name": "test.pdf", "url": "http://test", "jsonl_file": "data.jsonl", "line_idx": 1})
        from nemo_curator.tasks import FileGroupTask

        task = FileGroupTask(dataset_name="test", data=[entry])
        stage = PDFPreprocessStage(jsonl_base_dir=str(jsonl_dir))
        result = stage.process(task)
        assert result is not None

    def test_no_mode_raises_value_error(self):
        """When no source mode is configured, process() should raise ValueError."""
        entry = json.dumps({"file_name": "test.pdf"})
        from nemo_curator.tasks import FileGroupTask

        task = FileGroupTask(dataset_name="test", data=[entry])
        stage = PDFPreprocessStage()
        with pytest.raises(ValueError, match="One of"):
            stage.process(task)


class TestNemotronParsePostprocessStage:
    def test_postprocess_basic(self):
        import pandas as pd
        import pyarrow as pa

        from nemo_curator.tasks import InterleavedBatch

        img = Image.new("RGB", (100, 100), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result_df = pd.DataFrame(
            [
                {
                    "sample_id": "s1",
                    "position": 0,
                    "modality": "page_image",
                    "content_type": "image/png",
                    "text_content": "<x_0.0><y_0.0>Hello<x_1.0><y_1.0><class_Text>",
                    "binary_content": buf.getvalue(),
                    "source_ref": None,
                    "url": "http://test",
                    "pdf_name": "test.pdf",
                }
            ]
        )

        task = InterleavedBatch(
            dataset_name="test",
            data=pa.Table.from_pandas(result_df),
            _metadata={"proc_size": [100, 100], "model_path": "v1.2"},
        )

        stage = NemotronParsePostprocessStage(proc_size=(100, 100))
        result = stage.process(task)
        assert result is not None
        out_df = result.to_pandas()
        assert len(out_df) >= 2
        assert out_df.iloc[0]["modality"] == "metadata"
        text_rows = out_df[out_df["modality"] == "text"]
        assert len(text_rows) == 1
        assert text_rows.iloc[0]["text_content"] == "Hello"

    def test_no_valid_output_returns_none(self):
        """A task where all pages have empty model output produces no rows."""
        import pandas as pd
        import pyarrow as pa

        from nemo_curator.tasks import InterleavedBatch

        img = Image.new("RGB", (10, 10), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result_df = pd.DataFrame(
            [
                {
                    "sample_id": "s1",
                    "position": 0,
                    "modality": "page_image",
                    "content_type": "image/png",
                    "text_content": "",
                    "binary_content": buf.getvalue(),
                    "source_ref": None,
                    "url": "http://test",
                    "pdf_name": "test.pdf",
                }
            ]
        )

        task = InterleavedBatch(
            dataset_name="test",
            data=pa.Table.from_pandas(result_df),
            _metadata={"proc_size": [100, 100], "model_path": "v1.2"},
        )

        stage = NemotronParsePostprocessStage(proc_size=(100, 100))
        result = stage.process(task)
        # Empty model output still produces a metadata row, so result is not None
        assert result is not None
        out_df = result.to_pandas()
        assert out_df.iloc[0]["modality"] == "metadata"


class TestNemotronParseInferenceStageMetrics:
    def test_vllm_metrics_from_outputs(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseInferenceStage

        outputs = [
            SimpleNamespace(
                prompt_token_ids=[1, 2, 3],
                outputs=[SimpleNamespace(text="hello", token_ids=[4, 5, 6], finish_reason="stop")],
            ),
            SimpleNamespace(
                prompt_token_ids=[7, 8],
                outputs=[SimpleNamespace(text="", token_ids=[], finish_reason="length")],
            ),
        ]

        metrics = NemotronParseInferenceStage._vllm_metrics_from_outputs(
            outputs,
            inference_time_s=1.5,
            num_input_pages=3,
            num_valid_pages=2,
            num_skipped_pages=1,
            vllm_retries=1,
        )

        assert metrics["vllm_inference_time"] == 1.5
        assert metrics["num_input_pages"] == 3.0
        assert metrics["num_valid_pages"] == 2.0
        assert metrics["num_skipped_pages"] == 1.0
        assert metrics["total_prompt_tokens"] == 5.0
        assert metrics["total_output_tokens"] == 3.0
        assert metrics["total_output_chars"] == 5.0
        assert metrics["num_output_length_truncated"] == 1.0
        assert metrics["num_empty_outputs"] == 1.0
        assert metrics["vllm_retries"] == 1.0
        assert "avg_output_tokens_per_page" not in metrics
        assert "avg_output_chars_per_page" not in metrics

    def test_process_logs_vllm_metrics(self) -> None:
        import pandas as pd
        import pyarrow as pa

        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseInferenceStage
        from nemo_curator.tasks import InterleavedBatch

        img = Image.new("RGB", (10, 10), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        task_df = pd.DataFrame(
            [
                {
                    "sample_id": "s1",
                    "position": 0,
                    "modality": "page_image",
                    "content_type": "image/png",
                    "text_content": None,
                    "binary_content": buf.getvalue(),
                    "source_ref": None,
                }
            ]
        )
        task = InterleavedBatch(dataset_name="test", data=pa.Table.from_pandas(task_df))

        stage = NemotronParseInferenceStage(backend="vllm")
        stage._proc_size = (100, 100)

        raw_outputs = [
            SimpleNamespace(
                prompt_token_ids=[1, 2],
                outputs=[SimpleNamespace(text="parsed", token_ids=[3, 4, 5], finish_reason="stop")],
            )
        ]

        with patch.object(stage, "_infer_vllm", return_value=(["parsed"], raw_outputs, 0)):
            stage.process(task)

        assert hasattr(stage, "_custom_metrics")
        assert stage._custom_metrics["num_valid_pages"] == 1.0
        assert stage._custom_metrics["total_output_tokens"] == 3.0
        assert stage._custom_metrics["total_output_chars"] == 6.0
        assert "vllm_inference_time" in stage._custom_metrics

    def test_setup_vllm_engine_kwargs_override_stage_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import importlib.metadata
        import sys
        import types

        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseInferenceStage
        from nemo_curator.utils import vllm_utils

        fake_vllm = types.ModuleType("vllm")

        class FakeSamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_vllm.SamplingParams = FakeSamplingParams
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        package_version = importlib.metadata.version
        monkeypatch.setattr(
            "nemo_curator.stages.interleaved.pdf.nemotron_parse.inference.importlib.metadata.version",
            lambda package: "0.22.0" if package == "vllm" else package_version(package),
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("torch.cuda.get_device_capability", lambda: (10, 0))

        captured_kwargs: dict = {}

        def fake_create_vllm_llm(model_path: str, **kwargs) -> object:
            captured_kwargs["model_path"] = model_path
            captured_kwargs.update(kwargs)
            return object()

        fake_processor = SimpleNamespace(image_processor=SimpleNamespace(final_size=(100, 100)))
        monkeypatch.setattr(vllm_utils, "resolve_local_model_path", lambda _path: "/models/nemotron")
        monkeypatch.setattr(vllm_utils, "create_vllm_llm", fake_create_vllm_llm)
        monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *_args, **_kwargs: fake_processor)

        stage = NemotronParseInferenceStage(
            backend="vllm",
            max_num_seqs=64,
            enforce_eager=False,
            engine_kwargs={
                "max_num_seqs": 8,
                "enforce_eager": True,
                "gpu_memory_utilization": 0.9,
            },
        )

        stage._setup_vllm()

        assert captured_kwargs["model_path"] == "/models/nemotron"
        assert captured_kwargs["max_num_seqs"] == 8
        assert captured_kwargs["enforce_eager"] is True
        assert captured_kwargs["gpu_memory_utilization"] == 0.9
        assert captured_kwargs["attention_backend"] == "TRITON_ATTN"
        assert stage._proc_size == (100, 100)

    def test_in_process_and_http_client_sampling_parameters_match(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            _nemotron_parse_sampling_params,
            _nemotron_parse_server_generation_config,
        )

        http_client_config = _nemotron_parse_server_generation_config(1234)
        http_client_params = {
            "temperature": http_client_config.temperature,
            "top_p": http_client_config.top_p,
            "max_tokens": http_client_config.max_tokens,
            "seed": http_client_config.seed,
            **http_client_config.extra_kwargs["extra_body"],
        }

        assert http_client_params == _nemotron_parse_sampling_params(1234)

    def test_in_process_and_http_client_default_to_8192_max_tokens(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            NemotronParseHTTPClientStage,
            NemotronParseInferenceStage,
        )

        in_process_stage = NemotronParseInferenceStage()
        http_client_stage = NemotronParseHTTPClientStage(
            endpoint="http://localhost:8000/v1",
            model_name="nemotron-parse",
        )

        assert in_process_stage.max_tokens == 8192
        assert http_client_stage.max_tokens == 8192
        assert http_client_stage._generation_config.max_tokens == 8192

    def test_infer_vllm_empty_outputs_produces_empty_string(self) -> None:
        """RequestOutput with no completions should yield '' rather than IndexError."""
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseInferenceStage

        stage = NemotronParseInferenceStage(backend="vllm")
        stage._sampling_params = SimpleNamespace()
        # Simulate a RequestOutput where the model returned no completions.
        empty_req_output = SimpleNamespace(prompt_token_ids=[1, 2], outputs=[])
        stage._llm = SimpleNamespace(generate=lambda _p, _s: [empty_req_output])

        texts, raw, retries = stage._infer_vllm([Image.new("RGB", (10, 10))])

        assert texts == [""]
        assert raw == [empty_req_output]
        assert retries == 0

    def test_hf_page_failure_raises_after_batch_fallback(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseInferenceStage

        stage = NemotronParseInferenceStage(backend="hf")

        with (
            patch.object(stage, "_infer_batch_hf", side_effect=RuntimeError("inference failed")),
            pytest.raises(RuntimeError, match="inference failed"),
        ):
            stage._infer_hf([Image.new("RGB", (10, 10))])

    def test_infer_vllm_unreachable_loop_path_raises(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseInferenceStage

        stage = NemotronParseInferenceStage(backend="vllm")
        stage._sampling_params = SimpleNamespace()
        stage._llm = SimpleNamespace(generate=lambda _p, _s: [])
        image = Image.new("RGB", (10, 10))

        with patch("builtins.range", return_value=()), pytest.raises(RuntimeError, match="unreachable"):
            stage._infer_vllm([image])


class TestNemotronParseHTTPClientStage:
    def test_rejects_non_positive_inference_batch_size(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            NemotronParseHTTPClientStage,
        )

        with pytest.raises(ValueError, match="inference_batch_size must be at least 1"):
            NemotronParseHTTPClientStage(
                endpoint="http://localhost:8000/v1",
                model_name="nemotron-parse",
                inference_batch_size=0,
            )

    def test_warns_when_request_concurrency_is_below_recommended_starting_point(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            NemotronParseHTTPClientStage,
        )

        with patch("nemo_curator.stages.interleaved.pdf.nemotron_parse.inference.logger.warning") as warning:
            NemotronParseHTTPClientStage(
                endpoint="http://localhost:8000/v1",
                model_name="nemotron-parse",
                inference_batch_size=4,
            )

        warning.assert_called_once()

    def test_query_pages_runs_up_to_inference_batch_size_concurrently(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            NemotronParseHTTPClientStage,
        )

        active_requests = 0
        max_active_requests = 0
        two_requests_started = asyncio.Event()

        async def create_response(**create_kwargs: object) -> SimpleNamespace:
            nonlocal active_requests, max_active_requests
            active_requests += 1
            max_active_requests = max(max_active_requests, active_requests)
            if active_requests == 2:
                two_requests_started.set()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(two_requests_started.wait(), timeout=0.05)

            messages = create_kwargs["messages"]
            image_url = messages[0]["content"][1]["image_url"]["url"]  # type: ignore[index]
            page_text = base64.b64decode(image_url.split(",", 1)[1]).decode()
            active_requests -= 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=page_text), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        sdk_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create_response)),
            close=AsyncMock(),
        )
        stage = NemotronParseHTTPClientStage(
            endpoint="http://localhost:8000/v1",
            model_name="nemotron-parse",
        )
        stage.inference_batch_size = 2

        with patch("nemo_curator.models.client.openai_client.AsyncOpenAI", return_value=sdk_client):
            results = asyncio.run(stage._query_pages([(f"page-{index}".encode(), "image/png") for index in range(3)]))

        assert max_active_requests == 2
        assert [result.text for result in results] == ["page-0", "page-1", "page-2"]

    def test_parse_35_retries_only_unusable_pages(self):
        pytest.importorskip("nemotron_parse")
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            PARSE_35_MODEL,
            NemotronParseHTTPClientStage,
        )

        def response(text: str, reason: str = "stop") -> SimpleNamespace:
            choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=reason)
            return SimpleNamespace(choices=[choice], usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2))

        valid = "<x_0><y_0>ok<x_1><y_1><class_Text>"
        loop = valid + "repetition " * 100
        request = AsyncMock(
            side_effect=[
                response(valid),
                response(valid, "length"),
                response(loop),
                response(valid),
                response(valid.replace("ok", "")),
                response(valid * 250),
                response("invalid"),
            ]
        )
        client = SimpleNamespace(query_model_response=request)
        stage = NemotronParseHTTPClientStage(model_name=PARSE_35_MODEL, endpoint="http://localhost/v1")
        clean, recovered, failed = [asyncio.run(stage._query_page(client, b"png", "image/png")) for _ in range(3)]
        assert clean.blocks == recovered.blocks
        assert recovered.error is None
        assert (clean.retries, recovered.retries, recovered.output_tokens) == (0, 2, 6)
        assert failed.error == "No parseable blocks"
        temperatures = [call.kwargs["generation_config"].temperature for call in request.await_args_list]
        assert temperatures == [0, 0, 0.2, 0.5, 0, 0.2, 0.5]

    def test_recover_partial_only_after_retries(self):
        pytest.importorskip("nemotron_parse")
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            PARSE_35_MODEL,
            NemotronParseHTTPClientStage,
            _partial_blocks,
        )

        def reply(text: str, reason: str = "length") -> SimpleNamespace:
            choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=reason)
            return SimpleNamespace(choices=[choice], usage=SimpleNamespace(completion_tokens=20))

        title = "<x_0><y_0>Title<x_1><y_1><class_Text>"
        lines = reply(title + "<x_0><y_0>Whole line.\nunfinished")
        table = reply(r"<x_0><y_0>\begin{tabular}{cc} A & B \\ unfinished")
        loop = reply(title * 250)
        stage = NemotronParseHTTPClientStage(
            endpoint="http://localhost", model_name=PARSE_35_MODEL, recover_partial=True
        )
        request = AsyncMock(
            side_effect=[lines, reply(title, "stop"), lines, loop, loop, table, loop, loop, loop, loop, loop]
        )
        client = SimpleNamespace(query_model_response=request)
        full, text, rows, failed = [asyncio.run(stage._query_page(client, b"png", "image/png")) for _ in range(4)]
        assert not full.partial
        assert not full.error
        assert len(full.blocks) == 1
        assert text.partial
        assert not text.error
        assert text.retries == 2
        assert [b["content"] for b in text.blocks] == ["Title", "Whole line."]
        assert rows.partial
        assert rows.blocks[0]["bbox"] is None
        assert "<td>B</td>" in rows.blocks[0]["content"]
        assert "unfinished" not in rows.blocks[0]["content"]
        assert failed.error == "Repetitive output"
        assert not failed.partial
        assert _partial_blocks(title.split("<class_")[0])[0]["content"] == "Title"
        closed = _partial_blocks(r"<x_0><y_0>\begin{tabular}{cc}A&B\\C&D\end{tabular}<x_1>")
        assert "<td>D</td>" in closed[0]["content"]

    def test_parse_35_only_isolates_page_errors(self):
        import httpx
        import pyarrow as pa
        from openai import APIConnectionError, BadRequestError

        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            PARSE_35_MODEL,
            NemotronParseHTTPClientStage,
        )
        from nemo_curator.tasks import InterleavedBatch

        stage = NemotronParseHTTPClientStage(model_name=PARSE_35_MODEL, endpoint="http://localhost/v1")
        task = InterleavedBatch(
            dataset_name="test", data=pa.table({"sample_id": ["p", "p"], "binary_content": [b"png", b"png"]})
        )
        request = httpx.Request("POST", stage.endpoint)
        api = "nemo_curator.models.client.openai_client.AsyncOpenAIClient.query_model_response"
        with patch(api, side_effect=APIConnectionError(request=request)), pytest.raises(RuntimeError, match="All 2"):
            stage.process(task)
        response = httpx.Response(400, request=request)
        bad = BadRequestError("bad parameter", response=response, body={})
        with patch(api, side_effect=bad), pytest.raises(BadRequestError):
            stage.process(task)
        pytest.importorskip("nemotron_parse")
        limit = BadRequestError("too long", response=response, body={"code": "context_length_exceeded"})
        choice = SimpleNamespace(
            message=SimpleNamespace(content="<x_0><y_0>ok<x_1><y_1><class_Text>"), finish_reason="stop"
        )
        good = SimpleNamespace(choices=[choice], usage=SimpleNamespace(completion_tokens=10))
        with patch(api, side_effect=[good, limit]):
            rows = stage.process(task).to_pyarrow().to_pylist()
        assert json.loads(rows[0]["text_content"])[0]["content"] == "ok"
        assert "context length" in rows[1]["materialize_error"]

    def test_terminal_request_failure_raises(self) -> None:
        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            NemotronParseHTTPClientStage,
        )

        stage = NemotronParseHTTPClientStage(
            endpoint="http://localhost:8000/v1",
            model_name="nemotron-parse",
        )
        client = SimpleNamespace(query_model_response=AsyncMock(side_effect=RuntimeError("request failed")))

        with pytest.raises(RuntimeError, match="request failed"):
            asyncio.run(stage._query_page(client, b"png-bytes", "image/png"))

    def test_process_uses_openai_client_response_and_records_usage(self) -> None:
        import pandas as pd
        import pyarrow as pa

        from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
            NemotronParseHTTPClientStage,
        )
        from nemo_curator.tasks import InterleavedBatch

        task = InterleavedBatch(
            dataset_name="test",
            data=pa.Table.from_pandas(
                pd.DataFrame(
                    [
                        {
                            "sample_id": "s1",
                            "position": 0,
                            "modality": "page_image",
                            "content_type": "image/png",
                            "text_content": None,
                            "binary_content": b"png-bytes",
                            "source_ref": None,
                        }
                    ]
                )
            ),
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="parsed page"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7),
        )
        stage = NemotronParseHTTPClientStage(
            endpoint="http://localhost:8000/v1",
            model_name="nemotron-parse",
            model_path="/models/NVIDIA-Nemotron-Parse-v1.1",
        )

        with patch(
            "nemo_curator.stages.interleaved.pdf.nemotron_parse.inference.AsyncOpenAIClient.query_model_response",
            new_callable=AsyncMock,
            return_value=response,
        ):
            result = stage.process(task)

        assert result is not None
        assert result.to_pandas().iloc[0]["text_content"] == "parsed page"
        assert result._metadata["inference_server_endpoint"] == "http://localhost:8000/v1"
        assert result._metadata["model_path"] == "/models/NVIDIA-Nemotron-Parse-v1.1"
        assert result._metadata["proc_size"] == [2048, 1664]
        assert stage._custom_metrics["total_prompt_tokens"] == 5.0
        assert stage._custom_metrics["total_output_tokens"] == 7.0
        assert "vllm_inference_time" not in stage._custom_metrics
