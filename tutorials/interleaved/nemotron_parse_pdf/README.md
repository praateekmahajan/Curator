# PDF Extraction Pipeline using Nemotron-Parse

Convert PDFs into interleaved Parquet with **Nemotron 3.5 Parse**. The Dynamo
tutorial uses single-pass extraction. The in-process tutorial uses v1.2.

We recommend using NeMo Curator's Dynamo-backed
`InferenceServer` with the HTTP client stage instead of loading vLLM inside the
pipeline stage. Internal comparisons found this to be the better default
because the serving layer can batch requests across pipeline tasks and keep
model replicas fed while PDF rendering and postprocessing scale independently.

We tested the tutorial on 8 H100 GPUs with request concurrency values of 32 and
64. Use this starting configuration:

- One inference-server replica per GPU.
- A fixed HTTP stage pool of `4 * num_gpus` workers.
- `inference_batch_size=32`, which is the maximum number of concurrent page
  requests sent by each HTTP client worker. Because the best value depends on
  the GPU and corpus, benchmark 64 on the target workload and keep it only if it
  improves throughput without request failures or out-of-memory errors.

## Setup

```bash
git clone https://github.com/NVIDIA-NeMo/Curator.git
cd Curator
pip install uv
uv sync --extra interleaved_cuda13 --extra inference_server --extra cv2
uv run --no-sync hf download nvidia/Nemotron-3.5-Parse --local-dir "$PWD/parse35"
uv pip install beautifulsoup4
uv pip install --no-deps ./parse35
```

Use a trusted [model snapshot](https://huggingface.co/nvidia/Nemotron-3.5-Parse)
on a shared path. The client uses the model package to parse the output.
Dynamo installs the same snapshot in its workers for the vLLM plugin. We tested
Dynamo 1.4.2 with vLLM 0.26.0. The bundled template supplies the image placeholder
for Dynamo's Rust frontend. Leave the snapshot's chat template unchanged.

OpenCV is required for PDF page rendering and postprocessing but is not part of
the `all` extra, so the NeMo Curator container does not include it. Inside the
container, install it from the checkout's root with:

```bash
bash docker/common/install_cv2.sh
```

This installs the OpenCV dependencies using the checkout's constraints and
overrides while keeping the installed NumPy version.
Verify with `python -c "import cv2"`.

The NeMo Curator container includes the `etcd` and `nats-server` binaries that
Dynamo starts. For a source environment outside the container, install them
with [`docker/common/install_etcd_nats.sh`](https://github.com/NVIDIA-NeMo/Curator/blob/main/docker/common/install_etcd_nats.sh)
before running the recommended entry point.

## Run the tutorial

**Step 1 — Create a manifest listing your PDFs:**

```bash
# One JSON line per PDF
for f in /path/to/pdfs/*.pdf; do
    echo "{\"file_name\": \"$(basename $f)\"}" >> manifest.jsonl
done
```

**Step 2 — Start Dynamo and run the pipeline (recommended):**

```bash
uv run --no-sync python tutorials/interleaved/nemotron_parse_pdf/main.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --model-path "$PWD/parse35" \
    --max-tokens 9000 \
    --inference-batch-size 32
```

`main.py` detects the Ray-visible GPUs, starts one Dynamo model replica per GPU,
waits for the OpenAI-compatible endpoint to become healthy, runs the pipeline,
and stops Dynamo. No separately managed server process is required. It fixes
the HTTP stage pool at `4 * num_gpus` workers. Use `CUDA_VISIBLE_DEVICES` or
your Ray cluster resources to control which GPUs are used.

`main.py` always starts Dynamo with vLLM and does not expose a `--backend`
option.

**Alternative — Run v1.2 in process** in an environment without the 3.5 vLLM plugin.

```bash
uv pip install albumentations==2.0.8  # required by the model's remote processor code
uv run python tutorials/interleaved/nemotron_parse_pdf/inprocess.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --backend vllm \
    --enforce-eager
```

Use `inprocess.py` for local validation and debugging when you do not want a
separate serving topology.

The in-process and Ray Serve paths use Triton attention automatically on
Ampere GPUs, following the model's A100/A10 guidance. On Blackwell, they also
use Triton with vLLM versions before 0.23 to avoid the affected
FlashInfer/TRTLLM implementation. Ray Serve bases this choice on the
driver-visible GPU and assumes its architecture matches the serving replicas.
Explicit settings are preserved.

The entry point uses `create_nemotron_parse_inference_server`, which keeps the
Nemotron-Parse vLLM, Dynamo, and runtime-environment settings shared with the
benchmark. See the [Inference Server guide](https://docs.nvidia.com/nemo/curator/latest/curate-text/synthetic/inference-server)
for details about the underlying configuration objects.

## Input formats

The pipeline supports three input formats selected by a mutually exclusive flag:

| Flag | Description |
|------|-------------|
| `--pdf-dir PATH` | Flat directory of `.pdf` files |
| `--zip-base-dir PATH` | CC-MAIN-style numbered zip archives |
| `--jsonl-base-dir PATH` | GitHub-style JSONL with base64-encoded PDFs |

For Parse 3.5, pass `--pages-per-task 50` with one counted record per PDF,
such as `{"file_name":"report.pdf","num_pages":125}`. The partitioner packs
short PDFs together and splits long ones in manifest order. This replaces
both `--pdfs-per-task` and `--max-pages`. Use the full physical page count.

To select specific pages, supply `selected_page_indices` instead. The page
budget also works with these selections. Without a budget, each selection
must fit within `--max-pages`.
Use increasing, zero-based indices.
These two samples cover a five-page PDF with `--max-pages 3`.

```jsonl
{"file_name":"report.pdf","selected_page_indices":[0,1,2]}
{"file_name":"report.pdf","selected_page_indices":[3,4]}
```

The 3.5 reader appends `#page=<first index>` to each selected sample ID.
Use `pdf_name`, `page_number`, then `position` to read the elements in source
order across shards. Leave the field out to read the first `--max-pages` pages.

After the writer finishes, check all local shards against the counted or
explicit manifest for this run. A missing, unexpected or duplicate page raises
`ValueError`. Recorded errors count as outcomes. The check reads no image data.

```python
from nemo_curator.stages.interleaved.pdf.nemotron_parse import validate_pdf_output

print(validate_pdf_output("manifest.jsonl", "output"))
```

## Output schema

Each row in the output parquet is one **document element** in reading order:

| Column | Type | Description |
|--------|------|-------------|
| `sample_id` | string | PDF filename without extension, with a suffix for explicit page selections |
| `position` | int | Element index within document |
| `modality` | string | `text`, `image`, `table`, or `metadata` |
| `content_type` | string | `text/markdown`, `text/html`, `text/plain`, `image/png`, or `application/json` |
| `text_content` | string | Markdown text or table content (HTML for 3.5, plain text if conversion fails) |
| `materialize_error` | string | PDF read, page render, or generation failure (3.5) |
| `binary_content` | bytes | PNG bytes for image elements |
| `page_number` | int | Source page (0-indexed) |
| `url` | string | Source URL from manifest |

For 3.5, the metadata row reports `source_page_count` before the cap, `num_pages`
selected, `page_numbers`, zero-based `blank_pages` and `num_elements` (all rows
after the header, including page errors). The reader skips
uniform grayscale rasters and pages with at most 32 levels of grayscale contrast
and no embedded text. Very faint image-only scans may be skipped. An unreadable
PDF produces an error for each requested page, or one metadata error when no
page numbers are known. A count or selection that disagrees with PDFium fails
the task. Context-length errors affect only the rejected page.

If PDFium crashes or stalls for 30 seconds on a page, the reader marks that
page failed and resumes at the next page. After four restarts in one selection,
it marks any remaining pages failed. To retry slow pages separately, select
their indices and raise `page_timeout_s` on `PDFPreprocessStage`.

The first request is greedy with a repetition penalty of 1.1. Only truncated,
unparseable, or repetitive pages are retried at temperatures 0.2 and 0.5.
The task fails if all requests exhaust transport retries. The tutorial keeps
individual failures in Parquet with `on_materialize_error="warn"`. Check
`materialize_error` before consuming the output.

With `--recover-partial`, if no complete attempt succeeds, the first usable
length-limited response supplies closed blocks and complete lines or table
rows. The unfinished block has no bounding box. The metadata row lists these
source indices in `partial_pages`. Repetitive output is still rejected.

**Read the output:**

```python
import pandas as pd

df = pd.read_parquet("output/my_doc.parquet")
print(df[["modality", "content_type", "text_content"]].head(10))

# All text
text_blocks = df[df["modality"] == "text"]["text_content"].tolist()

# All images
from PIL import Image
import io
images = [Image.open(io.BytesIO(b)) for b in df[df["modality"] == "image"]["binary_content"]]
```

## Key options

| Flag | Default | Description |
|------|---------|-------------|
| `--backend` | `vllm` | In-process engine (`inprocess.py` only); also supports `hf`. |
| `--enforce-eager` | off | Skip vLLM CUDA graph capture (~35 min savings on first run) |
| `--max-num-seqs` | 64 | Max concurrent sequences for vLLM |
| `--inference-batch-size` | 32 (`main.py`), 4 (`inprocess.py`) | Concurrent requests per HTTP worker, or pages per in-process HF pass |
| `--pdfs-per-task` | 10 | PDFs batched per processing task |
| `--max-pdfs` | — | Cap total PDFs (for testing) |
| `--dpi` | 300 | PDF rendering resolution |
| `--max-pages` | 50 | Max pages per PDF |
| `--text-in-pic` | off for v1.2 | Predict text inside images. Always enabled for 3.5. |
