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

import gc
import io
import os
import random
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import cudf
import cupy as cp
import numpy as np
import pylibcudf as plc
from cudf.io.parquet import ParquetDatasetWriter
from cudf.utils import ioutils
from loguru import logger

from nemo_curator.backends.base import WorkerMetadata
from nemo_curator.backends.utils import RayStageSpecKeys
from nemo_curator.stages.base import CompositeStage, ProcessingStage
from nemo_curator.stages.deduplication.io_utils import DeduplicationIO
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.stages.resources import Resources
from nemo_curator.stages.text.embedders.utils import create_list_series_from_1d_or_2d_ar
from nemo_curator.tasks import EmptyTask, FileGroupTask
from nemo_curator.utils.file_utils import check_disallowed_kwargs, get_default_file_extensions

from .utils import (
    CUDF_COLUMN_SIZE_LIMIT,
    IS_PROBE_COL,
    ParquetFileInfo,
    break_parquet_partition_into_groups,
    get_array_from_df,
    read_parquet_file_info,
)

# Column names
L2_DIST_TO_CENT_COL = "l2_dist_to_cent"
COSINE_DIST_TO_CENT_COL = "cosine_dist_to_cent"
_AUTO_FIT_MEMORY_FRACTION = 0.9
KMeansEmbeddingOutputDtype = Literal["float16", "float32"]


def validate_embedding_output_dtype(embedding_output_dtype: object) -> None:
    if embedding_output_dtype not in {"float16", "float32"}:
        msg = f"embedding_output_dtype must be 'float16' or 'float32', got {embedding_output_dtype!r}"
        raise ValueError(msg)


def validate_n_probes(n_probes: object, probe_distance_ratio: object) -> None:
    if isinstance(n_probes, bool) or not isinstance(n_probes, int) or n_probes < 1:
        msg = f"n_probes must be a positive integer, got {n_probes!r}"
        raise ValueError(msg)
    if probe_distance_ratio is not None and not (
        isinstance(probe_distance_ratio, (int, float)) and probe_distance_ratio >= 1
    ):
        msg = f"probe_distance_ratio must be None or >= 1, got {probe_distance_ratio!r}"
        raise ValueError(msg)


def nearest_other_centroids(  # noqa: PLR0913
    embeddings: "cp.ndarray",
    centroids: "cp.ndarray",
    labels: "cp.ndarray",
    k: int,
    max_distance_ratio: float | None,
    batch_size: int,
) -> "cp.ndarray":
    """Return each row's ``k`` nearest centroids other than its own label, nearest first.

    A centroid farther than ``max_distance_ratio`` times the row's distance to its own centroid is -1.
    """
    centroid_sq_norms = (centroids * centroids).sum(axis=1)
    nearest = cp.empty((len(embeddings), k), dtype=cp.int32)
    for start in range(0, len(embeddings), batch_size):
        x = embeddings[start : start + batch_size]
        rows = cp.arange(len(x))
        distances = (x * x).sum(axis=1, keepdims=True) + centroid_sq_norms - 2 * x @ centroids.T
        own = distances[rows, labels[start : start + batch_size]]
        limit = cp.inf if max_distance_ratio is None else own * max_distance_ratio**2
        distances[rows, labels[start : start + batch_size]] = cp.inf
        for j in range(k):
            best = distances.argmin(axis=1)
            picked = distances[rows, best]
            nearest[start : start + len(x), j] = cp.where((picked <= limit) & (picked < cp.inf), best, -1)
            distances[rows, best] = cp.inf
    return nearest


# Threads issuing file writes for one _CentroidFileWriter: enough to overlap the per-file latency of K files.
_WRITE_THREADS = 64
# Host memory all of a writer's per-file buffers may hold, and the per-file buffer bounds.
_WRITE_BUFFER_BUDGET = 2 << 30
_MIN_FILE_BUFFER, _MAX_FILE_BUFFER = 64 << 10, 8 << 20


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    while view:
        written = os.pwrite(fd, view, offset)
        view, offset = view[written:], offset + written


class _PooledFile(io.RawIOBase):
    """Write-only file sink for libcudf that buffers writes and hands them to a thread pool."""

    def __init__(self, path: str, pool: ThreadPoolExecutor, buffer_bytes: int):
        self.fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        self.pool, self.buffer_bytes = pool, buffer_bytes
        self.offset, self.buffered, self.pending = 0, bytearray(), []

    def writable(self) -> bool:
        return True

    def write(self, data: memoryview) -> int:
        self.buffered += data  # copies: libcudf reuses its buffer once write returns
        if len(self.buffered) >= self.buffer_bytes:
            self.submit()
        return len(data)

    def submit(self) -> None:
        if self.buffered:
            self.pending.append(self.pool.submit(_pwrite_all, self.fd, bytes(self.buffered), self.offset))
            self.offset += len(self.buffered)
            self.buffered = bytearray()

    def close(self) -> None:
        if not self.closed:
            self.submit()
            try:
                for future in self.pending:
                    future.result()
            finally:
                os.close(self.fd)
        super().close()


class _CentroidFileWriter:
    """Write frames into one Parquet file per centroid, ``centroid=<c>/<file_name>``, kept open across frames.

    libcudf encodes all of a frame's partitions in one call, and a thread pool writes the bytes. Writing the files
    one after another, as ``to_parquet(partition_cols=...)`` does, was 3-5x slower on Lustre/Weka, which sync on close.
    A new set of files (``<stem>_<n>.parquet``) starts before any file exceeds ``max_rows_per_file``, so that
    readers can load every file whole.
    """

    def __init__(
        self, output_path: str, n_clusters: int, file_name: str, compression: str | None, max_rows_per_file: int
    ):
        self.output_path, self.n_clusters, self.file_name = output_path, n_clusters, file_name
        self.compression = plc.io.types.CompressionType[str(compression).upper()]
        self.max_rows_per_file = max_rows_per_file
        self.pool = ThreadPoolExecutor(_WRITE_THREADS)
        self.file_sets = 0
        self.files: list[_PooledFile] = []
        self.writer = None

    def __enter__(self) -> "_CentroidFileWriter":
        return self

    def write(self, frame: "cudf.DataFrame", centroid: "cp.ndarray") -> None:
        """Write each row of ``frame`` to the file of its ``centroid``, skipping rows where it is -1."""
        rows = cp.flatnonzero(centroid >= 0)
        counts = cp.bincount(centroid[rows], minlength=self.n_clusters).get()
        # One gather makes each centroid's rows contiguous.
        order = rows[cp.argsort(centroid[rows])]
        data = frame.drop(columns="centroid").take(order)
        table, _ = data.to_pylibcudf()
        if self.writer is not None and (self.rows + counts).max() > self.max_rows_per_file:
            self._close()
        if self.writer is None:
            self._open(table, list(data.columns))
        self.rows += counts
        starts = np.cumsum(counts) - counts
        self.writer.write(table, list(zip(starts.tolist(), counts.tolist(), strict=True)))

    def _open(self, table: "plc.Table", names: list[str]) -> None:
        name = self.file_name
        if self.file_sets:
            name = f"{name.removesuffix('.parquet')}_{self.file_sets}.parquet"
        self.file_sets += 1
        self.paths = [os.path.join(self.output_path, f"centroid={c}", name) for c in range(self.n_clusters)]
        self.rows = np.zeros(self.n_clusters, dtype=np.int64)
        list(self.pool.map(lambda path: os.makedirs(os.path.dirname(path), exist_ok=True), self.paths))
        buffer_bytes = max(_MIN_FILE_BUFFER, min(_MAX_FILE_BUFFER, _WRITE_BUFFER_BUDGET // self.n_clusters))
        self.files = list(self.pool.map(lambda path: _PooledFile(path, self.pool, buffer_bytes), self.paths))
        metadata = plc.io.types.TableInputMetadata(table)
        for index, column_name in enumerate(names):
            metadata.column_metadata[index].set_name(column_name)
        # The C++ writer points into the sink and options objects, so keep them alive until close.
        self.sinks = plc.io.SinkInfo(self.files)
        self.options = (
            plc.io.parquet.ChunkedParquetWriterOptions.builder(self.sinks)
            .metadata(metadata)
            .compression(self.compression)
            .build()
        )
        self.writer = plc.io.parquet.ChunkedParquetWriter.from_options(self.options)

    def _close(self) -> None:
        self.writer.close([])
        self.writer = None
        self._close_files()
        for path in np.asarray(self.paths)[self.rows == 0]:  # centroids that got no rows
            os.remove(path)

    def _close_files(self) -> None:
        for file in self.files:  # queue every write before any close waits on the pool
            file.submit()
        list(self.pool.map(_PooledFile.close, self.files))
        self.files = []

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        try:
            if exc_type is None and self.writer is not None:
                self._close()
            elif self.files:  # failed: drop the open set's partial files, which have no footer
                self.writer = None
                self._close_files()
                for path in self.paths:
                    os.remove(path)
        finally:
            self.pool.shutdown()


class KMeansReadFitWriteStage(ProcessingStage[FileGroupTask, EmptyTask], DeduplicationIO):
    """KMeans clustering stage that requires RAFT for distributed processing."""

    def __init__(  # noqa: PLR0913
        self,
        id_field: str,
        embedding_field: str,
        output_path: str,
        filetype: Literal["parquet", "jsonl"],
        # KMeans args
        n_clusters: int,
        metadata_fields: list[str] | None = None,
        verbose: bool = False,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int = 42,
        init: Literal["k-means||", "random"] | np.ndarray = "k-means||",
        n_init: int | Literal["auto"] = 1,
        oversampling_factor: float = 2.0,
        max_samples_per_batch: int = 1 << 15,
        fit_data_fraction: float | None = None,
        # I/O args
        cache_path: str | None = None,
        read_kwargs: dict[dict] | None = None,
        write_kwargs: dict[dict] | None = None,
        embedding_output_dtype: KMeansEmbeddingOutputDtype = "float32",
        n_probes: int = 1,
        probe_distance_ratio: float | None = 1.05,
    ):
        """KMeans clustering stage that requires RAFT for distributed processing.

        Args:
            id_field (str): The column name of the id column.
            embedding_field (str): The column name of the embedding column.
            output_path (str): The path to the output directory.
            n_clusters (int): The number of clusters to create.
            metadata_fields (list[str] | None): The columns to keep in the output. These columns can be used later to prioritize deduplication.
            verbose (bool): Whether to print verbose output.
            max_iter (int): The maximum number of iterations to run.
            tol (float): Tolerance for stopping criteria of the kmeans algorithm.
            random_state (int): Seed for the random number generator. Unseeded by default. Does not currently fully guarantee the exact same results.
            init (Literal["k-means||", "random"] | np.ndarray): 'scalable-k-means++' or 'k-means||': Uses fast and stable scalable kmeans++ initialization. 'random': Choose 'n_cluster' observations (rows) at random from data for the initial centroids. If an ndarray is passed, it should be of shape (n_clusters, n_features) and gives the initial centers.
            n_init (int | Literal["auto"]): Number of times the k-means algorithm will be run with different centroid seeds. The final results will be the best output of n_init consecutive runs in terms of inertia.
            oversampling_factor (float): The amount of points to sample in scalable k-means++ initialization for potential centroids. Increasing this value can lead to better initial centroids at the cost of memory. The total number of centroids sampled in scalable k-means++ is oversampling_factor * n_clusters * 8.
            max_samples_per_batch (int): The number of data samples to use for batches of the pairwise distance computation. This computation is done throughout both fit predict. The default should suit most cases. The total number of elements in the batched pairwise distance computation is max_samples_per_batch * n_clusters. It might become necessary to lower this number when n_clusters becomes prohibitively large.
            fit_data_fraction (float | None): Fraction of whole files used to fit KMeans. When None,
                Parquet selects as many complete files as fit the live GPU-memory budget, while JSONL
                fits all input files in one pass.
            cache_path (str | None): The path to save the centroids to. If None, the centroids will not be saved.
            read_kwargs (dict[dict]): Keyword arguments for the read stage.
            write_kwargs (dict[dict]): Keyword arguments for the write stage.
            embedding_output_dtype: Precision used to store embeddings in KMeans output files.
            n_probes (int): Clusters each row is written to. Rows are also copied, with ``is_probe`` set, into the
                files of their ``n_probes - 1`` nearest other centroids (no extra files; up to ``n_probes`` x the rows).
            probe_distance_ratio (float | None): Skip a copy whose centroid is farther than this times the row's
                distance to its own centroid. None copies to all ``n_probes - 1``.
        """
        self.id_field = id_field
        self.embedding_field = embedding_field
        self.output_path = output_path
        self.filetype = filetype
        self.n_clusters = n_clusters
        self.metadata_fields = metadata_fields if metadata_fields is not None else []
        self.verbose = verbose
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init = init
        self.n_init = n_init
        self.oversampling_factor = oversampling_factor
        self.max_samples_per_batch = max_samples_per_batch
        if fit_data_fraction is not None and not 0.0 < fit_data_fraction <= 1.0:
            msg = (
                f"fit_data_fraction must be in (0, 1], got {fit_data_fraction}; "
                "pass None to auto-size Parquet fitting or fit all JSONL input"
            )
            raise ValueError(msg)
        self.fit_data_fraction = fit_data_fraction
        self.cache_path = cache_path
        validate_embedding_output_dtype(embedding_output_dtype)
        self.embedding_output_dtype = embedding_output_dtype
        validate_n_probes(n_probes, probe_distance_ratio)
        self.n_probes = n_probes
        self.probe_distance_ratio = probe_distance_ratio
        self.read_kwargs = read_kwargs.copy() if read_kwargs is not None else {}
        self.write_kwargs = write_kwargs.copy() if write_kwargs is not None else {}

        check_disallowed_kwargs(self.read_kwargs, ["columns", "assign_id"])
        check_disallowed_kwargs(self.write_kwargs, ["partition_file_name", "partition_cols", "index"])

        self.input_storage_options = self.read_kwargs.pop("storage_options", None)
        self.output_storage_options = self.write_kwargs.pop("storage_options", None)

        self.name = "KMeansStage"
        self.resources = Resources(cpus=1.0, gpus=1.0)

    def process(self, task: FileGroupTask) -> EmptyTask:
        msg = "KMeansReadFitWriteStage does not support single-task processing"
        raise NotImplementedError(msg)

    def process_batch(self, tasks: list[FileGroupTask]) -> list[EmptyTask]:
        """Fit cooperatively, then predict and write each bounded frame."""

        if not tasks:
            return []

        all_files = [file for task in tasks for file in task.data]
        if self.filetype == "parquet":
            return self._process_parquet(tasks, all_files)
        if self.filetype != "jsonl":
            msg = f"Unsupported filetype: {self.filetype}. Only jsonl and parquet are supported."
            raise ValueError(msg)

        if self.fit_data_fraction is not None:
            return self._process_jsonl_two_pass(tasks, all_files)
        return self._process_jsonl_single_pass(tasks, all_files)

    def _process_parquet(self, tasks: list[FileGroupTask], files: list[str]) -> list[EmptyTask]:
        """Fit embeddings, release fit memory, then reread all files to predict and write."""
        columns = list(dict.fromkeys([self.id_field, self.embedding_field, *self.metadata_fields]))
        footer_start = time.perf_counter()
        file_info = read_parquet_file_info(
            files,
            retained_columns=[self.id_field, *self.metadata_fields],
            embedding_column=self.embedding_field,
            storage_options=self.input_storage_options,
        )
        footer_time = time.perf_counter() - footer_start
        self._log_metric("kmeans_footer_scan_time", footer_time)

        total_rows = sum(info.num_rows for info in file_info)
        centroids, fit_read_time = self._fit_parquet(file_info)
        predicted_rows, phase_times = self._predict_write_parquet(file_info, columns, tasks[0].task_id, centroids)

        if predicted_rows != total_rows:
            msg = f"Parquet footers reported {total_rows} rows but prediction processed {predicted_rows}"
            raise RuntimeError(msg)
        self._log_metrics(
            {
                "kmeans_read_time": fit_read_time + phase_times["read"],
                "kmeans_predict_time": phase_times["predict"],
                "kmeans_write_time": phase_times["write"],
                "num_rows": total_rows,
            }
        )
        actor_index = getattr(self, "_actor_index", 0)
        return [
            EmptyTask(
                dataset_name=f"kmeans_actor_{actor_index}",
                _metadata=None,
                _stage_perf=[],
                data=None,
            )
        ]

    def _fit_parquet(self, file_info: list[ParquetFileInfo]) -> tuple["cp.ndarray", float]:
        """Fit selected embeddings and release the fit buffer before prediction, even for a full fit."""
        fit_info = self._sample_fit_files(file_info)
        fit_rows = sum(info.num_rows for info in fit_info)
        if fit_rows < self.n_clusters:
            msg = f"KMeans fit sample has {fit_rows} rows but requires at least {self.n_clusters}"
            raise ValueError(msg)

        fit_elements = sum(info.embedding_elements for info in fit_info)
        embedding_width, remainder = divmod(fit_elements, fit_rows)
        if remainder:
            msg = f"KMeans fit sample has {fit_elements} embedding values across {fit_rows} rows"
            raise ValueError(msg)
        fit_embeddings = cp.empty((fit_rows, embedding_width), dtype=cp.float32)
        fit_frames = self._iter_chunked_fit_frames(fit_info, cp.cuda.runtime.memGetInfo()[0])
        read_start = time.perf_counter()
        offset = 0
        for df in fit_frames:
            stop = offset + len(df)
            embeddings = fit_embeddings[offset:stop]
            embeddings[...] = get_array_from_df(df, self.embedding_field)
            self._normalize_embeddings_in_place(embeddings)
            offset = stop
            del df
        read_time = time.perf_counter() - read_start
        if offset != fit_rows:
            msg = f"Parquet footers reported {fit_rows} fit rows but the reader returned {offset}"
            raise RuntimeError(msg)
        del embeddings

        fit_start = time.perf_counter()
        self.kmeans.fit(fit_embeddings, sample_weight=None)
        fit_time = time.perf_counter() - fit_start
        self._log_metrics(
            {
                "kmeans_fit_time": fit_time,
                "kmeans_fit_rows": fit_rows,
                "kmeans_fit_files": len(fit_info),
                "kmeans_input_files": len(file_info),
                "kmeans_fit_data_fraction": fit_rows / sum(info.num_rows for info in file_info),
                "kmeans_fit_file_fraction": len(fit_info) / len(file_info),
            }
        )
        centroids = cp.ascontiguousarray(cp.asarray(self.kmeans.cluster_centers_).copy())
        self._save_centroids(centroids)
        del fit_embeddings
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()

        return centroids, read_time

    def _predict_write_parquet(
        self, file_info: list[ParquetFileInfo], columns: list[str], task_id: str, centroids: "cp.ndarray"
    ) -> tuple[int, dict[str, float]]:
        """Reread every file in groups, predict labels, and write centroid partitions."""
        read_time = 0.0
        predict_time = 0.0
        write_time = 0.0
        predicted_rows = 0
        with self._open_writer(f"{task_id}.parquet", centroids.shape[1]) as writer:
            read_start = time.perf_counter()
            for output_index, df in enumerate(self._iter_parquet_frames(file_info, columns)):
                read_time += time.perf_counter() - read_start
                embeddings = get_array_from_df(df, self.embedding_field).astype(cp.float32, copy=False)
                self._normalize_embeddings_in_place(embeddings)
                predict_start = time.perf_counter()
                labels = cp.asarray(self.kmeans.predict(embeddings, convert_dtype=False)).astype(cp.int32, copy=False)
                predict_time += time.perf_counter() - predict_start
                del df[self.embedding_field]
                write_start = time.perf_counter()
                self._write_output_frame(
                    f"{task_id}_{output_index}.parquet", df, embeddings, labels, centroids, writer=writer
                )
                write_time += time.perf_counter() - write_start
                predicted_rows += len(df)
                del df, embeddings, labels
                read_start = time.perf_counter()
            read_time += time.perf_counter() - read_start
            close_start = time.perf_counter()
        write_time += time.perf_counter() - close_start

        return predicted_rows, {"read": read_time, "predict": predict_time, "write": write_time}

    def _sample_fit_files(self, file_info: list[ParquetFileInfo]) -> list[ParquetFileInfo]:
        rng = random.Random(self.random_state)  # noqa: S311
        shuffled = rng.sample(file_info, k=len(file_info))
        if self.fit_data_fraction is not None:
            count = max(1, round(len(file_info) * self.fit_data_fraction))
            fit = shuffled[:count]
        else:
            free_memory = cp.cuda.runtime.memGetInfo()[0]
            budget = int(free_memory * _AUTO_FIT_MEMORY_FRACTION)
            fit = []
            estimated_bytes = 0
            for info in shuffled:
                fit_embedding_bytes = info.embedding_elements * cp.dtype(cp.float32).itemsize
                if estimated_bytes + fit_embedding_bytes > budget:
                    continue
                fit.append(info)
                estimated_bytes += fit_embedding_bytes
            if not fit:
                msg = f"No complete Parquet file fits the automatic KMeans budget of {budget} bytes"
                raise MemoryError(msg)
        if self.fit_data_fraction is None and len(fit) < len(file_info):
            fit_rows = sum(info.num_rows for info in fit)
            total_rows = sum(info.num_rows for info in file_info)
            logger.warning(
                f"Automatic KMeans sizing selected {len(fit)}/{len(file_info)} files "
                f"({fit_rows}/{total_rows} rows) for fitting. Set fit_data_fraction=1.0 to fit all input rows."
            )
        else:
            logger.info(f"Selected {len(fit)}/{len(file_info)} complete files for KMeans fit")
        return fit

    def _iter_parquet_frames(
        self,
        file_info: list[ParquetFileInfo],
        columns: list[str],
    ) -> Iterator["cudf.DataFrame"]:
        for group in break_parquet_partition_into_groups(file_info):
            yield self._read_group(group, columns)

    def _iter_chunked_fit_frames(
        self, fit_info: list[ParquetFileInfo], free_memory: int
    ) -> Iterator["cudf.DataFrame"]:
        read_limit = free_memory // 2
        sources = ioutils.get_reader_filepath_or_buffer(
            [info.path for info in fit_info], storage_options=self.input_storage_options
        )
        options = (
            plc.io.parquet.ParquetReaderOptions.builder(plc.io.SourceInfo(sources))
            .allow_mismatched_pq_schemas(True)
            .build()
        )
        options.set_column_names([self.embedding_field])
        reader = plc.io.parquet.ChunkedParquetReader(
            options,
            chunk_read_limit=free_memory - read_limit,
            pass_read_limit=read_limit,
        )
        while reader.has_next():
            yield cudf.DataFrame.from_pylibcudf(reader.read_chunk())

    def _open_writer(
        self, output_filename: str, dimensions: int
    ) -> AbstractContextManager["_CentroidFileWriter | None"]:
        """Return a writer kept open across frames for local output, or None to write each frame separately."""
        if "://" in self.output_path or self.write_kwargs.keys() - {"compression"}:
            return nullcontext()
        return _CentroidFileWriter(
            self.output_path,
            self.n_clusters,
            output_filename,
            self.write_kwargs.get("compression", "snappy"),
            max_rows_per_file=CUDF_COLUMN_SIZE_LIMIT // dimensions - 1,
        )

    def _write_output_frame(  # noqa: PLR0913
        self,
        output_filename: str,
        metadata: "cudf.DataFrame",
        embeddings: "cp.ndarray",
        labels: "cp.ndarray",
        centroids: "cp.ndarray",
        writer: _CentroidFileWriter | None = None,
    ) -> None:
        """Write rows to their own centroid and, with probes, copies to their nearest other centroids."""
        if not len(metadata):
            return
        frame = metadata.copy(deep=False)
        frame["centroid"] = labels
        frame = self._assign_distances(frame, embeddings, centroids)
        self._set_output_embeddings(frame, embeddings)
        if self.n_probes == 1 and writer is None:
            self.write_parquet(
                frame,
                self.output_path,
                partition_file_name=output_filename,
                partition_cols=["centroid"],
                index=False,
                storage_options=self.output_storage_options,
                **self.write_kwargs,
            )
            return
        # Copies keep their own-cluster distances, so every cluster ranks them alike. Each copy is written
        # separately, which keeps every write within cuDF's column-size limit.
        nearest, copies = cp.empty((len(frame), 0), dtype=cp.int32), None
        if self.n_probes > 1:
            nearest = nearest_other_centroids(
                embeddings, centroids, labels, self.n_probes - 1, self.probe_distance_ratio, self.max_samples_per_batch
            )
            frame[IS_PROBE_COL] = False
            copies = frame.assign(**{IS_PROBE_COL: True})  # shallow: shares every other column with frame
        if writer is not None:
            writer.write(frame, labels)
            for probe in nearest.T:
                writer.write(copies, probe)
            return
        with ParquetDatasetWriter(
            self.output_path,
            partition_cols=["centroid"],
            index=False,
            file_name_prefix=output_filename,  # without max_file_size this is the file name
            storage_options=self.output_storage_options,
            **self.write_kwargs,
        ) as dataset_writer:
            dataset_writer.write_table(frame)
            for probe in nearest.T:
                dataset_writer.write_table(copies[probe >= 0].assign(centroid=probe[probe >= 0]))

    def _set_output_embeddings(self, frame: "cudf.DataFrame", embeddings: "cp.ndarray") -> None:
        """Materialize embeddings, carrying FP16 as uint16 until cuDF supports it."""
        if self.embedding_output_dtype == "float16":
            embeddings = embeddings.astype(cp.float16).view(cp.uint16)
        frame[self.embedding_field] = create_list_series_from_1d_or_2d_ar(embeddings, index=frame.index)

    def _save_centroids(self, centroids: "cp.ndarray") -> None:
        if self.cache_path is not None and getattr(self, "_actor_index", 0) == 0:
            os.makedirs(self.cache_path, exist_ok=True)
            cp.save(f"{self.cache_path}/kmeans_centroids.npy", centroids)
            logger.info(f"Saved {self.n_clusters} KMeans centroids to {self.cache_path}/kmeans_centroids.npy")

    def _read_group(self, group: list[str], columns: list[str]) -> "cudf.DataFrame":
        """Read a group of files into a cudf DataFrame."""
        if self.filetype == "parquet":
            return self.read_parquet(
                group,
                columns=columns,
                storage_options=self.input_storage_options,
                assign_id=False,
                **self.read_kwargs,
            )
        if self.filetype == "jsonl":
            return self.read_jsonl(
                group,
                columns=columns,
                storage_options=self.input_storage_options,
                assign_id=False,
                **self.read_kwargs,
            )
        msg = f"Unsupported data type: {self.filetype}"
        raise ValueError(msg)

    def _process_jsonl_single_pass(self, tasks: list[FileGroupTask], files: list[str]) -> list["EmptyTask"]:
        """Read, fit, predict, and write JSONL input in one pass."""
        t0 = time.perf_counter()
        df = self._read_group(files, [self.id_field, self.embedding_field, *self.metadata_fields])
        embeddings = get_array_from_df(df, self.embedding_field).astype(cp.float32, copy=False)
        self._normalize_embeddings_in_place(embeddings)

        t1 = time.perf_counter()
        self._log_metrics({"kmeans_read_time": t1 - t0, "num_rows": len(df)})
        logger.debug(f"Read time: {(t1 - t0):.2f} seconds")

        self.kmeans.fit(embeddings, sample_weight=None)
        centroids = cp.asarray(self.kmeans.cluster_centers_)
        self._save_centroids(centroids)
        labels = self.kmeans.predict(embeddings).astype(cp.int32)

        t2 = time.perf_counter()
        self._log_metric("kmeans_fit_predict_time", t2 - t1)
        logger.info(f"KMeans fit+predict time: {(t2 - t1):.2f} seconds")

        with self._open_writer(f"{tasks[0].task_id}_0.parquet", centroids.shape[1]) as writer:
            self._write_output_frame(f"{tasks[0].task_id}_0.parquet", df, embeddings, labels, centroids, writer=writer)

        t3 = time.perf_counter()
        self._log_metric("kmeans_write_time", t3 - t2)
        logger.info(f"Write time: {(t3 - t2):.2f} seconds")

        return [EmptyTask(dataset_name="kmeans_group_0", _metadata=None, _stage_perf=[], data=None)]

    def _process_jsonl_two_pass(self, tasks: list[FileGroupTask], files: list[str]) -> list["EmptyTask"]:
        """Fit on sampled JSONL files, then predict and write every file."""
        pass1_read_time = self._fit_pass(files)
        results, pass2_read_time, total_rows = self._predict_write_pass(tasks, files)
        self._log_metrics(
            {
                "kmeans_read_time": pass1_read_time + pass2_read_time,
                "num_rows": total_rows,
            }
        )
        return results

    def _fit_pass(self, files: list[str]) -> float:
        """Sample JSONL files, read embeddings, fit KMeans, and save centroids.

        Returns:
            Wall-clock seconds spent reading sampled files (for the combined
            kmeans_read_time metric reported by the orchestrator).
        """
        fraction = self.fit_data_fraction

        target_n_files = round(len(files) * fraction)
        n_files = max(1, target_n_files)
        if target_n_files < 1:
            # RAFT's cooperative fit needs every actor to contribute at least one row,
            # so we pull up to 1. Warn loudly: the user asked for less than that, and
            # if many actors hit this floor the realized sample is much larger than
            # fit_data_fraction would suggest.
            logger.warning(
                f"fit_data_fraction={fraction} on {len(files)} files would sample "
                f"0 files for this actor; bumping to 1 to keep it in the cooperative "
                f"fit. Increase fit_data_fraction (or pass None for full data) if you "
                f"care about pass-1 cost."
            )
        rng = random.Random(self.random_state)  # noqa: S311
        fit_files = rng.sample(files, n_files)

        t0 = time.perf_counter()
        df = self._read_group(fit_files, [self.embedding_field])
        sampled_rows = len(df)
        concatenated_samples = get_array_from_df(df, self.embedding_field).astype(cp.float32, copy=True)
        self._normalize_embeddings_in_place(concatenated_samples)
        del df
        gc.collect()

        t1 = time.perf_counter()
        pass1_read_time = t1 - t0
        logger.debug(
            f"Pass 1 (sampling) time: {pass1_read_time:.2f}s, "
            f"read {len(fit_files)}/{len(files)} files = {sampled_rows} rows"
        )

        logger.info(
            f"Fitting KMeans on {len(concatenated_samples)} sampled rows "
            f"(fit_data_fraction={fraction:.4f}, {len(fit_files)}/{len(files)} files)"
        )

        self.kmeans.fit(concatenated_samples, sample_weight=None)
        del concatenated_samples
        gc.collect()
        # Stop the fit-time clock before centroid I/O so the metric isn't skewed
        # by disk write latency on actor 0.
        t_fit_done = time.perf_counter()
        self._log_metric("kmeans_fit_time", t_fit_done - t1)
        logger.info(f"KMeans fit time: {(t_fit_done - t1):.2f} seconds")

        self._save_centroids(cp.asarray(self.kmeans.cluster_centers_))

        return pass1_read_time

    def _predict_write_pass(
        self, tasks: list[FileGroupTask], files: list[str]
    ) -> tuple[list["EmptyTask"], float, int]:
        """Read all JSONL files, predict labels, and write results.

        Returns:
            (results, pass2_read_time, total_rows). The orchestrator combines
            pass2_read_time with pass1_read_time into kmeans_read_time, and
            reports total_rows as num_rows.
        """
        t_start = time.perf_counter()
        df = self._read_group(files, [self.id_field, self.embedding_field, *self.metadata_fields])
        embeddings = get_array_from_df(df, self.embedding_field).astype(cp.float32, copy=False)
        self._normalize_embeddings_in_place(embeddings)
        pass2_read_time = time.perf_counter() - t_start
        total_rows = len(df)

        labels = self.kmeans.predict(embeddings).astype(cp.int32)
        centroids = cp.asarray(self.kmeans.cluster_centers_)
        with self._open_writer(f"{tasks[0].task_id}_0.parquet", centroids.shape[1]) as writer:
            self._write_output_frame(f"{tasks[0].task_id}_0.parquet", df, embeddings, labels, centroids, writer=writer)

        t_end = time.perf_counter()
        self._log_metric("kmeans_predict_write_time", (t_end - t_start) - pass2_read_time)
        logger.info(
            f"Pass 2 total time: {(t_end - t_start):.2f} seconds "
            f"(read: {pass2_read_time:.2f}s, predict+write: {(t_end - t_start) - pass2_read_time:.2f}s)"
        )

        return (
            [EmptyTask(dataset_name="kmeans_group_0", _metadata=None, _stage_perf=[], data=None)],
            pass2_read_time,
            total_rows,
        )

    def setup(self, _: WorkerMetadata | None = None) -> None:
        from cuml.cluster.kmeans_mg import KMeansMG as cumlKMeans

        if not hasattr(self, "_raft_handle"):
            msg = "RAFT handle not found. Make sure the stage is initialized with RAFT"
            raise ValueError(msg)

        self.kmeans = cumlKMeans(
            handle=self._raft_handle,
            output_type="cupy",
            init=self.init,
            n_clusters=self.n_clusters,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
            verbose=self.verbose,
            n_init=self.n_init,
            oversampling_factor=self.oversampling_factor,
            max_samples_per_batch=self.max_samples_per_batch,
        )

    @staticmethod
    def _normalize_embeddings_in_place(embeddings: "cp.ndarray") -> None:
        embeddings /= cp.linalg.norm(embeddings, axis=1, keepdims=True)

    @staticmethod
    def _assign_distances(
        df: "cudf.DataFrame", normalized_embeddings: "cp.ndarray", centroids: "cp.ndarray"
    ) -> "cudf.DataFrame":
        """
        Computes the L2 distance to nearest centroid to each embedding in the DataFrame.
        Embeddings are normalized. For cosine we'll need to normalize the centroids as well.
        """
        # We normalize the centroids as well for cosine distance
        normalized_centroids = centroids / cp.linalg.norm(centroids, axis=1, keepdims=True)

        df[L2_DIST_TO_CENT_COL] = cp.sqrt(
            cp.sum((normalized_embeddings - centroids[df["centroid"].values]) ** 2, axis=1)
        )
        df[COSINE_DIST_TO_CENT_COL] = 1 - (
            cp.sum(
                normalized_embeddings * normalized_centroids[df["centroid"].values],
                axis=1,
            )
        )
        return df

    def ray_stage_spec(self) -> dict[str, Any]:
        return {
            RayStageSpecKeys.IS_RAFT_ACTOR: True,
            RayStageSpecKeys.USE_TASK_WEIGHTS: True,
        }


@dataclass
class KMeansStage(CompositeStage[EmptyTask, EmptyTask]):
    """KMeans clustering stage that requires RAFT for distributed processing."""

    n_clusters: int
    id_field: str
    embedding_field: str
    input_path: str | list[str]
    output_path: str
    metadata_fields: list[str] | None = None
    verbose: bool = False
    # I/O args
    input_filetype: Literal["jsonl", "parquet"] = "parquet"
    input_file_extensions: list[str] | None = None
    read_kwargs: dict[dict] | None = None
    write_kwargs: dict[dict] | None = None
    # KMeans args
    max_iter: int = 300
    tol: float = 1e-4
    random_state: int = 42
    init: Literal["k-means||", "random"] | np.ndarray = "k-means||"
    n_init: int | Literal["auto"] = 1
    oversampling_factor: float = 2.0
    max_samples_per_batch: int = 1 << 15
    fit_data_fraction: float | None = None
    cache_path: str | None = None
    embedding_output_dtype: KMeansEmbeddingOutputDtype = "float32"
    n_probes: int = 1
    probe_distance_ratio: float | None = 1.05
    """KMeans clustering stage that requires RAFT for distributed processing.

    Args:
        n_clusters (int): The number of clusters to create.
        id_field (str): The column name of the id column.
        embedding_field (str): The column name of the embedding column.
        input_path (str | list[str]): The path to the input directory.
        output_path (str): The path to the output directory.
        metadata_fields (list[str] | None): The columns to keep in the output. These columns can be used later to prioritize deduplication.
        verbose (bool): Whether to print verbose output.
        input_filetype (Literal["jsonl", "parquet"]): The type of the input file
        read_kwargs (dict[dict]): Keyword arguments for the read stage.
        write_kwargs (dict[dict]): Keyword arguments for the write stage.
        max_iter (int): The maximum number of iterations to run.
        tol (float): Tolerance for stopping criteria of the kmeans algorithm.
        random_state (int): Seed for the random number generator. Unseeded by default. Does not currently fully guarantee the exact same results.
        init (Literal["k-means||", "random"] | np.ndarray): 'scalable-k-means++' or 'k-means||': Uses fast and stable scalable kmeans++ initialization. 'random': Choose 'n_cluster' observations (rows) at random from data for the initial centroids. If an ndarray is passed, it should be of shape (n_clusters, n_features) and gives the initial centers.
        n_init (int | Literal["auto"]): Number of times the k-means algorithm will be run with different centroid seeds. The final results will be the best output of n_init consecutive runs in terms of inertia.
        oversampling_factor (float): The amount of points to sample in scalable k-means++ initialization for potential centroids. Increasing this value can lead to better initial centroids at the cost of memory. The total number of centroids sampled in scalable k-means++ is oversampling_factor * n_clusters * 8.
        max_samples_per_batch (int): The number of data samples to use for batches of the pairwise distance computation. This computation is done throughout both fit predict. The default should suit most cases. The total number of elements in the batched pairwise distance computation is max_samples_per_batch * n_clusters. It might become necessary to lower this number when n_clusters becomes prohibitively large.
        fit_data_fraction (float | None): Fraction of whole files used for fitting. When None, Parquet
            sizes the sample automatically from free GPU memory, while JSONL fits all input files in
            one pass.
        cache_path (str | None): The path to save the centroids to. If None, the centroids will not be saved.
        embedding_output_dtype: Precision used to store embeddings in KMeans output files.
        n_probes (int): Clusters each row is compared in; see ``KMeansReadFitWriteStage``.
        probe_distance_ratio (float | None): See ``KMeansReadFitWriteStage``.
    """

    def __post_init__(self):
        """Initialize parent class after dataclass initialization."""
        super().__init__()
        # Validate eagerly so bad values surface at construction, not later in
        # decompose() / on a worker.
        if self.fit_data_fraction is not None and not 0.0 < self.fit_data_fraction <= 1.0:
            msg = (
                f"fit_data_fraction must be in (0, 1], got {self.fit_data_fraction}; "
                "pass None to auto-size Parquet fitting or fit all JSONL input"
            )
            raise ValueError(msg)
        if self.fit_data_fraction is None and self.input_filetype == "jsonl":
            logger.warning(
                "fit_data_fraction=None fits all JSONL input in one pass; automatic GPU-memory sizing is only "
                "available for Parquet input"
            )
        validate_embedding_output_dtype(self.embedding_output_dtype)
        validate_n_probes(self.n_probes, self.probe_distance_ratio)

    def decompose(self) -> list[ProcessingStage]:
        # Set default file extensions based on input_filetype if not provided
        file_extensions = self.input_file_extensions or get_default_file_extensions(self.input_filetype)

        return [
            FilePartitioningStage(
                file_paths=self.input_path,
                file_extensions=file_extensions,
                files_per_partition=1,  # We set this to one, and then the RaftActor will break it up into smaller groups
                include_file_size=True,
                storage_options=self.read_kwargs.get("storage_options") if self.read_kwargs is not None else None,
            ),
            KMeansReadFitWriteStage(
                id_field=self.id_field,
                embedding_field=self.embedding_field,
                output_path=self.output_path,
                filetype=self.input_filetype,
                n_clusters=self.n_clusters,
                metadata_fields=self.metadata_fields,
                verbose=self.verbose,
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=self.random_state,
                init=self.init,
                n_init=self.n_init,
                oversampling_factor=self.oversampling_factor,
                max_samples_per_batch=self.max_samples_per_batch,
                fit_data_fraction=self.fit_data_fraction,
                read_kwargs=self.read_kwargs,
                write_kwargs=self.write_kwargs,
                cache_path=self.cache_path,
                embedding_output_dtype=self.embedding_output_dtype,
                n_probes=self.n_probes,
                probe_distance_ratio=self.probe_distance_ratio,
            ),
        ]
