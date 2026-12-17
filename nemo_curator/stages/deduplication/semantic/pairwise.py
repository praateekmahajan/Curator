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

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import cudf
import cupy as cp
import rmm.mr
import torch
from loguru import logger
from rmm.allocators.torch import rmm_torch_allocator

from nemo_curator.stages.base import CompositeStage, ProcessingStage
from nemo_curator.stages.deduplication.io_utils import DeduplicationIO
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import EmptyTask, FileGroupTask
from nemo_curator.utils.file_utils import check_disallowed_kwargs, get_all_file_paths_under

from .pairwise_io import ClusterWiseFilePartitioningStage
from .ranking import RankingStrategy
from .utils import (
    IS_PROBE_COL,
    break_parquet_partition_into_groups,
    get_array_from_df,
    read_parquet_file_info,
)

if TYPE_CHECKING:
    from nemo_curator.backends.base import WorkerMetadata

PairwiseComputeDtype = Literal["auto", "float16", "float32"]


def _decode_embedding_array(df: "cudf.DataFrame", embedding_col: str) -> "cp.ndarray":
    """Decode the embedding storage representation independently of compute precision."""
    embeddings = get_array_from_df(df, embedding_col)
    if embeddings.dtype == cp.uint16:
        return embeddings.view(cp.float16)
    if embeddings.dtype == cp.float32:
        return embeddings
    if embeddings.dtype == cp.float64:
        # Python-float list columns historically arrive as float64. Pairwise
        # normalizes them to the previously used float32 precision.
        return embeddings.astype(cp.float32)
    msg = f"Expected uint16 FP16 bits or float32 embedding storage, got {embeddings.dtype}"
    raise TypeError(msg)


def validate_pairwise_batch_size(batch_size: object) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        msg = f"pairwise_batch_size must be a positive integer, got {batch_size!r}"
        raise ValueError(msg)


def _resolve_compute_dtype(cluster_reps: "torch.Tensor", compute_dtype: PairwiseComputeDtype) -> "torch.dtype":
    if cluster_reps.dtype not in {torch.float16, torch.float32}:
        msg = f"Pairwise requires float16 or float32 embeddings, got {cluster_reps.dtype}"
        raise TypeError(msg)
    if cluster_reps.dtype == torch.float16 and compute_dtype == "float32":
        msg = "float16 embeddings must use compute_dtype='auto' or 'float16'"
        raise ValueError(msg)
    if compute_dtype == "float16":
        return torch.float16
    if compute_dtype == "float32":
        return torch.float32
    return cluster_reps.dtype


def pairwise_cosine_similarity_batched(
    cluster_reps: "torch.Tensor",
    batch_size: int = 1024,
) -> tuple["cp.ndarray", "cp.ndarray"]:
    """Return each ranked row's most similar earlier row and its similarity.

    ``cluster_reps`` must be a prepared CUDA tensor in the desired compute dtype.

    The input order is a preservation preference: row ``A`` is preferred over
    ``B``, ``B`` over ``C``, and so on. For example, consider these normalized
    four-dimensional embeddings::

        X = A [1.00, 0.00, 0.00, 0.00]
            B [0.96, 0.28, 0.00, 0.00]
            C [0.00, 1.00, 0.00, 0.00]
            D [0.00, 0.00, 1.00, 0.00]
            E [0.00, 0.96, 0.00, 0.28]

    Because the rows have unit length, ``S = X @ X.T`` is their full cosine-
    similarity matrix::

        query \\ candidate    A       B       C       D       E
        A                  1.0000  0.9600  0.0000  0.0000  0.0000
        B                  0.9600  1.0000  0.2800  0.0000  0.2688
        C                  0.0000  0.2800  1.0000  0.0000  0.9600
        D                  0.0000  0.0000  0.0000  1.0000  0.0000
        E                  0.0000  0.2688  0.9600  0.0000  1.0000

    We use only the strict lower triangle of this matrix::

        query \\ candidate    A       B       C       D       E
        A                     -       x       x       x       x
        B                  0.9600     -       x       x       x
        C                  0.0000  0.2800     -       x       x
        D                  0.0000  0.0000  0.0000     -       x
        E                  0.0000  0.2688  0.9600  0.0000     -

    Here ``x`` is a later-ranked candidate and ``-`` is self-similarity; neither
    is eligible. Query row ``i`` may select candidate row ``j`` only when ``j < i``.
    Each query selects the maximum eligible similarity, giving ``B -> A (0.96)``,
    ``C -> B (0.28)``, ``D -> A (0.00)``, and ``E -> C (0.96)``. ``D`` demonstrates
    deterministic ties: ``torch.max`` chooses the earliest-ranked candidate ``A``.
    The first row has no eligible candidate, so it maps to itself with score zero.

    The downstream ``IdentifyDuplicatesStage`` removes the query row's ``id`` when
    its score is at least ``1 - eps``; ``max_id`` is the earlier row it matched, not
    the row to remove. With ``eps=0.1`` in the example, ``B`` and ``E`` are removed
    because their scores are at least ``0.9``, while ``A``, ``C``, and ``D`` remain.
    This is a fixed ranked comparison rather than greedy survivor tracking: an
    earlier candidate remains eligible here even if that candidate's own score later
    causes it to be removed.

    Materializing all of ``S`` requires ``O(N^2)`` memory. This implementation
    computes query columns in batches of width ``B`` and retains only an ``N x B``
    workspace, without changing which neighbor the full masked matrix would select.
    Multiplication and returned scores use the prepared CUDA tensor's dtype.
    """
    return max_similarity_to_ranked_prefix(
        cluster_reps, cluster_reps, torch.arange(len(cluster_reps), device=cluster_reps.device), batch_size
    )


# Upper bound on the N x B similarity workspace (~68 GB in fp16). A 50M-row cluster at B=1024 would need 102 GB; above
# this bound fewer query columns are computed per batch (results are identical, only the batching changes). Keep it
# generous: every batch rereads the cluster's N x D candidates, so a narrow B makes very large clusters much slower.
MAX_WORKSPACE_ELEMENTS = 1 << 35
MIN_BATCH_COLUMNS = 64


def max_similarity_to_ranked_prefix(
    candidates: "torch.Tensor",
    queries: "torch.Tensor",
    prefix_lengths: "torch.Tensor",
    batch_size: int = 1024,
) -> tuple["cp.ndarray", "cp.ndarray"]:
    """Return, for each query, its most similar row of ``candidates[:prefix_lengths[q]]`` and that row's index.

    ``prefix_lengths`` must be non-decreasing. A query with an empty prefix scores zero at index zero.
    ``pairwise_cosine_similarity_batched`` is the case ``queries = candidates`` with ``prefix_lengths[i] = i``;
    multi-probe Pairwise also uses it for copies of other clusters' rows against the rows ranked ahead of them.
    """
    validate_pairwise_batch_size(batch_size)
    if not (candidates.is_cuda and queries.is_cuda):
        msg = "max_similarity_to_ranked_prefix requires CUDA tensors"
        raise ValueError(msg)

    num_queries = len(queries)
    max_similarity = torch.zeros(num_queries, dtype=queries.dtype, device=queries.device)
    max_indices = torch.zeros(num_queries, dtype=torch.int64, device=queries.device)
    if not num_queries:
        return cp.asarray(max_similarity), cp.asarray(max_indices)

    host_lengths = prefix_lengths.cpu()  # batch bounds without a device sync per batch
    longest = max(int(host_lengths[-1]), 1)
    batch_size = min(batch_size, num_queries, max(MIN_BATCH_COLUMNS, MAX_WORKSPACE_ELEMENTS // longest))
    workspace = torch.empty((int(host_lengths[-1]), batch_size), dtype=queries.dtype, device=queries.device)

    for start_idx in range(0, num_queries, batch_size):
        end_idx = min(start_idx + batch_size, num_queries)
        stop = int(host_lengths[end_idx - 1])
        if stop == 0:
            continue
        # torch.mm stores candidates by query columns. Candidates before the batch's shortest prefix are
        # valid for every query; between the shortest and longest prefix, mask each query's later rows.
        pairwise_sim_matrix = workspace[:stop, : end_idx - start_idx]
        torch.mm(candidates[:stop], queries[start_idx:end_idx].T, out=pairwise_sim_matrix)
        first = int(host_lengths[start_idx])
        rows = torch.arange(first, stop, device=queries.device)[:, None]
        pairwise_sim_matrix[first:stop].masked_fill_(rows >= prefix_lengths[None, start_idx:end_idx], -torch.inf)
        max_similarity[start_idx:end_idx], max_indices[start_idx:end_idx] = torch.max(pairwise_sim_matrix, dim=0)

    empty = prefix_lengths == 0
    max_similarity.masked_fill_(empty, 0)
    max_indices.masked_fill_(empty, 0)
    return cp.asarray(max_similarity), cp.asarray(max_indices)


def top_k_neighbors(  # noqa: PLR0913
    candidates: "torch.Tensor",
    queries: "torch.Tensor",
    k: int | None,
    min_similarity: float,
    batch_size: int = 1024,
    self_offset: int | None = None,
) -> tuple["cp.ndarray", "cp.ndarray", "cp.ndarray"]:
    """Each query's ``k`` most similar candidates with similarity strictly above ``min_similarity`` (all of them
    when ``k`` is None, i.e. every pair above the floor as in Forge).

    Returns ``(query_index, candidate_index, similarity)`` for every kept pair. With ``self_offset``, query ``i``
    is candidate ``self_offset + i`` and never matches itself. This is the neighbour list of the A4 soft-dedup
    worker (per-row top-M within a cluster, ``sim > SIM_MIN``); the union of both directions is the edge set.
    """
    validate_pairwise_batch_size(batch_size)
    num_candidates = len(candidates)
    k = num_candidates if k is None else min(k, num_candidates - (self_offset is not None))
    if k <= 0 or not len(queries):
        empty = cp.empty(0, dtype=cp.int64)
        return empty, empty, cp.empty(0, dtype=cp.float32)
    batch_size = min(batch_size, max(MIN_BATCH_COLUMNS, MAX_WORKSPACE_ELEMENTS // num_candidates))
    query_index, candidate_index, similarity = [], [], []
    for start in range(0, len(queries), batch_size):
        end = min(start + batch_size, len(queries))
        sim = queries[start:end] @ candidates.T
        if self_offset is not None:
            rows = torch.arange(end - start, device=sim.device)
            sim[rows, rows + self_offset + start] = -torch.inf
        if k == num_candidates:  # uncapped: no top-k selection needed
            rows, columns = torch.nonzero(sim > min_similarity, as_tuple=True)
            values = sim[rows, columns]
        else:
            values, columns = torch.topk(sim, k, dim=1, sorted=False)  # the same entries, unordered: less work
            keep = values > min_similarity
            rows, columns, values = keep.nonzero(as_tuple=True)[0], columns[keep], values[keep]
        query_index.append(rows + start)
        candidate_index.append(columns)
        similarity.append(values.float())
        del sim, values, columns, rows
    return tuple(cp.asarray(torch.cat(parts)) for parts in (query_index, candidate_index, similarity))


def validate_probe_ranking(ranking_strategy: RankingStrategy, id_field: str) -> None:
    """Multi-probe compares a row in several clusters, so every cluster must rank rows in one total order."""
    if ranking_strategy.strategy != "sort" or id_field not in ranking_strategy.metadata_cols:
        msg = f"n_probes > 1 requires a 'sort' ranking whose metadata_cols include {id_field!r} as a tie-breaker"
        raise ValueError(msg)


def _matches_frame(ids: "cudf.Series", max_ids: "cudf.Series", similarity: "cp.ndarray") -> "cudf.DataFrame":
    # cuDF has no numeric FP16 column, so retain FP16 through the reduction and promote only when materializing.
    return cudf.DataFrame(
        {"id": ids, "max_id": max_ids, "cosine_sim_score": similarity.astype(cp.float32, copy=False)}
    )


def _rank_embeddings(
    frames: list["cudf.DataFrame"], embedding_col: str, order: "cp.ndarray", num_sources: int
) -> "cp.ndarray":
    """Gather the frames' embeddings so that row ``i`` of the result is source row ``order[i]``.

    Source rows missing from ``order`` (the other side of a multi-probe split) are skipped.
    """
    destination_indices = cp.full(num_sources, -1, dtype=cp.int64)
    destination_indices[order] = cp.arange(len(order), dtype=cp.int64)
    ranked_embeddings = None
    source_offset = 0
    for frame in frames:
        embeddings = _decode_embedding_array(frame, embedding_col)
        if ranked_embeddings is None:
            ranked_embeddings = cp.empty((len(order), embeddings.shape[1]), dtype=embeddings.dtype)
        if embeddings.shape[1:] != ranked_embeddings.shape[1:] or embeddings.dtype != ranked_embeddings.dtype:
            msg = "All Pairwise embedding files must have the same width and storage dtype"
            raise TypeError(msg)
        source_stop = source_offset + len(embeddings)
        destination = destination_indices[source_offset:source_stop]
        if len(order) < num_sources:
            keep = destination >= 0
            destination, embeddings = destination[keep], embeddings[keep]
        ranked_embeddings[destination] = embeddings
        source_offset = source_stop
    if source_offset != num_sources:
        msg = f"Pairwise metadata contained {num_sources} rows but embedding reads returned {source_offset}"
        raise RuntimeError(msg)
    return ranked_embeddings


class PairwiseCosineSimilarityStage(ProcessingStage[FileGroupTask, FileGroupTask], DeduplicationIO):
    """Pairwise cosine similarity stage that computes similarity within clusters."""

    def __init__(  # noqa: PLR0913
        self,
        id_field: str,
        embedding_field: str,
        output_path: str,
        ranking_strategy: RankingStrategy,
        pairwise_batch_size: int = 1024,
        verbose: bool = False,
        read_kwargs: dict[str, Any] | None = None,
        write_kwargs: dict[str, Any] | None = None,
        compute_dtype: PairwiseComputeDtype = "float32",
        n_probes: int = 1,
        min_similarity: float | None = None,
        top_k: int | None = None,
    ):
        """Initialize the pairwise cosine similarity stage.

        Args:
            id_field: The column name of the id column.
            embedding_field: The column name of the embedding column.
            output_path: The path to the output directory.
            ranking_strategy: Strategy for ranking/sorting clusters before similarity computation.
            pairwise_batch_size: Positive batch size for the bounded similarity workspace.
            verbose: Whether to print verbose output.
            compute_dtype: Multiplication dtype. ``"auto"`` retains the decoded embedding precision.
            read_kwargs: Kwargs for reading parquet files.
            write_kwargs: Kwargs for writing parquet files.
            n_probes: The KMeans ``n_probes``. With > 1, rows with ``is_probe`` set are copies of other clusters' rows;
                own rows and copies are compared in both directions (copies are not compared with each other).
            min_similarity: Write neighbour edges instead of each row's best ranked match: every pair of rows of a
                cluster with similarity above ``min_similarity`` (strict ``>``), written once per pair as ``id,
                neighbor_id, cosine_sim_score, via_probe`` (``via_probe`` marks an edge with a probe copy on either side).
                Ranking does not apply. Input for ``weighted_removals``.
            top_k: With ``min_similarity``, keep only each row's ``top_k`` most similar rows (home-cluster and probe
                edges each a separate top-k); None keeps all pairs above the floor.
        """
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            msg = f"top_k must be a positive integer or None, got {top_k!r}"
            raise ValueError(msg)
        if top_k is not None and min_similarity is None:
            msg = "top_k needs min_similarity (neighbour-edge mode)"
            raise ValueError(msg)
        self.top_k = top_k
        self.min_similarity = min_similarity
        if n_probes > 1:
            validate_probe_ranking(ranking_strategy, id_field)
        self.n_probes = n_probes
        self.id_field = id_field
        self.embedding_field = embedding_field
        self.output_path = output_path
        validate_pairwise_batch_size(pairwise_batch_size)
        self.pairwise_batch_size = pairwise_batch_size
        if compute_dtype not in {"auto", "float16", "float32"}:
            msg = f"Unsupported compute_dtype: {compute_dtype}"
            raise ValueError(msg)
        self.compute_dtype = compute_dtype
        self.ranking_strategy = ranking_strategy
        self.verbose = verbose
        self.read_kwargs = read_kwargs.copy() if read_kwargs is not None else {}
        self.write_kwargs = write_kwargs.copy() if write_kwargs is not None else {}
        check_disallowed_kwargs(self.read_kwargs, ["columns", "assign_id"])
        check_disallowed_kwargs(self.write_kwargs, ["index"])
        self.input_storage_options = self.read_kwargs.pop("storage_options", None) if self.read_kwargs else None
        self.output_storage_options = self.write_kwargs.pop("storage_options", None) if self.write_kwargs else None
        self.name = "PairwiseCosineSimilarityStage"
        self.resources = Resources(cpus=1.0, gpus=1.0)

    def setup(self, _: "WorkerMetadata | None" = None) -> None:
        """Make cuDF, CuPy, and Torch share a growing RMM pool."""
        self._rmm_memory_resource = rmm.mr.PoolMemoryResource(
            rmm.mr.CudaMemoryResource(),
            initial_pool_size="1GB",
        )
        rmm.mr.set_current_device_resource(self._rmm_memory_resource)
        torch.cuda.memory.change_current_allocator(rmm_torch_allocator)

    def process(self, task: FileGroupTask) -> FileGroupTask:  # noqa: PLR0915
        """Process a PairwiseFileGroupTask to compute pairwise similarities."""
        # TODO(NMCUR-457): Remove IdentifyDuplicatesStage's temporary Pairwise
        # metric propagation once core preserves every input across N-to-1 fan-in.
        if task._metadata.get("filetype") != "parquet":
            msg = f"PairwiseCosineSimilarityStage only supports parquet files, got {task._metadata.get('filetype')}"
            raise ValueError(msg)

        cluster_id = task._metadata.get("centroid_id")
        output_path = os.path.join(self.output_path, f"cluster_{cluster_id}.parquet")
        if cluster_id is None:
            msg = "centroid_id not found in task metadata"
            raise ValueError(msg)

        process_started = time.perf_counter()

        discovery_start = time.perf_counter()
        input_files = [
            file
            for path in task.data
            for file in get_all_file_paths_under(
                path,
                recurse_subdirectories=True,
                keep_extensions=[".parquet"],
                storage_options=self.input_storage_options,
            )
        ]
        discovery_time = time.perf_counter() - discovery_start

        footer_start = time.perf_counter()
        additional_cols = self.ranking_strategy.metadata_cols if self.ranking_strategy.strategy == "sort" else []
        probe_cols = [IS_PROBE_COL] if self.n_probes > 1 else []
        metadata_cols = list(dict.fromkeys([self.id_field, *additional_cols, *probe_cols]))
        columns = [*metadata_cols, self.embedding_field]
        file_info = read_parquet_file_info(
            input_files,
            retained_columns=metadata_cols,
            embedding_column=self.embedding_field,
            storage_options=self.input_storage_options,
        )
        footer_time = time.perf_counter() - footer_start

        read_start = time.perf_counter()
        frames = [
            self.read_parquet(
                group,
                columns=columns,
                assign_id=False,
                storage_options=self.input_storage_options,
                **self.read_kwargs,
            )
            for group in break_parquet_partition_into_groups(file_info)
        ]
        read_time = time.perf_counter() - read_start
        # A cluster may hold only probe copies of other clusters' rows; with no own rows they match nothing here.
        if (
            not frames
            or not any(len(frame) for frame in frames)
            or (self.n_probes > 1 and all(frame[IS_PROBE_COL].all() for frame in frames))
        ):
            logger.warning(f"No data found for cluster {cluster_id}")
            return FileGroupTask(
                dataset_name=task.dataset_name,
                _metadata=task._metadata,
                _stage_perf=task._stage_perf,
                data=[],
            )

        # Rank own rows and probe rows (copies of other clusters' rows whose nearest other centroid is this one) in one
        # order. Own rows are compared with the own and probe rows ranked ahead of them, probe rows with the own
        # rows ranked ahead of them. Probe rows are not compared with each other (a pair is found where one row
        # lives and the other probes).
        rank_start = time.perf_counter()
        metadata_df = cudf.concat([frame[metadata_cols] for frame in frames], ignore_index=True)
        num_sources = len(metadata_df)
        metadata_df["_original_idx"] = metadata_df.index
        ranked_sources = self.ranking_strategy.rank_cluster(metadata_df)["_original_idx"].values
        own_order, probe_order = ranked_sources, ranked_sources[:0]
        if self.n_probes > 1:
            is_own_row = ~metadata_df[IS_PROBE_COL].values[ranked_sources]
            own_order, probe_order = ranked_sources[is_own_row], ranked_sources[~is_own_row]
            # How many rows of the other kind are ranked ahead of each row.
            own_prefix = cp.cumsum(~is_own_row)[is_own_row]
            probe_prefix = cp.cumsum(is_own_row)[~is_own_row]

        ids = metadata_df[self.id_field]
        own_ids = ids.iloc[own_order].reset_index(drop=True)
        probe_ids = ids.iloc[probe_order].reset_index(drop=True)
        num_rows = len(own_order)
        cluster_embeddings = torch.as_tensor(
            _rank_embeddings(frames, self.embedding_field, own_order, num_sources), device="cuda"
        )
        probe_embeddings = None
        if len(probe_order):
            probe_embeddings = torch.as_tensor(
                _rank_embeddings(frames, self.embedding_field, probe_order, num_sources), device="cuda"
            )
        del frames, metadata_df
        # Finish queued reordering before closing the rank timing interval.
        torch.cuda.synchronize()
        rank_time = time.perf_counter() - rank_start

        conversion_start = time.perf_counter()
        resolved_compute_dtype = _resolve_compute_dtype(cluster_embeddings, self.compute_dtype)
        cluster_embeddings = cluster_embeddings.to(dtype=resolved_compute_dtype)
        if probe_embeddings is not None:
            probe_embeddings = probe_embeddings.to(dtype=resolved_compute_dtype)
        torch.cuda.synchronize()
        conversion_time = time.perf_counter() - conversion_start

        if self.min_similarity is not None:
            return self._write_neighbors(
                task, output_path, cluster_embeddings, probe_embeddings, own_ids, probe_ids, cluster_id
            )

        # Compute pairwise similarities after any requested precision conversion.
        compute_start = time.perf_counter()
        resolved_batch_size = min(self.pairwise_batch_size, num_rows)
        max_similarity, max_indices = pairwise_cosine_similarity_batched(cluster_embeddings, resolved_batch_size)
        # Finish the matrix multiplications before recording compute time and
        # returning their now-unused Torch workspace to the allocator.
        torch.cuda.synchronize()
        compute_time = time.perf_counter() - compute_start
        max_ids = own_ids.iloc[max_indices].reset_index(drop=True)
        probe_matches = []

        probe_compute_start = time.perf_counter()
        if probe_embeddings is not None:
            # Probe rows against own rows ranked ahead (F x H), and own rows against probe rows ranked ahead (H x F).
            probe_similarity, probe_indices = max_similarity_to_ranked_prefix(
                cluster_embeddings, probe_embeddings, torch.as_tensor(probe_prefix), self.pairwise_batch_size
            )
            reverse_similarity, reverse_indices = max_similarity_to_ranked_prefix(
                probe_embeddings, cluster_embeddings, torch.as_tensor(own_prefix), self.pairwise_batch_size
            )
            better = (own_prefix > 0) & (reverse_similarity > max_similarity)
            max_similarity = cp.where(better, reverse_similarity, max_similarity)
            max_ids = max_ids.where(~better, probe_ids.iloc[reverse_indices].reset_index(drop=True))
            matched = probe_prefix > 0
            probe_matches = [
                _matches_frame(
                    probe_ids[matched].reset_index(drop=True),
                    own_ids.iloc[probe_indices[matched]].reset_index(drop=True),
                    probe_similarity[matched],
                )
            ]
        torch.cuda.synchronize()
        del cluster_embeddings, probe_embeddings
        probe_compute_time = time.perf_counter() - probe_compute_start

        # A row compared in two clusters appears once in each; IdentifyDuplicatesStage removes it once.
        points_to_remove_df = cudf.concat(
            [_matches_frame(own_ids, max_ids, max_similarity), *probe_matches], ignore_index=True
        )
        # Write results
        write_start = time.perf_counter()
        self.write_parquet(
            points_to_remove_df,
            output_path,
            storage_options=self.output_storage_options,
            index=False,
            **self.write_kwargs,
        )
        write_time = time.perf_counter() - write_start
        metrics = {
            "pairwise_file_discovery_time": discovery_time,
            "pairwise_footer_scan_time": footer_time,
            "pairwise_read_time": read_time,
            "pairwise_rank_time": rank_time,
            "pairwise_conversion_time": conversion_time,
            "pairwise_compute_time": compute_time,
            "pairwise_write_time": write_time,
        }
        if self.n_probes > 1:
            metrics["pairwise_probe_compute_time"] = probe_compute_time
        self._log_metrics(metrics)

        if self.verbose:
            logger.debug(
                f"Pairwise computation for cluster {cluster_id} with {num_rows} rows done in "
                f"{time.perf_counter() - process_started:.2f} seconds"
            )

        return FileGroupTask(
            dataset_name=task.dataset_name,
            _metadata={**task._metadata, "centroid_id": cluster_id},
            _stage_perf=task._stage_perf,
            data=[output_path],
        )


    def _write_neighbors(  # noqa: PLR0913
        self,
        task: FileGroupTask,
        output_path: str,
        own: "torch.Tensor",
        probes: "torch.Tensor | None",
        own_ids: "cudf.Series",
        probe_ids: "cudf.Series",
        cluster_id: int,
    ) -> FileGroupTask:
        """Top-k of own rows among own rows (the home-cluster graph, ``via_probe`` False), and, with probes, of own
        rows among probe rows and of probe rows among own rows (copies are not compared together). Each side keeps
        its own top-k, so probe neighbours never crowd out home-cluster ones. A pair found from both ends is written
        once (``id``: the lower own row, or the own row of a probe edge), with its higher similarity."""
        compute_start = time.perf_counter()

        def neighbors(candidates: "torch.Tensor", queries: "torch.Tensor", self_offset: int | None) -> list:
            found = top_k_neighbors(
                candidates, queries, self.top_k, self.min_similarity, self.pairwise_batch_size, self_offset
            )
            return [torch.as_tensor(v) for v in found]

        query, neighbor, similarity = neighbors(own, own, 0)
        pairs = [(torch.minimum(query, neighbor), torch.maximum(query, neighbor), similarity, len(own), own_ids, False)]
        if probes is not None:
            own_query, probe_neighbor, own_similarity = neighbors(probes, own, None)
            probe_query, own_neighbor, probe_similarity = neighbors(own, probes, None)
            pairs.append(
                (
                    torch.cat([own_query, own_neighbor]),
                    torch.cat([probe_neighbor, probe_query]),
                    torch.cat([own_similarity, probe_similarity]),
                    len(probes),
                    probe_ids,
                    True,
                )
            )
        frames = []
        for first, second, similarity, num_second, second_ids, via_probe in pairs:
            key, inverse = torch.unique(first * num_second + second, return_inverse=True)
            best = similarity.new_full((len(key),), -torch.inf).scatter_reduce_(0, inverse, similarity, "amax")
            frames.append(
                cudf.DataFrame(
                    {
                        "id": own_ids.iloc[cp.asarray(key // num_second)].reset_index(drop=True),
                        "neighbor_id": second_ids.iloc[cp.asarray(key % num_second)].reset_index(drop=True),
                        "cosine_sim_score": cp.asarray(best),
                        "via_probe": cp.full(len(key), via_probe, dtype=bool),
                    }
                )
            )
            del key, inverse, best
        edges = cudf.concat(frames, ignore_index=True)
        torch.cuda.synchronize()
        compute_time = time.perf_counter() - compute_start
        write_start = time.perf_counter()
        self.write_parquet(edges, output_path, storage_options=self.output_storage_options, index=False, **self.write_kwargs)
        self._log_metrics(
            {"pairwise_neighbor_time": compute_time, "pairwise_write_time": time.perf_counter() - write_start}
        )
        return FileGroupTask(
            dataset_name=task.dataset_name,
            _metadata={**task._metadata, "centroid_id": cluster_id},
            _stage_perf=task._stage_perf,
            data=[output_path],
        )


@dataclass
class PairwiseStage(CompositeStage[EmptyTask, FileGroupTask]):
    """Pairwise similarity stage for semantic deduplication."""

    # Required parameters
    id_field: str
    embedding_field: str
    input_path: str  # Path to kmeans output
    output_path: str
    # Ranking strategy
    ranking_strategy: RankingStrategy | None = None

    # Optional parameters
    pairwise_batch_size: int = 1024
    verbose: bool = False
    read_kwargs: dict[str, Any] | None = None
    write_kwargs: dict[str, Any] | None = None
    # Ranking (for backward compatibility)
    which_to_keep: Literal["hard", "easy", "random"] = "hard"
    sim_metric: Literal["cosine", "l2"] = "cosine"
    random_seed: int = 42
    compute_dtype: PairwiseComputeDtype = "float32"
    n_probes: int = 1
    # Neighbour edges instead of best matches (see PairwiseCosineSimilarityStage)
    min_similarity: float | None = None
    top_k: int | None = None
    # Skip clusters whose output already exists (resume an interrupted run)
    resume: bool = False

    def __post_init__(self):
        """Initialize parent class after dataclass initialization."""
        super().__init__()
        if self.ranking_strategy is None:
            if self.which_to_keep == "random":
                self.ranking_strategy = RankingStrategy(
                    metadata_cols=[], strategy="random", random_seed=self.random_seed
                )
            else:
                if self.sim_metric not in {"cosine", "l2"}:
                    msg = f"Invalid similarity metric: {self.sim_metric}. Only 'cosine' and 'l2' are supported."
                    raise ValueError(msg)
                if self.which_to_keep not in {"hard", "easy"}:
                    msg = f"Invalid which_to_keep value: {self.which_to_keep}. Supported: 'hard', 'easy', 'random'"
                    raise ValueError(msg)
                distance_col = "cosine_dist_to_cent" if self.sim_metric == "cosine" else "l2_dist_to_cent"
                # Determine sort order for ranking within cluster:
                # - "hard": Keep outliers farthest from centroid (descending distance, i.e., ascending=False)
                # - "easy": Keep representatives closest to centroid (ascending distance, i.e., ascending=True)
                # - "random": Handled above, not used here
                ascending = False if self.which_to_keep == "hard" else True  # noqa: SIM211

                # For distance-based ranking, explicitly add ID column as tie-breaker to maintain
                # compatibility with original semantic deduplication behavior
                self.ranking_strategy = RankingStrategy(
                    metadata_cols=[distance_col, self.id_field],
                    ascending=[ascending, ascending],  # Same sort order for both distance and ID
                )

    def decompose(self) -> list[ProcessingStage]:
        return [
            ClusterWiseFilePartitioningStage(
                input_path=self.input_path,
                storage_options=self.read_kwargs.get("storage_options") if self.read_kwargs else None,
                done_path=self.output_path if self.resume else None,
            ),
            PairwiseCosineSimilarityStage(
                id_field=self.id_field,
                embedding_field=self.embedding_field,
                output_path=self.output_path,
                pairwise_batch_size=self.pairwise_batch_size,
                verbose=self.verbose,
                ranking_strategy=self.ranking_strategy,
                compute_dtype=self.compute_dtype,
                read_kwargs=self.read_kwargs,
                write_kwargs=self.write_kwargs,
                n_probes=self.n_probes,
                top_k=self.top_k,
                min_similarity=self.min_similarity,
            ),
        ]
