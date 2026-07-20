"""Reusable graph topology preparation for TPConv."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


class TPConvGraph:
    """Receiver- and sender-ordered topology reusable across TPConv layers.

    Edge features passed to :class:`TPConv` remain in the original edge order;
    the operator applies the stored receiver permutation. The prepared topology
    tensors must not be modified in place.
    """

    edge_index: Tensor
    row_ptr: Tensor
    source_perm: Tensor
    source_row_ptr: Tensor
    edge_perm: Tensor | None
    num_nodes: int
    _prepared_executions: dict[
        tuple[bool, tuple[int | None, ...]], _PreparedGraph
    ]

    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        sender_perm: Tensor | None = None,
    ) -> None:
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E].")
        if edge_index.dtype is not torch.long:
            raise TypeError("edge_index must use torch.long indices.")
        edge_count = edge_index.shape[1]
        if sender_perm is not None:
            if sender_perm.shape != (edge_count,):
                raise ValueError("sender_perm must have shape [E].")
            if sender_perm.dtype is not torch.long:
                raise TypeError("sender_perm must use torch.long indices.")
            if sender_perm.device != edge_index.device:
                raise ValueError(
                    "sender_perm must be on the same device as edge_index."
                )
            if not sender_perm.is_contiguous():
                raise ValueError("sender_perm must be contiguous.")

        ordered_edge_index = edge_index.detach().clone().contiguous()
        rows = ordered_edge_index[1]
        edge_perm = None
        if sender_perm is None and rows.numel() > 1 and bool(
            (rows[1:] < rows[:-1]).any()
        ):
            edge_perm = torch.argsort(rows, stable=True)
            ordered_edge_index = ordered_edge_index.index_select(
                1, edge_perm
            ).contiguous()
            rows = ordered_edge_index[1]
        row_ptr = torch._convert_indices_from_coo_to_csr(rows, num_nodes)
        cols = ordered_edge_index[0]
        ordered_source_perm = (
            torch.argsort(cols, stable=True)
            if sender_perm is None
            else sender_perm.detach().clone()
        )
        source_row_ptr = torch._convert_indices_from_coo_to_csr(
            cols.index_select(0, ordered_source_perm), num_nodes
        )
        self.edge_index = ordered_edge_index
        self.row_ptr = row_ptr
        self.source_perm = ordered_source_perm
        self.source_row_ptr = source_row_ptr
        self.edge_perm = edge_perm
        self.num_nodes = num_nodes
        self._prepared_executions = {}

    def _prepare_execution(
        self,
        source_chunk_nodes: tuple[int | None, ...],
    ) -> _PreparedGraph:
        key = (torch.is_inference_mode_enabled(), source_chunk_nodes)
        prepared = self._prepared_executions.get(key)
        if prepared is None:
            prepared = _prepare_execution_graph(self, source_chunk_nodes)
            self._prepared_executions[key] = prepared
        return prepared


@dataclass(frozen=True)
class _PreparedGraph:
    edge_index: Tensor
    row_ptr: Tensor
    source_perm: Tensor
    source_row_ptr: Tensor
    edge_perm: Tensor | None
    source_chunks: tuple[tuple[Tensor, Tensor, Tensor, Tensor], ...]
    source_chunk_nodes: tuple[int | None, ...]


def _prepare_execution_graph(
    graph: TPConvGraph,
    source_chunk_nodes: tuple[int | None, ...],
) -> _PreparedGraph:
    rows = graph.edge_index[1]
    cols = graph.edge_index[0]
    empty_index = cols.new_empty(0)
    source_chunks = []
    for chunk_nodes in source_chunk_nodes:
        if chunk_nodes is None or rows.numel() == 0:
            source_chunks.append((empty_index,) * 4)
            continue
        receiver_chunks = torch.div(rows, chunk_nodes, rounding_mode="floor")
        chunk_source_keys = receiver_chunks * graph.num_nodes + cols
        chunk_source_perm = torch.argsort(chunk_source_keys, stable=True)
        sorted_keys = chunk_source_keys.index_select(0, chunk_source_perm)
        unique_keys, counts = torch.unique_consecutive(
            sorted_keys, return_counts=True
        )
        chunk_source_nodes = torch.remainder(unique_keys, graph.num_nodes)
        chunk_source_edge_ptr = torch.cat(
            (counts.new_zeros(1), counts.cumsum(0))
        )
        pair_chunks = torch.div(
            unique_keys, graph.num_nodes, rounding_mode="floor"
        )
        chunk_count = (graph.num_nodes + chunk_nodes - 1) // chunk_nodes
        chunk_source_pair_ptr = torch._convert_indices_from_coo_to_csr(
            pair_chunks, chunk_count
        )
        source_chunks.append(
            (
                chunk_source_perm,
                chunk_source_nodes,
                chunk_source_edge_ptr,
                chunk_source_pair_ptr,
            )
        )
    return _PreparedGraph(
        edge_index=graph.edge_index,
        row_ptr=graph.row_ptr,
        source_perm=graph.source_perm,
        source_row_ptr=graph.source_row_ptr,
        edge_perm=graph.edge_perm,
        source_chunks=tuple(source_chunks),
        source_chunk_nodes=source_chunk_nodes,
    )


__all__ = ["TPConvGraph"]
