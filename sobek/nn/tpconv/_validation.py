"""Input-contract validation for TPConv execution."""

from __future__ import annotations

import torch
from torch import Tensor

from .graph import TPConvGraph
from .tpconvproblem import TPConvProblem


def validate_tpconv_inputs(
    problem: TPConvProblem,
    x: Tensor,
    graph: Tensor | TPConvGraph,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    sender_perm: Tensor | None,
) -> None:
    if not x.is_cuda:
        raise NotImplementedError("Sobek TPConv requires CUDA tensors.")
    if x.dtype is not torch.float32:
        raise TypeError("Sobek TPConv currently supports torch.float32 only.")
    if isinstance(graph, TPConvGraph):
        if sender_perm is not None:
            raise ValueError(
                "sender_perm must be omitted when using TPConvGraph."
            )
        if graph.num_nodes != x.shape[0]:
            raise ValueError("TPConvGraph num_nodes must match x.shape[0].")
        edge_index = graph.edge_index
    else:
        edge_index = graph
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E].")
        if edge_index.dtype is not torch.long:
            raise TypeError("edge_index must use torch.long indices.")
        if sender_perm is not None:
            edge_count = edge_index.shape[1]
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

    edge_count = edge_index.shape[1]
    if x.ndim != 2 or x.shape[1] != problem.node_irreps.dim:
        raise ValueError("x must have shape [N, irreps_in.dim].")
    if sh.shape != (edge_count, problem.sh_irreps.dim):
        raise ValueError("sh must have shape [E, irreps_sh.dim].")
    if phi.shape != (edge_count, problem.phi_dim):
        raise ValueError("phi must have shape [E, phi_dim].")
    if radial_linear.shape != (problem.phi_dim, problem.weight_numel):
        raise ValueError(
            "radial_linear must have shape [phi_dim, weight_numel]."
        )
    if any(
        tensor.dtype != x.dtype for tensor in (sh, phi, radial_linear)
    ):
        raise TypeError("x, sh, phi, and radial_linear must share a dtype.")
    if any(
        tensor.device != x.device
        for tensor in (edge_index, sh, phi, radial_linear)
    ):
        raise ValueError("All TPConv tensors must be on the same device.")
