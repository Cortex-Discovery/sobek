"""Validate, specialize, compile, and invoke UVW first backward."""

from __future__ import annotations

from functools import lru_cache

from torch import Tensor

from sobek.kernels._runtime import compile_cuda_extension
from sobek.kernels.config import CodegenConfig, configure_cuda_gemm_precision
from sobek.kernels.uvw.backward_codegen import generate_uvw_backward_cuda
from sobek.kernels.uvw.bindings import BACKWARD_BINDING
from sobek.kernels.uvw.spec import UVWSpec


@lru_cache(maxsize=192)
def _receiver_backward_source(
    tp_layout: UVWSpec,
    config: CodegenConfig,
    include_sh_grad: bool,
    include_grad_x: bool,
    compute_grad_radial_linear: bool,
    compute_grad_phi: bool,
):
    groups = tp_layout.groups
    source = configure_cuda_gemm_precision(
        generate_uvw_backward_cuda(
            tp_layout.phi_dim,
            tp_layout.weight_numel,
            tp_layout.x_dim,
            tp_layout.sh_dim,
            tp_layout.out_dim,
            groups,
            config.receiver_scratch_bytes,
            include_sh_grad,
            include_grad_x,
            compute_grad_radial_linear,
            compute_grad_phi=compute_grad_phi,
        ),
        config,
    )
    return BACKWARD_BINDING.bind(source)


def add_receiver_backward(
    grad_out: Tensor,
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    cols: Tensor,
    row_ptr: Tensor,
    rows: Tensor,
    source_perm: Tensor,
    source_row_ptr: Tensor,
    grad_x: Tensor,
    grad_sh: Tensor,
    grad_phi: Tensor,
    grad_radial_linear: Tensor,
    *,
    tp_layout: UVWSpec,
    config: CodegenConfig,
    include_sh_grad: bool,
    include_grad_x: bool = True,
    receiver_aggregates: tuple[Tensor, ...] = (),
    source_chunks: tuple[tuple[Tensor, Tensor, Tensor, Tensor], ...] = (),
    source_chunk_nodes: tuple[int | None, ...] = (),
    compute_grad_radial_linear: bool = True,
    compute_grad_phi: bool = True,
) -> None:
    groups = tp_layout.groups
    if not source_chunks:
        empty_index = source_perm.new_empty(0)
        source_chunks = tuple(
            (empty_index,) * 4 for _ in range(len(groups) + 1)
        )
    if not source_chunk_nodes:
        source_chunk_nodes = tuple(None for _ in range(len(groups) + 1))
    chunk_source_perms = [tensors[0] for tensors in source_chunks]
    chunk_source_nodes = [tensors[1] for tensors in source_chunks]
    chunk_source_edge_ptrs = [tensors[2] for tensors in source_chunks]
    chunk_source_pair_ptrs = [tensors[3] for tensors in source_chunks]
    extension = compile_cuda_extension(
        _receiver_backward_source(
            tp_layout,
            config,
            include_sh_grad,
            include_grad_x,
            compute_grad_radial_linear,
            compute_grad_phi,
        )
    )
    extension.sobek_receiver_backward_cuda(
        grad_out,
        x,
        sh,
        phi,
        radial_linear,
        cols,
        row_ptr,
        rows,
        source_perm,
        source_row_ptr,
        chunk_source_perms,
        chunk_source_nodes,
        chunk_source_edge_ptrs,
        chunk_source_pair_ptrs,
        [-1 if nodes is None else nodes for nodes in source_chunk_nodes],
        grad_x,
        grad_sh,
        grad_phi,
        grad_radial_linear,
        list(receiver_aggregates),
    )


__all__ = ["add_receiver_backward"]
