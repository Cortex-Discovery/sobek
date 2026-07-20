from __future__ import annotations

import torch
from torch import Tensor

from sobek.kernels.uvw.backward import add_receiver_backward
from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig
from sobek.kernels.uvu.spec import UVUSpec
from sobek.kernels.uvw.spec import UVWSpec


def _backward(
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
    *,
    tp_layout: UVWSpec | UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
    receiver_aggregates: tuple[Tensor, ...] = (),
    source_chunks: tuple[tuple[Tensor, Tensor, Tensor, Tensor], ...] = (),
    source_chunk_nodes: tuple[int | None, ...] = (),
    compute_grad_x: bool,
    compute_grad_sh: bool,
    compute_grad_phi: bool,
    compute_grad_radial_linear: bool = True,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """Return the requested first-order gradients."""

    if tp_layout.connection_mode == "uvu":
        from sobek.kernels.uvu.backward import uvu_backward

        grad_x, grad_sh, grad_phi, grad_radial_linear = uvu_backward(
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
            tp_layout=tp_layout,
            config=config,
            receiver_aggregates=receiver_aggregates,
            compute_grad_x=compute_grad_x,
            compute_grad_radial_linear=compute_grad_radial_linear,
            compute_grad_phi=compute_grad_phi,
            include_sh_grad=compute_grad_sh,
        )
        return grad_x, grad_sh, grad_phi, grad_radial_linear
    grad_x = torch.zeros_like(x) if compute_grad_x else None
    grad_sh = torch.zeros_like(sh) if compute_grad_sh else None
    grad_phi = torch.zeros_like(phi) if compute_grad_phi else None
    grad_radial_linear = (
        torch.zeros_like(radial_linear)
        if compute_grad_radial_linear
        else None
    )
    if cols.numel() == 0:
        return grad_x, grad_sh, grad_phi, grad_radial_linear

    add_receiver_backward(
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
        grad_x if grad_x is not None else x.new_empty(0),
        grad_sh if grad_sh is not None else x.new_empty(0),
        grad_phi if grad_phi is not None else x.new_empty(0),
        (
            grad_radial_linear
            if grad_radial_linear is not None
            else radial_linear.new_empty(0)
        ),
        tp_layout=tp_layout,
        config=config,
        include_sh_grad=compute_grad_sh,
        include_grad_x=compute_grad_x,
        receiver_aggregates=receiver_aggregates,
        source_chunks=source_chunks,
        source_chunk_nodes=source_chunk_nodes,
        compute_grad_radial_linear=compute_grad_radial_linear,
        compute_grad_phi=compute_grad_phi,
    )
    return grad_x, grad_sh, grad_phi, grad_radial_linear


def backward(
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
    *,
    tp_layout: UVWSpec | UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
    receiver_aggregates: tuple[Tensor, ...] = (),
    source_chunks: tuple[tuple[Tensor, Tensor, Tensor, Tensor], ...] = (),
    source_chunk_nodes: tuple[int | None, ...] = (),
    compute_grad_radial_linear: bool = True,
    include_sh_grad: bool = True,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor | None]:
    """Return first-order gradients from receiver-owned CUDA."""

    grad_x, grad_sh, grad_phi, grad_radial_linear = _backward(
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
        tp_layout=tp_layout,
        config=config,
        receiver_aggregates=receiver_aggregates,
        source_chunks=source_chunks,
        source_chunk_nodes=source_chunk_nodes,
        compute_grad_x=True,
        compute_grad_sh=include_sh_grad,
        compute_grad_phi=True,
        compute_grad_radial_linear=compute_grad_radial_linear,
    )
    assert grad_x is not None
    if include_sh_grad:
        assert grad_sh is not None
    assert grad_phi is not None
    return grad_x, grad_sh, grad_phi, grad_radial_linear


__all__ = ["backward"]
