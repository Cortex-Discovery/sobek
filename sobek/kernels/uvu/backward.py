"""Validate, allocate, compile, and invoke UVU first backward."""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from sobek.kernels._runtime import compile_cuda_extension
from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig
from sobek.kernels.uvu.spec import UVUSpec
from sobek.kernels.uvu.backward_codegen import generate_uvu_backward_cuda
from sobek.kernels.uvu.bindings import BACKWARD_BINDING


@lru_cache(maxsize=192)
def _uvu_backward_source(
    tp_layout: UVUSpec,
    config: CodegenConfig,
    compute_grad_x: bool,
    include_sh_grad: bool,
    compute_grad_phi: bool,
    compute_grad_radial_linear: bool,
):
    return BACKWARD_BINDING.bind(
        generate_uvu_backward_cuda(
            tp_layout,
            compute_grad_x=compute_grad_x,
            include_sh_grad=include_sh_grad,
            compute_grad_phi=compute_grad_phi,
            compute_grad_radial_linear=compute_grad_radial_linear,
            config=config,
        )
    )


def uvu_backward(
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
    tp_layout: UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
    receiver_aggregates: tuple[Tensor, ...] = (),
    compute_grad_x: bool = True,
    compute_grad_radial_linear: bool = True,
    compute_grad_phi: bool = True,
    include_sh_grad: bool = True,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    spec = tp_layout
    grad_x = torch.zeros_like(x) if compute_grad_x else None
    grad_sh = torch.zeros_like(sh) if include_sh_grad else None
    grad_phi = torch.zeros_like(phi) if compute_grad_phi else None
    grad_radial_linear = (
        torch.zeros_like(radial_linear)
        if compute_grad_radial_linear
        else None
    )
    if cols.numel() == 0:
        return grad_x, grad_sh, grad_phi, grad_radial_linear
    empty = x.new_empty(0)
    extension = compile_cuda_extension(
        _uvu_backward_source(
            tp_layout,
            config,
            compute_grad_x,
            include_sh_grad,
            compute_grad_phi,
            compute_grad_radial_linear,
        )
    )
    extension.sobek_uvu_backward_cuda(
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
        grad_x if grad_x is not None else empty,
        grad_sh if grad_sh is not None else empty,
        grad_phi if grad_phi is not None else empty,
        (
            grad_radial_linear
            if grad_radial_linear is not None
            else empty
        ),
        list(receiver_aggregates),
    )
    return grad_x, grad_sh, grad_phi, grad_radial_linear


__all__ = ["uvu_backward"]
