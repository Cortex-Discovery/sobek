"""Execute UVU double backward as generated directional contractions."""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from sobek.kernels._runtime import compile_cuda_extension
from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig
from sobek.kernels.uvu.spec import UVUSpec
from sobek.kernels.uvu.bindings import (
    DIRECTIONAL_BACKWARD_BINDING,
    DIRECTIONAL_FORWARD_BINDING,
)
from sobek.kernels.uvu.double_backward_codegen import (
    generate_uvu_directional_backward_cuda,
    generate_uvu_directional_forward_cuda,
)


@lru_cache(maxsize=96)
def _directional_forward_source(
    tp_layout: UVUSpec,
    config: CodegenConfig,
):
    return DIRECTIONAL_FORWARD_BINDING.bind(
        generate_uvu_directional_forward_cuda(tp_layout, config)
    )


@lru_cache(maxsize=96)
def _directional_backward_source(
    tp_layout: UVUSpec,
    config: CodegenConfig,
):
    return DIRECTIONAL_BACKWARD_BINDING.bind(
        generate_uvu_directional_backward_cuda(tp_layout, config)
    )


def uvu_directional_forward(
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    cols: Tensor,
    row_ptr: Tensor,
    d_x: Tensor | None,
    d_sh: Tensor | None,
    d_phi: Tensor | None,
    d_radial_linear: Tensor | None,
    *,
    tp_layout: UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> Tensor | None:
    tangents = (d_x, d_sh, d_phi, d_radial_linear)
    if all(tangent is None for tangent in tangents):
        return None
    contiguous = tuple(
        primal if tangent is None else tangent.contiguous()
        for primal, tangent in zip((x, sh, phi, radial_linear), tangents)
    )
    extension = compile_cuda_extension(
        _directional_forward_source(tp_layout, config)
    )
    return extension.sobek_uvu_directional_forward_cuda(
        x,
        sh,
        phi,
        radial_linear,
        *contiguous,
        *(tangent is not None for tangent in tangents),
        cols,
        row_ptr,
    )


def uvu_directional_backward(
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
    d_x: Tensor | None,
    d_sh: Tensor | None,
    d_phi: Tensor | None,
    d_radial_linear: Tensor | None,
    *,
    tp_layout: UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    tangents = (d_x, d_sh, d_phi, d_radial_linear)
    active_dx, active_dsh, active_dphi, active_da = (
        tangent is not None for tangent in tangents
    )
    needs_grad_x = active_dsh or active_dphi or active_da
    needs_grad_sh = active_dx or active_dphi or active_da
    needs_grad_phi = active_dx or active_dsh or active_da
    needs_grad_a = active_dx or active_dsh or active_dphi
    if all(tangent is None for tangent in tangents):
        return None, None, None, None
    contiguous = tuple(
        primal if tangent is None else tangent.contiguous()
        for primal, tangent in zip((x, sh, phi, radial_linear), tangents)
    )
    grad_x = torch.zeros_like(x)
    grad_sh = torch.zeros_like(sh)
    grad_phi = torch.zeros_like(phi)
    grad_radial_linear = torch.zeros_like(radial_linear)
    if cols.numel() != 0:
        extension = compile_cuda_extension(
            _directional_backward_source(tp_layout, config)
        )
        extension.sobek_uvu_directional_backward_cuda(
            grad_out,
            x,
            sh,
            phi,
            radial_linear,
            *contiguous,
            active_dx,
            active_dsh,
            active_dphi,
            active_da,
            cols,
            row_ptr,
            rows,
            source_perm,
            source_row_ptr,
            grad_x,
            grad_sh,
            grad_phi,
            grad_radial_linear,
        )
    return (
        grad_x if needs_grad_x else None,
        grad_sh if needs_grad_sh else None,
        grad_phi if needs_grad_phi else None,
        grad_radial_linear if needs_grad_a else None,
    )


def uvu_double_backward(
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
    d_grad_x: Tensor | None,
    d_grad_sh: Tensor | None,
    d_grad_phi: Tensor | None,
    d_grad_radial_linear: Tensor | None,
    *,
    tp_layout: UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    cotangents = (
        d_grad_x,
        d_grad_sh,
        d_grad_phi,
        d_grad_radial_linear,
    )
    grad_primals = uvu_directional_backward(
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
        *cotangents,
        tp_layout=tp_layout,
        config=config,
    )
    grad_grad_out = uvu_directional_forward(
        x,
        sh,
        phi,
        radial_linear,
        cols,
        row_ptr,
        *cotangents,
        tp_layout=tp_layout,
        config=config,
    )
    return grad_grad_out, *grad_primals


__all__ = [
    "uvu_double_backward",
    "uvu_directional_backward",
    "uvu_directional_forward",
]
