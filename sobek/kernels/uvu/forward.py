"""Runtime entry point for generated UVU forward execution."""

from __future__ import annotations

from functools import lru_cache

from torch import Tensor

from sobek.kernels._runtime import compile_cuda_extension
from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig
from sobek.kernels.uvu.spec import UVUSpec
from sobek.kernels.uvu.bindings import FORWARD_BINDING
from sobek.kernels.uvu.forward_codegen import generate_uvu_forward_cuda


@lru_cache(maxsize=96)
def _uvu_forward_source(
    tp_layout: UVUSpec,
    config: CodegenConfig,
):
    return FORWARD_BINDING.bind(
        generate_uvu_forward_cuda(tp_layout, config)
    )


def uvu_forward(
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    cols: Tensor,
    row_ptr: Tensor,
    *,
    tp_layout: UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
    receiver_aggregates: tuple[Tensor, ...] = (),
) -> Tensor:
    extension = compile_cuda_extension(
        _uvu_forward_source(tp_layout, config)
    )
    return extension.sobek_uvu_forward_cuda(
        x,
        sh,
        phi,
        radial_linear,
        cols,
        row_ptr,
        list(receiver_aggregates),
    )


__all__ = ["uvu_forward"]
