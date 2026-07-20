"""Runtime entry point for generated UVW forward execution."""

from __future__ import annotations

from functools import lru_cache

from torch import Tensor

from sobek.kernels._runtime import compile_cuda_extension
from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig
from sobek.kernels.uvw.spec import UVWSpec
from sobek.kernels.uvw.bindings import FORWARD_BINDING
from sobek.kernels.uvw.forward_codegen import generate_uvw_forward_cuda


@lru_cache(maxsize=96)
def _uvw_forward_source(tp_layout: UVWSpec, config: CodegenConfig):
    return FORWARD_BINDING.bind(
        generate_uvw_forward_cuda(tp_layout, config)
    )


def uvw_forward(
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    cols: Tensor,
    row_ptr: Tensor,
    *,
    tp_layout: UVWSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
    receiver_aggregates: tuple[Tensor, ...] = (),
) -> Tensor:
    """Run receiver-owned UVW forward without radial edge weights."""

    extension = compile_cuda_extension(
        _uvw_forward_source(tp_layout, config)
    )
    return extension.sobek_codegen_forward_cuda(
        x,
        sh,
        phi,
        radial_linear,
        cols,
        row_ptr,
        list(receiver_aggregates),
    )


__all__ = ["uvw_forward"]
