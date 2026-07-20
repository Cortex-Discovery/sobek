"""Connection-mode dispatch for generated TPConv forward execution."""

from __future__ import annotations

from torch import Tensor

from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig
from sobek.kernels.uvu.spec import UVUSpec
from sobek.kernels.uvw.spec import UVWSpec


def generate_forward_cuda(
    tp_layout: UVWSpec | UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> str:
    if tp_layout.connection_mode == "uvu":
        from sobek.kernels.uvu.forward_codegen import generate_uvu_forward_cuda

        return generate_uvu_forward_cuda(tp_layout, config)
    from sobek.kernels.uvw.forward_codegen import generate_uvw_forward_cuda

    return generate_uvw_forward_cuda(tp_layout, config)


def forward(
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    cols: Tensor,
    row_ptr: Tensor,
    *,
    tp_layout: UVWSpec | UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
    receiver_aggregates: tuple[Tensor, ...] = (),
) -> Tensor:
    if tp_layout.connection_mode == "uvu":
        from sobek.kernels.uvu.forward import uvu_forward

        return uvu_forward(
            x,
            sh,
            phi,
            radial_linear,
            cols,
            row_ptr,
            tp_layout=tp_layout,
            config=config,
            receiver_aggregates=receiver_aggregates,
        )
    from sobek.kernels.uvw.forward import uvw_forward

    return uvw_forward(
        x,
        sh,
        phi,
        radial_linear,
        cols,
        row_ptr,
        tp_layout=tp_layout,
        config=config,
        receiver_aggregates=receiver_aggregates,
    )


__all__ = ["forward", "generate_forward_cuda"]
