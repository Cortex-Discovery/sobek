"""Connection-mode dispatch for generated TPConv double backward."""

from __future__ import annotations

from torch import Tensor

from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig
from sobek.kernels.uvu.spec import UVUSpec
from sobek.kernels.uvw.spec import UVWSpec


def double_backward(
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
    tp_layout: UVWSpec | UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
    source_chunks: tuple[tuple[Tensor, Tensor, Tensor, Tensor], ...] = (),
    source_chunk_nodes: tuple[int | None, ...] = (),
    receiver_aggregates: tuple[Tensor, ...] = (),
):
    common = (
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
        d_grad_x,
        d_grad_sh,
        d_grad_phi,
        d_grad_radial_linear,
    )
    if tp_layout.connection_mode == "uvu":
        from sobek.kernels.uvu.double_backward import uvu_double_backward

        return uvu_double_backward(
            *common,
            tp_layout=tp_layout,
            config=config,
        )
    from sobek.kernels.uvw.double_backward import uvw_double_backward

    return uvw_double_backward(
        *common,
        tp_layout=tp_layout,
        config=config,
        source_chunks=source_chunks,
        source_chunk_nodes=source_chunk_nodes,
        receiver_aggregates=receiver_aggregates,
    )


__all__ = ["double_backward"]
