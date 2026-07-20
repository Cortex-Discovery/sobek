"""PyTorch autograd integration for generated TPConv kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from sobek.kernels import CodegenConfig


class _DifferentiableCodegenBackward(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        source_chunks: tuple[tuple[Tensor, Tensor, Tensor, Tensor], ...],
        source_chunk_nodes: tuple[int | None, ...],
        tp_layout,
        codegen_config: CodegenConfig,
        receiver_aggregates: tuple[Tensor, ...],
        compute_grad_x: bool,
        compute_grad_sh: bool,
        compute_grad_phi: bool,
        compute_grad_radial_linear: bool,
    ) -> tuple[
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
    ]:
        from sobek.kernels.backward import _backward

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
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
            *receiver_aggregates,
        )
        ctx.receiver_aggregate_count = len(receiver_aggregates)
        ctx.tp_layout = tp_layout
        ctx.codegen_config = codegen_config
        ctx.source_chunks = source_chunks
        ctx.source_chunk_nodes = source_chunk_nodes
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
            config=codegen_config,
            receiver_aggregates=receiver_aggregates,
            source_chunks=source_chunks,
            source_chunk_nodes=source_chunk_nodes,
            compute_grad_x=compute_grad_x,
            compute_grad_sh=compute_grad_sh,
            compute_grad_phi=compute_grad_phi,
            compute_grad_radial_linear=compute_grad_radial_linear,
        )
        return grad_x, grad_sh, grad_phi, grad_radial_linear

    @staticmethod
    def backward(
        ctx,
        d_grad_x: Tensor | None,
        d_grad_sh: Tensor | None,
        d_grad_phi: Tensor | None,
        d_grad_radial_linear: Tensor | None,
    ):
        if torch.is_grad_enabled():
            raise NotImplementedError(
                "Sobek's generated CUDA kernels do not support third-order "
                "gradients."
            )
        from sobek.kernels.double_backward import double_backward

        saved = ctx.saved_tensors
        (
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
        ) = saved[:10]
        receiver_aggregates = tuple(
            saved[10 : 10 + ctx.receiver_aggregate_count]
        )
        second_gradients = double_backward(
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
            tp_layout=ctx.tp_layout,
            config=ctx.codegen_config,
            source_chunks=ctx.source_chunks,
            source_chunk_nodes=ctx.source_chunk_nodes,
            receiver_aggregates=receiver_aggregates,
        )
        return (
            *second_gradients,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _CodegenTPConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        sh: Tensor,
        phi: Tensor,
        radial_linear: Tensor,
        cols: Tensor,
        row_ptr: Tensor,
        rows: Tensor,
        source_perm: Tensor,
        source_row_ptr: Tensor,
        source_chunks: tuple[tuple[Tensor, Tensor, Tensor, Tensor], ...],
        source_chunk_nodes: tuple[int | None, ...],
        tp_layout,
        codegen_config: CodegenConfig,
    ) -> Tensor:
        from sobek.kernels.forward import forward as codegen_forward
        from sobek.kernels.uvw.scratch import allocate_receiver_aggregates

        if tp_layout.connection_mode == "uvu":
            from sobek.kernels.uvu.spec import allocate_uvu_receiver_aggregates

            allocate_receiver_aggregates = allocate_uvu_receiver_aggregates
        receiver_aggregates = (
            allocate_receiver_aggregates(
                x, tp_layout, codegen_config
            )
            if ctx.needs_input_grad[3]
            else ()
        )
        out = codegen_forward(
            x,
            sh,
            phi,
            radial_linear,
            cols,
            row_ptr,
            tp_layout=tp_layout,
            config=codegen_config,
            receiver_aggregates=receiver_aggregates,
        )
        ctx.save_for_backward(
            x,
            sh,
            phi,
            radial_linear,
            cols,
            row_ptr,
            rows,
            source_perm,
            source_row_ptr,
            *receiver_aggregates,
        )
        ctx.receiver_aggregate_count = len(receiver_aggregates)
        ctx.source_chunks = source_chunks
        ctx.source_chunk_nodes = source_chunk_nodes
        ctx.tp_layout = tp_layout
        ctx.codegen_config = codegen_config
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        from sobek.kernels.backward import _backward

        saved = ctx.saved_tensors
        (
            x,
            sh,
            phi,
            radial_linear,
            cols,
            row_ptr,
            rows,
            source_perm,
            source_row_ptr,
        ) = saved[:9]
        receiver_aggregates = tuple(
            saved[9 : 9 + ctx.receiver_aggregate_count]
        )
        source_chunks = ctx.source_chunks
        source_chunk_nodes = ctx.source_chunk_nodes
        grad_out = grad_out.contiguous()
        (
            compute_grad_x,
            compute_grad_sh,
            compute_grad_phi,
            compute_grad_radial_linear,
        ) = ctx.needs_input_grad[:4]
        if torch.is_grad_enabled():
            grad_x, grad_sh, grad_phi, grad_radial_linear = (
                _DifferentiableCodegenBackward.apply(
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
                    source_chunks,
                    source_chunk_nodes,
                    ctx.tp_layout,
                    ctx.codegen_config,
                    receiver_aggregates,
                    compute_grad_x,
                    compute_grad_sh,
                    compute_grad_phi,
                    compute_grad_radial_linear,
                )
            )
        else:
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
                tp_layout=ctx.tp_layout,
                config=ctx.codegen_config,
                receiver_aggregates=receiver_aggregates,
                source_chunks=source_chunks,
                source_chunk_nodes=source_chunk_nodes,
                compute_grad_x=compute_grad_x,
                compute_grad_sh=compute_grad_sh,
                compute_grad_phi=compute_grad_phi,
                compute_grad_radial_linear=compute_grad_radial_linear,
            )
        return (
            grad_x,
            grad_sh,
            grad_phi,
            grad_radial_linear,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
