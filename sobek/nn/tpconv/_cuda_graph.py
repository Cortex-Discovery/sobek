"""Fixed-shape CUDA Graph execution for TPConv."""

from __future__ import annotations

from typing import Self, TYPE_CHECKING

import torch
from torch import Tensor

from .graph import TPConvGraph
from .irreps import to_ir_mul, to_mul_ir

if TYPE_CHECKING:
    from .tpconv import TPConv


class _CUDAGraphBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        grad_out: Tensor,
        x: Tensor,
        sh: Tensor,
        phi: Tensor,
        radial_linear: Tensor,
        session,
    ):
        session._static_grad_out.copy_(grad_out)
        session._backward_graph.replay()
        ctx.set_materialize_grads(False)
        ctx.session = session
        return (
            session._static_grad_x.clone(),
            (
                session._static_grad_sh.clone()
                if session._include_sh_grad
                else None
            ),
            session._static_grad_phi.clone(),
            session._static_grad_radial_linear.clone(),
        )

    @staticmethod
    def backward(
        ctx,
        d_grad_x,
        d_grad_sh,
        d_grad_phi,
        d_grad_radial_linear,
    ):
        session = ctx.session
        if torch.is_grad_enabled():
            session._active_autograd_call = False
            raise NotImplementedError(
                "Sobek's generated CUDA kernels do not support third-order "
                "gradients."
            )
        try:
            second_gradients = session._replay_double_backward(
                d_grad_x,
                d_grad_sh,
                d_grad_phi,
                d_grad_radial_linear,
            )
        finally:
            session._active_autograd_call = False
        return (*second_gradients, None)


class _CUDAGraphTPConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        sh: Tensor,
        phi: Tensor,
        radial_linear: Tensor,
        session,
    ) -> Tensor:
        needs_backward = any(ctx.needs_input_grad[:4])
        if needs_backward and session._active_autograd_call:
            raise RuntimeError(
                "A CUDA-graph TPConv session supports one outstanding "
                "autograd call. Run backward before invoking it again."
            )
        session._copy_inputs(x, sh, phi, radial_linear)
        session._forward_graph.replay()
        if needs_backward:
            session._active_autograd_call = True
        ctx.session = session
        ctx.save_for_backward(x, sh, phi, radial_linear)
        return session._static_out.clone()

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        session = ctx.session
        if torch.is_grad_enabled():
            if session.derivative_order < 2:
                session._active_autograd_call = False
                raise NotImplementedError(
                    "This CUDA-graph TPConv session supports first "
                    "derivatives only. Capture it with "
                    "derivative_order=2 for second order."
                )
            x, sh, phi, radial_linear = ctx.saved_tensors
            grad_x, grad_sh, grad_phi, grad_radial_linear = (
                _CUDAGraphBackwardFunction.apply(
                    grad_out,
                    x,
                    sh,
                    phi,
                    radial_linear,
                    session,
                )
            )
            return (
                grad_x if ctx.needs_input_grad[0] else None,
                grad_sh if ctx.needs_input_grad[1] else None,
                grad_phi if ctx.needs_input_grad[2] else None,
                (
                    grad_radial_linear
                    if ctx.needs_input_grad[3]
                    else None
                ),
                None,
            )
        session._static_grad_out.copy_(grad_out)
        session._backward_graph.replay()
        session._active_autograd_call = False
        grad_x = (
            session._static_grad_x.clone() if ctx.needs_input_grad[0] else None
        )
        grad_sh = (
            session._static_grad_sh.clone() if ctx.needs_input_grad[1] else None
        )
        grad_phi = (
            session._static_grad_phi.clone() if ctx.needs_input_grad[2] else None
        )
        grad_radial_linear = (
            session._static_grad_radial_linear.clone()
            if ctx.needs_input_grad[3]
            else None
        )
        return grad_x, grad_sh, grad_phi, grad_radial_linear, None


class TPConvCUDAGraph:
    """Fixed-shape captured TPConv execution session.

    Calling the session copies complete inputs and preserves PyTorch autograd.
    :meth:`update_` and :meth:`replay` expose the lower-overhead inference path,
    where omitted inputs retain their previous values and the default output is
    borrowed until the next replay.
    """

    def __init__(
        self,
        module: TPConv,
        x: Tensor,
        graph: Tensor | TPConvGraph,
        sh: Tensor,
        phi: Tensor,
        radial_linear: Tensor,
        sender_perm: Tensor | None,
        include_sh_grad: bool,
        derivative_order: int,
        warmup: int,
    ) -> None:
        if not x.is_cuda:
            raise ValueError("CUDA-graph TPConv requires CUDA inputs.")
        if warmup <= 0:
            raise ValueError("warmup must be positive.")
        if derivative_order not in (0, 1, 2):
            raise ValueError("derivative_order must be 0, 1, or 2.")
        module._validate_inputs(
            x, graph, sh, phi, radial_linear, sender_perm
        )
        if isinstance(graph, TPConvGraph):
            frozen_graph = graph
            frozen_sender_perm = None
        else:
            frozen_graph = graph.detach().clone()
            frozen_sender_perm = (
                None if sender_perm is None else sender_perm.detach().clone()
            )
        self._module = module
        from sobek.kernels.uvw.scratch import receiver_source_chunk_schedule

        self._tp_layout = module._kernel_spec(x.device, x.dtype)
        self._codegen_config = module._resolved_codegen_config()
        source_chunk_nodes = (
            receiver_source_chunk_schedule(
                x.shape[0],
                self._tp_layout.groups,
                self._codegen_config,
            )
            if self._tp_layout.connection_mode == "uvw"
            else ()
        )
        self._graph = module._prepare_graph(
            frozen_graph,
            x.shape[0],
            frozen_sender_perm,
            source_chunk_nodes,
        )
        self._include_sh_grad = include_sh_grad
        self.derivative_order = derivative_order
        self._active_autograd_call = False
        self.x = x.detach().clone().contiguous()
        self.sh = torch.empty_like(sh, memory_format=torch.contiguous_format)
        self.phi = torch.empty_like(phi, memory_format=torch.contiguous_format)
        self.radial_linear = radial_linear.detach().clone().contiguous()
        self._copy_edge_inputs(sh, phi)

        if self._tp_layout.connection_mode == "uvu":
            from sobek.kernels.uvu.spec import allocate_uvu_receiver_aggregates

            allocate_receiver_aggregates = allocate_uvu_receiver_aggregates
        else:
            from sobek.kernels.uvw.scratch import allocate_receiver_aggregates

        self._receiver_aggregates = (
            allocate_receiver_aggregates(
                self.x,
                self._tp_layout,
                self._codegen_config,
            )
            if derivative_order >= 1
            else ()
        )
        self._capture_stream = torch.cuda.Stream(device=self.x.device)
        self._graph_pool = torch.cuda.graph_pool_handle()
        self._capture_forward(warmup)
        if derivative_order >= 1:
            self._capture_backward(warmup)
        if derivative_order == 2:
            self._capture_double_backward(warmup)

    def _copy_edge_inputs(self, sh: Tensor, phi: Tensor) -> None:
        self.sh.copy_(sh)
        self.phi.copy_(phi)

    def _copy_inputs(
        self,
        x: Tensor,
        sh: Tensor,
        phi: Tensor,
        radial_linear: Tensor,
    ) -> None:
        if x.shape != self.x.shape:
            raise ValueError(
                f"CUDA-graph TPConv expected x shape {tuple(self.x.shape)}, "
                f"got {tuple(x.shape)}."
            )
        self._module._validate_inputs(
            x,
            self._graph.edge_index,
            sh,
            phi,
            radial_linear,
            None,
        )
        self.x.copy_(x)
        self._copy_edge_inputs(sh, phi)
        self.radial_linear.copy_(radial_linear)

    def _forward_call(self) -> Tensor:
        from sobek.kernels.forward import forward as codegen_forward

        x = self.x
        if self._module.feature_layout == "mul_ir":
            x = to_ir_mul(x, self._module.problem.node_irreps)
        sh = self.sh
        phi = self.phi
        if self._graph.edge_perm is not None:
            sh = sh.index_select(0, self._graph.edge_perm)
            phi = phi.index_select(0, self._graph.edge_perm)
        out = codegen_forward(
            x,
            sh,
            phi,
            self.radial_linear,
            self._graph.edge_index[0],
            self._graph.row_ptr,
            tp_layout=self._tp_layout,
            config=self._codegen_config,
            receiver_aggregates=self._receiver_aggregates,
        )
        if self._module.feature_layout == "mul_ir":
            out = to_mul_ir(out, self._module.problem.out_irreps)
        return out

    def _backward_call(self):
        from sobek.kernels.backward import backward as codegen_backward

        x = self.x
        grad_out = self._static_grad_out
        if self._module.feature_layout == "mul_ir":
            x = to_ir_mul(x, self._module.problem.node_irreps)
            grad_out = to_ir_mul(grad_out, self._module.problem.out_irreps)
        sh = self.sh
        phi = self.phi
        if self._graph.edge_perm is not None:
            sh = sh.index_select(0, self._graph.edge_perm)
            phi = phi.index_select(0, self._graph.edge_perm)
        common = (
            grad_out,
            x,
            sh,
            phi,
            self.radial_linear,
            self._graph.edge_index[0],
            self._graph.row_ptr,
            self._graph.edge_index[1],
            self._graph.source_perm,
            self._graph.source_row_ptr,
        )
        grad_x, grad_sh, grad_phi, grad_radial_linear = codegen_backward(
            *common,
            tp_layout=self._tp_layout,
            config=self._codegen_config,
            receiver_aggregates=self._receiver_aggregates,
            source_chunks=self._graph.source_chunks,
            source_chunk_nodes=self._graph.source_chunk_nodes,
            include_sh_grad=self._include_sh_grad,
        )
        if self._graph.edge_perm is not None:
            original_grad_phi = torch.empty_like(self.phi)
            original_grad_phi.index_copy_(
                0, self._graph.edge_perm, grad_phi
            )
            grad_phi = original_grad_phi
            if grad_sh is not None:
                original_grad_sh = torch.empty_like(self.sh)
                original_grad_sh.index_copy_(
                    0, self._graph.edge_perm, grad_sh
                )
                grad_sh = original_grad_sh
        if self._module.feature_layout == "mul_ir":
            grad_x = to_mul_ir(grad_x, self._module.problem.node_irreps)
        return grad_x, grad_sh, grad_phi, grad_radial_linear

    def _double_backward_call(self):
        from sobek.kernels.double_backward import double_backward

        x = self.x
        grad_out = self._static_grad_out
        d_grad_x = self._static_d_grad_x
        if self._module.feature_layout == "mul_ir":
            x = to_ir_mul(x, self._module.problem.node_irreps)
            grad_out = to_ir_mul(grad_out, self._module.problem.out_irreps)
            d_grad_x = to_ir_mul(
                d_grad_x, self._module.problem.node_irreps
            )
        sh = self.sh
        phi = self.phi
        d_grad_sh = (
            self._static_d_grad_sh if self._include_sh_grad else None
        )
        d_grad_phi = self._static_d_grad_phi
        if self._graph.edge_perm is not None:
            edge_perm = self._graph.edge_perm
            sh = sh.index_select(0, edge_perm)
            phi = phi.index_select(0, edge_perm)
            if d_grad_sh is not None:
                d_grad_sh = d_grad_sh.index_select(0, edge_perm)
            d_grad_phi = d_grad_phi.index_select(0, edge_perm)
        second_gradients = double_backward(
            grad_out,
            x,
            sh,
            phi,
            self.radial_linear,
            self._graph.edge_index[0],
            self._graph.row_ptr,
            self._graph.edge_index[1],
            self._graph.source_perm,
            self._graph.source_row_ptr,
            d_grad_x,
            d_grad_sh,
            d_grad_phi,
            self._static_d_grad_radial_linear,
            tp_layout=self._tp_layout,
            config=self._codegen_config,
            source_chunks=self._graph.source_chunks,
            source_chunk_nodes=self._graph.source_chunk_nodes,
            receiver_aggregates=self._receiver_aggregates,
        )
        grad_grad_out, grad_x, grad_sh, grad_phi, grad_radial_linear = (
            second_gradients
        )
        if self._graph.edge_perm is not None:
            edge_perm = self._graph.edge_perm
            original_grad_phi = torch.empty_like(self.phi)
            original_grad_phi.index_copy_(0, edge_perm, grad_phi)
            grad_phi = original_grad_phi
            if self._include_sh_grad:
                original_grad_sh = torch.empty_like(self.sh)
                original_grad_sh.index_copy_(0, edge_perm, grad_sh)
                grad_sh = original_grad_sh
        if self._module.feature_layout == "mul_ir":
            grad_grad_out = to_mul_ir(
                grad_grad_out,
                self._module.problem.out_irreps,
            )
            grad_x = to_mul_ir(grad_x, self._module.problem.node_irreps)
        if not self._include_sh_grad:
            grad_sh = None
        return grad_grad_out, grad_x, grad_sh, grad_phi, grad_radial_linear

    def _warmup_stream(self, call, warmup: int) -> torch.cuda.Stream:
        stream = self._capture_stream
        stream.wait_stream(torch.cuda.current_stream(self.x.device))
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                call()
        stream.synchronize()
        return stream

    def _capture_forward(self, warmup: int) -> None:
        stream = self._warmup_stream(self._forward_call, warmup)
        self._forward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self._forward_graph,
            pool=self._graph_pool,
            stream=stream,
        ):
            self._static_out = self._forward_call()

    def _capture_backward(self, warmup: int) -> None:
        self._static_grad_out = torch.empty_like(self._static_out)
        stream = self._warmup_stream(self._backward_call, warmup)
        self._backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self._backward_graph,
            pool=self._graph_pool,
            stream=stream,
        ):
            (
                self._static_grad_x,
                self._static_grad_sh,
                self._static_grad_phi,
                self._static_grad_radial_linear,
            ) = self._backward_call()

    def _capture_double_backward(self, warmup: int) -> None:
        self._static_d_grad_x = torch.zeros_like(self._static_grad_x)
        self._static_d_grad_sh = (
            torch.zeros_like(self._static_grad_sh)
            if self._include_sh_grad
            else None
        )
        self._static_d_grad_phi = torch.zeros_like(self._static_grad_phi)
        self._static_d_grad_radial_linear = torch.zeros_like(
            self._static_grad_radial_linear
        )
        stream = self._warmup_stream(self._double_backward_call, warmup)
        self._double_backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self._double_backward_graph,
            pool=self._graph_pool,
            stream=stream,
        ):
            (
                self._static_grad_grad_out,
                self._static_second_grad_x,
                self._static_second_grad_sh,
                self._static_second_grad_phi,
                self._static_second_grad_radial_linear,
            ) = self._double_backward_call()

    def _replay_double_backward(
        self,
        d_grad_x: Tensor | None,
        d_grad_sh: Tensor | None,
        d_grad_phi: Tensor | None,
        d_grad_radial_linear: Tensor | None,
    ):
        buffers_and_values = (
            (self._static_d_grad_x, d_grad_x),
            (self._static_d_grad_phi, d_grad_phi),
            (self._static_d_grad_radial_linear, d_grad_radial_linear),
        )
        for buffer, value in buffers_and_values:
            if value is None:
                buffer.zero_()
            else:
                buffer.copy_(value)
        if self._include_sh_grad:
            if d_grad_sh is None:
                self._static_d_grad_sh.zero_()
            else:
                self._static_d_grad_sh.copy_(d_grad_sh)
        self._double_backward_graph.replay()
        return (
            self._static_grad_grad_out.clone(),
            self._static_second_grad_x.clone(),
            (
                self._static_second_grad_sh.clone()
                if self._include_sh_grad
                else None
            ),
            self._static_second_grad_phi.clone(),
            self._static_second_grad_radial_linear.clone(),
        )

    def __call__(
        self,
        x: Tensor,
        sh: Tensor,
        phi: Tensor,
        *,
        radial_linear: Tensor | None = None,
    ) -> Tensor:
        if radial_linear is None:
            if self._module.radial_linear is None:
                raise ValueError("radial_linear must be provided.")
            radial_linear = self._module.radial_linear
        if (
            torch.is_grad_enabled()
            and sh.requires_grad
            and not self._include_sh_grad
        ):
            raise ValueError(
                "This CUDA-graph session was captured without SH gradients."
            )
        inputs = (x, sh, phi, radial_linear)
        if self.derivative_order == 0:
            if torch.is_grad_enabled() and any(
                tensor.requires_grad for tensor in inputs
            ):
                raise RuntimeError(
                    "This CUDA-graph TPConv session was captured for forward "
                    "only. Capture it with derivative_order=1 or 2 for "
                    "autograd."
                )
            return self.replay(
                x=x,
                sh=sh,
                phi=phi,
                radial_linear=radial_linear,
                clone=True,
            )
        return _CUDAGraphTPConvFunction.apply(
            x, sh, phi, radial_linear, self
        )

    def update_(
        self,
        *,
        x: Tensor | None = None,
        sh: Tensor | None = None,
        phi: Tensor | None = None,
        radial_linear: Tensor | None = None,
    ) -> Self:
        """Copy provided values into fixed-address inputs in place."""

        if self._active_autograd_call:
            raise RuntimeError(
                "Cannot update inputs while an autograd call is outstanding."
            )
        if all(value is None for value in (x, sh, phi, radial_linear)):
            return self
        next_x = self.x if x is None else x
        next_sh = self.sh if sh is None else sh
        next_phi = self.phi if phi is None else phi
        next_radial_linear = (
            self.radial_linear if radial_linear is None else radial_linear
        )
        if next_x.shape != self.x.shape:
            raise ValueError(
                f"CUDA-graph TPConv expected x shape {tuple(self.x.shape)}, "
                f"got {tuple(next_x.shape)}."
            )
        self._module._validate_inputs(
            next_x,
            self._graph.edge_index,
            next_sh,
            next_phi,
            next_radial_linear,
            None,
        )
        with torch.no_grad():
            if x is not None:
                self.x.copy_(x)
            if sh is not None:
                self.sh.copy_(sh)
            if phi is not None:
                self.phi.copy_(phi)
            if radial_linear is not None:
                self.radial_linear.copy_(radial_linear)
        return self

    def replay(
        self,
        *,
        x: Tensor | None = None,
        sh: Tensor | None = None,
        phi: Tensor | None = None,
        radial_linear: Tensor | None = None,
        clone: bool = False,
    ) -> Tensor:
        """Update optional inputs and replay the captured forward graph.

        With ``clone=False``, the returned tensor aliases session-owned storage
        and remains valid only until the next replay. ``clone=True`` returns an
        independently owned tensor.
        """

        self.update_(
            x=x,
            sh=sh,
            phi=phi,
            radial_linear=radial_linear,
        )
        self._forward_graph.replay()
        return self._static_out.clone() if clone else self._static_out


__all__ = ["TPConvCUDAGraph"]
