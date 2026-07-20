"""Code-generated tensor-product convolution module."""

from __future__ import annotations

from dataclasses import replace
import logging
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn

from ._autograd import _CodegenTPConv
from ._cuda_graph import TPConvCUDAGraph
from ._validation import validate_tpconv_inputs
from .graph import TPConvGraph, _PreparedGraph
from .irreps import IrrepsSpec, to_ir_mul, to_mul_ir
from .tpconvproblem import TPConvProblem

if TYPE_CHECKING:
    from sobek.kernels import CodegenConfig

logger = logging.getLogger(__name__)


class TPConv(nn.Module):
    """Fused radial projection and tensor-product convolution.

    The generated CUDA implementation supports float32 inputs,
    spherical-harmonic multiplicity one, homogeneous ``uvw``/``uvu``
    instructions, native ``ir_mul`` execution, first gradients for both modes,
    and generated second-order gradients for both modes.
    """

    def __init__(
        self,
        irreps_in: IrrepsSpec,
        irreps_sh: IrrepsSpec,
        irreps_out: IrrepsSpec,
        *,
        phi_dim: int,
        instructions: list[tuple] | None = None,
        internal_weights: bool = True,
        codegen_config: CodegenConfig | None = None,
        gemm: Literal["ieee", "tf32"] | None = None,
        feature_layout: Literal["mul_ir", "ir_mul"] = "ir_mul",
    ) -> None:
        super().__init__()
        if codegen_config is None:
            from sobek.kernels import DEFAULT_CODEGEN_CONFIG

            codegen_config = DEFAULT_CODEGEN_CONFIG
        if phi_dim <= 0:
            raise ValueError("phi_dim must be positive.")
        if gemm not in (None, "ieee", "tf32"):
            raise ValueError("gemm must be None, 'ieee', or 'tf32'.")
        if feature_layout not in ("mul_ir", "ir_mul"):
            raise ValueError("feature_layout must be 'mul_ir' or 'ir_mul'.")
        if feature_layout == "mul_ir":
            logger.warning(
                "TPConv internally operates in ir_mul. For better efficiency, "
                "transpose features with to_ir_mul() and use "
                "feature_layout='ir_mul'."
            )
        self.problem = TPConvProblem.from_specs(
            irreps_in,
            irreps_sh,
            irreps_out,
            phi_dim=phi_dim,
            instructions=instructions,
        )
        if any(multiplicity != 1 for multiplicity, _ in self.problem.sh_irreps):
            raise ValueError(
                "Sobek TPConv only supports spherical-harmonic multiplicity 1."
            )
        self.codegen_config = codegen_config
        self.gemm = gemm
        self.feature_layout = feature_layout
        self.weight_numel = self.problem.weight_numel
        self._resolved_codegen_configs = {
            precision: (
                codegen_config
                if codegen_config.gemm == precision
                else replace(codegen_config, gemm=precision)
            )
            for precision in ("ieee", "tf32")
        }
        self._kernel_specs = {}
        if internal_weights:
            radial_linear = torch.empty(phi_dim, self.weight_numel)
            nn.init.xavier_uniform_(radial_linear)
            self.radial_linear = nn.Parameter(radial_linear)
        else:
            self.register_parameter("radial_linear", None)
        self._graph_key: tuple | None = None
        self._prepared_graph: _PreparedGraph | None = None

    def forward(
        self,
        x: Tensor,
        graph: Tensor | TPConvGraph,
        sh: Tensor,
        phi: Tensor,
        *,
        radial_linear: Tensor | None = None,
        sender_perm: Tensor | None = None,
    ) -> Tensor:
        if radial_linear is None:
            if self.radial_linear is None:
                raise ValueError("radial_linear must be provided.")
            radial_linear = self.radial_linear
        self._validate_inputs(
            x, graph, sh, phi, radial_linear, sender_perm
        )
        from sobek.kernels.uvw.scratch import receiver_source_chunk_schedule

        tp_layout = self._kernel_spec(x.device, x.dtype)
        codegen_config = self._resolved_codegen_config()
        needs_backward = any(
            tensor.requires_grad for tensor in (x, sh, phi, radial_linear)
        )
        source_chunk_nodes = (
            receiver_source_chunk_schedule(
                x.shape[0],
                tp_layout.groups,
                codegen_config,
                radial_linear.requires_grad,
            )
            if needs_backward and tp_layout.connection_mode == "uvw"
            else ()
        )
        prepared_graph = self._prepare_graph(
            graph, x.shape[0], sender_perm, source_chunk_nodes
        )
        if prepared_graph.edge_perm is not None:
            sh = sh.index_select(0, prepared_graph.edge_perm)
            phi = phi.index_select(0, prepared_graph.edge_perm)
        if self.feature_layout == "mul_ir":
            x = to_ir_mul(x, self.problem.node_irreps)
        out = _CodegenTPConv.apply(
            x.contiguous(),
            sh.contiguous(),
            phi.contiguous(),
            radial_linear.contiguous(),
            prepared_graph.edge_index[0],
            prepared_graph.row_ptr,
            prepared_graph.edge_index[1],
            prepared_graph.source_perm,
            prepared_graph.source_row_ptr,
            prepared_graph.source_chunks,
            prepared_graph.source_chunk_nodes,
            tp_layout,
            codegen_config,
        )
        if self.feature_layout == "mul_ir":
            out = to_mul_ir(out, self.problem.out_irreps)
        return out

    def cuda_graph(
        self,
        x: Tensor,
        graph: Tensor | TPConvGraph,
        sh: Tensor,
        phi: Tensor,
        *,
        radial_linear: Tensor | None = None,
        sender_perm: Tensor | None = None,
        include_sh_grad: bool = True,
        derivative_order: Literal[0, 1, 2] = 1,
        warmup: int = 3,
    ) -> TPConvCUDAGraph:
        """Capture a fixed-topology forward and backward session.

        The returned callable copies new values into fixed-address buffers.
        Calling the session copies complete inputs and preserves autograd.
        For inference, :meth:`TPConvCUDAGraph.update_` and
        :meth:`TPConvCUDAGraph.replay` support partial input updates and a
        borrowed zero-copy output. ``derivative_order=0`` captures forward
        only, while values 1 and 2 additionally capture first- and
        second-order execution. Use ordinary :meth:`forward` for dynamic
        shapes.
        """

        if radial_linear is None:
            if self.radial_linear is None:
                raise ValueError("radial_linear must be provided.")
            radial_linear = self.radial_linear
        return TPConvCUDAGraph(
            self,
            x,
            graph,
            sh,
            phi,
            radial_linear,
            sender_perm,
            include_sh_grad,
            derivative_order,
            warmup,
        )

    def _resolved_codegen_config(self) -> CodegenConfig:
        gemm = self.gemm
        if gemm is None:
            from sobek.kernels._runtime import torch_global_gemm_precision

            gemm = torch_global_gemm_precision()
        return self._resolved_codegen_configs[gemm]

    def _kernel_spec(self, device: torch.device, dtype: torch.dtype):
        key = (device, dtype)
        tp_layout = self._kernel_specs.get(key)
        if tp_layout is not None:
            return tp_layout
        if self.problem.connection_mode == "uvu":
            from sobek.kernels.uvu.spec import lower_uvu_spec

            tp_layout = lower_uvu_spec(self.problem, device, dtype)
        else:
            from sobek.kernels.uvw.spec import lower_uvw_spec

            tp_layout = lower_uvw_spec(self.problem, device, dtype)
        self._kernel_specs[key] = tp_layout
        return tp_layout

    def _prepare_graph(
        self,
        graph: Tensor | TPConvGraph,
        num_nodes: int,
        sender_perm: Tensor | None,
        source_chunk_nodes: tuple[int | None, ...] = (),
    ) -> _PreparedGraph:
        cacheable = not torch.is_inference_mode_enabled()
        if isinstance(graph, TPConvGraph):
            if sender_perm is not None:
                raise ValueError(
                    "sender_perm must be omitted when using TPConvGraph."
                )
            cacheable = cacheable and not any(
                torch.is_inference(tensor)
                for tensor in (
                    graph.edge_index,
                    graph.row_ptr,
                    graph.source_perm,
                    graph.source_row_ptr,
                )
            )
            topology: TPConvGraph | None = graph
            key = (
                (
                    graph.edge_index.data_ptr(),
                    graph.edge_index._version,
                    graph.source_perm.data_ptr(),
                    graph.source_perm._version,
                    graph.num_nodes,
                    source_chunk_nodes,
                )
                if cacheable
                else None
            )
        else:
            cacheable = cacheable and not torch.is_inference(graph) and (
                sender_perm is None or not torch.is_inference(sender_perm)
            )
            topology = None
            key = (
                (
                    graph.data_ptr(),
                    graph._version,
                    graph.device,
                    graph.shape[1],
                    num_nodes,
                    source_chunk_nodes,
                    None
                    if sender_perm is None
                    else (sender_perm.data_ptr(), sender_perm._version),
                )
                if cacheable
                else None
            )
        if cacheable and key == self._graph_key:
            assert self._prepared_graph is not None
            return self._prepared_graph
        if topology is None:
            topology = TPConvGraph(
                graph,
                num_nodes,
                sender_perm=sender_perm,
            )
        prepared_graph = topology._prepare_execution(source_chunk_nodes)
        if cacheable:
            self._graph_key = key
            self._prepared_graph = prepared_graph
        return prepared_graph

    def _validate_inputs(
        self,
        x: Tensor,
        graph: Tensor | TPConvGraph,
        sh: Tensor,
        phi: Tensor,
        radial_linear: Tensor,
        sender_perm: Tensor | None,
    ) -> None:
        validate_tpconv_inputs(
            self.problem,
            x,
            graph,
            sh,
            phi,
            radial_linear,
            sender_perm,
        )


__all__ = ["TPConv"]
