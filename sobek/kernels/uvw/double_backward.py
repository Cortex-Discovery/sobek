"""Plan and execute UVW receiver-native double backward."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import torch
from torch import Tensor

from sobek.kernels._runtime import (
    compile_cuda_extension,
)
from sobek.kernels.config import (
    DEFAULT_CODEGEN_CONFIG,
    CodegenConfig,
    configure_cuda_gemm_precision,
)
from sobek.kernels.uvw.bindings import DOUBLE_BACKWARD_BINDING
from sobek.kernels.uvw.derivative_plan import (
    ReceiverDerivativePlan,
    receiver_derivative_plan,
)
from sobek.kernels.uvw.double_backward_codegen import (
    generate_double_backward_cuda,
)
from sobek.kernels.uvw.spec import UVWSpec


@lru_cache(maxsize=96)
def _double_backward_source(
    tp_layout: UVWSpec,
    derivative_plan: ReceiverDerivativePlan,
    config: CodegenConfig,
):
    return DOUBLE_BACKWARD_BINDING.bind(
        configure_cuda_gemm_precision(
            generate_double_backward_cuda(tp_layout, derivative_plan), config
        )
    )


def _retained_primal_group_indices(
    receiver_aggregates: tuple[Tensor, ...],
    plan: ReceiverDerivativePlan,
) -> tuple[int, ...]:
    if not plan.required_S or not receiver_aggregates:
        return ()
    return tuple(
        index
        for index, aggregate in enumerate(receiver_aggregates)
        if aggregate.numel() != 0
    )


def _use_retained_primal_chunk_plan(
    plan: ReceiverDerivativePlan,
    group_count: int,
    node_count: int,
) -> bool:
    return (
        len(plan.chunks) == 1
        and plan.chunks[0].group_start == 0
        and plan.chunks[0].group_end == group_count
        and plan.chunks[0].node_chunk_size == node_count
    )


def uvw_double_backward(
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
    tp_layout: UVWSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
    source_chunks: tuple[tuple[Tensor, Tensor, Tensor, Tensor], ...] = (),
    source_chunk_nodes: tuple[int | None, ...] = (),
    receiver_aggregates: tuple[Tensor, ...] = (),
) -> tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    """Run receiver-native full double backward."""

    cotangents = (
        d_grad_x,
        d_grad_sh,
        d_grad_phi,
        d_grad_radial_linear,
    )
    active = tuple(cotangent is not None for cotangent in cotangents)
    if not any(active):
        return None, None, None, None, None

    groups = tp_layout.groups
    plan = receiver_derivative_plan(
        groups,
        active_dx=active[0],
        active_dsh=active[1],
        active_dphi=active[2],
        active_dA=active[3],
        node_count=x.shape[0],
        element_size=x.element_size(),
        scratch_bytes=config.receiver_scratch_bytes,
        common_group_chunk=False,
    )
    retained_primal_groups = _retained_primal_group_indices(
        receiver_aggregates, plan
    )
    if retained_primal_groups:
        retained_plan = receiver_derivative_plan(
            groups,
            active_dx=active[0],
            active_dsh=active[1],
            active_dphi=active[2],
            active_dA=active[3],
            node_count=x.shape[0],
            element_size=x.element_size(),
            scratch_bytes=config.receiver_scratch_bytes,
            common_group_chunk=False,
            retained_primal_groups=retained_primal_groups,
        )
        if _use_retained_primal_chunk_plan(
            retained_plan, len(groups), x.shape[0]
        ):
            plan = retained_plan
    grad_grad_out = torch.zeros(
        (x.shape[0], tp_layout.out_dim),
        device=x.device,
        dtype=x.dtype,
    )
    grad_x = torch.zeros_like(x) if plan.output_grad_x else None
    grad_sh = torch.zeros_like(sh) if plan.output_grad_sh else None
    grad_phi = torch.zeros_like(phi) if plan.output_grad_phi else None
    grad_A = (
        torch.zeros_like(radial_linear) if plan.output_grad_A else None
    )
    if x.shape[0] == 0 or cols.numel() == 0:
        return grad_grad_out, grad_x, grad_sh, grad_phi, grad_A

    empty = x.new_empty(0)
    dx = d_grad_x.contiguous() if d_grad_x is not None else empty
    dsh = d_grad_sh.contiguous() if d_grad_sh is not None else empty
    dphi = d_grad_phi.contiguous() if d_grad_phi is not None else empty
    dA = (
        d_grad_radial_linear.contiguous()
        if d_grad_radial_linear is not None
        else empty
    )
    fused_adjoint_state = (
        plan.required_S
        and plan.required_dS
        and plan.required_grad_S
        and plan.required_dgrad_S
    )
    retained_storage_count = (
        1
        if fused_adjoint_state
        else plan.required_grad_S + plan.required_dgrad_S
    )
    scratch_numel = (
        max(chunk.scratch_bytes for chunk in plan.chunks)
        // x.element_size()
        + 3 * len(groups) * retained_storage_count
        + 12
    )
    extension = compile_cuda_extension(
        _double_backward_source(tp_layout, replace(plan, chunks=()), config)
    )
    if not source_chunks:
        empty_index = source_perm.new_empty(0)
        source_chunks = tuple(
            (empty_index,) * 4 for _ in range(len(groups) + 1)
        )
        source_chunk_nodes = tuple(None for _ in range(len(groups) + 1))
    extension.sobek_receiver_double_backward_cuda(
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
        dx,
        dsh,
        dphi,
        dA,
        [tensors[0] for tensors in source_chunks],
        [tensors[1] for tensors in source_chunks],
        [tensors[2] for tensors in source_chunks],
        [tensors[3] for tensors in source_chunks],
        [-1 if nodes is None else nodes for nodes in source_chunk_nodes],
        list(receiver_aggregates),
        [chunk.group_start for chunk in plan.chunks],
        [chunk.group_end for chunk in plan.chunks],
        [chunk.node_chunk_size for chunk in plan.chunks],
        scratch_numel,
        grad_grad_out,
        grad_x if grad_x is not None else empty,
        grad_sh if grad_sh is not None else empty,
        grad_phi if grad_phi is not None else empty,
        grad_A if grad_A is not None else empty,
    )
    return grad_grad_out, grad_x, grad_sh, grad_phi, grad_A


__all__ = ["uvw_double_backward"]
