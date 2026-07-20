from __future__ import annotations

from dataclasses import replace
import importlib
import inspect
import logging
import subprocess
import sys

import pytest
import torch

import sobek.kernels.uvw.backward as receiver_module
import sobek.kernels.uvw.backward_codegen as backward_codegen_module
import sobek.kernels.uvw.double_backward_codegen as db_codegen_module
import sobek.kernels.uvw.forward_codegen as forward_codegen_module
import sobek.kernels.uvu.aggregate_codegen as uvu_aggregate_codegen_module
import sobek.kernels.uvu.backward_codegen as uvu_backward_codegen_module
import sobek.kernels.uvu.double_backward_codegen as uvu_db_codegen_module
import sobek.kernels.uvu.forward_codegen as uvu_forward_codegen_module
from sobek.kernels import CodegenConfig
from sobek.kernels.uvu.spec import lower_uvu_spec
from sobek.kernels.uvw.double_backward import (
    _use_retained_primal_chunk_plan,
)
from sobek.kernels.uvw.spec import lower_uvw_spec
from sobek.kernels.uvw.double_backward_codegen import (
    _generate_double_backward_cuda,
    _resolve_double_backward_plan as _resolve_uvw_double_backward_plan,
)
from sobek.kernels.forward import generate_forward_cuda
from sobek.kernels.uvw.backward import add_receiver_backward
from sobek.kernels.uvw.backward_codegen import (
    _BackwardPlan,
    _generate_uvw_backward_cuda,
    _group_aggregate_kernel,
    _resolve_backward_plan,
    _staged_source_path_batches,
)
from sobek.kernels.codegen.source import CudaExtension
from sobek.kernels.uvw.source_codegen import (
    LaunchGeometry,
    SourceArchitecture,
)
from sobek.kernels.uvw.scratch import (
    allocate_receiver_aggregates,
    receiver_aggregate_indices,
    receiver_source_chunk_nodes,
    receiver_source_chunk_schedule,
)
from sobek.kernels.uvw.spec import (
    source_input_groups,
    uvw_shape,
)
from sobek.kernels.uvw.derivative_plan import receiver_derivative_plan
from sobek.kernels.uvu.spec import allocate_uvu_receiver_aggregates
from sobek.kernels.uvu.backward_codegen import generate_uvu_backward_cuda
from sobek.kernels.uvu.double_backward_codegen import (
    _resolve_double_backward_plan as _resolve_uvu_double_backward_plan,
    generate_uvu_directional_backward_cuda,
    generate_uvu_directional_forward_cuda,
)
from sobek.nn import (
    TPConv,
    TPConvCUDAGraph,
    TPConvGraph,
    to_ir_mul,
    to_mul_ir,
)
from sobek.nn.tpconv._autograd import _CodegenTPConv
from sobek.nn.tpconv.cg_tables import (
    PREGENERATED_MAX_L,
    PREGENERATED_SPARSE_CG_TABLES,
    dense_cg_tensor,
    sparse_cg_table,
)
from sobek.nn.tpconv.irreps import parse_irreps
from sobek.nn.tpconv.tpconvproblem import TPConvProblem
from sobek.reference import ReferenceTPConv
from sobek.reference.backend import get_backend, set_backend
from sobek.reference.streaming_poc import torch_tpconv


def _lower_problem(
    problem: TPConvProblem,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
):
    lower = (
        lower_uvu_spec
        if problem.connection_mode == "uvu"
        else lower_uvw_spec
    )
    return lower(problem, torch.device(device), dtype)


def generate_uvw_backward_cuda(
    phi_dim,
    weight_numel,
    x_dim,
    sh_dim,
    out_dim,
    groups,
    scratch_bytes,
    include_sh_grad,
    include_grad_x,
    common_source_chunks,
    vectorize_receiver_phi,
    compute_grad_radial_linear,
    reassociate_source=False,
    source_low_dim_tile=4,
    source_subwarp_max_dim=0,
    high_dim_subwarp_width=0,
    uniform_multiplicity_source_subgroups=False,
    specialized_group_aggregates=(),
    cta_shared_source_tile=False,
    edge_subwarp=False,
    source_blocks_per_sm=4,
    source_threads=256,
    compute_grad_phi=True,
    retained_group_aggregates=(),
    staged_source_pair_min_channels=0,
):
    """Build explicit policies for source-generation structure tests."""

    architecture = SourceArchitecture(
        low_dim_channel_tile=source_low_dim_tile,
        subwarp_max_dim=source_subwarp_max_dim,
        high_dim_subwarp_width=high_dim_subwarp_width,
        reassociate_angular=reassociate_source,
        uniform_subgroups=uniform_multiplicity_source_subgroups,
        cta_shared=cta_shared_source_tile,
    )
    source_inputs = architecture.input_plans(groups)
    policy = _BackwardPlan(
        vectorize_receiver_phi=vectorize_receiver_phi,
        source_inputs=source_inputs,
        specialized_group_aggregates=specialized_group_aggregates,
        edge_subwarp=edge_subwarp,
        source_launch=LaunchGeometry(
            source_blocks_per_sm, source_threads
        ),
        staged_source_pair_min_channels=staged_source_pair_min_channels,
    )
    return _generate_uvw_backward_cuda(
        phi_dim,
        weight_numel,
        x_dim,
        sh_dim,
        out_dim,
        groups,
        scratch_bytes,
        include_sh_grad,
        include_grad_x,
        compute_grad_radial_linear,
        policy,
        compute_grad_phi=compute_grad_phi,
    )


def generate_double_backward_cuda(
    tp_layout,
    plan,
    vectorize_phi=False,
    fuse_adjoint_state=False,
    source_blocks_per_sm=None,
    source_threads=None,
    interleave_adjoint_elements=False,
    vectorize_adjoint_pairs=False,
    retained_primal_groups=(),
):
    """Build explicit double-backward policies for source tests."""

    groups = tp_layout.groups
    policy = _resolve_uvw_double_backward_plan(
        groups,
        tp_layout.phi_dim,
        plan,
    )
    if interleave_adjoint_elements:
        adjoint_layout = "interleaved"
    elif fuse_adjoint_state:
        adjoint_layout = "fused"
    else:
        adjoint_layout = "separate"
    source_launch = policy.source_launch
    if source_blocks_per_sm is not None and source_threads is not None:
        source_launch = LaunchGeometry(
            source_blocks_per_sm, source_threads
        )
    policy = replace(
        policy,
        vectorize_receiver_phi=vectorize_phi,
        adjoint_state_layout=adjoint_layout,
        vectorize_adjoint_pairs=vectorize_adjoint_pairs,
        source_launch=source_launch,
    )
    return _generate_double_backward_cuda(
        tp_layout.phi_dim,
        tp_layout.weight_numel,
        tp_layout.x_dim,
        tp_layout.sh_dim,
        tp_layout.out_dim,
        groups,
        policy,
    )


@pytest.fixture(autouse=True)
def e3nn_backend_for_reference_tests():
    previous = get_backend()
    set_backend("e3nn")
    try:
        yield
    finally:
        set_backend(previous)


def _homogeneous_uvu_instructions(
    spec: str,
    sh_spec: str,
) -> list[tuple]:
    node = parse_irreps(spec, "node")
    sh = parse_irreps(sh_spec, "sh")
    return [
        (i_in, i_sh, i_out, "uvu", True)
        for i_in, node_entry in enumerate(node)
        for i_sh, sh_entry in enumerate(sh)
        for i_out, out_entry in enumerate(node)
        if (
            node_entry.ir.p * sh_entry.ir.p == out_entry.ir.p
            and abs(node_entry.ir.l - sh_entry.ir.l)
            <= out_entry.ir.l
            <= node_entry.ir.l + sh_entry.ir.l
        )
    ]
