"""CPU-only workload quantities for dispatch-policy experiments."""

from __future__ import annotations

from dataclasses import dataclass

from sobek.kernels.config import CodegenConfig
from sobek.kernels.uvu.spec import UVUSpec
from sobek.kernels.uvw.source_codegen import SourceArchitecture
from sobek.kernels.uvw.scratch import (
    common_source_chunk_candidate,
    receiver_source_chunk_nodes,
)
from sobek.kernels.uvw.spec import UVWSpec, source_input_groups, uvw_shape


@dataclass(frozen=True)
class UVWGroupWork:
    group_index: int
    dim_out: int
    input_channels: int
    receiver_bytes_per_node: int
    chunk_nodes: int
    mout_channel_rows: int


@dataclass(frozen=True)
class UVWWorkloadEstimate:
    node_count: int
    edge_count: int
    degree: float
    group_count: int
    path_count: int
    receiver_state_bytes_per_node: int
    receiver_state_bytes: int
    angular_direct_sites: int
    angular_reassociated_sites: int
    angular_work_ratio: float
    weighted_angular_direct_sites: int
    weighted_angular_reassociated_sites: int
    weighted_angular_work_ratio: float
    weighted_angular_sites_per_receiver_byte_per_node: float
    reassociation_exposes_parallel_executor: bool
    group_local_source_channel_traversals: int
    common_source_channel_traversals: int
    avoided_source_channel_traversals: int
    avoided_source_channel_edges: int
    avoided_source_channel_edges_per_receiver_byte: float
    common_source_candidate: bool | None
    common_source_chunk_nodes: int | None
    common_source_chunk_count: int | None
    common_source_route_active: bool | None
    maximum_mout_channel_rows: int
    groups: tuple[UVWGroupWork, ...]


@dataclass(frozen=True)
class UVUWorkloadEstimate:
    node_count: int
    edge_count: int
    degree: float
    group_count: int
    path_count: int
    channels: int
    receiver_state_bytes: int
    receiver_warps: int
    receiver_warps_per_sm: float | None
    row_work: float
    row_work_per_receiver_warp: float | None
    group_edge_body_sites: tuple[int, ...]
    fused_edge_body_sites: int
    fused_live_outputs: int
    forward_edge_body_sites_per_receiver: float
    forward_edge_body_sites_per_resident_warp: float | None


PolicyWorkloadEstimate = UVWWorkloadEstimate | UVUWorkloadEstimate


def estimate_policy_workload(
    spec: UVWSpec | UVUSpec,
    node_count: int,
    edge_count: int,
    *,
    element_size: int = 4,
    receiver_scratch_bytes: int | None = None,
    sm_count: int | None = None,
) -> PolicyWorkloadEstimate:
    """Estimate policy-relevant work without allocating tensors or using CUDA."""

    if node_count <= 0:
        raise ValueError("node_count must be positive.")
    if edge_count < 0:
        raise ValueError("edge_count must be non-negative.")
    if element_size <= 0:
        raise ValueError("element_size must be positive.")
    if receiver_scratch_bytes is not None and receiver_scratch_bytes <= 0:
        raise ValueError("receiver_scratch_bytes must be positive.")
    if sm_count is not None and sm_count <= 0:
        raise ValueError("sm_count must be positive.")
    if isinstance(spec, UVWSpec):
        return _estimate_uvw(
            spec,
            node_count,
            edge_count,
            element_size,
            receiver_scratch_bytes,
        )
    return _estimate_uvu(
        spec,
        node_count,
        edge_count,
        element_size,
        sm_count,
    )


def _estimate_uvw(
    spec: UVWSpec,
    node_count: int,
    edge_count: int,
    element_size: int,
    receiver_scratch_bytes: int | None,
) -> UVWWorkloadEstimate:
    shape = uvw_shape(spec.groups)
    direct, reassociated = SourceArchitecture.angular_work(
        spec.groups, spec.phi_dim
    )
    weighted_entries = sum(
        input_shape.in_channels * input_shape.angular_matrix_entries
        for input_shape in shape.source_inputs
    )
    weighted_outputs = sum(
        input_shape.in_channels * input_shape.angular_output_states
        for input_shape in shape.source_inputs
    )
    weighted_direct = spec.phi_dim * weighted_entries
    weighted_reassociated = (
        spec.phi_dim * weighted_outputs + weighted_entries
    )
    architecture = SourceArchitecture.resolve(spec.groups, spec.phi_dim)
    source_plans = architecture.input_plans(spec.groups)

    common_channel_traversals = sum(
        input_group.in_channels
        for input_group in source_input_groups(spec.groups)
    )
    group_local_channel_traversals = sum(
        input_group.in_channels
        for group in spec.groups
        for input_group in source_input_groups((group,))
    )
    avoided_traversals = (
        group_local_channel_traversals - common_channel_traversals
    )
    receiver_state_bytes = element_size * node_count * sum(
        group.dim_out * group.inner for group in spec.groups
    )
    avoided_channel_edges = edge_count * avoided_traversals
    common_source_candidate = None
    common_source_chunk_nodes = None
    common_source_chunk_count = None
    common_source_route_active = None
    if receiver_scratch_bytes is not None:
        config = CodegenConfig(
            receiver_scratch_bytes=receiver_scratch_bytes
        )
        common_source_candidate = common_source_chunk_candidate(
            node_count, spec.groups, config
        )
        common_source_chunk_nodes = receiver_source_chunk_nodes(
            node_count, spec.groups, config
        )
        common_source_chunk_count = (
            (node_count + common_source_chunk_nodes - 1)
            // common_source_chunk_nodes
            if common_source_chunk_nodes is not None
            else 0
        )
        common_source_route_active = common_source_chunk_nodes is not None

    group_work = []
    for group_index, group in enumerate(spec.groups):
        bytes_per_node = element_size * group.dim_out * (
            group.inner + group.out_channels
        )
        chunk_nodes = node_count
        if receiver_scratch_bytes is not None:
            chunk_nodes = min(
                node_count,
                max(1, receiver_scratch_bytes // bytes_per_node),
            )
        input_channels = sum(path.in_channels for path in group.paths)
        group_work.append(
            UVWGroupWork(
                group_index=group_index,
                dim_out=group.dim_out,
                input_channels=input_channels,
                receiver_bytes_per_node=bytes_per_node,
                chunk_nodes=chunk_nodes,
                mout_channel_rows=chunk_nodes * input_channels,
            )
        )

    return UVWWorkloadEstimate(
        node_count=node_count,
        edge_count=edge_count,
        degree=edge_count / node_count,
        group_count=shape.group_count,
        path_count=shape.path_count,
        receiver_state_bytes_per_node=(receiver_state_bytes // node_count),
        receiver_state_bytes=receiver_state_bytes,
        angular_direct_sites=direct,
        angular_reassociated_sites=reassociated,
        angular_work_ratio=direct / reassociated,
        weighted_angular_direct_sites=weighted_direct,
        weighted_angular_reassociated_sites=weighted_reassociated,
        weighted_angular_work_ratio=weighted_direct / weighted_reassociated,
        weighted_angular_sites_per_receiver_byte_per_node=(
            weighted_direct / (receiver_state_bytes // node_count)
        ),
        reassociation_exposes_parallel_executor=any(
            plan.executor != "warp" for plan in source_plans
        ),
        group_local_source_channel_traversals=(
            group_local_channel_traversals
        ),
        common_source_channel_traversals=common_channel_traversals,
        avoided_source_channel_traversals=avoided_traversals,
        avoided_source_channel_edges=avoided_channel_edges,
        avoided_source_channel_edges_per_receiver_byte=(
            avoided_channel_edges / receiver_state_bytes
            if receiver_state_bytes
            else 0.0
        ),
        common_source_candidate=common_source_candidate,
        common_source_chunk_nodes=common_source_chunk_nodes,
        common_source_chunk_count=common_source_chunk_count,
        common_source_route_active=common_source_route_active,
        maximum_mout_channel_rows=max(
            group.mout_channel_rows for group in group_work
        ),
        groups=tuple(group_work),
    )


def _estimate_uvu(
    spec: UVUSpec,
    node_count: int,
    edge_count: int,
    element_size: int,
    sm_count: int | None,
) -> UVUWorkloadEstimate:
    channels = spec.groups[0].channels
    channel_tiles = (channels + 31) // 32
    receiver_warps = node_count * channel_tiles
    receiver_warps_per_sm = (
        receiver_warps / sm_count if sm_count is not None else None
    )
    degree = edge_count / node_count
    row_work = degree * len(spec.groups)
    group_body_sites = tuple(
        sum(
            spec.phi_dim + len(path.terms) + group.dim_out
            for path in group.paths
        )
        for group in spec.groups
    )
    fused_body_sites = sum(group_body_sites)
    fused_live_outputs = sum(group.dim_out for group in spec.groups)
    body_sites_per_receiver = degree * fused_body_sites
    body_sites_per_resident_warp = (
        body_sites_per_receiver / receiver_warps_per_sm
        if receiver_warps_per_sm is not None
        else None
    )
    return UVUWorkloadEstimate(
        node_count=node_count,
        edge_count=edge_count,
        degree=degree,
        group_count=len(spec.groups),
        path_count=sum(len(group.paths) for group in spec.groups),
        channels=channels,
        receiver_state_bytes=element_size * node_count * sum(
            group.dim_out * group.inner for group in spec.groups
        ),
        receiver_warps=receiver_warps,
        receiver_warps_per_sm=receiver_warps_per_sm,
        row_work=row_work,
        row_work_per_receiver_warp=(
            row_work / receiver_warps_per_sm
            if receiver_warps_per_sm is not None
            else None
        ),
        group_edge_body_sites=group_body_sites,
        fused_edge_body_sites=fused_body_sites,
        fused_live_outputs=fused_live_outputs,
        forward_edge_body_sites_per_receiver=body_sites_per_receiver,
        forward_edge_body_sites_per_resident_warp=(
            body_sites_per_resident_warp
        ),
    )


__all__ = [
    "estimate_policy_workload",
    "PolicyWorkloadEstimate",
    "UVUWorkloadEstimate",
    "UVWGroupWork",
    "UVWWorkloadEstimate",
]
