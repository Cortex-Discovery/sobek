"""Bounded UVW receiver-state retention and source chunk planning."""

from __future__ import annotations

from functools import lru_cache

from torch import Tensor

from sobek.kernels.config import CodegenConfig
from sobek.kernels.uvw.derivative_plan import (
    _COMMON_SOURCE_MIN_PATHS,
    receiver_derivative_plan,
)
from sobek.kernels.uvw.spec import ReceiverGroup, UVWSpec, uvw_shape

_SOURCE_CHUNK_MIN_COUNT = 3


def common_source_chunk_candidate(
    node_count: int,
    groups: tuple[ReceiverGroup, ...],
    config: CodegenConfig,
) -> bool:
    elements_per_node = sum(group.dim_out * group.inner for group in groups)
    return (
        uvw_shape(groups).path_count >= _COMMON_SOURCE_MIN_PATHS
        and node_count * elements_per_node * 4
        > config.receiver_scratch_bytes
    )


@lru_cache(maxsize=192)
def receiver_source_chunk_nodes(
    node_count: int,
    groups: tuple[ReceiverGroup, ...],
    config: CodegenConfig,
) -> int | None:
    if not common_source_chunk_candidate(node_count, groups, config):
        return None
    fixed_elements = sum(
        2 * group.inner * group.out_channels for group in groups
    )
    elements_per_node = sum(group.dim_out * group.inner for group in groups)
    transient_elements_per_node = max(
        group.dim_out * (group.out_channels + group.inner)
        for group in groups
    )
    bytes_per_node = 4 * (elements_per_node + transient_elements_per_node)
    available = max(
        bytes_per_node,
        config.receiver_scratch_bytes - 4 * fixed_elements,
    )
    chunk_nodes = min(node_count, max(1, available // bytes_per_node))
    derivative_plan = receiver_derivative_plan(
        groups,
        active_dx=True,
        active_dsh=True,
        active_dphi=True,
        active_dA=True,
        node_count=node_count,
        element_size=4,
        scratch_bytes=config.receiver_scratch_bytes,
        common_group_chunk=False,
    )
    chunk_nodes = min(
        chunk_nodes,
        *(chunk.node_chunk_size for chunk in derivative_plan.chunks),
    )
    return (
        chunk_nodes
        if node_count > (_SOURCE_CHUNK_MIN_COUNT - 1) * chunk_nodes
        else None
    )


@lru_cache(maxsize=192)
def receiver_source_chunk_schedule(
    node_count: int,
    groups: tuple[ReceiverGroup, ...],
    config: CodegenConfig,
    compute_grad_radial_linear: bool = True,
) -> tuple[int | None, ...]:
    common_chunk_nodes = receiver_source_chunk_nodes(
        node_count, groups, config
    )
    if common_chunk_nodes is not None:
        return (
            *(None for _ in groups),
            common_chunk_nodes,
        )
    elements_per_node = sum(group.dim_out * group.inner for group in groups)
    if node_count * elements_per_node * 4 <= config.receiver_scratch_bytes:
        return tuple(None for _ in range(len(groups) + 1))
    schedule = []
    for group in groups:
        fixed_buffer_count = 2 if compute_grad_radial_linear else 1
        fixed_bytes = fixed_buffer_count * group.inner * group.out_channels * 4
        variable_inner_count = 2 if compute_grad_radial_linear else 1
        bytes_per_node = (
            group.dim_out
            * (variable_inner_count * group.inner + group.out_channels)
            * 4
        )
        available = max(
            bytes_per_node,
            config.receiver_scratch_bytes - fixed_bytes,
        )
        chunk_nodes = min(node_count, max(1, available // bytes_per_node))
        schedule.append(
            chunk_nodes
            if node_count
            > (_SOURCE_CHUNK_MIN_COUNT - 1) * chunk_nodes
            else None
        )
    return (*schedule, None)


def allocate_receiver_aggregates(
    x: Tensor,
    tp_layout: UVWSpec,
    config: CodegenConfig,
) -> tuple[Tensor, ...]:
    groups = tp_layout.groups
    shapes = tuple((x.shape[0] * group.dim_out, group.inner) for group in groups)
    retained_indices = receiver_aggregate_indices(
        x.shape[0], x.element_size(), groups, config
    )
    if not retained_indices:
        return ()
    retained = set(retained_indices)
    return tuple(
        x.new_empty(shape) if index in retained else x.new_empty(0)
        for index, shape in enumerate(shapes)
    )


@lru_cache(maxsize=192)
def receiver_aggregate_indices(
    node_count: int,
    element_size: int,
    groups: tuple[ReceiverGroup, ...],
    config: CodegenConfig,
) -> tuple[int, ...]:
    """Select retained groups without allocating their receiver state."""

    shapes = tuple((node_count * group.dim_out, group.inner) for group in groups)
    costs = tuple(shape[0] * shape[1] * element_size for shape in shapes)
    values = tuple(
        sum(path.in_channels * len(path.terms) for path in group.paths)
        for group in groups
    )
    best_value = 0
    best_cost = 0
    retained_indices: tuple[int, ...] = ()
    for mask in range(1, 1 << len(groups)):
        indices = tuple(
            index for index in range(len(groups)) if mask & (1 << index)
        )
        cost = sum(costs[index] for index in indices)
        if cost > config.receiver_scratch_bytes:
            continue
        value = sum(values[index] for index in indices)
        if value > best_value or (value == best_value and cost < best_cost):
            best_value = value
            best_cost = cost
            retained_indices = indices
    return retained_indices


__all__ = [
    "allocate_receiver_aggregates",
    "common_source_chunk_candidate",
    "receiver_aggregate_indices",
    "receiver_source_chunk_nodes",
    "receiver_source_chunk_schedule",
]
