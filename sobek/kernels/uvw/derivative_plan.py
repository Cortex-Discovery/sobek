from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from sobek.kernels.uvw.spec import ReceiverGroup

_COMMON_SOURCE_MIN_PATHS = 20


@dataclass(frozen=True)
class ReceiverDerivativeGroupChunk:
    group_start: int
    group_end: int
    node_chunk_size: int
    scratch_bytes: int


@dataclass(frozen=True)
class ReceiverDerivativePlan:
    active_dx: bool
    active_dsh: bool
    active_dphi: bool
    active_dA: bool
    required_S: bool
    required_dS: bool
    required_grad_S: bool
    required_dgrad_S: bool
    output_grad_x: bool
    output_grad_sh: bool
    output_grad_phi: bool
    output_grad_A: bool
    chunks: tuple[ReceiverDerivativeGroupChunk, ...]


@lru_cache(maxsize=192)
def receiver_derivative_plan(
    groups: tuple[ReceiverGroup, ...],
    *,
    active_dx: bool,
    active_dsh: bool,
    active_dphi: bool,
    active_dA: bool,
    node_count: int,
    element_size: int,
    scratch_bytes: int,
    common_group_chunk: bool,
    retained_primal_groups: tuple[int, ...] = (),
) -> ReceiverDerivativePlan:
    """Derive receiver state, outputs, and bounded group/node chunking."""

    required_S = active_dA
    required_dS = active_dx or active_dsh or active_dphi
    required_grad_S = (
        active_dx or active_dsh or active_dphi
    )
    required_dgrad_S = active_dA
    output_grad_x = active_dsh or active_dphi or active_dA
    output_grad_sh = active_dx or active_dphi or active_dA
    output_grad_phi = active_dx or active_dsh or active_dA
    output_grad_A = required_dS
    retained_state_count = required_grad_S + required_dgrad_S
    aggregate_state_count = required_S + required_dS

    retained = tuple(
        element_size
        * group.dim_out
        * group.inner
        * retained_state_count
        for group in groups
    )
    retained_primal = set(retained_primal_groups)
    temporary = tuple(
        element_size
        * group.dim_out
        * (
            group.inner
            * (
                aggregate_state_count
                - (required_S and index in retained_primal)
            )
            + 2 * group.out_channels
        )
        for index, group in enumerate(groups)
    )
    complete_bytes_per_node = sum(retained) + max(temporary, default=0)
    path_count = sum(len(group.paths) for group in groups)
    if (
        common_group_chunk
        and path_count >= _COMMON_SOURCE_MIN_PATHS
        and complete_bytes_per_node * node_count > scratch_bytes
    ):
        node_chunk_size = min(
            node_count,
            max(1, scratch_bytes // max(1, complete_bytes_per_node)),
        )
        chunks = [
            ReceiverDerivativeGroupChunk(
                group_start=0,
                group_end=len(groups),
                node_chunk_size=node_chunk_size,
                scratch_bytes=node_chunk_size * complete_bytes_per_node,
            )
        ]
    else:
        chunks = []
        group_start = 0
        while group_start < len(groups):
            group_end = group_start
            retained_bytes_per_node = 0
            temporary_bytes_per_node = 0
            while group_end < len(groups):
                candidate_retained = (
                    retained_bytes_per_node + retained[group_end]
                )
                candidate_temporary = max(
                    temporary_bytes_per_node, temporary[group_end]
                )
                candidate_per_node = (
                    candidate_retained + candidate_temporary
                )
                if (
                    group_end > group_start
                    and candidate_per_node * node_count > scratch_bytes
                ):
                    break
                retained_bytes_per_node = candidate_retained
                temporary_bytes_per_node = candidate_temporary
                group_end += 1
                if candidate_per_node * node_count > scratch_bytes:
                    break
            bytes_per_node = (
                retained_bytes_per_node + temporary_bytes_per_node
            )
            node_chunk_size = min(
                node_count,
                max(1, scratch_bytes // max(1, bytes_per_node)),
            )
            chunks.append(
                ReceiverDerivativeGroupChunk(
                    group_start=group_start,
                    group_end=group_end,
                    node_chunk_size=node_chunk_size,
                    scratch_bytes=node_chunk_size * bytes_per_node,
                )
            )
            group_start = group_end

    return ReceiverDerivativePlan(
        active_dx=active_dx,
        active_dsh=active_dsh,
        active_dphi=active_dphi,
        active_dA=active_dA,
        required_S=required_S,
        required_dS=required_dS,
        required_grad_S=required_grad_S,
        required_dgrad_S=required_dgrad_S,
        output_grad_x=output_grad_x,
        output_grad_sh=output_grad_sh,
        output_grad_phi=output_grad_phi,
        output_grad_A=output_grad_A,
        chunks=tuple(chunks),
    )


__all__ = [
    "ReceiverDerivativeGroupChunk",
    "ReceiverDerivativePlan",
    "receiver_derivative_plan",
]
