"""Typed UVW kernel contract lowered directly from :class:`TPConvProblem`."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from sobek.nn.tpconv.cg_tables import CGTerm, sparse_cg_table
from sobek.nn.tpconv.tpconvproblem import TPConvProblem


@dataclass(frozen=True, eq=False)
class ReceiverPath:
    in_start: int
    sh_start: int
    weight_offset: int
    in_channels: int
    dim_in: int
    inner_offset: int
    path_weight: float
    terms: tuple[CGTerm, ...]


@dataclass(frozen=True, eq=False)
class ReceiverGroup:
    out_start: int
    out_channels: int
    dim_out: int
    inner: int
    paths: tuple[ReceiverPath, ...]


@dataclass(frozen=True, eq=False)
class UVWSpec:
    x_dim: int
    sh_dim: int
    out_dim: int
    phi_dim: int
    weight_numel: int
    connection_mode: str
    groups: tuple[ReceiverGroup, ...]

@lru_cache(maxsize=32)
def lower_uvw_spec(
    problem: TPConvProblem,
    _device: torch.device,
    _dtype: torch.dtype,
) -> UVWSpec:
    if problem.connection_mode != "uvw":
        raise ValueError("UVW generation requires a UVW problem.")
    sparse_terms = tuple(
        sparse_cg_table(path.l_in, path.l_sh, path.l_out).as_terms()
        for path in problem.paths
    )
    groups = []
    for out_index, (out_irrep, out_slice) in enumerate(
        zip(problem.out_irreps, problem.out_irreps.slices())
    ):
        paths = []
        inner_offset = 0
        for path_index, path in enumerate(problem.paths):
            if path.i_out != out_index:
                continue
            paths.append(
                ReceiverPath(
                    in_start=path.in_start,
                    sh_start=path.sh_start,
                    weight_offset=path.weight_offset,
                    in_channels=path.mul_in,
                    dim_in=2 * path.l_in + 1,
                    inner_offset=inner_offset,
                    path_weight=path.path_weight,
                    terms=sparse_terms[path_index],
                )
            )
            inner_offset += problem.phi_dim * path.mul_in
        groups.append(
            ReceiverGroup(
                out_start=out_slice.start,
                out_channels=out_irrep.mul,
                dim_out=out_irrep.ir.dim,
                inner=inner_offset,
                paths=tuple(paths),
            )
        )
    return UVWSpec(
        x_dim=problem.node_irreps.dim,
        sh_dim=problem.sh_irreps.dim,
        out_dim=problem.out_irreps.dim,
        phi_dim=problem.phi_dim,
        weight_numel=problem.weight_numel,
        connection_mode=problem.connection_mode,
        groups=tuple(groups),
    )


@dataclass(frozen=True)
class SourceInputGroup:
    in_start: int
    in_channels: int
    dim_in: int
    paths: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class SourceInputShape:
    """Arithmetic and live-state descriptors for one source input sector."""

    in_channels: int
    angular_matrix_entries: int
    angular_output_states: int


@dataclass(frozen=True)
class UVWShape:
    """Small immutable summary of one static UVW contract."""

    group_count: int
    path_count: int
    input_multiplicities: frozenset[int]
    angular_matrix_entries: int
    angular_output_states: int
    source_inputs: tuple[SourceInputShape, ...]


@lru_cache(maxsize=96)
def source_input_groups(
    groups: tuple[ReceiverGroup, ...],
    group_start: int = 0,
    group_end: int | None = None,
) -> tuple[SourceInputGroup, ...]:
    if group_end is None:
        group_end = len(groups)
    grouped: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for group_index in range(group_start, group_end):
        group = groups[group_index]
        for path_index, path in enumerate(group.paths):
            key = (path.in_start, path.in_channels, path.dim_in)
            grouped.setdefault(key, []).append((group_index, path_index))
    return tuple(
        SourceInputGroup(*key, tuple(paths))
        for key, paths in grouped.items()
    )


@lru_cache(maxsize=96)
def uvw_shape(groups: tuple[ReceiverGroup, ...]) -> UVWShape:
    inputs = source_input_groups(groups)
    input_shapes = []
    for input_group in inputs:
        matrix_entries = 0
        output_states = 0
        for group_index, path_index in input_group.paths:
            path = groups[group_index].paths[path_index]
            matrix_entries += len(
                {(term.m_out, term.m_in) for term in path.terms}
            )
            output_states += len({term.m_out for term in path.terms})
        input_shapes.append(
            SourceInputShape(
                in_channels=input_group.in_channels,
                angular_matrix_entries=matrix_entries,
                angular_output_states=output_states,
            )
        )
    return UVWShape(
        group_count=len(groups),
        path_count=sum(len(group.paths) for group in groups),
        input_multiplicities=frozenset(
            group.in_channels for group in inputs
        ),
        angular_matrix_entries=sum(
            input_shape.angular_matrix_entries
            for input_shape in input_shapes
        ),
        angular_output_states=sum(
            input_shape.angular_output_states
            for input_shape in input_shapes
        ),
        source_inputs=tuple(input_shapes),
    )


__all__ = [
    "lower_uvw_spec",
    "ReceiverGroup",
    "ReceiverPath",
    "source_input_groups",
    "SourceInputGroup",
    "SourceInputShape",
    "uvw_shape",
    "UVWShape",
    "UVWSpec",
]
