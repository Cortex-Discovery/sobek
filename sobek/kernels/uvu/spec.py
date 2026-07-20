"""Typed tied-channel UVU problem metadata and retained-state allocation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from sobek.kernels.config import CodegenConfig
from sobek.nn.tpconv.cg_tables import CGTerm, sparse_cg_table
from sobek.nn.tpconv.tpconvproblem import TPConvProblem


@dataclass(frozen=True, eq=False)
class UVUPath:
    in_start: int
    sh_start: int
    weight_offset: int
    channels: int
    dim_in: int
    inner_offset: int
    path_weight: float
    terms: tuple[CGTerm, ...]


@dataclass(frozen=True, eq=False)
class UVUGroup:
    out_start: int
    channels: int
    dim_out: int
    inner: int
    paths: tuple[UVUPath, ...]


@dataclass(frozen=True, eq=False)
class UVUSpec:
    x_dim: int
    sh_dim: int
    out_dim: int
    phi_dim: int
    weight_numel: int
    connection_mode: str
    groups: tuple[UVUGroup, ...]

@dataclass(frozen=True)
class UVUInputGroup:
    in_start: int
    channels: int
    dim_in: int
    paths: tuple[tuple[int, int], ...]


@lru_cache(maxsize=32)
def lower_uvu_spec(
    problem: TPConvProblem,
    _device: torch.device,
    _dtype: torch.dtype,
) -> UVUSpec:
    if problem.connection_mode != "uvu":
        raise ValueError("UVU generation requires a homogeneous UVU problem.")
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
            if path.mul_in != out_irrep.mul:
                raise ValueError("UVU path channels must match its output group.")
            paths.append(
                UVUPath(
                    in_start=path.in_start,
                    sh_start=path.sh_start,
                    weight_offset=path.weight_offset,
                    channels=path.mul_in,
                    dim_in=2 * path.l_in + 1,
                    inner_offset=inner_offset,
                    path_weight=path.path_weight,
                    terms=sparse_terms[path_index],
                )
            )
            inner_offset += problem.phi_dim * path.mul_in
        if paths:
            groups.append(
                UVUGroup(
                    out_start=out_slice.start,
                    channels=out_irrep.mul,
                    dim_out=out_irrep.ir.dim,
                    inner=inner_offset,
                    paths=tuple(paths),
                )
            )
    return UVUSpec(
        x_dim=problem.node_irreps.dim,
        sh_dim=problem.sh_irreps.dim,
        out_dim=problem.out_irreps.dim,
        phi_dim=problem.phi_dim,
        weight_numel=problem.weight_numel,
        connection_mode=problem.connection_mode,
        groups=tuple(groups),
    )


@lru_cache(maxsize=96)
def uvu_input_groups(spec: UVUSpec) -> tuple[UVUInputGroup, ...]:
    grouped: dict[
        tuple[int, int, int],
        list[tuple[int, int]],
    ] = {}
    for group_index, group in enumerate(spec.groups):
        for path_index, path in enumerate(group.paths):
            key = (path.in_start, path.channels, path.dim_in)
            grouped.setdefault(key, []).append((group_index, path_index))
    return tuple(
        UVUInputGroup(*key, tuple(paths))
        for key, paths in grouped.items()
    )


def allocate_uvu_receiver_aggregates(
    x: Tensor,
    tp_layout: UVUSpec,
    config: CodegenConfig,
) -> tuple[Tensor, ...]:
    spec = tp_layout
    total_numel = x.shape[0] * sum(
        group.dim_out * group.inner for group in spec.groups
    )
    if total_numel * x.element_size() > config.receiver_scratch_bytes:
        return ()
    return tuple(
        x.new_empty((x.shape[0] * group.dim_out, group.inner))
        for group in spec.groups
    )


__all__ = [
    "UVUGroup",
    "UVUInputGroup",
    "UVUPath",
    "UVUSpec",
    "allocate_uvu_receiver_aggregates",
    "lower_uvu_spec",
    "uvu_input_groups",
]
