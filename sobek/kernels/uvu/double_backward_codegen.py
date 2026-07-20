"""Emit UVU directional kernels used to compose double backward."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from sobek.kernels.uvu.spec import (
    UVUGroup,
    UVUInputGroup,
    UVUPath,
    UVUSpec,
    uvu_input_groups,
)
from sobek.kernels.codegen.source import (
    cuda_float,
    cuda_translation_unit,
    feature_index,
    render_cuda_template,
)
from sobek.nn.tpconv.cg_tables import CGTerm
from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig


_TEMPLATE_PACKAGE = "sobek.kernels.uvu"


@dataclass(frozen=True)
class _DirectionalForwardGroup:
    group_indices: tuple[int, ...]
    kernel_name: str
    path_start: int = 0
    path_end: int | None = None
    accumulate: bool = False


@dataclass(frozen=True)
class _DirectionalSourceInputPlan:
    input_group: UVUInputGroup
    path_batch_widths: tuple[int, ...]


@dataclass(frozen=True)
class _DoubleBackwardPlan:
    directional_forward_groups: tuple[_DirectionalForwardGroup, ...]
    source_inputs: tuple[_DirectionalSourceInputPlan, ...]
    edge_width: int
    edge_path_batch_widths: tuple[tuple[int, ...], ...]
    grad_a_group_batches: tuple[tuple[int, ...], ...]
    embedding_tile: int
    vectorize_phi: bool
    scratch_bytes: int


def _consecutive_batches(item_count: int, width: int) -> tuple[int, ...]:
    return (width,) * (item_count // width) + (
        (item_count % width,) if item_count % width else ()
    )


def _edge_path_batches(group: UVUGroup) -> tuple[int, ...]:
    widths = []
    path_index = 0
    while path_index < len(group.paths):
        path = group.paths[path_index]
        paired = (
            path_index + 1 < len(group.paths)
            and group.paths[path_index + 1].in_start == path.in_start
        )
        width = 2 if paired else 1
        widths.append(width)
        path_index += width
    return tuple(widths)


@lru_cache(maxsize=96)
def _resolve_double_backward_plan(
    spec: UVUSpec,
    config: CodegenConfig,
) -> _DoubleBackwardPlan:
    group_count = len(spec.groups)
    max_dim_out = max(group.dim_out for group in spec.groups)
    indices = tuple(range(group_count))
    leading_width = min(
        1 if max_dim_out >= 7 else 2,
        group_count,
    )
    forward_batches = (indices[:leading_width],) + tuple(
        (index,) for index in indices[leading_width:]
    )
    forward_groups = []
    for index, group_indices in enumerate(forward_batches):
        kernel_name = (
            "fused"
            if len(group_indices) == group_count
            else f"sector_{index}"
        )
        if len(group_indices) == 1 and max_dim_out >= 7:
            path_count = len(spec.groups[group_indices[0]].paths)
            path_batch = min(4, path_count)
            for part, path_start in enumerate(
                range(0, path_count, path_batch)
            ):
                forward_groups.append(
                    _DirectionalForwardGroup(
                        group_indices=group_indices,
                        kernel_name=f"{kernel_name}_part_{part}",
                        path_start=path_start,
                        path_end=min(path_start + path_batch, path_count),
                        accumulate=part > 0,
                    )
                )
        else:
            forward_groups.append(
                _DirectionalForwardGroup(group_indices, kernel_name)
            )
    return _DoubleBackwardPlan(
        directional_forward_groups=tuple(forward_groups),
        source_inputs=tuple(
            _DirectionalSourceInputPlan(
                input_group,
                _consecutive_batches(len(input_group.paths), 2),
            )
            for input_group in uvu_input_groups(spec)
        ),
        edge_width=16 if max_dim_out >= 5 else 32,
        edge_path_batch_widths=tuple(
            _edge_path_batches(group) for group in spec.groups
        ),
        grad_a_group_batches=tuple(
            indices[start : start + 2]
            for start in range(0, group_count, 2)
        ),
        embedding_tile=min(8, spec.phi_dim),
        vectorize_phi=spec.phi_dim % 4 == 0,
        scratch_bytes=config.receiver_scratch_bytes,
    )


def _directional_kernel(
    spec: UVUSpec,
    groups: tuple[tuple[int, UVUGroup], ...],
    kernel_name: str,
    path_start: int,
    path_end: int | None,
    accumulate: bool,
) -> str:
    channels = groups[0][1].channels
    channel_tiles = (channels + 31) // 32
    path_blocks = []
    for group_index, group in groups:
        for path in group.paths[path_start:path_end]:
            radial = []
            for emb in range(spec.phi_dim):
                weight_index = (
                    f"{emb * spec.weight_numel + path.weight_offset} + channel"
                )
                phi_index = f"edge * {spec.phi_dim} + {emb}"
                radial.append(
                    f"        radial += phi[{phi_index}] * "
                    f"radial_linear[{weight_index}];"
                )
                radial.append(
                    f"        if (active_dphi) d_radial += d_phi[{phi_index}] "
                    f"* radial_linear[{weight_index}];"
                )
                radial.append(
                    f"        if (active_da) d_radial += phi[{phi_index}] * "
                    f"d_radial_linear[{weight_index}];"
                )
            coupled_declarations = "\n".join(
                f"        float coupled_{m_out} = 0.0f;\n"
                f"        float d_coupled_{m_out} = 0.0f;"
                for m_out in range(group.dim_out)
            )
            angular = []
            for term in path.terms:
                coefficient = cuda_float(
                    path.path_weight * term.coefficient
                )
                x_index = feature_index(
                    "src",
                    spec.x_dim,
                    path.in_start,
                    path.channels,
                    term.m_in,
                    "channel",
                )
                sh_index = f"edge * {spec.sh_dim} + {path.sh_start + term.m_sh}"
                angular.append(
                    f"        coupled_{term.m_out} += x[{x_index}] * "
                    f"sh[{sh_index}] * {coefficient};"
                )
                angular.append(
                    f"        if (active_dx) d_coupled_{term.m_out} += "
                    f"d_x[{x_index}] * sh[{sh_index}] * {coefficient};"
                )
                angular.append(
                    f"        if (active_dsh) d_coupled_{term.m_out} += "
                    f"x[{x_index}] * d_sh[{sh_index}] * {coefficient};"
                )
            updates = "\n".join(
                f"        value_{group_index}_{m_out} += "
                f"radial * d_coupled_{m_out} + "
                f"d_radial * coupled_{m_out};"
                for m_out in range(group.dim_out)
            )
            path_blocks.append(
                render_cuda_template(
                    _TEMPLATE_PACKAGE,
                    "templates/double_backward_forward_path.cu.in",
                    RADIAL_UPDATES="\n".join(radial),
                    COUPLED_DECLARATIONS=coupled_declarations,
                    ANGULAR_UPDATES="\n".join(angular),
                    OUTPUT_UPDATES=updates,
                ).rstrip()
            )
    value_declarations = "\n".join(
        f"      float value_{group_index}_{m_out} = 0.0f;"
        for group_index, group in groups
        for m_out in range(group.dim_out)
    )
    stores = "\n".join(
        f"      out[{feature_index('node', spec.out_dim, group.out_start, group.channels, m_out, 'channel')}] "
        f"{'+=' if accumulate else '='} value_{group_index}_{m_out};"
        for group_index, group in groups
        for m_out in range(group.dim_out)
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_forward.cu.in",
        KERNEL_NAME=kernel_name,
        CHANNEL_TILES=channel_tiles,
        CHANNELS=channels,
        VALUE_DECLARATIONS=value_declarations,
        PATH_BLOCKS="\n".join(path_blocks),
        STORES=stores,
    )


@lru_cache(maxsize=96)
def _generate_uvu_directional_forward_cuda(
    spec: UVUSpec,
    policy: _DoubleBackwardPlan,
) -> str:
    kernels = []
    launchers = []
    for forward_group in policy.directional_forward_groups:
        groups = tuple(
            (group_index, spec.groups[group_index])
            for group_index in forward_group.group_indices
        )
        kernels.append(
            _directional_kernel(
                spec,
                groups,
                forward_group.kernel_name,
                forward_group.path_start,
                forward_group.path_end,
                forward_group.accumulate,
            )
        )
        launchers.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_forward_launch.cu.in",
                KERNEL_NAME=(
                    f"sobek_uvu_directional_{forward_group.kernel_name}"
                ),
            ).rstrip()
        )
    launcher = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_forward_launcher.cu.in",
        OUT_DIM=spec.out_dim,
        KERNEL_LAUNCHES="\n".join(launchers),
    )
    return cuda_translation_unit(tuple(kernels), launcher)


def _directional_source_path_updates(
    spec: UVUSpec,
    group: UVUGroup,
    path: UVUPath,
    suffix: str,
) -> str:
    updates = []
    for term in path.terms:
        grad_out_index = feature_index(
            "receiver",
            spec.out_dim,
            group.out_start,
            group.channels,
            term.m_out,
            "channel",
        )
        sh_index = f"edge * {spec.sh_dim} + {path.sh_start + term.m_sh}"
        coefficient = cuda_float(path.path_weight * term.coefficient)
        updates.extend(
            (
                f"        float angular_tangent_{term.m_in}_"
                f"{term.m_sh}_{term.m_out} = d_radial{suffix} * "
                f"sh[{sh_index}];",
                f"        if (active_dsh) angular_tangent_"
                f"{term.m_in}_{term.m_sh}_{term.m_out} += radial{suffix} * "
                f"d_sh[{sh_index}];",
                f"        acc_{term.m_in} += grad_out["
                f"{grad_out_index}] * angular_tangent_{term.m_in}_"
                f"{term.m_sh}_{term.m_out} * {coefficient};",
            )
        )
    return "\n".join(updates)


def _directional_backward_source_kernel(
    spec: UVUSpec,
    policy: _DoubleBackwardPlan,
) -> str:
    input_blocks = []
    tile_start = 0
    for source_policy in policy.source_inputs:
        input_group = source_policy.input_group
        channel_tiles = (input_group.channels + 31) // 32
        path_blocks = []
        path_index = 0
        for batch_width in source_policy.path_batch_widths:
            if batch_width == 2:
                first_group_index, first_path_index = (
                    input_group.paths[path_index]
                )
                second_group_index, second_path_index = (
                    input_group.paths[path_index + 1]
                )
                first_group = spec.groups[first_group_index]
                first_path = first_group.paths[first_path_index]
                second_group = spec.groups[second_group_index]
                second_path = second_group.paths[second_path_index]
                path_blocks.append(
                    render_cuda_template(
                        _TEMPLATE_PACKAGE,
                        "templates/double_backward_source_paired_path.cu.in",
                        RADIAL_UPDATES=_directional_edge_paired_radial(
                            spec, (first_path, second_path)
                        ),
                        FIRST_PATH_UPDATES=_directional_source_path_updates(
                            spec, first_group, first_path, "_0"
                        ),
                        SECOND_PATH_UPDATES=_directional_source_path_updates(
                            spec, second_group, second_path, "_1"
                        ),
                    ).rstrip()
                )
            else:
                group_index, local_path_index = input_group.paths[path_index]
                group = spec.groups[group_index]
                path = group.paths[local_path_index]
                path_blocks.append(
                    render_cuda_template(
                        _TEMPLATE_PACKAGE,
                        "templates/double_backward_source_path.cu.in",
                        RADIAL_UPDATES=_directional_edge_radial(
                            spec, path, ""
                        ),
                        PATH_UPDATES=_directional_source_path_updates(
                            spec, group, path, ""
                        ),
                    ).rstrip()
                )
            path_index += batch_width
        stores = "\n".join(
            f"      grad_x[{feature_index('node', spec.x_dim, input_group.in_start, input_group.channels, m_in, 'channel')}] = acc_{m_in};"
            for m_in in range(input_group.dim_in)
        )
        input_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_source_input.cu.in",
                TILE_START=tile_start,
                TILE_END=tile_start + channel_tiles,
                CHANNELS=input_group.channels,
                ACCUMULATORS="\n".join(
                    f"      float acc_{m_in} = 0.0f;"
                    for m_in in range(input_group.dim_in)
                ),
                PATH_BLOCKS="\n".join(path_blocks),
                STORES=stores,
            ).rstrip()
        )
        tile_start += channel_tiles
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_source.cu.in",
        INPUT_TILES=tile_start,
        INPUT_BLOCKS="\n".join(input_blocks),
    )


def _directional_edge_radial(
    spec: UVUSpec,
    path: UVUPath,
    suffix: str,
) -> str:
    updates = []
    for emb in range(spec.phi_dim):
        phi_index = f"edge * {spec.phi_dim} + {emb}"
        weight_index = (
            f"{emb * spec.weight_numel + path.weight_offset} + channel"
        )
        updates.extend(
            (
                f"      radial{suffix} += phi[{phi_index}] * "
                f"radial_linear[{weight_index}];",
                f"      if (active_dphi) d_radial{suffix} += d_phi["
                f"{phi_index}] * radial_linear[{weight_index}];",
                f"      if (active_da) d_radial{suffix} += phi[{phi_index}] "
                f"* d_radial_linear[{weight_index}];",
            )
        )
    return "\n".join(updates)


def _directional_edge_phi_updates(
    spec: UVUSpec,
    path: UVUPath,
    suffix: str,
) -> str:
    return "\n".join(
        f"      grad_phi_values[{emb}] += d_grad_radial{suffix} * "
        f"radial_linear[{emb * spec.weight_numel + path.weight_offset} + channel];\n"
        f"      if (active_da) grad_phi_values[{emb}] += "
        f"grad_radial{suffix} * d_radial_linear["
        f"{emb * spec.weight_numel + path.weight_offset} + channel];"
        for emb in range(spec.phi_dim)
    )


def _directional_edge_paired_radial(
    spec: UVUSpec,
    paths: tuple[UVUPath, UVUPath],
) -> str:
    updates = []
    for emb in range(spec.phi_dim):
        phi_index = f"edge * {spec.phi_dim} + {emb}"
        first_weight_index = (
            f"{emb * spec.weight_numel + paths[0].weight_offset} + channel"
        )
        second_weight_index = (
            f"{emb * spec.weight_numel + paths[1].weight_offset} + channel"
        )
        updates.extend(
            (
                f"      const float phi_value_{emb} = phi[{phi_index}];",
                f"      const float radial_weight_0_{emb} = "
                f"radial_linear[{first_weight_index}];",
                f"      const float radial_weight_1_{emb} = "
                f"radial_linear[{second_weight_index}];",
                f"      radial_0 += phi_value_{emb} * radial_weight_0_{emb};",
                f"      radial_1 += phi_value_{emb} * radial_weight_1_{emb};",
                f"      if (active_dphi) {{\n"
                f"        const float d_phi_value_{emb} = d_phi[{phi_index}];\n"
                f"        d_radial_0 += d_phi_value_{emb} * "
                f"radial_weight_0_{emb};\n"
                f"        d_radial_1 += d_phi_value_{emb} * "
                f"radial_weight_1_{emb};\n"
                f"      }}",
                f"      if (active_da) d_radial_0 += phi_value_{emb} * "
                f"d_radial_linear[{first_weight_index}];",
                f"      if (active_da) d_radial_1 += phi_value_{emb} * "
                f"d_radial_linear[{second_weight_index}];",
            )
        )
    return "\n".join(updates)


def _directional_edge_single_path(
    spec: UVUSpec,
    group: UVUGroup,
    path: UVUPath,
    edge_width: int,
) -> str:
    term_updates = []
    for term in path.terms:
        coefficient = cuda_float(path.path_weight * term.coefficient)
        grad_out_index = feature_index(
            "receiver",
            spec.out_dim,
            group.out_start,
            group.channels,
            term.m_out,
            "channel",
        )
        x_index = feature_index(
            "src",
            spec.x_dim,
            path.in_start,
            path.channels,
            term.m_in,
            "channel",
        )
        sh_index = f"edge * {spec.sh_dim} + {path.sh_start + term.m_sh}"
        term_updates.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_edge_term.cu.in",
                GRAD_OUT_INDEX=grad_out_index,
                COEFFICIENT=coefficient,
                X_INDEX=x_index,
                SH_INDEX=sh_index,
                SH_COMPONENT=path.sh_start + term.m_sh,
            ).rstrip()
        )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_edge_path.cu.in",
        CHANNELS=path.channels,
        EDGE_WIDTH=edge_width,
        RADIAL_UPDATES=_directional_edge_radial(spec, path, ""),
        TERM_UPDATES="\n".join(term_updates),
        PHI_UPDATES=_directional_edge_phi_updates(spec, path, ""),
    ).rstrip()


def _directional_edge_paired_paths(
    spec: UVUSpec,
    group: UVUGroup,
    paths: tuple[UVUPath, UVUPath],
    edge_width: int,
) -> str:
    terms_by_pair: dict[
        tuple[int, int], list[tuple[int, UVUPath, CGTerm]]
    ] = {}
    for path_index, path in enumerate(paths):
        for term in path.terms:
            terms_by_pair.setdefault((term.m_in, term.m_out), []).append(
                (path_index, path, term)
            )
    term_updates = []
    for (m_in, m_out), occurrences in terms_by_pair.items():
        grad_out_index = feature_index(
            "receiver",
            spec.out_dim,
            group.out_start,
            group.channels,
            m_out,
            "channel",
        )
        x_index = feature_index(
            "src",
            spec.x_dim,
            paths[0].in_start,
            paths[0].channels,
            m_in,
            "channel",
        )
        occurrence_updates = []
        for path_index, path, term in occurrences:
            coefficient = cuda_float(path.path_weight * term.coefficient)
            sh_index = (
                f"edge * {spec.sh_dim} + {path.sh_start + term.m_sh}"
            )
            occurrence_updates.append(
                render_cuda_template(
                    _TEMPLATE_PACKAGE,
                    "templates/double_backward_edge_pair_occurrence.cu.in",
                    PATH_INDEX=path_index,
                    COEFFICIENT=coefficient,
                    SH_INDEX=sh_index,
                    SH_COMPONENT=path.sh_start + term.m_sh,
                ).rstrip()
            )
        term_updates.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_edge_pair_term.cu.in",
                GRAD_OUT_INDEX=grad_out_index,
                X_INDEX=x_index,
                OCCURRENCE_UPDATES="\n".join(occurrence_updates),
            ).rstrip()
        )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_edge_paired_paths.cu.in",
        CHANNELS=paths[0].channels,
        EDGE_WIDTH=edge_width,
        RADIAL_UPDATES=_directional_edge_paired_radial(spec, paths),
        TERM_UPDATES="\n".join(term_updates),
        FIRST_PHI_UPDATES=_directional_edge_phi_updates(
            spec, paths[0], "_0"
        ),
        SECOND_PHI_UPDATES=_directional_edge_phi_updates(
            spec, paths[1], "_1"
        ),
    ).rstrip()


def _directional_backward_edge_kernel(
    spec: UVUSpec,
    policy: _DoubleBackwardPlan,
) -> str:
    edge_width = policy.edge_width
    edges_per_warp = 32 // edge_width
    path_blocks = []
    for group, batch_widths in zip(
        spec.groups, policy.edge_path_batch_widths
    ):
        path_index = 0
        for batch_width in batch_widths:
            path = group.paths[path_index]
            if batch_width == 2:
                path_blocks.append(
                    _directional_edge_paired_paths(
                        spec,
                        group,
                        (path, group.paths[path_index + 1]),
                        edge_width,
                    )
                )
            else:
                path_blocks.append(
                    _directional_edge_single_path(
                        spec,
                        group,
                        path,
                        edge_width,
                    )
                )
            path_index += batch_width
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_edge.cu.in",
        EDGE_MASK=edge_width - 1,
        EDGE_WIDTH=edge_width,
        EDGES_PER_WARP=edges_per_warp,
        SH_DIM=spec.sh_dim,
        PHI_DIM=spec.phi_dim,
        PATH_BLOCKS="\n".join(path_blocks),
        REDUCTION_START=edge_width // 2,
    )


def _directional_aggregate_kernel(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
    policy: _DoubleBackwardPlan,
) -> str:
    embedding_tile = policy.embedding_tile
    embedding_tiles = (spec.phi_dim + embedding_tile - 1) // embedding_tile
    channel_tiles = (group.channels + 31) // 32
    path_blocks = []
    for path_index, path in enumerate(group.paths):
        declarations = "\n".join(
            (
                *(
                    f"      float value_{local_emb} = 0.0f;"
                    for local_emb in range(embedding_tile)
                ),
                *(
                    f"      const float grad_out_{m_out} = grad_out["
                    f"{feature_index('node', spec.out_dim, group.out_start, group.channels, m_out, 'channel')}];"
                    for m_out in range(group.dim_out)
                ),
            )
        )
        coupled_declarations = "\n".join(
            f"        float coupled_{m_out} = 0.0f;\n"
            f"        float d_coupled_{m_out} = 0.0f;"
            for m_out in range(group.dim_out)
        )
        angular = []
        for term in path.terms:
            coefficient = cuda_float(path.path_weight * term.coefficient)
            x_index = feature_index(
                "src",
                spec.x_dim,
                path.in_start,
                path.channels,
                term.m_in,
                "channel",
            )
            sh_index = f"edge * {spec.sh_dim} + {path.sh_start + term.m_sh}"
            angular.extend(
                (
                    f"        coupled_{term.m_out} += x[{x_index}] * "
                    f"sh[{sh_index}] * {coefficient};",
                    f"        if (active_dx) d_coupled_{term.m_out} += "
                    f"d_x[{x_index}] * sh[{sh_index}] * {coefficient};",
                    f"        if (active_dsh) d_coupled_{term.m_out} += "
                    f"x[{x_index}] * d_sh[{sh_index}] * {coefficient};",
                )
            )
        vectorized_phi = policy.vectorize_phi
        phi_loads = (
            _directional_aggregate_phi_loads(spec, embedding_tile)
            if vectorized_phi
            else ""
        )
        phi_values = (
            _vector_phi_values("phi", embedding_tile)
            if vectorized_phi
            else tuple(
                f"phi[edge * {spec.phi_dim} + embedding_tile * "
                f"{embedding_tile} + {local_emb}]"
                for local_emb in range(embedding_tile)
            )
        )
        d_phi_values = (
            _vector_phi_values("d_phi", embedding_tile)
            if vectorized_phi
            else tuple(
                f"d_phi[edge * {spec.phi_dim} + embedding_tile * "
                f"{embedding_tile} + {local_emb}]"
                for local_emb in range(embedding_tile)
            )
        )
        output_contraction = "\n".join(
            (
                "        float coupled_out = 0.0f;",
                "        float d_coupled_out = 0.0f;",
                *(
                    f"        coupled_out += grad_out_{m_out} * "
                    f"coupled_{m_out};\n"
                    f"        d_coupled_out += grad_out_{m_out} * "
                    f"d_coupled_{m_out};"
                    for m_out in range(group.dim_out)
                ),
            )
        )
        updates = "\n".join(
            f"        if (embedding_tile * {embedding_tile} + "
            f"{local_emb} < {spec.phi_dim}) value_{local_emb} += "
            f"{phi_values[local_emb]} * d_coupled_out + "
            f"(active_dphi ? {d_phi_values[local_emb]} * "
            f"coupled_out : 0.0f);"
            for local_emb in range(embedding_tile)
        )
        stores = "\n".join(
            f"      if (embedding_tile * {embedding_tile} + {local_emb} "
            f"< {spec.phi_dim}) aggregate[local_node * {group.inner} + "
            f"{path.inner_offset} + (embedding_tile * {embedding_tile} + "
            f"{local_emb}) * {path.channels} + channel] = "
            f"value_{local_emb};"
            for local_emb in range(embedding_tile)
        )
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_aggregate_path.cu.in",
                PATH_INDEX=path_index,
                CHANNELS=path.channels,
                VALUE_DECLARATIONS=declarations,
                COUPLED_DECLARATIONS=coupled_declarations,
                ANGULAR_UPDATES="\n".join(angular),
                OUTPUT_CONTRACTION=output_contraction,
                PHI_LOADS=phi_loads,
                VALUE_UPDATES=updates,
                STORES=stores,
            ).rstrip()
        )
    work_per_node = len(group.paths) * embedding_tiles * channel_tiles
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_aggregate.cu.in",
        GROUP_INDEX=group_index,
        WORK_PER_NODE=work_per_node,
        CHANNEL_TILES=channel_tiles,
        EMBEDDING_TILES=embedding_tiles,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _directional_aggregate_phi_loads(
    spec: UVUSpec,
    embedding_tile: int,
) -> str:
    loads = []
    for vector in range(embedding_tile // 4):
        offset = 4 * vector
        predicate = (
            f"embedding_tile * {embedding_tile} + {offset} < "
            f"{spec.phi_dim}"
        )
        for name in ("phi", "d_phi"):
            if spec.phi_dim % embedding_tile and offset >= 4:
                loads.append(
                    f"        const float4 {name}_vector_{vector} = "
                    f"{predicate} ? reinterpret_cast<const float4*>("
                    f"{name} + edge * {spec.phi_dim} + embedding_tile * "
                    f"{embedding_tile})[{vector}] : make_float4(0.0f, "
                    f"0.0f, 0.0f, 0.0f);"
                )
            else:
                loads.append(
                    f"        const float4 {name}_vector_{vector} = "
                    f"reinterpret_cast<const float4*>({name} + edge * "
                    f"{spec.phi_dim} + embedding_tile * "
                    f"{embedding_tile})[{vector}];"
                )
    return "\n".join(loads)


def _vector_phi_values(name: str, embedding_tile: int) -> tuple[str, ...]:
    return tuple(
        f"{name}_vector_{vector}.{component}"
        for vector in range(embedding_tile // 4)
        for component in ("x", "y", "z", "w")
    )


def _paired_directional_aggregate_kernel(
    spec: UVUSpec,
    first_group: UVUGroup,
    first_index: int,
    second_group: UVUGroup,
    second_index: int,
    policy: _DoubleBackwardPlan,
) -> str:
    embedding_tile = policy.embedding_tile
    embedding_tiles = (spec.phi_dim + embedding_tile - 1) // embedding_tile
    channel_tiles = (first_group.channels + 31) // 32
    path_count = max(len(first_group.paths), len(second_group.paths))
    unit_blocks = []
    for path_index in range(path_count):
        entries = tuple(
            (group_index, group, group.paths[path_index])
            for group_index, group in (
                (first_index, first_group),
                (second_index, second_group),
            )
            if path_index < len(group.paths)
        )
        declarations = "\n".join(
            (
                *(
                    f"      float value_{group_index}_{local_emb} = 0.0f;"
                    for group_index, _, _ in entries
                    for local_emb in range(embedding_tile)
                ),
                *(
                    f"      const float grad_out_{group_index}_{m_out} = "
                    f"grad_out[{feature_index('node', spec.out_dim, group.out_start, group.channels, m_out, 'channel')}];"
                    for group_index, group, _ in entries
                    for m_out in range(group.dim_out)
                ),
            )
        )
        vectorized_phi = policy.vectorize_phi
        phi_loads = (
            _directional_aggregate_phi_loads(spec, embedding_tile)
            if vectorized_phi
            else ""
        )
        phi_values = (
            _vector_phi_values("phi", embedding_tile)
            if vectorized_phi
            else tuple(
                f"phi[edge * {spec.phi_dim} + embedding_tile * "
                f"{embedding_tile} + {local_emb}]"
                for local_emb in range(embedding_tile)
            )
        )
        d_phi_values = (
            _vector_phi_values("d_phi", embedding_tile)
            if vectorized_phi
            else tuple(
                f"d_phi[edge * {spec.phi_dim} + embedding_tile * "
                f"{embedding_tile} + {local_emb}]"
                for local_emb in range(embedding_tile)
            )
        )
        path_blocks = []
        for group_index, group, path in entries:
            coupled_declarations = "\n".join(
                f"        float coupled_{group_index}_{m_out} = 0.0f;\n"
                f"        float d_coupled_{group_index}_{m_out} = 0.0f;"
                for m_out in range(group.dim_out)
            )
            angular = []
            for term in path.terms:
                coefficient = cuda_float(path.path_weight * term.coefficient)
                x_index = feature_index(
                    "src",
                    spec.x_dim,
                    path.in_start,
                    path.channels,
                    term.m_in,
                    "channel",
                )
                sh_index = (
                    f"edge * {spec.sh_dim} + {path.sh_start + term.m_sh}"
                )
                angular.extend(
                    (
                        f"        coupled_{group_index}_{term.m_out} += "
                        f"x[{x_index}] * sh[{sh_index}] * {coefficient};",
                        f"        if (active_dx) "
                        f"d_coupled_{group_index}_{term.m_out} += "
                        f"d_x[{x_index}] * sh[{sh_index}] * {coefficient};",
                        f"        if (active_dsh) "
                        f"d_coupled_{group_index}_{term.m_out} += "
                        f"x[{x_index}] * d_sh[{sh_index}] * {coefficient};",
                    )
                )
            output_contraction = "\n".join(
                (
                    f"        float coupled_out_{group_index} = 0.0f;",
                    f"        float d_coupled_out_{group_index} = 0.0f;",
                    *(
                        f"        coupled_out_{group_index} += "
                        f"grad_out_{group_index}_{m_out} * "
                        f"coupled_{group_index}_{m_out};\n"
                        f"        d_coupled_out_{group_index} += "
                        f"grad_out_{group_index}_{m_out} * "
                        f"d_coupled_{group_index}_{m_out};"
                        for m_out in range(group.dim_out)
                    ),
                )
            )
            updates = "\n".join(
                f"        if (embedding_tile * {embedding_tile} + "
                f"{local_emb} < {spec.phi_dim}) "
                f"value_{group_index}_{local_emb} += "
                f"{phi_values[local_emb]} * "
                f"d_coupled_out_{group_index} + "
                f"(active_dphi ? {d_phi_values[local_emb]} * "
                f"coupled_out_{group_index} : 0.0f);"
                for local_emb in range(embedding_tile)
            )
            path_blocks.append(
                "\n".join(
                    (
                        coupled_declarations,
                        "\n".join(angular),
                        output_contraction,
                        updates,
                    )
                )
            )
        stores = "\n".join(
            f"      if (embedding_tile * {embedding_tile} + "
            f"{local_emb} < {spec.phi_dim}) "
            f"aggregate_{group_index}[local_node * {group.inner} + "
            f"{path.inner_offset} + (embedding_tile * {embedding_tile} + "
            f"{local_emb}) * {path.channels} + channel] = "
            f"value_{group_index}_{local_emb};"
            for group_index, group, path in entries
            for local_emb in range(embedding_tile)
        )
        unit_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_paired_aggregate_path.cu.in",
                PATH_INDEX=path_index,
                CHANNELS=first_group.channels,
                VALUE_DECLARATIONS=declarations,
                PHI_LOADS=phi_loads,
                PATH_BLOCKS="\n".join(path_blocks),
                STORES=stores,
            ).rstrip()
        )
    work_per_node = path_count * embedding_tiles * channel_tiles
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_paired_aggregate.cu.in",
        FIRST_INDEX=first_index,
        SECOND_INDEX=second_index,
        WORK_PER_NODE=work_per_node,
        CHANNEL_TILES=channel_tiles,
        EMBEDDING_TILES=embedding_tiles,
        PATH_BLOCKS="\n".join(unit_blocks),
    )


def _directional_grad_a_path_blocks(
    spec: UVUSpec,
    group: UVUGroup,
    aggregate: str,
    work_start: int,
) -> tuple[str, int]:
    path_blocks = []
    for path in group.paths:
        channel_tiles = (path.channels + 31) // 32
        work_count = spec.phi_dim * channel_tiles
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_grad_a_path.cu.in",
                WORK_START=work_start,
                WORK_END=work_start + work_count,
                CHANNEL_TILES=channel_tiles,
                CHANNELS=path.channels,
                AGGREGATE=aggregate,
                GROUP_INNER=group.inner,
                INNER_OFFSET=path.inner_offset,
                WEIGHT_NUMEL=spec.weight_numel,
                WEIGHT_OFFSET=path.weight_offset,
            ).rstrip()
        )
        work_start += work_count
    return "\n".join(path_blocks), work_start


def _directional_grad_a_kernel(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
) -> str:
    path_blocks, work_count = _directional_grad_a_path_blocks(
        spec, group, "aggregate", 0
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_grad_a.cu.in",
        GROUP_INDEX=group_index,
        WORK_COUNT=work_count,
        PATH_BLOCKS=path_blocks,
    )


def _paired_directional_grad_a_kernel(
    spec: UVUSpec,
    first_group: UVUGroup,
    first_index: int,
    second_group: UVUGroup,
    second_index: int,
) -> str:
    first_blocks, work_count = _directional_grad_a_path_blocks(
        spec, first_group, "aggregate_first", 0
    )
    second_blocks, work_count = _directional_grad_a_path_blocks(
        spec, second_group, "aggregate_second", work_count
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_paired_grad_a.cu.in",
        FIRST_INDEX=first_index,
        SECOND_INDEX=second_index,
        WORK_COUNT=work_count,
        PATH_BLOCKS=f"{first_blocks}\n{second_blocks}",
    )


def _directional_grad_a_launcher(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
    scratch_bytes: int,
) -> str:
    bytes_per_node = 4 * group.inner
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_grad_a_launch.cu.in",
        SCRATCH_BYTES=scratch_bytes,
        BYTES_PER_NODE=bytes_per_node,
        GROUP_INNER=group.inner,
        GROUP_INDEX=group_index,
    )


def _paired_directional_grad_a_launcher(
    spec: UVUSpec,
    first_group: UVUGroup,
    first_index: int,
    second_group: UVUGroup,
    second_index: int,
    scratch_bytes: int,
) -> str:
    bytes_per_node = 4 * (first_group.inner + second_group.inner)
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_paired_grad_a_launch.cu.in",
        SCRATCH_BYTES=scratch_bytes,
        BYTES_PER_NODE=bytes_per_node,
        FIRST_INDEX=first_index,
        FIRST_INNER=first_group.inner,
        SECOND_INDEX=second_index,
        SECOND_INNER=second_group.inner,
    )


@lru_cache(maxsize=96)
def _generate_uvu_directional_backward_cuda(
    spec: UVUSpec,
    policy: _DoubleBackwardPlan,
) -> str:
    kernels = [
        _directional_backward_source_kernel(spec, policy),
        _directional_backward_edge_kernel(spec, policy),
    ]
    grad_a_launchers = []
    for group_batch in policy.grad_a_group_batches:
        if len(group_batch) == 2:
            first_index, second_index = group_batch
            first_group = spec.groups[first_index]
            second_group = spec.groups[second_index]
            kernels.append(
                _paired_directional_aggregate_kernel(
                    spec,
                    first_group,
                    first_index,
                    second_group,
                    second_index,
                    policy,
                )
            )
            kernels.append(
                _paired_directional_grad_a_kernel(
                    spec,
                    first_group,
                    first_index,
                    second_group,
                    second_index,
                )
            )
            grad_a_launchers.append(
                _paired_directional_grad_a_launcher(
                    spec,
                    first_group,
                    first_index,
                    second_group,
                    second_index,
                    policy.scratch_bytes,
                )
            )
        else:
            group_index = group_batch[0]
            group = spec.groups[group_index]
            kernels.append(
                _directional_grad_a_kernel(spec, group, group_index)
            )
            kernels.append(
                _directional_aggregate_kernel(
                    spec, group, group_index, policy
                )
            )
            grad_a_launchers.append(
                _directional_grad_a_launcher(
                    spec,
                    group,
                    group_index,
                    policy.scratch_bytes,
                )
            )
    launcher = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_launcher.cu.in",
        GRAD_A_LAUNCHES="\n".join(grad_a_launchers),
    )
    return cuda_translation_unit(tuple(kernels), launcher)


def generate_uvu_directional_forward_cuda(
    tp_layout: UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> str:
    spec = tp_layout
    policy = _resolve_double_backward_plan(spec, config)
    return _generate_uvu_directional_forward_cuda(spec, policy)


def generate_uvu_directional_backward_cuda(
    tp_layout: UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> str:
    spec = tp_layout
    policy = _resolve_double_backward_plan(spec, config)
    return _generate_uvu_directional_backward_cuda(spec, policy)


__all__ = [
    "generate_uvu_directional_backward_cuda",
    "generate_uvu_directional_forward_cuda",
]
