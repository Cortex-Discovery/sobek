"""Emit UVW receiver-native double-backward CUDA source."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

from sobek.kernels.uvw.source_codegen import (
    LaunchGeometry,
    SourceArchitecture,
)
from sobek.kernels.uvw.derivative_plan import (
    ReceiverDerivativePlan,
)
from sobek.kernels.codegen.source import (
    cuda_float,
    cuda_translation_unit,
    feature_index,
    indent_cuda,
    render_cuda_template,
)
from sobek.kernels.uvw.spec import (
    ReceiverGroup,
    SourceInputGroup,
    UVWSpec,
    source_input_groups,
    uvw_shape,
)


_TEMPLATE_PACKAGE = "sobek.kernels.uvw"


DoubleBackwardSourceExecutor = Literal["warp", "subwarp"]


@dataclass(frozen=True)
class _DoubleBackwardSourceInputPlan:
    input_group: SourceInputGroup
    channel_tile: int
    edge_width: int
    executor: DoubleBackwardSourceExecutor
    embedding_unroll: int
    path_batch_widths: tuple[int, ...]


@dataclass(frozen=True)
class _DoubleBackwardSourceRangePlan:
    group_start: int
    group_end: int
    source_inputs: tuple[_DoubleBackwardSourceInputPlan, ...]


@dataclass(frozen=True)
class _DoubleBackwardPlan:
    derivative_plan: ReceiverDerivativePlan
    vectorize_receiver_phi: bool
    adjoint_state_layout: Literal["separate", "interleaved"]
    vectorize_adjoint_pairs: bool
    pair_source_paths: bool
    edge_widths: tuple[int, ...]
    source_ranges: tuple[_DoubleBackwardSourceRangePlan, ...]
    source_launch: LaunchGeometry

    @property
    def fuse_adjoint_state(self) -> bool:
        return self.adjoint_state_layout != "separate"

    @property
    def interleave_adjoint_elements(self) -> bool:
        return self.adjoint_state_layout == "interleaved"


def _resolve_source_input_plan(
    groups: tuple[ReceiverGroup, ...],
    input_group: SourceInputGroup,
    low_dim_tile: int,
    source_subwarp: bool,
    pair_source_paths: bool,
) -> _DoubleBackwardSourceInputPlan:
    channel_tile = min(
        input_group.in_channels,
        SourceArchitecture.channel_tile(input_group.dim_in, low_dim_tile),
    )
    edge_width = (
        8 if source_subwarp and channel_tile in (4, 8, 16) else 32
    )
    widths = []
    path_start = 0
    while path_start < len(input_group.paths):
        group_index, _ = input_group.paths[path_start]
        group = groups[group_index]
        pairable = (
            pair_source_paths
            and path_start + 1 < len(input_group.paths)
            and input_group.paths[path_start + 1][0] == group_index
            and (
                (group.dim_out == 3 and len(group.paths) >= 6)
                or (group.dim_out >= 5 and input_group.in_channels >= 32)
            )
        )
        width = 2 if pairable else 1
        widths.append(width)
        path_start += width
    return _DoubleBackwardSourceInputPlan(
        input_group=input_group,
        channel_tile=channel_tile,
        edge_width=edge_width,
        executor="subwarp" if edge_width < 32 else "warp",
        embedding_unroll=(
            4 if source_subwarp and input_group.dim_in <= 3 else 1
        ),
        path_batch_widths=tuple(widths),
    )


@lru_cache(maxsize=96)
def _resolve_double_backward_plan(
    groups: tuple[ReceiverGroup, ...],
    phi_dim: int,
    derivative_plan: ReceiverDerivativePlan,
) -> _DoubleBackwardPlan:
    architecture = SourceArchitecture.resolve(groups, phi_dim)
    fused_adjoint = (
        derivative_plan.required_S
        and derivative_plan.required_dS
        and derivative_plan.required_grad_S
        and derivative_plan.required_dgrad_S
    )
    adjoint_layout = "interleaved" if fused_adjoint else "separate"
    source_subwarp = architecture.double_backward_uses_subwarps
    low_dim_tile = (
        architecture.low_dim_channel_tile if source_subwarp else 4
    )
    if derivative_plan.required_S and derivative_plan.required_dS:
        low_dim_tile //= 2
    complete_fixed_sh_l2 = (
        not derivative_plan.active_dsh
        and derivative_plan.active_dx
        and len(groups) == 3
    )
    pair_source_paths = (
        derivative_plan.output_grad_x
        and derivative_plan.active_dA
        and derivative_plan.active_dphi
        and (derivative_plan.active_dsh or complete_fixed_sh_l2)
        and uvw_shape(groups).path_count >= 10
    )
    source_ranges = tuple(
        _DoubleBackwardSourceRangePlan(
            group_start,
            group_end,
            tuple(
                _resolve_source_input_plan(
                    groups,
                    input_group,
                    low_dim_tile,
                    source_subwarp,
                    pair_source_paths,
                )
                for input_group in source_input_groups(
                    groups, group_start, group_end
                )
            ),
        )
        for group_start in range(len(groups))
        for group_end in range(group_start + 1, len(groups) + 1)
    )
    input_channels = {
        input_group.in_channels
        for input_group in source_input_groups(groups)
    }
    if not architecture.double_backward_uses_subwarps:
        source_launch = LaunchGeometry(4, 256)
    elif len(input_channels) > 1 and max(input_channels) >= 128:
        source_launch = LaunchGeometry(8, 256)
    elif architecture.subwarp_max_dim == 3:
        source_launch = LaunchGeometry(8, 128)
    else:
        source_launch = LaunchGeometry(4, 256)
    return _DoubleBackwardPlan(
        derivative_plan=replace(derivative_plan, chunks=()),
        vectorize_receiver_phi=phi_dim % 4 == 0,
        adjoint_state_layout=adjoint_layout,
        vectorize_adjoint_pairs=(
            adjoint_layout == "interleaved" and len(input_channels) == 1
        ),
        pair_source_paths=pair_source_paths,
        edge_widths=tuple(
            16 if any(group.dim_out >= 5 for group in groups) else 32
            for _ in groups
        ),
        source_ranges=source_ranges,
        source_launch=source_launch,
    )


def _aggregate_kernel(
    group: ReceiverGroup,
    group_index: int,
    plan: ReceiverDerivativePlan,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    vectorize_phi: bool,
    variant_suffix: str = "",
) -> str:
    total_inputs = sum(path.in_channels for path in group.paths)
    path_blocks = []
    input_start = 0
    for path in group.paths:
        coupled = []
        d_coupled = []
        for term in path.terms:
            coefficient = cuda_float(path.path_weight * term.coefficient)
            x_index = feature_index(
                "src",
                x_dim,
                path.in_start,
                path.in_channels,
                term.m_in,
                "input",
            )
            sh_index = f"edge * {sh_dim} + {path.sh_start + term.m_sh}"
            predicate = f"m_out == {term.m_out}"
            if plan.required_S or plan.active_dphi:
                coupled.append(
                    f"        if ({predicate}) coupled += x[{x_index}] * "
                    f"sh[{sh_index}] * {coefficient};"
                )
            directional_terms = []
            if plan.active_dx:
                directional_terms.append(
                    f"d_x[{x_index}] * sh[{sh_index}]"
                )
            if plan.active_dsh:
                directional_terms.append(
                    f"x[{x_index}] * d_sh[{sh_index}]"
                )
            if directional_terms:
                d_coupled.append(
                    f"        if ({predicate}) d_coupled += "
                    f"({' + '.join(directional_terms)}) * {coefficient};"
                )
        declarations = []
        if plan.required_S:
            declarations.append(f"      float values[{phi_dim}] = {{0.0f}};")
        if plan.required_dS:
            declarations.append(f"      float d_values[{phi_dim}] = {{0.0f}};")
        edge_lines = []
        if plan.required_S or plan.active_dphi:
            edge_lines.append("        float coupled = 0.0f;")
        if plan.active_dx or plan.active_dsh:
            edge_lines.append("        float d_coupled = 0.0f;")
        edge_lines.extend(coupled)
        edge_lines.extend(d_coupled)
        if vectorize_phi and phi_dim % 4 == 0:
            for vector in range(phi_dim // 4):
                edge_lines.append(
                    f"        const float4 phi_vector_{vector} = "
                    f"reinterpret_cast<const float4*>(phi + edge * "
                    f"{phi_dim})[{vector}];"
                )
                if plan.active_dphi:
                    edge_lines.append(
                        f"        const float4 dphi_vector_{vector} = "
                        f"reinterpret_cast<const float4*>(d_phi + edge * "
                        f"{phi_dim})[{vector}];"
                    )
                for lane, component in enumerate(("x", "y", "z", "w")):
                    emb = vector * 4 + lane
                    if plan.required_S:
                        edge_lines.append(
                            f"        values[{emb}] += phi_vector_{vector}."
                            f"{component} * coupled;"
                        )
                    if plan.required_dS:
                        terms = []
                        if plan.active_dx or plan.active_dsh:
                            terms.append(
                                f"phi_vector_{vector}.{component} * "
                                f"d_coupled"
                            )
                        if plan.active_dphi:
                            terms.append(
                                f"dphi_vector_{vector}.{component} * coupled"
                            )
                        edge_lines.append(
                            f"        d_values[{emb}] += "
                            f"{' + '.join(terms)};"
                        )
        else:
            for emb in range(phi_dim):
                if plan.required_S:
                    edge_lines.append(
                        f"        values[{emb}] += phi[edge * {phi_dim} + "
                        f"{emb}] * coupled;"
                    )
                if plan.required_dS:
                    terms = []
                    if plan.active_dx or plan.active_dsh:
                        terms.append(
                            f"phi[edge * {phi_dim} + {emb}] * d_coupled"
                        )
                    if plan.active_dphi:
                        terms.append(
                            f"d_phi[edge * {phi_dim} + {emb}] * coupled"
                        )
                    edge_lines.append(
                        f"        d_values[{emb}] += {' + '.join(terms)};"
                    )
        stores = []
        if plan.required_S:
            stores.append(
                f"        S[(local_node * {group.dim_out} + m_out) * "
                f"{group.inner} + {path.inner_offset} + emb * "
                f"{path.in_channels} + input] = values[emb];"
            )
        if plan.required_dS:
            stores.append(
                f"        dS[(local_node * {group.dim_out} + m_out) * "
                f"{group.inner} + {path.inner_offset} + emb * "
                f"{path.in_channels} + input] = d_values[emb];"
            )
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_aggregate_path.cu.in",
                INPUT_START=input_start,
                INPUT_END=input_start + path.in_channels,
                DECLARATIONS="\n".join(declarations),
                EDGE_LINES="\n".join(edge_lines),
                PHI_DIM=phi_dim,
                STORES="\n".join(stores),
            ).rstrip()
        )
        input_start += path.in_channels
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_aggregate.cu.in",
        GROUP_INDEX=group_index,
        VARIANT_SUFFIX=variant_suffix,
        WORK_PER_NODE=group.dim_out * total_inputs,
        TOTAL_INPUTS=total_inputs,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _grouped_aggregate_kernel(
    group: ReceiverGroup,
    group_index: int,
    plan: ReceiverDerivativePlan,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    vectorize_phi: bool,
    m_outs: tuple[int, ...],
    variant_suffix: str = "",
) -> str:
    total_inputs = sum(path.in_channels for path in group.paths)
    path_blocks = []
    input_start = 0
    for path in group.paths:
        coupled_declarations = []
        coupled_updates = []
        directional_declarations = []
        directional_updates = []
        for m_out in m_outs:
            if plan.required_S or plan.active_dphi:
                coupled_declarations.append(
                    f"        float coupled_{m_out} = 0.0f;"
                )
            if plan.active_dx or plan.active_dsh:
                directional_declarations.append(
                    f"        float d_coupled_{m_out} = 0.0f;"
                )
            for term in path.terms:
                if term.m_out != m_out:
                    continue
                coefficient = cuda_float(
                    path.path_weight * term.coefficient
                )
                x_index = feature_index(
                    "src",
                    x_dim,
                    path.in_start,
                    path.in_channels,
                    term.m_in,
                    "input",
                )
                sh_index = f"edge * {sh_dim} + {path.sh_start + term.m_sh}"
                if plan.required_S or plan.active_dphi:
                    coupled_updates.append(
                        f"        coupled_{m_out} += x[{x_index}] * "
                        f"sh[{sh_index}] * {coefficient};"
                    )
                directional_terms = []
                if plan.active_dx:
                    directional_terms.append(
                        f"d_x[{x_index}] * sh[{sh_index}]"
                    )
                if plan.active_dsh:
                    directional_terms.append(
                        f"x[{x_index}] * d_sh[{sh_index}]"
                    )
                if directional_terms:
                    directional_updates.append(
                        f"        d_coupled_{m_out} += "
                        f"({' + '.join(directional_terms)}) * {coefficient};"
                    )

        declarations = []
        if plan.required_S:
            declarations.extend(
                f"      float values_{m_out}[{phi_dim}] = {{0.0f}};"
                for m_out in m_outs
            )
        if plan.required_dS:
            declarations.extend(
                f"      float d_values_{m_out}[{phi_dim}] = {{0.0f}};"
                for m_out in m_outs
            )
        edge_updates = []
        if vectorize_phi and phi_dim % 4 == 0:
            for vector in range(phi_dim // 4):
                edge_updates.append(
                    f"        const float4 phi_vector_{vector} = "
                    f"reinterpret_cast<const float4*>(phi + edge * "
                    f"{phi_dim})[{vector}];"
                )
                if plan.active_dphi:
                    edge_updates.append(
                        f"        const float4 dphi_vector_{vector} = "
                        f"reinterpret_cast<const float4*>(d_phi + edge * "
                        f"{phi_dim})[{vector}];"
                    )
                for lane, component in enumerate(("x", "y", "z", "w")):
                    emb = vector * 4 + lane
                    for m_out in m_outs:
                        if plan.required_S:
                            edge_updates.append(
                                f"        values_{m_out}[{emb}] += "
                                f"phi_vector_{vector}.{component} * "
                                f"coupled_{m_out};"
                            )
                        if plan.required_dS:
                            terms = []
                            if plan.active_dx or plan.active_dsh:
                                terms.append(
                                    f"phi_vector_{vector}.{component} * "
                                    f"d_coupled_{m_out}"
                                )
                            if plan.active_dphi:
                                terms.append(
                                    f"dphi_vector_{vector}.{component} * "
                                    f"coupled_{m_out}"
                                )
                            edge_updates.append(
                                f"        d_values_{m_out}[{emb}] += "
                                f"{' + '.join(terms)};"
                            )
        else:
            for emb in range(phi_dim):
                for m_out in m_outs:
                    if plan.required_S:
                        edge_updates.append(
                            f"        values_{m_out}[{emb}] += "
                            f"phi[edge * {phi_dim} + {emb}] * "
                            f"coupled_{m_out};"
                        )
                    if plan.required_dS:
                        terms = []
                        if plan.active_dx or plan.active_dsh:
                            terms.append(
                                f"phi[edge * {phi_dim} + {emb}] * "
                                f"d_coupled_{m_out}"
                            )
                        if plan.active_dphi:
                            terms.append(
                                f"d_phi[edge * {phi_dim} + {emb}] * "
                                f"coupled_{m_out}"
                            )
                        edge_updates.append(
                            f"        d_values_{m_out}[{emb}] += "
                            f"{' + '.join(terms)};"
                        )
        stores = []
        for m_out in m_outs:
            if plan.required_S:
                stores.append(
                    f"        S[(local_node * {group.dim_out} + {m_out}) * "
                    f"{group.inner} + {path.inner_offset} + emb * "
                    f"{path.in_channels} + input] = values_{m_out}[emb];"
                )
            if plan.required_dS:
                stores.append(
                    f"        dS[(local_node * {group.dim_out} + {m_out}) * "
                    f"{group.inner} + {path.inner_offset} + emb * "
                    f"{path.in_channels} + input] = d_values_{m_out}[emb];"
                )
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_grouped_aggregate_path.cu.in",
                INPUT_START=input_start,
                INPUT_END=input_start + path.in_channels,
                DECLARATIONS="\n".join(declarations),
                COUPLED_DECLARATIONS="\n".join(coupled_declarations),
                DIRECTIONAL_DECLARATIONS="\n".join(
                    directional_declarations
                ),
                COUPLED_UPDATES="\n".join(coupled_updates),
                DIRECTIONAL_UPDATES="\n".join(directional_updates),
                EDGE_UPDATES="\n".join(edge_updates),
                PHI_DIM=phi_dim,
                STORES="\n".join(stores),
            ).rstrip()
        )
        input_start += path.in_channels
    suffix = "_".join(str(m_out) for m_out in m_outs)
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_grouped_aggregate.cu.in",
        GROUP_INDEX=group_index,
        SUFFIX=suffix,
        VARIANT_SUFFIX=variant_suffix,
        TOTAL_INPUTS=total_inputs,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _edge_kernel(
    group: ReceiverGroup,
    group_index: int,
    plan: ReceiverDerivativePlan,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    edge_width: int = 32,
    fuse_adjoint_state: bool = False,
    interleave_adjoint_elements: bool = False,
) -> str:
    state_row_stride = group.inner * (2 if fuse_adjoint_state else 1)
    edge_groups = 32 // edge_width
    path_blocks = []
    matrix_builds = []
    angular_offset = 0
    for path_index, path in enumerate(group.paths):
        matrix_terms: dict[tuple[int, int], list[str]] = {}
        for term in path.terms:
            coefficient = cuda_float(path.path_weight * term.coefficient)
            matrix_terms.setdefault((term.m_out, term.m_in), []).append(
                f"sh_path_{path_index}[{term.m_sh}] * {coefficient}"
            )
        matrix_entries = tuple(sorted(matrix_terms))
        primal_indices = {
            key: angular_offset + index
            for index, key in enumerate(matrix_entries)
        }
        angular_offset += len(matrix_entries)
        directional_indices = {
            key: angular_offset + index
            for index, key in enumerate(matrix_entries)
        }
        if plan.output_grad_phi:
            builds = []
            if plan.active_dA or plan.active_dx:
                builds.extend(
                    f"    if (edge_lane == "
                    f"{primal_indices[key] % edge_width}) "
                    f"angular[{primal_indices[key]}] = "
                    f"{' + '.join(matrix_terms[key])};"
                    for key in matrix_entries
                )
            if plan.active_dsh:
                for key in matrix_entries:
                    directional_terms = []
                    for term in path.terms:
                        if (term.m_out, term.m_in) == key:
                            directional_terms.append(
                                f"d_sh_path_{path_index}[{term.m_sh}] * "
                                f"{cuda_float(path.path_weight * term.coefficient)}"
                            )
                    builds.append(
                        f"    if (edge_lane == "
                        f"{directional_indices[key] % edge_width}) "
                        f"angular[{directional_indices[key]}] = "
                        f"{' + '.join(directional_terms)};"
                    )
            matrix_builds.append(
                f"    const float* sh_path_{path_index} = "
                f"sh_edge + {path.sh_start};\n"
                f"    const float* d_sh_path_{path_index} = "
                f"d_sh_edge + {path.sh_start};\n"
                + "\n".join(builds)
            )
        angular_offset += len(matrix_entries)
        x_values = "\n".join(
            f"      const float x_{path_index}_{m_in} = x_edge["
            f"{path.in_start + m_in * path.in_channels} + input];"
            for m_in in range(path.dim_in)
        )
        dx_values = (
            "\n".join(
                f"      const float dx_{path_index}_{m_in} = d_x_edge["
                f"{path.in_start + m_in * path.in_channels} + input];"
                for m_in in range(path.dim_in)
            )
            if plan.active_dx
            else ""
        )
        primal_values = []
        directional_values = []
        if plan.output_grad_phi:
            for m_out in range(group.dim_out):
                if plan.active_dA:
                    primal_values.append(
                        f"      const float u_{path_index}_{m_out} = "
                        + " + ".join(
                            f"angular[{primal_indices[m_out, m_in]}] * "
                            f"x_{path_index}_{m_in}"
                            for m_in in range(path.dim_in)
                            if (m_out, m_in) in primal_indices
                        )
                        + ";"
                    )
                directional_terms = []
                if plan.active_dx:
                    directional_terms.extend(
                        f"angular[{primal_indices[m_out, m_in]}] * "
                        f"dx_{path_index}_{m_in}"
                        for m_in in range(path.dim_in)
                        if (m_out, m_in) in primal_indices
                    )
                if plan.active_dsh:
                    directional_terms.extend(
                        f"angular[{directional_indices[m_out, m_in]}] * "
                        f"x_{path_index}_{m_in}"
                        for m_in in range(path.dim_in)
                        if (m_out, m_in) in directional_indices
                    )
                if directional_terms:
                    directional_values.append(
                        f"      const float du_{path_index}_{m_out} = "
                        f"{' + '.join(directional_terms)};"
                    )
        q_entries = matrix_entries if plan.output_grad_sh else ()
        q_declarations = "\n".join(
            f"      float q_{path_index}_{m_out}_{m_in} = 0.0f;"
            for m_out, m_in in q_entries
        )
        embedding_updates = []
        for m_out in range(group.dim_out):
            inner_index = (
                f"{path.inner_offset} + emb * {path.in_channels} + input"
            )
            state_index = (
                f"(local_node * {group.dim_out} + {m_out}) * "
                f"{state_row_stride} + "
                + (
                    f"2 * ({inner_index})"
                    if interleave_adjoint_elements
                    else inner_index
                )
            )
            if interleave_adjoint_elements:
                adjoint_name = f"adjoint_{path_index}_{m_out}"
                embedding_updates.append(
                    f"        const float2 {adjoint_name} = "
                    f"*reinterpret_cast<const float2*>(grad_S + "
                    f"{state_index});"
                )
                grad_state = f"{adjoint_name}.x"
                dgrad_state = f"{adjoint_name}.y"
            else:
                grad_state = f"grad_S[{state_index}]"
                dgrad_state = f"dgrad_S[{state_index}]"
            if plan.output_grad_phi:
                terms = []
                if plan.active_dA:
                    terms.append(
                        f"{dgrad_state} * u_{path_index}_{m_out}"
                    )
                if plan.active_dx or plan.active_dsh:
                    terms.append(
                        f"{grad_state} * du_{path_index}_{m_out}"
                    )
                embedding_updates.append(
                    f"        grad_phi_values[emb] += {' + '.join(terms)};"
                )
            if plan.output_grad_sh:
                for entry_m_out, m_in in q_entries:
                    if entry_m_out != m_out:
                        continue
                    terms = []
                    if plan.active_dA:
                        terms.append(
                            f"{dgrad_state} * phi_value * "
                            f"x_{path_index}_{m_in}"
                        )
                    if plan.active_dx:
                        terms.append(
                            f"{grad_state} * phi_value * "
                            f"dx_{path_index}_{m_in}"
                        )
                    if plan.active_dphi:
                        terms.append(
                            f"{grad_state} * dphi_value * "
                            f"x_{path_index}_{m_in}"
                        )
                    embedding_updates.append(
                        f"        q_{path_index}_{m_out}_{m_in} += "
                        f"{' + '.join(terms)};"
                    )
        dphi_value = (
            "        const float dphi_value = d_phi_edge[emb];"
            if plan.active_dphi
            else ""
        )
        grad_sh_updates = (
            "\n".join(
                f"      grad_sh_values[{path.sh_start + term.m_sh}] += "
                f"q_{path_index}_{term.m_out}_{term.m_in} * "
                f"{cuda_float(path.path_weight * term.coefficient)};"
                for term in path.terms
            )
            if plan.output_grad_sh
            else ""
        )
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_edge_path.cu.in",
                IN_CHANNELS=path.in_channels,
                EDGE_WIDTH=edge_width,
                X_VALUES=x_values,
                DX_VALUES=dx_values,
                PRIMAL_VALUES="\n".join(primal_values),
                DIRECTIONAL_VALUES="\n".join(directional_values),
                Q_DECLARATIONS=q_declarations,
                PHI_DIM=phi_dim,
                DPHI_VALUE=dphi_value,
                EMBEDDING_UPDATES="\n".join(embedding_updates),
                GRAD_SH_UPDATES=grad_sh_updates,
            ).rstrip()
        )
    phi_declaration = (
        f"    float grad_phi_values[{phi_dim}] = {{0.0f}};"
        if plan.output_grad_phi
        else ""
    )
    sh_declaration = (
        f"    float grad_sh_values[{sh_dim}] = {{0.0f}};"
        if plan.output_grad_sh
        else ""
    )
    phi_reduce = (
        f"""      #pragma unroll
      for (int emb = 0; emb < {phi_dim}; ++emb)
        grad_phi_values[emb] += __shfl_down_sync(
            subgroup_mask, grad_phi_values[emb], offset, {edge_width});"""
        if plan.output_grad_phi
        else ""
    )
    sh_reduce = (
        f"""      #pragma unroll
      for (int component = 0; component < {sh_dim}; ++component)
        grad_sh_values[component] += __shfl_down_sync(
            subgroup_mask, grad_sh_values[component], offset, {edge_width});"""
        if plan.output_grad_sh
        else ""
    )
    phi_store = (
        f"""      #pragma unroll
      for (int emb = 0; emb < {phi_dim}; ++emb)
        grad_phi[edge * {phi_dim} + emb] += grad_phi_values[emb];"""
        if plan.output_grad_phi
        else ""
    )
    sh_store = (
        f"""      #pragma unroll
      for (int component = 0; component < {sh_dim}; ++component)
        grad_sh[edge * {sh_dim} + component] += grad_sh_values[component];"""
        if plan.output_grad_sh
        else ""
    )
    shared_angular = (
        f"__shared__ float angular_storage[{8 * edge_groups}]"
        f"[{max(1, angular_offset)}];"
        if plan.output_grad_phi
        else ""
    )
    angular_pointer = (
        f"    float* angular = angular_storage[warp * {edge_groups} "
        "+ edge_group];"
        if plan.output_grad_phi
        else ""
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_edge.cu.in",
        GROUP_INDEX=group_index,
        EDGE_MASK=edge_width - 1,
        EDGE_WIDTH=edge_width,
        SUBGROUP_MASK=(
            "0xffffffffu"
            if edge_width == 32
            else "0xffffu << (edge_group * 16)"
        ),
        SHARED_ANGULAR=indent_cuda(shared_angular, 2),
        EDGE_GROUPS=edge_groups,
        X_DIM=x_dim,
        SH_DIM=sh_dim,
        PHI_DIM=phi_dim,
        ANGULAR_POINTER=angular_pointer,
        PHI_DECLARATION=phi_declaration,
        SH_DECLARATION=sh_declaration,
        MATRIX_BUILDS="\n".join(matrix_builds),
        PATH_BLOCKS="\n".join(path_blocks),
        REDUCTION_START=edge_width // 2,
        PHI_REDUCE=phi_reduce,
        SH_REDUCE=sh_reduce,
        PHI_STORE=phi_store,
        SH_STORE=sh_store,
    )


def _source_kernel(
    groups: tuple[ReceiverGroup, ...],
    range_policy: _DoubleBackwardSourceRangePlan,
    policy: _DoubleBackwardPlan,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
) -> str:
    plan = policy.derivative_plan
    group_start = range_policy.group_start
    group_end = range_policy.group_end
    input_warp_count = sum(
        (
            input_policy.input_group.in_channels
            + input_policy.channel_tile
            - 1
        )
        // input_policy.channel_tile
        for input_policy in range_policy.source_inputs
    )
    prefix_elements = {}
    prefix = "0"
    for group_index in range(group_start, group_end):
        prefix = f"(({prefix} + 3) & -4LL)"
        prefix_elements[group_index] = prefix
        group = groups[group_index]
        elements_per_node = group.dim_out * group.inner * (
            2 if policy.fuse_adjoint_state else 1
        )
        prefix = f"({prefix} + node_count * {elements_per_node})"
    input_blocks = []
    warp_start = 0
    for input_policy in range_policy.source_inputs:
        input_group = input_policy.input_group
        in_start = input_group.in_start
        in_channels = input_group.in_channels
        dim_in = input_group.dim_in
        paths = input_group.paths
        channel_tile = input_policy.channel_tile
        edge_width = input_policy.edge_width
        channel_subtile = channel_tile // (32 // edge_width)
        embedding_unroll = input_policy.embedding_unroll
        path_specs = []
        for group_index, path_index in paths:
            group = groups[group_index]
            path = group.paths[path_index]
            matrix_terms: dict[tuple[int, int], list[str]] = {}
            directional_matrix_terms: dict[tuple[int, int], list[str]] = {}
            for term in path.terms:
                coefficient = cuda_float(path.path_weight * term.coefficient)
                key = (term.m_out, term.m_in)
                matrix_terms.setdefault(key, []).append(
                    f"sh_edge[{path.sh_start + term.m_sh}] * {coefficient}"
                )
                if plan.active_dsh:
                    directional_matrix_terms.setdefault(key, []).append(
                        f"d_sh_edge[{path.sh_start + term.m_sh}] * "
                        f"{coefficient}"
                    )
            matrix_values = "\n".join(
                f"      const float angular_{group_index}_{path_index}_"
                f"{m_out}_{m_in} = {' + '.join(terms)};"
                for (m_out, m_in), terms in sorted(matrix_terms.items())
            )
            directional_matrix_values = "\n".join(
                f"      const float dangular_{group_index}_{path_index}_"
                f"{m_out}_{m_in} = {' + '.join(terms)};"
                for (m_out, m_in), terms in sorted(
                    directional_matrix_terms.items()
                )
            )
            m_outs = tuple(sorted({m_out for m_out, _ in matrix_terms}))
            path_tag = f"{group_index}_{path_index}"
            h_declarations = "\n".join(
                f"      float h_{path_tag}_{channel}_{m_out} = 0.0f;"
                for channel in range(channel_subtile)
                for m_out in m_outs
            )
            dh_declarations = (
                "\n".join(
                    f"      float dh_{path_tag}_{channel}_{m_out} = 0.0f;"
                    for channel in range(channel_subtile)
                    for m_out in m_outs
                )
                if plan.active_dsh
                else ""
            )
            embedding_updates = []
            vector_adjoint_loads = []
            use_vector_adjoint_pairs = (
                policy.vectorize_adjoint_pairs
                and policy.interleave_adjoint_elements
                and channel_subtile >= 2
                and channel_subtile % 2 == 0
                and in_channels % channel_tile == 0
            )
            for channel in range(channel_subtile):
                inner_index = (
                    f"{path.inner_offset} + emb * {path.in_channels} + "
                    f"input_base + {channel}"
                )
                state_row_stride = group.inner * (
                    2 if policy.fuse_adjoint_state else 1
                )
                state_base = (
                    f"{prefix_elements[group_index]} + "
                    f"local_receiver * "
                    f"{group.dim_out * state_row_stride} + "
                    + (
                        f"2 * ({inner_index})"
                        if policy.interleave_adjoint_elements
                        else inner_index
                    )
                )
                channel_updates = []
                for m_out in m_outs:
                    grad_state_index = (
                        f"{state_base} + {m_out * state_row_stride}"
                    )
                    dgrad_state_index = (
                        f"{grad_state_index}"
                        + (
                            f" + {group.inner}"
                            if policy.fuse_adjoint_state
                            else ""
                        )
                    )
                    if policy.interleave_adjoint_elements:
                        if use_vector_adjoint_pairs:
                            pair_channel = channel - channel % 2
                            adjoint_name = (
                                f"adjoint_pair_{path_tag}_{pair_channel}_"
                                f"{m_out}"
                            )
                            if channel % 2 == 0:
                                vector_adjoint_loads.append(
                                    f"        const float4 {adjoint_name} = "
                                    f"*reinterpret_cast<const float4*>("
                                    f"grad_S + {grad_state_index});"
                                )
                                grad_component = "x"
                                dgrad_component = "y"
                            else:
                                grad_component = "z"
                                dgrad_component = "w"
                            grad_state = (
                                f"{adjoint_name}.{grad_component}"
                            )
                            dgrad_state = (
                                f"{adjoint_name}.{dgrad_component}"
                            )
                        else:
                            adjoint_name = (
                                f"adjoint_{path_tag}_{channel}_{m_out}"
                            )
                            channel_updates.append(
                                f"          const float2 {adjoint_name} = "
                                f"*reinterpret_cast<const float2*>(grad_S + "
                                f"{grad_state_index});"
                            )
                            grad_state = f"{adjoint_name}.x"
                            dgrad_state = f"{adjoint_name}.y"
                    else:
                        grad_state = f"grad_S[{grad_state_index}]"
                        dgrad_state = f"dgrad_S[{dgrad_state_index}]"
                    h_terms = []
                    if plan.active_dA:
                        h_terms.append(
                            f"{dgrad_state} * phi_value"
                        )
                    if plan.active_dphi:
                        h_terms.append(
                            f"{grad_state} * dphi_value"
                        )
                    if h_terms:
                        channel_updates.append(
                            f"          h_{path_tag}_{channel}_{m_out} += "
                            f"{' + '.join(h_terms)};"
                        )
                    if plan.active_dsh:
                        channel_updates.append(
                            f"          dh_{path_tag}_{channel}_{m_out} += "
                            f"{grad_state} * phi_value;"
                        )
                embedding_updates.append(
                    f"        if (input_base + {channel} < {in_channels}) {{\n"
                    + "\n".join(channel_updates)
                    + "\n        }"
                )
            angular_updates = []
            for channel in range(channel_subtile):
                updates = []
                for m_in in range(dim_in):
                    terms = []
                    for m_out in m_outs:
                        if (m_out, m_in) not in matrix_terms:
                            continue
                        terms.append(
                            f"h_{path_tag}_{channel}_{m_out} * "
                            f"angular_{group_index}_{path_index}_"
                            f"{m_out}_{m_in}"
                        )
                        if plan.active_dsh:
                            terms.append(
                                f"dh_{path_tag}_{channel}_{m_out} * "
                                f"dangular_{group_index}_{path_index}_"
                                f"{m_out}_{m_in}"
                            )
                    updates.append(
                        f"        acc_{channel}_{m_in} += "
                        f"{' + '.join(terms)};"
                    )
                angular_updates.append(
                    f"      if (input_base + {channel} < {in_channels}) {{\n"
                    + "\n".join(updates)
                    + "\n      }"
                )
            dphi_load = (
                f"        const float dphi_value = "
                f"d_phi_edge[emb];"
                if plan.active_dphi
                else ""
            )
            path_specs.append(
                (
                    matrix_values,
                    directional_matrix_values,
                    h_declarations,
                    dh_declarations,
                    "\n".join(vector_adjoint_loads + embedding_updates),
                    "\n".join(angular_updates),
                    dphi_load,
                )
            )
        path_batches = []
        path_start = 0
        for width in input_policy.path_batch_widths:
            path_batches.append(path_specs[path_start : path_start + width])
            path_start += width
        path_blocks = []
        for path_batch in path_batches:
            path_blocks.append(
                render_cuda_template(
                    _TEMPLATE_PACKAGE,
                    "templates/double_backward_source_path.cu.in",
                    MATRIX_VALUES="\n".join(
                        spec[0] for spec in path_batch
                    ),
                    DIRECTIONAL_MATRIX_VALUES="\n".join(
                        spec[1] for spec in path_batch
                    ),
                    H_DECLARATIONS="\n".join(
                        spec[2] for spec in path_batch
                    ),
                    DH_DECLARATIONS="\n".join(
                        spec[3] for spec in path_batch
                    ),
                    EMBEDDING_UNROLL=embedding_unroll,
                    PHI_DIM=phi_dim,
                    DPHI_LOAD=path_batch[0][6],
                    EMBEDDING_UPDATES="\n".join(
                        spec[4] for spec in path_batch
                    ),
                    ANGULAR_UPDATES="\n".join(
                        spec[5] for spec in path_batch
                    ),
                ).rstrip()
            )
        tile_count = (in_channels + channel_tile - 1) // channel_tile
        reductions = "\n".join(
            f"      acc_{channel}_{m_in} += __shfl_down_sync("
            f"0xffffffffu, acc_{channel}_{m_in}, offset, {edge_width});"
            for channel in range(channel_subtile)
            for m_in in range(dim_in)
        )
        stores = "\n".join(
            f"      if (input_base + {channel} < {in_channels}) {{\n"
            + "\n".join(
                f"        grad_x[{feature_index('node', x_dim, in_start, in_channels, m_in, f'input_base + {channel}')}] += "
                f"acc_{channel}_{m_in};"
                for m_in in range(dim_in)
            )
            + "\n      }"
            for channel in range(channel_subtile)
        )
        input_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_source_input.cu.in",
                WARP_START=warp_start,
                WARP_END=warp_start + tile_count,
                EDGE_MASK=edge_width - 1,
                EDGE_WIDTH=edge_width,
                CHANNEL_TILE=channel_tile,
                CHANNEL_SUBTILE=channel_subtile,
                ACCUMULATORS="\n".join(
                    f"    float acc_{channel}_{m_in} = 0.0f;"
                    for channel in range(channel_subtile)
                    for m_in in range(dim_in)
                ),
                SH_DIM=sh_dim,
                PHI_DIM=phi_dim,
                PATH_BLOCKS="\n".join(path_blocks),
                REDUCTION_START=edge_width // 2,
                REDUCTIONS=reductions,
                STORES=stores,
            ).rstrip()
        )
        warp_start += tile_count
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_source.cu.in",
        GROUP_START=group_start,
        GROUP_END=group_end,
        INPUT_WARP_COUNT=input_warp_count,
        INPUT_BLOCKS="\n".join(input_blocks),
    )


def _fixed_workspace_layout(
    groups: tuple[ReceiverGroup, ...],
    policy: _DoubleBackwardPlan,
) -> tuple[tuple[dict[str, int | None], ...], int]:
    plan = policy.derivative_plan
    layouts = []
    offset = 0
    for group in groups:
        elements = group.inner * group.out_channels
        layout: dict[str, int | None] = {}
        for name, enabled, count in (
            (
                "radial",
                plan.required_dS or plan.required_grad_S,
                elements,
            ),
            (
                "d_radial",
                plan.required_S or plan.required_dgrad_S,
                elements,
            ),
            ("dual", policy.fuse_adjoint_state, 2 * elements),
            ("grad_a", plan.output_grad_A, elements),
        ):
            if enabled:
                offset = (offset + 3) & ~3
                layout[name] = offset
                offset += count
            else:
                layout[name] = None
        layouts.append(layout)
    return tuple(layouts), (offset + 3) & ~3


def _radial_packing_kernels(
    groups: tuple[ReceiverGroup, ...],
    workspace_layouts: tuple[dict[str, int | None], ...],
    *,
    phi_dim: int,
    weight_numel: int,
    policy: _DoubleBackwardPlan,
) -> str:
    plan = policy.derivative_plan
    path_blocks = []
    unpack_blocks = []
    group_start = 0
    for group, workspace in zip(groups, workspace_layouts, strict=True):
        cout = group.out_channels
        for path in group.paths:
            start = group_start + path.inner_offset * cout
            elements = phi_dim * path.in_channels * cout
            radial_store = (
                "      const float radial_value = radial_linear[source];\n"
                f"      workspace[{workspace['radial']} + group_index] = "
                "radial_value;"
                if plan.required_dS or plan.required_grad_S
                else ""
            )
            d_radial_store = (
                "      const float d_radial_value = "
                "d_radial_linear[source];\n"
                f"      workspace[{workspace['d_radial']} + group_index] = "
                "d_radial_value;"
                if plan.required_S or plan.required_dgrad_S
                else ""
            )
            if policy.interleave_adjoint_elements:
                dual_store = f"""      const int64_t row = group_index / {cout};
      const int64_t column = group_index - row * {cout};
      workspace[{workspace['dual']} + (2 * row) * {cout} + column] = radial_value;
      workspace[{workspace['dual']} + (2 * row + 1) * {cout} + column] = d_radial_value;"""
            elif policy.fuse_adjoint_state:
                dual_store = f"""      workspace[{workspace['dual']} + group_index] = radial_value;
      workspace[{workspace['dual']} + {group.inner * cout} + group_index] = d_radial_value;"""
            else:
                dual_store = ""
            values = {
                "START": start,
                "END": start + elements,
                "GROUP_START": group_start,
                "PATH_MATRIX_SIZE": path.in_channels * cout,
                "WEIGHT_NUMEL": weight_numel,
                "WEIGHT_OFFSET": path.weight_offset,
            }
            path_blocks.append(
                render_cuda_template(
                    _TEMPLATE_PACKAGE,
                    "templates/double_backward_pack_radial_path.cu.in",
                    **values,
                    RADIAL_STORE=radial_store,
                    D_RADIAL_STORE=d_radial_store,
                    DUAL_STORE=dual_store,
                ).rstrip()
            )
            if plan.output_grad_A:
                unpack_blocks.append(
                    render_cuda_template(
                        _TEMPLATE_PACKAGE,
                        "templates/double_backward_unpack_grad_a_path.cu.in",
                        **values,
                        GRAD_A_OFFSET=workspace["grad_a"],
                    ).rstrip()
                )
        group_start += group.inner * cout
    kernels = [
        render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/double_backward_pack_radial.cu.in",
            ELEMENT_COUNT=group_start,
            PATH_BLOCKS="\n".join(path_blocks),
        )
    ]
    if plan.output_grad_A:
        kernels.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_unpack_grad_a.cu.in",
                ELEMENT_COUNT=group_start,
                PATH_BLOCKS="\n".join(unpack_blocks),
            )
        )
    return "".join(kernels)


def _group_io_kernels(
    group: ReceiverGroup,
    group_index: int,
    *,
    out_dim: int,
) -> str:
    cout = group.out_channels
    return "".join(
        (
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_pack_grad_out.cu.in",
                GROUP_INDEX=group_index,
                GROUP_OUTPUT_SIZE=group.dim_out * cout,
                OUT_CHANNELS=cout,
                DIM_OUT=group.dim_out,
                OUT_DIM=out_dim,
                OUT_START=group.out_start,
            ),
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/double_backward_unpack_group_out.cu.in",
                GROUP_INDEX=group_index,
                GROUP_OUTPUT_SIZE=group.dim_out * cout,
                OUT_CHANNELS=cout,
                DIM_OUT=group.dim_out,
                OUT_DIM=out_dim,
                OUT_START=group.out_start,
            ),
        )
    )


def _group_orchestration(
    group: ReceiverGroup,
    group_index: int,
    aggregate_kernel_names: tuple[str, ...],
    workspace: dict[str, int | None],
    policy: _DoubleBackwardPlan,
) -> str:
    plan = policy.derivative_plan
    cout = group.out_channels
    inner = group.inner
    if plan.required_S:
        s_setup = f"""        const bool primal_retained =
            receiver_aggregates.size() > {group_index}
            && receiver_aggregates[{group_index}].numel() != 0;
        if (primal_retained) {{
          S = receiver_aggregates[{group_index}].data_ptr<float>()
              + node_start * {group.dim_out * inner};
        }} else {{
          transient_offset = (transient_offset + 3) & -4LL;
          S = transient + transient_offset;
          transient_offset += elements;
        }}"""
    else:
        s_setup = "        const bool primal_retained = false;"
    ds_setup = (
        """        transient_offset = (transient_offset + 3) & -4LL;
        dS = transient + transient_offset;
        transient_offset += elements;"""
        if plan.required_dS
        else ""
    )
    aggregate_calls = "\n".join(
        f"""        {kernel_name}<<<
            sobek_sm_count * 4, 256, 0, stream>>>(
            x.data_ptr<float>(), sh.data_ptr<float>(), phi.data_ptr<float>(),
            d_x.data_ptr<float>(), d_sh.data_ptr<float>(),
            d_phi.data_ptr<float>(), cols.data_ptr<int64_t>(),
            row_ptr.data_ptr<int64_t>(), node_start, node_count, S, dS);"""
        for kernel_name in aggregate_kernel_names
    )
    if plan.required_S:
        retained_calls = aggregate_calls.replace("<<<", "_retained<<<")
        aggregate_launches = (
            "        if (primal_retained) {\n"
            + retained_calls
            + "\n        } else {\n"
            + aggregate_calls
            + "\n        }"
        )
    else:
        aggregate_launches = aggregate_calls

    group_out_gemms = []
    if plan.required_dS:
        group_out_gemms.append(
            f"""        TORCH_CUDABLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, {cout}, row_count, {inner},
            &alpha, workspace_ptr + {workspace['radial']}, CUDA_R_32F,
            {cout}, dS, CUDA_R_32F, {inner}, &zero, group_out,
            CUDA_R_32F, {cout}, CUBLAS_COMPUTE_32F_PEDANTIC,
            CUBLAS_GEMM_DEFAULT));"""
        )
    if plan.required_S:
        beta = "one" if plan.required_dS else "zero"
        group_out_gemms.append(
            f"""        TORCH_CUDABLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, {cout}, row_count, {inner},
            &alpha, workspace_ptr + {workspace['d_radial']}, CUDA_R_32F,
            {cout}, S, CUDA_R_32F, {inner}, &{beta}, group_out,
            CUDA_R_32F, {cout}, CUBLAS_COMPUTE_32F_PEDANTIC,
            CUBLAS_GEMM_DEFAULT));"""
        )

    adjoint_gemms = [
        "        float* group_grad_S = grad_S_base + state_offset;",
        (
            "        float* group_dgrad_S = group_grad_S;"
            if policy.fuse_adjoint_state
            else "        float* group_dgrad_S = dgrad_S_base + state_offset;"
        ),
    ]
    if policy.fuse_adjoint_state:
        adjoint_gemms.append(
            f"""        TORCH_CUDABLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, {2 * inner}, row_count, {cout},
            &alpha, workspace_ptr + {workspace['dual']}, CUDA_R_32F,
            {cout}, packed_grad_out, CUDA_R_32F, {cout}, &zero,
            group_grad_S, CUDA_R_32F, {2 * inner},
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));"""
        )
    else:
        if plan.required_grad_S:
            adjoint_gemms.append(
                f"""        TORCH_CUDABLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, {inner}, row_count, {cout},
            &alpha, workspace_ptr + {workspace['radial']}, CUDA_R_32F,
            {cout}, packed_grad_out, CUDA_R_32F, {cout}, &zero,
            group_grad_S, CUDA_R_32F, {inner},
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));"""
            )
        if plan.required_dgrad_S:
            adjoint_gemms.append(
                f"""        TORCH_CUDABLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, {inner}, row_count, {cout},
            &alpha, workspace_ptr + {workspace['d_radial']}, CUDA_R_32F,
            {cout}, packed_grad_out, CUDA_R_32F, {cout}, &zero,
            group_dgrad_S, CUDA_R_32F, {inner},
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));"""
            )
    edge_launch = (
        f"""        sobek_db_edge_{group_index}<<<
            sobek_sm_count * 4, 256, 0, stream>>>(
            x.data_ptr<float>(), sh.data_ptr<float>(), phi.data_ptr<float>(),
            d_x.data_ptr<float>(), d_sh.data_ptr<float>(),
            d_phi.data_ptr<float>(), cols.data_ptr<int64_t>(),
            rows.data_ptr<int64_t>(), row_ptr.data_ptr<int64_t>(), node_start,
            node_count, group_grad_S, group_dgrad_S,
            grad_sh.data_ptr<float>(), grad_phi.data_ptr<float>());"""
        if plan.output_grad_sh or plan.output_grad_phi
        else ""
    )
    grad_a_gemm = (
        f"""        const float* grad_a_beta = node_start == 0 ? &zero : &one;
        TORCH_CUDABLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, {cout}, {inner}, row_count,
            &alpha, packed_grad_out, CUDA_R_32F, {cout}, dS, CUDA_R_32F,
            {inner}, grad_a_beta, workspace_ptr + {workspace['grad_a']},
            CUDA_R_32F, {cout}, CUBLAS_COMPUTE_32F_PEDANTIC,
            CUBLAS_GEMM_DEFAULT));"""
        if plan.output_grad_A
        else ""
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_group_orchestration.cu.in",
        GROUP_INDEX=group_index,
        DIM_OUT=group.dim_out,
        INNER=inner,
        OUT_CHANNELS=cout,
        S_SETUP=s_setup,
        DS_SETUP=ds_setup,
        AGGREGATE_LAUNCHES=aggregate_launches,
        GROUP_OUT_GEMMS="\n".join(group_out_gemms),
        ADJOINT_GEMMS="\n".join(adjoint_gemms),
        EDGE_LAUNCH=edge_launch,
        GRAD_A_GEMM=grad_a_gemm,
    ).rstrip()


@lru_cache(maxsize=96)
def _generate_double_backward_cuda(
    phi_dim: int,
    weight_numel: int,
    x_dim: int,
    sh_dim: int,
    out_dim: int,
    groups: tuple[ReceiverGroup, ...],
    policy: _DoubleBackwardPlan,
) -> str:
    plan = policy.derivative_plan
    workspace_layouts, fixed_numel = _fixed_workspace_layout(groups, policy)
    kernels = [
        _radial_packing_kernels(
            groups,
            workspace_layouts,
            phi_dim=phi_dim,
            weight_numel=weight_numel,
            policy=policy,
        )
    ]
    aggregate_kernel_names = []
    for group_index, group in enumerate(groups):
        kernels.append(
            _group_io_kernels(
                group,
                group_index,
                out_dim=out_dim,
            )
        )
        aggregate_plan = plan
        retained_plan = replace(plan, required_S=False)
        receiver_state_count = (
            aggregate_plan.required_S + aggregate_plan.required_dS
        )
        m_out_width = 4 if receiver_state_count <= 1 else 2
        if group.dim_out >= 5:
            names = []
            for start in range(0, group.dim_out, m_out_width):
                m_outs = tuple(
                    range(start, min(start + m_out_width, group.dim_out))
                )
                kernels.append(
                    _grouped_aggregate_kernel(
                        group,
                        group_index,
                        aggregate_plan,
                        phi_dim=phi_dim,
                        x_dim=x_dim,
                        sh_dim=sh_dim,
                        vectorize_phi=policy.vectorize_receiver_phi,
                        m_outs=m_outs,
                    )
                )
                if plan.required_S:
                    kernels.append(
                        _grouped_aggregate_kernel(
                            group,
                            group_index,
                            retained_plan,
                            phi_dim=phi_dim,
                            x_dim=x_dim,
                            sh_dim=sh_dim,
                            vectorize_phi=policy.vectorize_receiver_phi,
                            m_outs=m_outs,
                            variant_suffix="_retained",
                        )
                    )
                names.append(
                    f"sobek_db_aggregate_{group_index}_m"
                    + "_".join(str(m_out) for m_out in m_outs)
                )
            aggregate_kernel_names.append(tuple(names))
        else:
            kernels.append(
                _aggregate_kernel(
                    group,
                    group_index,
                    aggregate_plan,
                    phi_dim=phi_dim,
                    x_dim=x_dim,
                    sh_dim=sh_dim,
                    vectorize_phi=policy.vectorize_receiver_phi,
                )
            )
            if plan.required_S:
                kernels.append(
                    _aggregate_kernel(
                        group,
                        group_index,
                        retained_plan,
                        phi_dim=phi_dim,
                        x_dim=x_dim,
                        sh_dim=sh_dim,
                        vectorize_phi=policy.vectorize_receiver_phi,
                        variant_suffix="_retained",
                    )
                )
            aggregate_kernel_names.append(
                (f"sobek_db_aggregate_{group_index}",)
            )
        kernels.append(
            _edge_kernel(
                group,
                group_index,
                plan,
                phi_dim=phi_dim,
                x_dim=x_dim,
                sh_dim=sh_dim,
                edge_width=policy.edge_widths[group_index],
                fuse_adjoint_state=policy.fuse_adjoint_state,
                interleave_adjoint_elements=(
                    policy.interleave_adjoint_elements
                ),
            )
        )
    source_launches = []
    if plan.output_grad_x:
        for range_policy in policy.source_ranges:
            kernels.append(
                _source_kernel(
                    groups,
                    range_policy,
                    policy,
                    phi_dim=phi_dim,
                    x_dim=x_dim,
                    sh_dim=sh_dim,
                )
            )
            source_launches.append(
                f"""        if (group_start == {range_policy.group_start}
            && group_end == {range_policy.group_end})
          sobek_db_source_{range_policy.group_start}_{range_policy.group_end}<<<
              sobek_sm_count * {policy.source_launch.blocks_per_sm}, {policy.source_launch.threads},
              0, stream>>>(
              sh.data_ptr<float>(), phi.data_ptr<float>(),
              d_sh.data_ptr<float>(), d_phi.data_ptr<float>(),
              rows.data_ptr<int64_t>(), source_perm.data_ptr<int64_t>(),
              source_row_ptr.data_ptr<int64_t>(), x.size(0),
              chunk_source_perms[source_slot].data_ptr<int64_t>(),
              chunk_source_nodes[source_slot].data_ptr<int64_t>(),
              chunk_source_edge_ptrs[source_slot].data_ptr<int64_t>(),
              chunk_source_pair_ptrs[source_slot].data_ptr<int64_t>(),
              use_chunk_index, chunk_index, node_start, node_count,
              grad_S_base, dgrad_S_base, grad_x.data_ptr<float>());"""
            )
    group_blocks = []
    for group_index, group in enumerate(groups):
        workspace = workspace_layouts[group_index]
        group_blocks.append(
            _group_orchestration(
                group,
                group_index,
                aggregate_kernel_names[group_index],
                workspace,
                policy,
            )
        )
    launcher = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/double_backward_full_launcher.cu.in",
        GROUP_COUNT=len(groups),
        STATE_PER_NODE=", ".join(
            str(group.dim_out * group.inner) for group in groups
        ),
        FIXED_NUMEL=fixed_numel,
        STATE_MULTIPLIER=2 if policy.fuse_adjoint_state else 1,
        PACK_LAUNCHES=f"""  sobek_db_pack_radial<<<
      sobek_sm_count * 4, 256, 0, stream>>>(
      radial_linear.data_ptr<float>(), d_radial_linear.data_ptr<float>(),
      workspace_ptr);""",
        DGRAD_BASE=(
            "scratch"
            if policy.fuse_adjoint_state
            else "scratch + "
            f"{int(plan.required_grad_S)} * state_elements"
        ),
        PERSISTENT_EXPRESSION=(
            "state_elements"
            if policy.fuse_adjoint_state
            else f"{int(plan.required_grad_S) + int(plan.required_dgrad_S)} "
            "* state_elements"
        ),
        GROUP_BLOCKS="\n".join(group_blocks),
        SOURCE_LAUNCHES="\n".join(source_launches),
        UNPACK_LAUNCHES=(
            f"""  sobek_db_unpack_grad_a<<<
      sobek_sm_count * 4, 256, 0, stream>>>(
      workspace_ptr, grad_radial_linear.data_ptr<float>());"""
            if plan.output_grad_A
            else ""
        ),
    )
    return cuda_translation_unit(tuple(kernels), launcher)


def generate_double_backward_cuda(
    tp_layout: UVWSpec,
    derivative_plan: ReceiverDerivativePlan,
) -> str:
    groups = tp_layout.groups
    policy = _resolve_double_backward_plan(
        groups, tp_layout.phi_dim, derivative_plan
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


__all__ = ["generate_double_backward_cuda"]
