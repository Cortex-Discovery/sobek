"""Emit UVW first-backward CUDA kernels and their launcher."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from sobek.kernels.codegen.source import (
    cuda_float,
    cuda_translation_unit,
    feature_index,
    indent_cuda,
    render_cuda_template,
)
from sobek.kernels.uvw.source_codegen import (
    LaunchGeometry,
    SourceArchitecture,
    SourceInputPlan,
)
from sobek.kernels.uvw.spec import ReceiverGroup
from sobek.kernels.uvw.spec import (
    SourceInputGroup,
    source_input_groups,
    uvw_shape,
)


_TEMPLATE_PACKAGE = "sobek.kernels.uvw"


@dataclass(frozen=True)
class _BackwardPlan:
    vectorize_receiver_phi: bool
    source_inputs: tuple[SourceInputPlan, ...]
    specialized_group_aggregates: tuple[int, ...]
    edge_subwarp: bool
    source_launch: LaunchGeometry
    staged_source_pair_min_channels: int


def _resolve_backward_plan(
    groups: tuple[ReceiverGroup, ...],
    phi_dim: int,
    compute_grad_radial_linear: bool,
) -> _BackwardPlan:
    architecture = SourceArchitecture.resolve(groups, phi_dim)
    source_inputs = architecture.input_plans(groups)
    return _BackwardPlan(
        vectorize_receiver_phi=phi_dim % 4 == 0,
        source_inputs=source_inputs,
        specialized_group_aggregates=(
            tuple(
                index
                for index, group in enumerate(groups)
                if group.dim_out >= 3
            )
            if compute_grad_radial_linear
            else ()
        ),
        edge_subwarp=any(group.dim_out >= 5 for group in groups),
        source_launch=architecture.launch_for(source_inputs),
        staged_source_pair_min_channels=(
            64 if phi_dim * 64 <= 2_048 else 0
        ),
    )


def _subwarp_input_block(
    groups: tuple[ReceiverGroup, ...],
    input_group: SourceInputGroup,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    warp_start: int,
    tile_count: int,
    channel_tile: int,
    edge_width: int,
    common_phi_loop: bool = False,
) -> str:
    channel_group_count = 32 // edge_width
    channel_subtile = channel_tile // channel_group_count
    path_specs = []
    for group_index, path_index in input_group.paths:
        group = groups[group_index]
        path = group.paths[path_index]
        matrix_terms: dict[tuple[int, int], list[str]] = {}
        for term in path.terms:
            matrix_terms.setdefault((term.m_out, term.m_in), []).append(
                f"sh[edge * {sh_dim} + {path.sh_start + term.m_sh}] * "
                f"{cuda_float(path.path_weight * term.coefficient)}"
            )
        angular_values = "\n".join(
            f"      const float angular_{group_index}_{path_index}_"
            f"{m_out}_{m_in} = "
            f"__shfl_sync(0xffffffffu, channel_group == 0 && active_edge "
            f"? ({' + '.join(terms)}) : 0.0f, edge_lane);"
            for (m_out, m_in), terms in sorted(matrix_terms.items())
        )
        m_outs = tuple(sorted({m_out for m_out, _ in matrix_terms}))
        h_declarations = "\n".join(
            f"      float h_{group_index}_{path_index}_{channel}_{m_out} = 0.0f;"
            for channel in range(channel_subtile)
            for m_out in m_outs
        )
        if (
            channel_subtile == 4
            and path.in_channels % 4 == 0
        ):
            components = ("x", "y", "z", "w")
            h_updates = (
                f"        if (active_edge && input_base + 3 < "
                f"{input_group.in_channels}) {{\n"
                + "\n".join(
                    f"          const float4 grad_s_vector_{group_index}_{path_index}_{m_out} = "
                    f"*reinterpret_cast<const float4*>(grad_s_{group_index} + "
                    f"(local_node * {group.dim_out} + {m_out}) * {group.inner} "
                    f"+ {path.inner_offset} + emb * {path.in_channels} "
                    "+ input_base);\n"
                    + "\n".join(
                        f"          h_{group_index}_{path_index}_{channel}_{m_out} += "
                        f"phi_value * grad_s_vector_{group_index}_{path_index}_{m_out}.{component};"
                        for channel, component in enumerate(components)
                    )
                    for m_out in m_outs
                )
                + "\n        }"
            )
        else:
            h_updates = "\n".join(
                f"        if (active_edge && input_base + {channel} < "
                f"{input_group.in_channels}) {{\n"
                + "\n".join(
                    f"          h_{group_index}_{path_index}_{channel}_{m_out} += phi_value * "
                    f"grad_s_{group_index}[(local_node * {group.dim_out} + "
                    f"{m_out}) * {group.inner} + {path.inner_offset} + "
                    f"emb * {path.in_channels} + input_base + {channel}];"
                    for m_out in m_outs
                )
                + "\n        }"
                for channel in range(channel_subtile)
            )
        angular_updates = "\n".join(
            f"      if (active_edge && input_base + {channel} < "
            f"{input_group.in_channels})\n"
            f"        acc_{channel}_{m_in} += "
            + " + ".join(
                f"h_{group_index}_{path_index}_{channel}_{m_out} * angular_{group_index}_"
                f"{path_index}_{m_out}_{m_in}"
                for m_out in m_outs
                if (m_out, m_in) in matrix_terms
            )
            + ";"
            for channel in range(channel_subtile)
            for m_in in range(input_group.dim_in)
        )
        path_specs.append(
            (angular_values, h_declarations, h_updates, angular_updates)
        )
    if common_phi_loop:
        path_code = f"""
{chr(10).join(spec[1] for spec in path_specs)}
      #pragma unroll 1
      for (int emb = 0; emb < {phi_dim}; ++emb) {{
        const float phi_value = __shfl_sync(
            0xffffffffu,
            channel_group == 0 && active_edge
                ? phi[edge * {phi_dim} + emb] : 0.0f,
            edge_lane);
{chr(10).join(spec[2] for spec in path_specs)}
      }}
{chr(10).join(spec[0] + chr(10) + spec[3] for spec in path_specs)}"""
    else:
        path_code = "\n".join(f"""    {{
{angular_values}
{h_declarations}
      #pragma unroll 4
      for (int emb = 0; emb < {phi_dim}; ++emb) {{
        const float phi_value = __shfl_sync(
            0xffffffffu,
            channel_group == 0 && active_edge
                ? phi[edge * {phi_dim} + emb] : 0.0f,
            edge_lane);
{h_updates}
      }}
{angular_updates}
    }}""" for angular_values, h_declarations, h_updates, angular_updates in path_specs)
    reductions = "\n".join(
        f"      acc_{channel}_{m_in} += __shfl_down_sync("
        f"0xffffffffu, acc_{channel}_{m_in}, offset, {edge_width});"
        for channel in range(channel_subtile)
        for m_in in range(input_group.dim_in)
    )
    stores = "\n".join(
        f"      if (input_base + {channel} < {input_group.in_channels}) {{\n"
        + "\n".join(
            f"        grad_x[{feature_index('node', x_dim, input_group.in_start, input_group.in_channels, m_in, f'input_base + {channel}')}] += acc_{channel}_{m_in};"
            for m_in in range(input_group.dim_in)
        )
        + "\n      }"
        for channel in range(channel_subtile)
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_source_subwarp_input.cu.in",
        WARP_START=warp_start,
        WARP_END=warp_start + tile_count,
        EDGE_MASK=edge_width - 1,
        EDGE_WIDTH=edge_width,
        CHANNEL_TILE=channel_tile,
        CHANNEL_SUBTILE=channel_subtile,
        ACCUMULATORS="\n".join(
            f"    float acc_{channel}_{m_in} = 0.0f;"
            for channel in range(channel_subtile)
            for m_in in range(input_group.dim_in)
        ),
        PATH_CODE=path_code,
        REDUCTION_START=edge_width // 2,
        REDUCTIONS=reductions,
        STORES=stores,
    ).rstrip()


def _cta_shared_source_input_block(
    groups: tuple[ReceiverGroup, ...],
    input_group: SourceInputGroup,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    warp_start: int,
    tile_count: int,
) -> str:
    path_specs = []
    angular_loads = [[] for _ in range(8)]
    angular_offset = 0
    for group_index, path_index in input_group.paths:
        group = groups[group_index]
        path = group.paths[path_index]
        matrix_terms: dict[tuple[int, int], list[str]] = {}
        for term in path.terms:
            matrix_terms.setdefault((term.m_out, term.m_in), []).append(
                f"sh[edge * {sh_dim} + {path.sh_start + term.m_sh}] * "
                f"{cuda_float(path.path_weight * term.coefficient)}"
            )
        matrix_entries = tuple(sorted(matrix_terms))
        angular_values = "\n".join(
            f"        const float angular_{group_index}_{path_index}_"
            f"{m_out}_{m_in} = source_angular["
            f"{angular_offset + entry_index} * 32 + edge_slot];"
            for entry_index, (m_out, m_in) in enumerate(matrix_entries)
        )
        for entry_index, entry in enumerate(matrix_entries):
            shared_index = angular_offset + entry_index
            angular_loads[shared_index % 8].append(
                f"        source_angular[{shared_index} * 32 + lane] = "
                f"active_edge ? ({' + '.join(matrix_terms[entry])}) : 0.0f;"
            )
        angular_offset += len(matrix_entries)
        m_outs = tuple(sorted({m_out for m_out, _ in matrix_entries}))
        h_declarations = "\n".join(
            f"        float h_{group_index}_{path_index}_{m_out} = 0.0f;"
            for m_out in m_outs
        )
        h_updates = "\n".join(
            f"          h_{group_index}_{path_index}_{m_out} += phi_value * "
            f"grad_s_{group_index}[(local_node * {group.dim_out} + {m_out}) "
            f"* {group.inner} + {path.inner_offset} + emb * "
            f"{path.in_channels} + input_base];"
            for m_out in m_outs
        )
        angular_updates = "\n".join(
            f"        acc_{m_in} += "
            + " + ".join(
                f"h_{group_index}_{path_index}_{m_out} * "
                f"angular_{group_index}_{path_index}_{m_out}_{m_in}"
                for m_out in m_outs
                if (m_out, m_in) in matrix_terms
            )
            + ";"
            for m_in in range(input_group.dim_in)
        )
        path_specs.append(
            (
                angular_values,
                h_declarations,
                h_updates,
                angular_updates,
                len(m_outs),
            )
        )
    if tile_count == 8 and len(path_specs) > 1:
        total_h = sum(spec[4] for spec in path_specs)
        split = min(
            range(1, len(path_specs)),
            key=lambda index: abs(
                total_h - 2 * sum(spec[4] for spec in path_specs[:index])
            ),
        )
        path_phases = (path_specs[:split], path_specs[split:])
        path_code = "\n".join(f"""        {{
{chr(10).join(spec[1] for spec in phase)}
          #pragma unroll 2
          for (int emb = 0; emb < {phi_dim}; ++emb) {{
            const float phi_value = source_phi[emb * 32 + edge_slot];
{chr(10).join(spec[2] for spec in phase)}
          }}
{chr(10).join(spec[0] + chr(10) + spec[3] for spec in phase)}
        }}""" for phase in path_phases)
    else:
        path_code = f"""
{chr(10).join(spec[1] for spec in path_specs)}
        #pragma unroll 2
        for (int emb = 0; emb < {phi_dim}; ++emb) {{
          const float phi_value = source_phi[emb * 32 + edge_slot];
{chr(10).join(spec[2] for spec in path_specs)}
        }}
{chr(10).join(spec[0] + chr(10) + spec[3] for spec in path_specs)}"""
    warp_loads = "\n".join(
        f"""      if (warp == {warp}) {{
{chr(10).join(angular_loads[warp])}
{chr(10).join(
    f'        source_phi[{component} * 32 + lane] = active_edge '
    f'? phi[edge * {phi_dim} + {component}] : 0.0f;'
    for component in range(warp, phi_dim, 8)
)}
      }}"""
        for warp in range(8)
    )
    edge_batches = "\n".join(
        f"""      {{
        const int edge_slot = {edge_base} + edge_lane;
        const int64_t local_node = source_local_nodes[edge_slot];
        if (local_node >= 0 && input_base < {input_group.in_channels}) {{
{path_code}
        }}
      }}"""
        for edge_base in range(0, 32, 8)
    )
    reductions = "\n".join(
        f"      acc_{m_in} += __shfl_down_sync("
        f"0xffffffffu, acc_{m_in}, offset, 8);"
        for m_in in range(input_group.dim_in)
    )
    stores = "\n".join(
        f"        grad_x[{feature_index('node', x_dim, input_group.in_start, input_group.in_channels, m_in, 'input_base')}] += acc_{m_in};"
        for m_in in range(input_group.dim_in)
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_source_cta_input.cu.in",
        WARP_START=warp_start,
        WARP_END=warp_start + tile_count,
        ACCUMULATORS="\n".join(
            f"    float acc_{m_in} = 0.0f;"
            for m_in in range(input_group.dim_in)
        ),
        WARP_LOADS=warp_loads,
        EDGE_BATCHES=edge_batches,
        REDUCTIONS=reductions,
        IN_CHANNELS=input_group.in_channels,
        STORES=stores,
    ).rstrip()


def _fused_source_kernel(
    groups: tuple[ReceiverGroup, ...],
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    policy: _BackwardPlan,
) -> str:
    input_groups = source_input_groups(groups)
    if len(input_groups) != len(policy.source_inputs):
        raise ValueError("source input policy must match source input groups.")
    input_warp_count = sum(
        (group.in_channels + input_policy.channel_tile - 1)
        // input_policy.channel_tile
        for group, input_policy in zip(input_groups, policy.source_inputs)
    )
    input_blocks = []
    warp_start = 0
    for input_group, input_policy in zip(
        input_groups, policy.source_inputs
    ):
        channel_tile = input_policy.channel_tile
        tile_count = (
            input_group.in_channels + channel_tile - 1
        ) // channel_tile
        if input_policy.executor != "warp":
            if input_policy.executor == "cta_shared":
                input_blocks.append(_cta_shared_source_input_block(
                    groups,
                    input_group,
                    phi_dim=phi_dim,
                    x_dim=x_dim,
                    sh_dim=sh_dim,
                    warp_start=warp_start,
                    tile_count=tile_count,
                ))
            else:
                input_blocks.append(
                    _subwarp_input_block(
                        groups,
                        input_group,
                        phi_dim=phi_dim,
                        x_dim=x_dim,
                        sh_dim=sh_dim,
                        warp_start=warp_start,
                        tile_count=tile_count,
                        channel_tile=channel_tile,
                        edge_width=input_policy.edge_width,
                        common_phi_loop=input_policy.common_phi_loop,
                    )
                )
            warp_start += tile_count
            continue
        uncached_path_blocks = []
        for group_index, path_index in input_group.paths:
            group = groups[group_index]
            path = group.paths[path_index]
            matrix_terms: dict[tuple[int, int], list[str]] = {}
            for term in path.terms:
                matrix_terms.setdefault((term.m_out, term.m_in), []).append(
                    f"sh_edge[{path.sh_start + term.m_sh}] * "
                    f"{cuda_float(path.path_weight * term.coefficient)}"
                )
            matrix_values = "\n".join(
                f"      const float angular_{group_index}_{path_index}_"
                f"{m_out}_{m_in} = {' + '.join(terms)};"
                for (m_out, m_in), terms in sorted(matrix_terms.items())
            )
            path_updates = "\n".join(
                f"        if (input_base + {channel} < "
                f"{input_group.in_channels}) {{\n"
                + "\n".join(
                    f"          acc_{channel}_{m_in} += phi_value * "
                    f"grad_s_{group_index}[(local_node * {group.dim_out} + "
                    f"{m_out}) * {group.inner} + {path.inner_offset} + "
                    f"emb * {path.in_channels} + input_base + {channel}] * "
                    f"angular_{group_index}_{path_index}_{m_out}_{m_in};"
                    for m_out, m_in in sorted(matrix_terms)
                )
                + "\n        }"
                for channel in range(channel_tile)
            )
            if input_policy.reassociate_angular:
                m_outs = tuple(sorted({m_out for m_out, _ in matrix_terms}))
                h_declarations = "\n".join(
                    f"      float h_{channel}_{m_out} = 0.0f;"
                    for channel in range(channel_tile)
                    for m_out in m_outs
                )
                h_updates = "\n".join(
                    f"        if (input_base + {channel} < "
                    f"{input_group.in_channels}) {{\n"
                    + "\n".join(
                        f"          h_{channel}_{m_out} += phi_value * "
                        f"grad_s_{group_index}[(local_node * {group.dim_out} + "
                        f"{m_out}) * {group.inner} + {path.inner_offset} + "
                        f"emb * {path.in_channels} + input_base + {channel}];"
                        for m_out in m_outs
                    )
                    + "\n        }"
                    for channel in range(channel_tile)
                )
                angular_updates = "\n".join(
                    f"      if (input_base + {channel} < "
                    f"{input_group.in_channels}) {{\n"
                    + "\n".join(
                        f"        acc_{channel}_{m_in} += "
                        + " + ".join(
                            f"h_{channel}_{m_out} * angular_{group_index}_"
                            f"{path_index}_{m_out}_{m_in}"
                            for m_out in m_outs
                            if (m_out, m_in) in matrix_terms
                        )
                        + ";"
                        for m_in in range(input_group.dim_in)
                    )
                    + "\n      }"
                    for channel in range(channel_tile)
                )
                uncached_body = f"""{h_declarations}
      #pragma unroll 1
      for (int emb = 0; emb < {phi_dim}; ++emb) {{
        const float phi_value = phi_edge[emb];
{h_updates}
      }}
{angular_updates}"""
            else:
                uncached_body = f"""      #pragma unroll 1
      for (int emb = 0; emb < {phi_dim}; ++emb) {{
        const float phi_value = phi_edge[emb];
{path_updates}
      }}"""
            uncached_path_blocks.append(f"""    {{
{matrix_values}
{uncached_body}
    }}""")
        reductions = []
        for channel in range(channel_tile):
            for m_in in range(input_group.dim_in):
                reductions.append(
                    f"      acc_{channel}_{m_in} += __shfl_down_sync("
                    f"0xffffffffu, acc_{channel}_{m_in}, offset);"
                )
        stores = "\n".join(
            f"      if (input_base + {channel} < "
            f"{input_group.in_channels}) {{\n"
            + "\n".join(
                f"        grad_x[{feature_index('node', x_dim, input_group.in_start, input_group.in_channels, m_in, f'input_base + {channel}')}] += "
                f"acc_{channel}_{m_in};"
                for m_in in range(input_group.dim_in)
            )
            + "\n      }"
            for channel in range(channel_tile)
        )
        input_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/backward_source_input.cu.in",
                WARP_START=warp_start,
                WARP_END=warp_start + tile_count,
                CHANNEL_TILE=channel_tile,
                ACCUMULATORS="\n".join(
                    f"    float acc_{channel}_{m_in} = 0.0f;"
                    for channel in range(channel_tile)
                    for m_in in range(input_group.dim_in)
                ),
                PHI_DIM=phi_dim,
                SH_DIM=sh_dim,
                PATH_BLOCKS="\n".join(uncached_path_blocks),
                REDUCTIONS="\n".join(reductions),
                STORES=stores,
            ).rstrip()
        )
        warp_start += tile_count
    grad_s_arguments = ",\n    ".join(
        f"const float* __restrict__ grad_s_{group_index}"
        for group_index in range(len(groups))
    )
    shared_source_state = ""
    if any(
        input_policy.executor == "cta_shared"
        for input_policy in policy.source_inputs
    ):
        max_angular_entries = max(
            input_shape.angular_matrix_entries
            for input_shape in uvw_shape(groups).source_inputs
        )
        shared_source_state = f"""
  __shared__ float source_phi[{phi_dim * 32}];
  __shared__ float source_angular[{max_angular_entries * 32}];
  __shared__ int64_t source_local_nodes[32];"""
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_source.cu.in",
        GRAD_S_ARGUMENTS=grad_s_arguments,
        SHARED_SOURCE_STATE=shared_source_state,
        INPUT_WARP_COUNT=input_warp_count,
        INPUT_BLOCKS="\n".join(input_blocks),
    )


def _source_launches(
    *,
    grad_s_arguments: str,
    arguments: str,
    blocks_per_sm: int,
    threads: int,
) -> str:
    return (
        "    sobek_si_fused_source_grad_x<<<"
        f"sobek_sm_count * {blocks_per_sm}, {threads}, 0, stream>>>(\n"
        f"{grad_s_arguments}{arguments});"
    )


def _path_kernels(
    group: ReceiverGroup,
    path_index: int,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    paired_path_index: int | None = None,
) -> str:
    path = group.paths[path_index]
    paths = (
        (path,)
        if paired_path_index is None
        else (path, group.paths[paired_path_index])
    )
    if any(
        candidate.in_start != path.in_start
        or candidate.in_channels != path.in_channels
        or candidate.dim_in != path.dim_in
        for candidate in paths[1:]
    ):
        raise ValueError("paired staged source paths must share their input.")
    cin = path.in_channels
    grad_x_terms = tuple(
        (
            term.m_in,
            "grad_s[(local_node * {dim_out} + {m_out}) * "
            "{inner} + {offset} + emb * {cin} + input] * phi_value * "
            "sh[edge * {sh_dim} + {sh_index}] * {coefficient}"
            .format(
                dim_out=group.dim_out,
                m_out=term.m_out,
                inner=group.inner,
                offset=candidate.inner_offset,
                cin=cin,
                sh_dim=sh_dim,
                sh_index=candidate.sh_start + term.m_sh,
                coefficient=cuda_float(
                    candidate.path_weight * term.coefficient
                ),
            ),
        )
        for candidate in paths
        for term in candidate.terms
    )
    m_in_cases = []
    for m_in in range(path.dim_in):
        updates = "\n".join(
            f"            value += {expression};"
            for term_m_in, expression in grad_x_terms
            if term_m_in == m_in
        )
        if not updates:
            continue
        m_in_cases.append(f"""        case {m_in}:
          #pragma unroll
          for (int emb = 0; emb < {phi_dim}; ++emb) {{
            const float phi_value = phi[edge * {phi_dim} + emb];
{updates}
          }}
          break;""")
    kernel_suffix = "_".join(
        str(index)
        for index in (
            (path_index,)
            if paired_path_index is None
            else (path_index, paired_path_index)
        )
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_staged_source.cu.in",
        KERNEL_NAME=(
            f"sobek_si_grad_x_{group.out_start}_{kernel_suffix}"
        ),
        COMPONENT_COUNT=cin * path.dim_in,
        DIM_IN=path.dim_in,
        M_IN_CASES="\n".join(m_in_cases),
        GRAD_X_INDEX=feature_index(
            "src",
            x_dim,
            path.in_start,
            path.in_channels,
            "m_in",
            "input",
        ),
    )


def _staged_source_path_batches(
    group: ReceiverGroup,
    pair_min_channels: int,
) -> tuple[tuple[int, ...], ...]:
    if pair_min_channels <= 0:
        return tuple((index,) for index in range(len(group.paths)))
    batches = []
    path_index = 0
    while path_index < len(group.paths):
        path = group.paths[path_index]
        if path_index + 1 < len(group.paths):
            following = group.paths[path_index + 1]
            if (
                path.in_channels >= pair_min_channels
                and following.in_start == path.in_start
                and following.in_channels == path.in_channels
                and following.dim_in == path.dim_in
            ):
                batches.append((path_index, path_index + 1))
                path_index += 2
                continue
        batches.append((path_index,))
        path_index += 1
    return tuple(batches)


def _group_pack_kernels(
    group: ReceiverGroup,
    *,
    phi_dim: int,
    weight_numel: int,
    include_pack: bool,
    include_unpack: bool,
) -> str:
    cout = group.out_channels
    pack_blocks = []
    unpack_blocks = []
    for path in group.paths:
        start = path.inner_offset * cout
        elements = phi_dim * path.in_channels * cout
        values = {
            "START": start,
            "END": start + elements,
            "PATH_MATRIX_SIZE": path.in_channels * cout,
            "WEIGHT_NUMEL": weight_numel,
            "WEIGHT_OFFSET": path.weight_offset,
        }
        pack_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/backward_pack_path.cu.in",
                **values,
            ).rstrip()
        )
        unpack_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/backward_unpack_path.cu.in",
                **values,
            ).rstrip()
        )
    pack_kernel = (
        render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/backward_pack.cu.in",
            OUT_START=group.out_start,
            ELEMENT_COUNT=group.inner * cout,
            PATH_BLOCKS="\n".join(pack_blocks),
        )
        if include_pack
        else ""
    )
    unpack_kernel = (
        render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/backward_unpack.cu.in",
            OUT_START=group.out_start,
            ELEMENT_COUNT=group.inner * cout,
            PATH_BLOCKS="\n".join(unpack_blocks),
        )
        if include_unpack
        else ""
    )
    return pack_kernel + unpack_kernel


def _group_aggregate_kernel(
    group: ReceiverGroup,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    vectorize_phi: bool,
    fixed_m_out: int | None = None,
) -> str:
    total_inputs = sum(path.in_channels for path in group.paths)
    path_blocks = []
    input_start = 0
    if vectorize_phi and phi_dim % 4 == 0:
        phi_accumulate = "\n".join(
            "        const float4 phi_vector_{vector} = "
            "reinterpret_cast<const float4*>(phi + edge * {phi_dim})"
            "[{vector}];\n{updates}".format(
                vector=vector,
                phi_dim=phi_dim,
                updates="\n".join(
                    f"        values[{vector * 4 + lane}] += "
                    f"phi_vector_{vector}.{component} * coupled;"
                    for lane, component in enumerate(("x", "y", "z", "w"))
                ),
            )
            for vector in range(phi_dim // 4)
        )
    else:
        phi_accumulate = (
            f"""        #pragma unroll
        for (int emb = 0; emb < {phi_dim}; ++emb)
          values[emb] += phi[edge * {phi_dim} + emb] * coupled;"""
        )
    for path in group.paths:
        terms = "\n".join(
            (
                "        if (m_out == {m_out}) coupled += ".format(
                    m_out=term.m_out
                )
                if fixed_m_out is None
                else "        coupled += "
            )
            + (
                "x[{x_index}] * "
                "sh[edge * {sh_dim} + {sh_index}] * {coefficient};"
            ).format(
                x_dim=x_dim,
                in_start=path.in_start,
                x_index=feature_index(
                    "src", x_dim, path.in_start, path.in_channels,
                    term.m_in, "input"
                ),
                m_in=term.m_in,
                sh_dim=sh_dim,
                sh_index=path.sh_start + term.m_sh,
                coefficient=cuda_float(path.path_weight * term.coefficient),
            )
            for term in path.terms
            if fixed_m_out is None or term.m_out == fixed_m_out
        )
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/backward_group_aggregate_path.cu.in",
                INPUT_START=input_start,
                INPUT_END=input_start + path.in_channels,
                PHI_DIM=phi_dim,
                COUPLING_TERMS=terms,
                PHI_ACCUMULATE=phi_accumulate,
                DIM_OUT=group.dim_out,
                M_OUT=(fixed_m_out if fixed_m_out is not None else "m_out"),
                INNER=group.inner,
                INNER_OFFSET=path.inner_offset,
                IN_CHANNELS=path.in_channels,
            ).rstrip()
        )
        input_start += path.in_channels
    if fixed_m_out is None:
        kernel_suffix = ""
        work_count = f"node_count * {group.dim_out * total_inputs}"
        work_mapping = f"""    const int64_t local_node = work / {group.dim_out * total_inputs};
    const int component = work - local_node * {group.dim_out * total_inputs};
    const int m_out = component / {total_inputs};
    const int group_input = component - m_out * {total_inputs};"""
    else:
        kernel_suffix = f"_m{fixed_m_out}"
        work_count = f"node_count * {total_inputs}"
        work_mapping = f"""    const int64_t local_node = work / {total_inputs};
    const int group_input = work - local_node * {total_inputs};"""
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_group_aggregate.cu.in",
        KERNEL_NAME=(
            f"sobek_si_group_aggregate_{group.out_start}{kernel_suffix}"
        ),
        WORK_COUNT=work_count,
        WORK_MAPPING=work_mapping,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _grouped_group_aggregate_kernel(
    group: ReceiverGroup,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    vectorize_phi: bool,
    m_outs: tuple[int, ...],
) -> str:
    total_inputs = sum(path.in_channels for path in group.paths)
    if vectorize_phi and phi_dim % 4 == 0:
        phi_accumulate = "\n".join(
            "        const float4 phi_vector_{vector} = "
            "reinterpret_cast<const float4*>(phi + edge * {phi_dim})"
            "[{vector}];\n{updates}".format(
                vector=vector,
                phi_dim=phi_dim,
                updates="\n".join(
                    f"        values_{m_out}[{vector * 4 + lane}] += "
                    f"phi_vector_{vector}.{component} * coupled_{m_out};"
                    for m_out in m_outs
                    for lane, component in enumerate(("x", "y", "z", "w"))
                ),
            )
            for vector in range(phi_dim // 4)
        )
    else:
        phi_accumulate = f"""        #pragma unroll
        for (int emb = 0; emb < {phi_dim}; ++emb) {{
          const float phi_value = phi[edge * {phi_dim} + emb];
{chr(10).join(
    f'          values_{m_out}[emb] += phi_value * coupled_{m_out};'
    for m_out in m_outs
)}
        }}"""
    path_blocks = []
    input_start = 0
    for path in group.paths:
        coupled = "\n".join(
            f"        float coupled_{m_out} = 0.0f;\n"
            + "\n".join(
                f"        coupled_{m_out} += "
                f"x[{feature_index('src', x_dim, path.in_start, path.in_channels, term.m_in, 'input')}] * "
                f"sh[edge * {sh_dim} + {path.sh_start + term.m_sh}] * "
                f"{cuda_float(path.path_weight * term.coefficient)};"
                for term in path.terms
                if term.m_out == m_out
            )
            for m_out in m_outs
        )
        stores = "\n".join(
            f"        aggregate[(local_node * {group.dim_out} + {m_out}) "
            f"* {group.inner} + {path.inner_offset} + emb * "
            f"{path.in_channels} + input] = values_{m_out}[emb];"
            for m_out in m_outs
        )
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/backward_grouped_aggregate_path.cu.in",
                INPUT_START=input_start,
                INPUT_END=input_start + path.in_channels,
                VALUE_DECLARATIONS="\n".join(
                    f"      float values_{m_out}[{phi_dim}] = {{0.0f}};"
                    for m_out in m_outs
                ),
                COUPLED_VALUES=coupled,
                PHI_ACCUMULATE=phi_accumulate,
                PHI_DIM=phi_dim,
                STORES=stores,
            ).rstrip()
        )
        input_start += path.in_channels
    suffix = "_".join(str(m_out) for m_out in m_outs)
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_grouped_aggregate.cu.in",
        KERNEL_NAME=(
            f"sobek_si_group_aggregate_{group.out_start}_m{suffix}"
        ),
        TOTAL_INPUTS=total_inputs,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _group_kernels(
    group: ReceiverGroup,
    *,
    phi_dim: int,
    x_dim: int,
    sh_dim: int,
    out_dim: int,
    include_sh_grad: bool,
    compute_grad_phi: bool,
    edge_width: int = 32,
) -> str:
    path_blocks = []
    matrix_builds = []
    angular_offset = 0
    for path_index, path in enumerate(group.paths):
        matrix_terms: dict[tuple[int, int], list[str]] = {}
        for term in path.terms:
            matrix_terms.setdefault((term.m_out, term.m_in), []).append(
                f"sh_path_{path_index}[{term.m_sh}] * "
                f"{cuda_float(path.path_weight * term.coefficient)}"
            )
        matrix_entries = tuple(sorted(matrix_terms))
        matrix_indices = {
            key: angular_offset + index
            for index, key in enumerate(matrix_entries)
        }
        if compute_grad_phi:
            matrix_builds.append(
                f"    const float* sh_path_{path_index} = "
                f"sh_edge + {path.sh_start};\n"
                + "\n".join(
                    f"    if (edge_lane == {matrix_indices[key] % edge_width}) "
                    f"angular[{matrix_indices[key]}] = "
                    f"{' + '.join(matrix_terms[key])};"
                    for key in matrix_entries
                )
            )
        x_values = "\n".join(
            f"      const float x_{path_index}_{m_in} = "
            f"x_edge[{path.in_start + m_in * path.in_channels} + input];"
            for m_in in range(path.dim_in)
        )
        u_values = (
            "\n".join(
                f"      const float u_{path_index}_{m_out} = "
                + " + ".join(
                    f"angular[{matrix_indices[m_out, m_in]}] * "
                    f"x_{path_index}_{m_in}"
                    for m_in in range(path.dim_in)
                    if (m_out, m_in) in matrix_indices
                )
                + ";"
                for m_out in range(group.dim_out)
            )
            if compute_grad_phi
            else ""
        )
        h_declarations = (
            "\n".join(
                f"      float h_{path_index}_{m_out} = 0.0f;"
                for m_out in range(group.dim_out)
            )
            if include_sh_grad
            else ""
        )
        embedding_body = []
        for m_out in range(group.dim_out):
            embedding_body.append(
                f"        const float g_{path_index}_{m_out} = "
                f"grad_s_emb[{m_out * group.inner}];"
            )
            if compute_grad_phi:
                embedding_body.append(
                    f"        grad_phi_values[emb] += "
                    f"g_{path_index}_{m_out} * u_{path_index}_{m_out};"
                )
            if include_sh_grad:
                embedding_body.append(
                    f"        h_{path_index}_{m_out} += "
                    f"g_{path_index}_{m_out} * phi_value;"
                )
        grad_sh_terms = (
            "\n".join(
                f"      grad_sh_values[{path.sh_start + term.m_sh}] += "
                f"h_{path_index}_{term.m_out} * "
                f"x_{path_index}_{term.m_in} * "
                f"{cuda_float(path.path_weight * term.coefficient)};"
                for term in path.terms
            )
            if include_sh_grad
            else ""
        )
        embedding_lines = []
        if include_sh_grad:
            embedding_lines.append(
                "        const float phi_value = phi_edge[emb];"
            )
        embedding_lines.extend(embedding_body)
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/backward_edge_path.cu.in",
                IN_CHANNELS=path.in_channels,
                EDGE_WIDTH=edge_width,
                GROUP_STATE_SIZE=group.dim_out * group.inner,
                INNER_OFFSET=path.inner_offset,
                X_VALUES=x_values,
                ANGULAR_VALUES=u_values,
                SH_ACCUMULATORS=h_declarations,
                PHI_DIM=phi_dim,
                EMBEDDING_BODY="\n".join(embedding_lines),
                GRAD_SH_TERMS=grad_sh_terms,
            ).rstrip()
        )
        angular_offset += len(matrix_entries)
    grad_sh_decl = (
        f"    float grad_sh_values[{sh_dim}] = {{0.0f}};"
        if include_sh_grad
        else ""
    )
    grad_sh_store = (
        "\n".join(
            f"      grad_sh_edge[{index}] += grad_sh_values[{index}];"
            for index in range(sh_dim)
        )
        if include_sh_grad
        else ""
    )
    grad_sh_reduce = (
        f"""
      #pragma unroll
      for (int index = 0; index < {sh_dim}; ++index)
        grad_sh_values[index] += __shfl_down_sync(
            subgroup_mask, grad_sh_values[index], offset, {edge_width});"""
        if include_sh_grad
        else ""
    )
    edge_groups = 32 // edge_width
    shared_angular = (
        f"__shared__ float angular_storage[{8 * edge_groups}]"
        f"[{angular_offset}];"
        if compute_grad_phi
        else ""
    )
    angular_setup = (
        f"    float* angular = "
        f"angular_storage[warp * {edge_groups} + edge_group];"
        if compute_grad_phi
        else ""
    )
    grad_phi_decl = (
        f"    float grad_phi_values[{phi_dim}] = {{0.0f}};"
        if compute_grad_phi
        else ""
    )
    grad_phi_reduce = (
        f"""
      #pragma unroll
      for (int emb = 0; emb < {phi_dim}; ++emb)
        grad_phi_values[emb] += __shfl_down_sync(
            subgroup_mask, grad_phi_values[emb], offset, {edge_width});"""
        if compute_grad_phi
        else ""
    )
    grad_phi_store = (
        f"""
      #pragma unroll
      for (int emb = 0; emb < {phi_dim}; ++emb)
        grad_phi_edge[emb] += grad_phi_values[emb];"""
        if compute_grad_phi
        else ""
    )
    pack_grad_out_kernel = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_pack_grad_out.cu.in",
        OUT_START=group.out_start,
        GROUP_OUTPUT_SIZE=group.dim_out * group.out_channels,
        OUT_CHANNELS=group.out_channels,
        DIM_OUT=group.dim_out,
        GRAD_OUT_INDEX=feature_index(
            "(node_start + local_node)",
            out_dim,
            group.out_start,
            group.out_channels,
            "m_out",
            "cout",
        ),
    )

    edge_kernel = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_edge.cu.in",
        OUT_START=group.out_start,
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
        ANGULAR_SETUP=angular_setup,
        PHI_DIM=phi_dim,
        GRAD_PHI_DECLARATION=grad_phi_decl,
        GRAD_SH_DECLARATION=grad_sh_decl,
        MATRIX_BUILDS="\n".join(matrix_builds),
        PATH_BLOCKS="\n".join(path_blocks),
        REDUCTION_START=edge_width // 2,
        GRAD_PHI_REDUCTION=grad_phi_reduce,
        GRAD_SH_REDUCTION=grad_sh_reduce,
        GRAD_PHI_STORE=grad_phi_store,
        GRAD_SH_STORE=grad_sh_store,
    )
    return (
        pack_grad_out_kernel + edge_kernel
        if include_sh_grad or compute_grad_phi
        else pack_grad_out_kernel
    )


def _group_aggregate_kernel_names(
    group: ReceiverGroup,
    specialize: bool,
) -> tuple[str, ...]:
    if not specialize or group.dim_out < 3:
        return (f"sobek_si_group_aggregate_{group.out_start}",)
    return tuple(
        f"sobek_si_group_aggregate_{group.out_start}_m"
        + "_".join(
            str(m_out)
            for m_out in range(start, min(start + 4, group.dim_out))
        )
        for start in range(0, group.dim_out, 4)
    )


def _group_launcher(
    group: ReceiverGroup,
    group_index: int,
    *,
    phi_dim: int,
    scratch_bytes: int,
    include_grad_x: bool,
    include_sh_grad: bool,
    compute_grad_phi: bool,
    compute_grad_radial_linear: bool,
    fuse_source: bool,
    specialize_group_aggregate: bool,
    staged_source_pair_min_channels: int,
) -> str:
    cout = group.out_channels
    rows_per_node = group.dim_out
    needs_grad_s = include_grad_x or include_sh_grad or compute_grad_phi
    if not needs_grad_s:
        assert compute_grad_radial_linear
        aggregate_kernel_names = _group_aggregate_kernel_names(
            group,
            specialize_group_aggregate,
        )
        aggregate_calls = "\n".join(
            f"""        {kernel_name}<<<
          sobek_sm_count * 4, 256, 0, stream>>>(x.data_ptr<float>(),
          sh.data_ptr<float>(), phi.data_ptr<float>(), cols.data_ptr<int64_t>(),
          row_ptr.data_ptr<int64_t>(), node_start, node_count,
          aggregate.data_ptr<float>());"""
            for kernel_name in aggregate_kernel_names
        )
        aggregate_allocation = f"""    const bool aggregate_retained =
        receiver_aggregates.size() > {group_index}
        && receiver_aggregates[{group_index}].numel() != 0;
    auto aggregate = aggregate_retained
        ? receiver_aggregates[{group_index}]
        : torch::empty(
            {{chunk_nodes * {rows_per_node}, {group.inner}}}, x.options());"""
        aggregate_offset = (
            f"aggregate_retained ? node_start * "
            f"{rows_per_node * group.inner} : 0"
        )
        aggregate_launch = f"""    if (!aggregate_retained) {{
{aggregate_calls}
    }}"""
        variable_elements = cout + group.inner
        bytes_per_node = rows_per_node * variable_elements * 4
        fixed_bytes = group.inner * cout * 4
        return render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/backward_grad_a_only_launcher.cu.in",
            BYTES_PER_NODE=bytes_per_node,
            SCRATCH_BYTES=scratch_bytes,
            FIXED_BYTES=fixed_bytes,
            AGGREGATE_ALLOCATION=aggregate_allocation,
            ROWS_PER_NODE=rows_per_node,
            OUT_CHANNELS=cout,
            INNER=group.inner,
            AGGREGATE_OFFSET=aggregate_offset,
            AGGREGATE_LAUNCH=aggregate_launch,
            OUT_START=group.out_start,
        )
    pack_launches = f"""    sobek_si_pack_{group.out_start}<<<
        sobek_sm_count * 4, 256, 0, stream>>>(radial_linear.data_ptr<float>(),
        packed_radial.data_ptr<float>());"""
    aggregate_kernel_names = _group_aggregate_kernel_names(
        group,
        specialize_group_aggregate,
    )
    aggregate_calls = "\n".join(
        f"""        {kernel_name}<<<
          sobek_sm_count * 4, 256, 0, stream>>>(x.data_ptr<float>(),
          sh.data_ptr<float>(), phi.data_ptr<float>(), cols.data_ptr<int64_t>(),
          row_ptr.data_ptr<int64_t>(), node_start, node_count,
          aggregate.data_ptr<float>());"""
        for kernel_name in aggregate_kernel_names
    )
    aggregate_launches = (
        f"""      if (!aggregate_retained) {{
{aggregate_calls}
      }}"""
        if compute_grad_radial_linear
        else ""
    )
    grad_x_launches = "\n".join(
        f"""      sobek_si_grad_x_{group.out_start}_{'_'.join(str(index) for index in path_batch)}<<<
          sobek_sm_count * 4, 256, 0, stream>>>(grad_s.data_ptr<float>(),
          sh.data_ptr<float>(), phi.data_ptr<float>(),
          rows.data_ptr<int64_t>(), source_perm.data_ptr<int64_t>(),
          source_row_ptr.data_ptr<int64_t>(),
          chunk_source_perms[{group_index}].data_ptr<int64_t>(),
          chunk_source_nodes[{group_index}].data_ptr<int64_t>(),
          chunk_source_edge_ptrs[{group_index}].data_ptr<int64_t>(),
          chunk_source_pair_ptrs[{group_index}].data_ptr<int64_t>(),
          chunk_source_pair_ptrs[{group_index}].numel() != 0,
          node_start / chunk_nodes, x.size(0), node_start, node_count,
          grad_x.data_ptr<float>());"""
        for path_batch in _staged_source_path_batches(
            group, staged_source_pair_min_channels
        )
    ) if include_grad_x else ""
    if fuse_source:
        grad_x_launches = f"""      if (!fuse_source) {{
{grad_x_launches}
      }}"""
    edge_launch = (
        f"""      sobek_si_edge_grad_{group.out_start}<<<
          sobek_sm_count * 4, 256, 0, stream>>>(grad_s.data_ptr<float>(),
          x.data_ptr<float>(), sh.data_ptr<float>(), phi.data_ptr<float>(),
          cols.data_ptr<int64_t>(), rows.data_ptr<int64_t>(),
          row_ptr.data_ptr<int64_t>(), node_start, node_count,
          grad_sh.data_ptr<float>(),
          grad_phi.data_ptr<float>());"""
        if include_sh_grad or compute_grad_phi
        else ""
    )
    if compute_grad_radial_linear:
        unpack_launches = f"""    sobek_si_unpack_grad_a_{group.out_start}<<<
        sobek_sm_count * 4, 256, 0, stream>>>(grad_a.data_ptr<float>(),
        grad_radial_linear.data_ptr<float>());"""
    else:
        unpack_launches = ""
    grad_a_allocation = (
        f"    auto grad_a = torch::empty({{{{{group.inner}, {cout}}}}}, x.options());"
        if compute_grad_radial_linear
        else ""
    )
    aggregate_allocation = (
        f"""    const bool aggregate_retained =
        receiver_aggregates.size() > {group_index}
        && receiver_aggregates[{group_index}].numel() != 0;
    auto aggregate = aggregate_retained
        ? receiver_aggregates[{group_index}]
        : torch::empty(
            {{chunk_nodes * {rows_per_node}, {group.inner}}}, x.options());"""
        if compute_grad_radial_linear
        else ""
    )
    aggregate_offset = (
        f"""      const int64_t aggregate_offset = aggregate_retained
          ? node_start * {rows_per_node * group.inner} : 0;"""
        if compute_grad_radial_linear
        else ""
    )
    grad_a_gemm = (
        f"""      const float* beta = node_start == 0 ? &zero : &one;
      TORCH_CUDABLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
          {cout}, {group.inner}, row_count, &alpha,
          packed_grad_out.data_ptr<float>(), CUDA_R_32F, {cout},
          aggregate.data_ptr<float>() + aggregate_offset, CUDA_R_32F,
          {group.inner}, beta, grad_a.data_ptr<float>(), CUDA_R_32F, {cout},
          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));"""
        if compute_grad_radial_linear
        else ""
    )
    fixed_buffer_count = 2 if compute_grad_radial_linear else 1
    fixed_bytes = fixed_buffer_count * group.inner * cout * 4
    variable_inner_count = 2 if compute_grad_radial_linear else 1
    bytes_per_node = (
        rows_per_node * (variable_inner_count * group.inner + cout) * 4
    )
    grad_s_allocation = (
        f"""    auto grad_s = fuse_source
        ? fused_grad_s[{group_index}]
        : torch::empty(
            {{chunk_nodes * {rows_per_node}, {group.inner}}}, x.options());"""
        if fuse_source
        else f"""    auto grad_s = torch::empty(
        {{chunk_nodes * {rows_per_node}, {group.inner}}}, x.options());"""
    )
    chunk_nodes = (
        f"""    const int64_t chunk_nodes = fuse_source
        ? x.size(0)
        : std::min<int64_t>(x.size(0),
            std::max<int64_t>(1, available / {bytes_per_node}));"""
        if fuse_source
        else f"""    const int64_t chunk_nodes = std::min<int64_t>(x.size(0),
        std::max<int64_t>(1, available / {bytes_per_node}));"""
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_group_launcher.cu.in",
        BYTES_PER_NODE=bytes_per_node,
        SCRATCH_BYTES=scratch_bytes,
        FIXED_BYTES=fixed_bytes,
        CHUNK_NODES=chunk_nodes,
        AGGREGATE_ALLOCATION=aggregate_allocation,
        GRAD_S_ALLOCATION=grad_s_allocation,
        ROWS_PER_NODE=rows_per_node,
        OUT_CHANNELS=cout,
        INNER=group.inner,
        GRAD_A_ALLOCATION=grad_a_allocation,
        PACK_LAUNCH=pack_launches,
        AGGREGATE_OFFSET=aggregate_offset,
        AGGREGATE_LAUNCHES=aggregate_launches,
        OUT_START=group.out_start,
        GRAD_A_GEMM=grad_a_gemm,
        EDGE_LAUNCH=edge_launch,
        GRAD_X_LAUNCHES=grad_x_launches,
        UNPACK_LAUNCHES=unpack_launches,
    )


def _common_chunk_launcher(
    groups: tuple[ReceiverGroup, ...],
    *,
    include_sh_grad: bool,
    compute_grad_phi: bool,
    compute_grad_radial_linear: bool,
    specialized_group_aggregates: tuple[int, ...],
    source_blocks_per_sm: int,
    source_threads: int,
) -> str:
    fixed_allocations = []
    grad_s_allocations = []
    pack_launches = []
    group_chunks = []
    unpack_launches = []
    for group_index, group in enumerate(groups):
        cout = group.out_channels
        rows_per_node = group.dim_out
        fixed_allocations.append(
            f"    auto packed_radial_{group_index} = torch::empty("
            f"{{{{{group.inner}, {cout}}}}}, x.options());"
        )
        if compute_grad_radial_linear:
            fixed_allocations.append(
                f"    auto grad_a_{group_index} = torch::empty("
                f"{{{{{group.inner}, {cout}}}}}, x.options());"
            )
        grad_s_allocations.append(
            f"    auto grad_s_{group_index} = torch::empty("
            f"{{chunk_nodes * {rows_per_node}, {group.inner}}}, x.options());"
        )
        pack_launches.append(
            f"""    sobek_si_pack_{group.out_start}<<<
        sobek_sm_count * 4, 256, 0, stream>>>(radial_linear.data_ptr<float>(),
        packed_radial_{group_index}.data_ptr<float>());"""
        )

        if compute_grad_radial_linear:
            aggregate_kernel_names = _group_aggregate_kernel_names(
                group,
                group_index in specialized_group_aggregates,
            )
            aggregate_calls = "\n".join(
                f"""        {kernel_name}<<<
            sobek_sm_count * 4, 256, 0, stream>>>(x.data_ptr<float>(),
            sh.data_ptr<float>(), phi.data_ptr<float>(), cols.data_ptr<int64_t>(),
            row_ptr.data_ptr<int64_t>(), node_start, node_count,
            aggregate.data_ptr<float>());"""
                for kernel_name in aggregate_kernel_names
            )
            aggregate_setup = f"""      const bool aggregate_retained =
          receiver_aggregates.size() > {group_index}
          && receiver_aggregates[{group_index}].numel() != 0;
      auto aggregate = aggregate_retained
          ? receiver_aggregates[{group_index}]
          : torch::empty(
              {{node_count * {rows_per_node}, {group.inner}}}, x.options());
      const int64_t aggregate_offset = aggregate_retained
          ? node_start * {rows_per_node * group.inner} : 0;
      if (!aggregate_retained) {{
{aggregate_calls}
      }}"""
            grad_a_gemm = f"""      const float* grad_a_beta = node_start == 0 ? &zero : &one;
      TORCH_CUDABLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
          {cout}, {group.inner}, row_count, &alpha,
          packed_grad_out.data_ptr<float>(), CUDA_R_32F, {cout},
          aggregate.data_ptr<float>() + aggregate_offset, CUDA_R_32F,
          {group.inner}, grad_a_beta, grad_a_{group_index}.data_ptr<float>(),
          CUDA_R_32F, {cout}, CUBLAS_COMPUTE_32F_PEDANTIC,
          CUBLAS_GEMM_DEFAULT));"""
            unpack_launches.append(
                f"""    sobek_si_unpack_grad_a_{group.out_start}<<<
        sobek_sm_count * 4, 256, 0, stream>>>(
        grad_a_{group_index}.data_ptr<float>(),
        grad_radial_linear.data_ptr<float>());"""
            )
        else:
            aggregate_setup = ""
            grad_a_gemm = ""

        edge_launch = (
            f"""      sobek_si_edge_grad_{group.out_start}<<<
          sobek_sm_count * 4, 256, 0, stream>>>(
          grad_s_{group_index}.data_ptr<float>(), x.data_ptr<float>(),
          sh.data_ptr<float>(), phi.data_ptr<float>(),
          cols.data_ptr<int64_t>(), rows.data_ptr<int64_t>(),
          row_ptr.data_ptr<int64_t>(), node_start,
          node_count, grad_sh.data_ptr<float>(), grad_phi.data_ptr<float>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();"""
            if include_sh_grad or compute_grad_phi
            else ""
        )
        group_chunks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/backward_common_group.cu.in",
                ROWS_PER_NODE=rows_per_node,
                AGGREGATE_SETUP=aggregate_setup,
                OUT_CHANNELS=cout,
                OUT_START=group.out_start,
                INNER=group.inner,
                GROUP_INDEX=group_index,
                GRAD_A_GEMM=grad_a_gemm,
                EDGE_LAUNCH=edge_launch,
            ).rstrip()
        )

    grad_s_arguments = "\n        ".join(
        f"grad_s_{group_index}.data_ptr<float>(),"
        for group_index in range(len(groups))
    )
    source_arguments = f"""
        sh.data_ptr<float>(), phi.data_ptr<float>(),
        rows.data_ptr<int64_t>(), source_perm.data_ptr<int64_t>(),
        source_row_ptr.data_ptr<int64_t>(),
        chunk_source_perms[{len(groups)}].data_ptr<int64_t>(),
        chunk_source_nodes[{len(groups)}].data_ptr<int64_t>(),
        chunk_source_edge_ptrs[{len(groups)}].data_ptr<int64_t>(),
        chunk_source_pair_ptrs[{len(groups)}].data_ptr<int64_t>(),
        chunk_source_pair_ptrs[{len(groups)}].numel() != 0,
        node_start / chunk_nodes,
        node_start, node_count, x.size(0), grad_x.data_ptr<float>()"""
    source_launches = _source_launches(
        grad_s_arguments=grad_s_arguments,
        arguments=source_arguments,
        blocks_per_sm=source_blocks_per_sm,
        threads=source_threads,
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_common_launcher.cu.in",
        COMMON_SLOT=len(groups),
        FIXED_ALLOCATIONS="\n".join(fixed_allocations),
        GRAD_S_ALLOCATIONS="\n".join(grad_s_allocations),
        PACK_LAUNCHES="\n".join(pack_launches),
        GROUP_CHUNKS="\n".join(group_chunks),
        SOURCE_LAUNCHES=source_launches,
        UNPACK_LAUNCHES="\n".join(unpack_launches),
    )


@lru_cache(maxsize=192)
def _generate_uvw_backward_cuda(
    phi_dim: int,
    weight_numel: int,
    x_dim: int,
    sh_dim: int,
    out_dim: int,
    groups: tuple[ReceiverGroup, ...],
    scratch_bytes: int,
    include_sh_grad: bool,
    include_grad_x: bool,
    compute_grad_radial_linear: bool,
    policy: _BackwardPlan,
    compute_grad_phi: bool = True,
) -> str:
    kernels = []
    launchers = []
    fuse_source = include_grad_x
    needs_grad_s = include_grad_x or include_sh_grad or compute_grad_phi
    common_source_chunks = fuse_source
    if fuse_source:
        kernels.append(_fused_source_kernel(
            groups,
            phi_dim=phi_dim,
            x_dim=x_dim,
            sh_dim=sh_dim,
            policy=policy,
        ))
    for group_index, group in enumerate(groups):
        specialize_group_aggregate = (
            group_index in policy.specialized_group_aggregates
        )
        kernels.append(
            _group_pack_kernels(
                group,
                phi_dim=phi_dim,
                weight_numel=weight_numel,
                include_pack=needs_grad_s,
                include_unpack=compute_grad_radial_linear,
            )
        )
        if (
            compute_grad_radial_linear
            and specialize_group_aggregate
            and group.dim_out >= 3
        ):
            for start in range(0, group.dim_out, 4):
                m_outs = tuple(
                    range(start, min(start + 4, group.dim_out))
                )
                if len(m_outs) > 1:
                    kernels.append(_grouped_group_aggregate_kernel(
                        group,
                        phi_dim=phi_dim,
                        x_dim=x_dim,
                        sh_dim=sh_dim,
                        vectorize_phi=policy.vectorize_receiver_phi,
                        m_outs=m_outs,
                    ))
                else:
                    kernels.append(_group_aggregate_kernel(
                        group,
                        phi_dim=phi_dim,
                        x_dim=x_dim,
                        sh_dim=sh_dim,
                        vectorize_phi=policy.vectorize_receiver_phi,
                        fixed_m_out=m_outs[0],
                    ))
        elif compute_grad_radial_linear:
            kernels.append(_group_aggregate_kernel(
                group,
                phi_dim=phi_dim,
                x_dim=x_dim,
                sh_dim=sh_dim,
                vectorize_phi=policy.vectorize_receiver_phi,
            ))
        if include_grad_x:
            kernels.extend(
                _path_kernels(
                    group,
                    path_batch[0],
                    phi_dim=phi_dim,
                    x_dim=x_dim,
                    sh_dim=sh_dim,
                    paired_path_index=(
                        path_batch[1] if len(path_batch) == 2 else None
                    ),
                )
                for path_batch in _staged_source_path_batches(
                    group, policy.staged_source_pair_min_channels
                )
            )
        kernels.append(
            _group_kernels(
                group,
                phi_dim=phi_dim,
                x_dim=x_dim,
                sh_dim=sh_dim,
                out_dim=out_dim,
                include_sh_grad=include_sh_grad,
                compute_grad_phi=compute_grad_phi,
                edge_width=16 if policy.edge_subwarp else 32,
            )
        )
        launchers.append(
            _group_launcher(
                group,
                group_index,
                phi_dim=phi_dim,
                scratch_bytes=scratch_bytes,
                include_grad_x=include_grad_x,
                include_sh_grad=include_sh_grad,
                compute_grad_phi=compute_grad_phi,
                compute_grad_radial_linear=compute_grad_radial_linear,
                fuse_source=fuse_source,
                specialize_group_aggregate=specialize_group_aggregate,
                staged_source_pair_min_channels=(
                    policy.staged_source_pair_min_channels
                ),
            )
        )
    common_launcher = (
        _common_chunk_launcher(
            groups,
            include_sh_grad=include_sh_grad,
            compute_grad_phi=compute_grad_phi,
            compute_grad_radial_linear=compute_grad_radial_linear,
            specialized_group_aggregates=(
                policy.specialized_group_aggregates
            ),
            source_blocks_per_sm=policy.source_launch.blocks_per_sm,
            source_threads=policy.source_launch.threads,
        )
        if common_source_chunks
        else ""
    )
    if fuse_source:
        grad_s_elements_per_node = sum(
            group.dim_out * group.inner for group in groups
        )
        fused_grad_s_allocations = "\n".join(
            "    fused_grad_s.push_back(torch::empty("
            f"{{x.size(0) * {group.dim_out}, {group.inner}}}, x.options()));"
            for group in groups
        )
        fused_grad_s_setup = f"""
  const bool fuse_source =
      x.size(0) * {grad_s_elements_per_node} * sizeof(float)
      <= {scratch_bytes};
  std::vector<torch::Tensor> fused_grad_s;
  if (fuse_source) {{
{fused_grad_s_allocations}
  }}"""
        fused_grad_s_arguments = "\n          ".join(
            f"fused_grad_s[{group_index}].data_ptr<float>(),"
            for group_index in range(len(groups))
        )
        source_arguments = """
          sh.data_ptr<float>(), phi.data_ptr<float>(),
          rows.data_ptr<int64_t>(), source_perm.data_ptr<int64_t>(),
          source_row_ptr.data_ptr<int64_t>(),
          chunk_source_perms[0].data_ptr<int64_t>(),
          chunk_source_nodes[0].data_ptr<int64_t>(),
          chunk_source_edge_ptrs[0].data_ptr<int64_t>(),
          chunk_source_pair_ptrs[0].data_ptr<int64_t>(), false, 0,
          0, x.size(0), x.size(0), grad_x.data_ptr<float>()"""
        source_launches = _source_launches(
            grad_s_arguments=fused_grad_s_arguments,
            arguments=source_arguments,
            blocks_per_sm=policy.source_launch.blocks_per_sm,
            threads=policy.source_launch.threads,
        )
        fused_source_launch = f"""
  if (fuse_source) {{
{source_launches}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }}"""
    else:
        fused_grad_s_setup = ""
        fused_source_launch = ""
    launcher = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_launcher.cu.in",
        COMMON_ENABLED="true" if fuse_source else "false",
        COMMON_SLOT=len(groups),
        COMMON_LAUNCHER=common_launcher,
        FUSED_GRAD_S_SETUP=fused_grad_s_setup,
        GROUP_LAUNCHERS="\n".join(launchers),
        FUSED_SOURCE_LAUNCH=fused_source_launch,
    )
    return cuda_translation_unit(tuple(kernels), launcher)


def generate_uvw_backward_cuda(
    phi_dim: int,
    weight_numel: int,
    x_dim: int,
    sh_dim: int,
    out_dim: int,
    groups: tuple[ReceiverGroup, ...],
    scratch_bytes: int,
    include_sh_grad: bool,
    include_grad_x: bool,
    compute_grad_radial_linear: bool,
    compute_grad_phi: bool = True,
) -> str:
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
        _resolve_backward_plan(
            groups, phi_dim, compute_grad_radial_linear
        ),
        compute_grad_phi=compute_grad_phi,
    )


__all__ = ["generate_uvw_backward_cuda"]
