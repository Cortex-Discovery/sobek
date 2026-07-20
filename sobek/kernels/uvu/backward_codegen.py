"""Emit tied-channel UVU first-backward CUDA source."""

from __future__ import annotations

from functools import lru_cache

from sobek.kernels.codegen.source import (
    CudaFragment,
    cuda_float,
    cuda_translation_unit,
    feature_index,
    indent_cuda,
    render_cuda_template,
)
from sobek.kernels.config import DEFAULT_CODEGEN_CONFIG, CodegenConfig
from sobek.kernels.uvu.spec import (
    UVUGroup,
    UVUPath,
    UVUSpec,
    uvu_input_groups,
)
_TEMPLATE_PACKAGE = "sobek.kernels.uvu"


def _source_path(spec: UVUSpec, group: UVUGroup, path: UVUPath) -> str:
    radial = CudaFragment()
    updates = CudaFragment()
    for emb in range(spec.phi_dim):
        radial.line(
            "radial += phi[edge * {phi_dim} + {emb}] * "
            "radial_linear[{weight_index} + channel];",
            phi_dim=spec.phi_dim,
            emb=emb,
            weight_index=emb * spec.weight_numel + path.weight_offset,
        )
    for term in path.terms:
        grad_out_index = feature_index(
            "receiver",
            spec.out_dim,
            group.out_start,
            group.channels,
            term.m_out,
            "channel",
        )
        updates.line(
            "acc_{m_in} += grad_out[{grad_out_index}] * radial * "
            "sh[edge * {sh_dim} + {sh_index}] * {coefficient};",
            m_in=term.m_in,
            grad_out_index=grad_out_index,
            sh_dim=spec.sh_dim,
            sh_index=path.sh_start + term.m_sh,
            coefficient=cuda_float(path.path_weight * term.coefficient),
        )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_source_path.cu.in",
        RADIAL=indent_cuda(radial.render(), 8),
        UPDATES=indent_cuda(updates.render(), 8),
    ).rstrip()


def _source_kernel(spec: UVUSpec) -> str:
    input_blocks = []
    tile_start = 0
    for input_group in uvu_input_groups(spec):
        channel_tiles = (input_group.channels + 31) // 32
        accumulators = CudaFragment()
        stores = CudaFragment()
        for m_in in range(input_group.dim_in):
            accumulators.line("float acc_{m_in} = 0.0f;", m_in=m_in)
            stores.line(
                "grad_x[{index}] = acc_{m_in};",
                index=feature_index(
                    "node",
                    spec.x_dim,
                    input_group.in_start,
                    input_group.channels,
                    m_in,
                    "channel",
                ),
                m_in=m_in,
            )
        path_blocks = tuple(
            _source_path(
                spec,
                spec.groups[group_index],
                spec.groups[group_index].paths[path_index],
            )
            for group_index, path_index in input_group.paths
        )
        input_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/backward_source_input.cu.in",
                TILE_START=tile_start,
                TILE_END=tile_start + channel_tiles,
                CHANNELS=input_group.channels,
                ACCUMULATORS=indent_cuda(accumulators.render(), 6),
                PATH_BLOCKS="\n".join(path_blocks),
                STORES=indent_cuda(stores.render(), 6),
            ).rstrip()
        )
        tile_start += channel_tiles
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_source.cu.in",
        TILE_COUNT=tile_start,
        INPUT_BLOCKS="\n".join(input_blocks),
    )


def _edge_path(
    spec: UVUSpec,
    group: UVUGroup,
    path: UVUPath,
    edge_width: int,
    *,
    compute_sh_grad: bool,
    compute_phi_grad: bool,
) -> str:
    radial = CudaFragment()
    term_updates = CudaFragment()
    phi_updates = CudaFragment()
    if compute_sh_grad:
        for emb in range(spec.phi_dim):
            radial.line(
                "radial += phi[edge * {phi_dim} + {emb}] * "
                "radial_linear[{weight_index} + channel];",
                phi_dim=spec.phi_dim,
                emb=emb,
                weight_index=emb * spec.weight_numel + path.weight_offset,
            )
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
        if compute_phi_grad:
            term_updates.line(
                "grad_radial += grad_out[{grad_out_index}] * x[{x_index}] "
                "* sh[{sh_index}] * {coefficient};",
                grad_out_index=grad_out_index,
                x_index=x_index,
                sh_index=sh_index,
                coefficient=coefficient,
            )
        if compute_sh_grad:
            term_updates.line(
                "grad_sh_values[{component}] += grad_out[{grad_out_index}] "
                "* radial * x[{x_index}] * {coefficient};",
                component=path.sh_start + term.m_sh,
                grad_out_index=grad_out_index,
                x_index=x_index,
                coefficient=coefficient,
            )
    if compute_phi_grad:
        for emb in range(spec.phi_dim):
            phi_updates.line(
                "grad_phi_values[{emb}] += grad_radial * "
                "radial_linear[{weight_index} + channel];",
                emb=emb,
                weight_index=emb * spec.weight_numel + path.weight_offset,
            )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_edge_path.cu.in",
        CHANNELS=path.channels,
        EDGE_WIDTH=edge_width,
        RADIAL_DECLARATION="float radial = 0.0f;" if compute_sh_grad else "",
        RADIAL=indent_cuda(radial.render(), 4),
        GRAD_RADIAL_DECLARATION=(
            "float grad_radial = 0.0f;" if compute_phi_grad else ""
        ),
        TERM_UPDATES=indent_cuda(term_updates.render(), 4),
        PHI_UPDATES=indent_cuda(phi_updates.render(), 4),
    ).rstrip()


def _edge_component_fragments(
    spec: UVUSpec,
    edge_width: int,
    *,
    compute_sh_grad: bool,
    compute_phi_grad: bool,
) -> dict[str, str]:
    values: dict[str, str] = {}
    for name, enabled, count, pointer in (
        ("SH", compute_sh_grad, spec.sh_dim, "grad_sh"),
        ("PHI", compute_phi_grad, spec.phi_dim, "grad_phi"),
    ):
        if not enabled:
            values[f"{name}_DECLARATION"] = ""
            values[f"{name}_REDUCTION"] = ""
            values[f"{name}_STORE"] = ""
            continue
        variable = f"grad_{name.lower()}_values"
        index_name = "component" if name == "SH" else "emb"
        declaration = f"float {variable}[{count}] = {{0.0f}};"
        reduction = CudaFragment()
        reduction.line("#pragma unroll")
        reduction.line(
            "for (int {index} = 0; {index} < {count}; ++{index})",
            index=index_name,
            count=count,
        )
        reduction.line(
            "  {variable}[{index}] += __shfl_down_sync(0xffffffffu, "
            "{variable}[{index}], offset, {edge_width});",
            variable=variable,
            index=index_name,
            edge_width=edge_width,
        )
        store = CudaFragment()
        store.line("#pragma unroll")
        store.line(
            "for (int {index} = 0; {index} < {count}; ++{index})",
            index=index_name,
            count=count,
        )
        store.line(
            "  {pointer}[edge * {count} + {index}] = {variable}[{index}];",
            pointer=pointer,
            count=count,
            index=index_name,
            variable=variable,
        )
        values[f"{name}_DECLARATION"] = declaration
        values[f"{name}_REDUCTION"] = reduction.render()
        values[f"{name}_STORE"] = store.render()
    return values


def _edge_kernel(
    spec: UVUSpec,
    *,
    edge_width: int,
    compute_sh_grad: bool,
    compute_phi_grad: bool,
    kernel_name: str,
) -> str:
    edges_per_warp = 32 // edge_width
    path_blocks = tuple(
        _edge_path(
            spec,
            group,
            path,
            edge_width,
            compute_sh_grad=compute_sh_grad,
            compute_phi_grad=compute_phi_grad,
        )
        for group in spec.groups
        for path in group.paths
    )
    components = _edge_component_fragments(
        spec,
        edge_width,
        compute_sh_grad=compute_sh_grad,
        compute_phi_grad=compute_phi_grad,
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_edge.cu.in",
        KERNEL_NAME=kernel_name,
        EDGE_MASK=edge_width - 1,
        EDGE_WIDTH=edge_width,
        EDGES_PER_WARP=edges_per_warp,
        REDUCTION_START=edge_width // 2,
        PHI_DECLARATION=indent_cuda(components["PHI_DECLARATION"], 4),
        SH_DECLARATION=indent_cuda(components["SH_DECLARATION"], 4),
        PATH_BLOCKS="\n".join(path_blocks),
        PHI_REDUCTION=indent_cuda(components["PHI_REDUCTION"], 6),
        SH_REDUCTION=indent_cuda(components["SH_REDUCTION"], 4),
        PHI_STORE=indent_cuda(components["PHI_STORE"], 6),
        SH_STORE=indent_cuda(components["SH_STORE"], 4),
    )


def _grad_a_path(
    spec: UVUSpec,
    path: UVUPath,
    work_start: int,
    node_reduction: str,
) -> tuple[str, int]:
    channel_tiles = (path.channels + 31) // 32
    work_end = work_start + spec.phi_dim * channel_tiles
    return (
        render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/backward_grad_a_path.cu.in",
            WORK_START=work_start,
            WORK_END=work_end,
            CHANNEL_TILES=channel_tiles,
            CHANNELS=path.channels,
            NODE_REDUCTION=indent_cuda(node_reduction, 8),
            WEIGHT_NUMEL=spec.weight_numel,
            WEIGHT_OFFSET=path.weight_offset,
        ).rstrip(),
        work_end,
    )


def _grad_a_group_blocks(
    spec: UVUSpec,
    group: UVUGroup,
    work_start: int,
    aggregate: str,
) -> tuple[str, int]:
    path_blocks = []
    for path in group.paths:
        reduction = CudaFragment()
        reduction.line(
            "for (int64_t local_node = 0; local_node < node_count; "
            "++local_node) {"
        )
        reduction.line("  #pragma unroll")
        reduction.line(
            "  for (int m_out = 0; m_out < {dim_out}; ++m_out) {{",
            dim_out=group.dim_out,
        )
        out_index = feature_index(
            "(node_start + local_node)",
            spec.out_dim,
            group.out_start,
            group.channels,
            "m_out",
            "channel",
        )
        reduction.line(
            "    const int64_t row = local_node * {dim_out} + m_out;",
            dim_out=group.dim_out,
        )
        reduction.line(
            "    value += {aggregate}[row * {inner} + {inner_offset} + "
            "emb * {channels} + channel] * grad_out[{out_index}];",
            aggregate=aggregate,
            inner=group.inner,
            inner_offset=path.inner_offset,
            channels=path.channels,
            out_index=out_index,
        )
        reduction.line("  }")
        reduction.line("}")
        block, work_start = _grad_a_path(
            spec, path, work_start, reduction.render()
        )
        path_blocks.append(block)
    return "\n".join(path_blocks), work_start


def _grad_a_kernel(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
) -> str:
    path_blocks = []
    work_count = 0
    for path in group.paths:
        reduction = (
            "for (int64_t local_node = 0; local_node < node_count; "
            "++local_node)\n"
            f"  value += aggregate[local_node * {group.inner} + "
            f"{path.inner_offset} + emb * {path.channels} + channel];"
        )
        block, work_count = _grad_a_path(
            spec, path, work_count, reduction
        )
        path_blocks.append(block)
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_grad_a.cu.in",
        GROUP_INDEX=group_index,
        WORK_COUNT=work_count,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _contracted_grad_a_path(
    spec: UVUSpec,
    group: UVUGroup,
    path: UVUPath,
    path_index: int,
    embedding_tile: int,
) -> str:
    declarations = CudaFragment()
    coupled = CudaFragment()
    angular = CudaFragment()
    output_contraction = CudaFragment()
    phi_loads = CudaFragment()
    updates = CudaFragment()
    stores = CudaFragment()
    for local_emb in range(embedding_tile):
        declarations.line(
            "float value_{local_emb} = 0.0f;",
            local_emb=local_emb,
        )
    for m_out in range(group.dim_out):
        out_index = feature_index(
            "node",
            spec.out_dim,
            group.out_start,
            group.channels,
            m_out,
            "channel",
        )
        declarations.line(
            "const float grad_out_{m_out} = grad_out[{out_index}];",
            m_out=m_out,
            out_index=out_index,
        )
        coupled.line("float coupled_{m_out} = 0.0f;", m_out=m_out)
    for term in path.terms:
        x_index = feature_index(
            "src",
            spec.x_dim,
            path.in_start,
            path.channels,
            term.m_in,
            "channel",
        )
        angular.line(
            "coupled_{m_out} += x[{x_index}] * "
            "sh[edge * {sh_dim} + {sh_index}] * {coefficient};",
            m_out=term.m_out,
            x_index=x_index,
            sh_dim=spec.sh_dim,
            sh_index=path.sh_start + term.m_sh,
            coefficient=cuda_float(path.path_weight * term.coefficient),
        )
    vectorized = spec.phi_dim % 4 == 0
    if vectorized:
        for vector in range(embedding_tile // 4):
            offset = 4 * vector
            if spec.phi_dim % embedding_tile and offset >= 4:
                phi_loads.line(
                    "const float4 phi_vector_{vector} = "
                    "embedding_tile * {embedding_tile} + {offset} "
                    "< {phi_dim} ? reinterpret_cast<const float4*>(phi + "
                    "edge * {phi_dim} + embedding_tile * "
                    "{embedding_tile})[{vector}] : "
                    "make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
                    vector=vector,
                    phi_dim=spec.phi_dim,
                    embedding_tile=embedding_tile,
                    offset=offset,
                )
            else:
                phi_loads.line(
                    "const float4 phi_vector_{vector} = "
                    "reinterpret_cast<const float4*>(phi + edge * "
                    "{phi_dim} + embedding_tile * "
                    "{embedding_tile})[{vector}];",
                    vector=vector,
                    phi_dim=spec.phi_dim,
                    embedding_tile=embedding_tile,
                )
        phi_values = tuple(
            f"phi_vector_{vector}.{component}"
            for vector in range(embedding_tile // 4)
            for component in ("x", "y", "z", "w")
        )
    else:
        phi_values = tuple(
            f"phi[edge * {spec.phi_dim} + embedding_tile * "
            f"{embedding_tile} + {local_emb}]"
            for local_emb in range(embedding_tile)
        )
    output_contraction.line("float coupled_out = 0.0f;")
    for m_out in range(group.dim_out):
        output_contraction.line(
            "coupled_out += grad_out_{m_out} * coupled_{m_out};",
            m_out=m_out,
        )
    for local_emb in range(embedding_tile):
        component = f"embedding_tile * {embedding_tile} + {local_emb}"
        updates.line(
            "if ({component} < {phi_dim}) value_{local_emb} += "
            "{phi_value} * coupled_out;",
            component=component,
            phi_dim=spec.phi_dim,
            local_emb=local_emb,
            phi_value=phi_values[local_emb],
        )
        stores.line(
            "if ({component} < {phi_dim}) aggregate[local_node * {inner} + "
            "{inner_offset} + ({component}) * {channels} + channel] = "
            "value_{local_emb};",
            component=component,
            phi_dim=spec.phi_dim,
            inner=group.inner,
            inner_offset=path.inner_offset,
            channels=path.channels,
            local_emb=local_emb,
        )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_contracted_path.cu.in",
        PATH_INDEX=path_index,
        CHANNELS=path.channels,
        DECLARATIONS=indent_cuda(declarations.render(), 6),
        COUPLED_DECLARATIONS=indent_cuda(coupled.render(), 8),
        ANGULAR=indent_cuda(angular.render(), 8),
        OUTPUT_CONTRACTION=indent_cuda(output_contraction.render(), 8),
        PHI_LOADS=indent_cuda(phi_loads.render(), 8),
        UPDATES=indent_cuda(updates.render(), 8),
        STORES=indent_cuda(stores.render(), 6),
    ).rstrip()


def _contracted_grad_a_aggregate_kernel(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
    embedding_tile: int,
) -> str:
    embedding_tiles = (spec.phi_dim + embedding_tile - 1) // embedding_tile
    channel_tiles = (group.channels + 31) // 32
    path_blocks = tuple(
        _contracted_grad_a_path(
            spec, group, path, path_index, embedding_tile
        )
        for path_index, path in enumerate(group.paths)
    )
    work_per_node = len(group.paths) * embedding_tiles * channel_tiles
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_contracted_aggregate.cu.in",
        GROUP_INDEX=group_index,
        WORK_PER_NODE=work_per_node,
        CHANNEL_TILES=channel_tiles,
        EMBEDDING_TILES=embedding_tiles,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _retained_grad_a_kernel(spec: UVUSpec) -> str:
    aggregate_arguments = ", ".join(
        f"const float* __restrict__ aggregate_{index}"
        for index in range(len(spec.groups))
    )
    group_blocks = []
    work_count = 0
    for group_index, group in enumerate(spec.groups):
        blocks, work_count = _grad_a_group_blocks(
            spec,
            group,
            work_count,
            f"aggregate_{group_index}",
        )
        group_blocks.append(blocks)
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_retained_grad_a.cu.in",
        AGGREGATE_ARGUMENTS=aggregate_arguments,
        WORK_COUNT=work_count,
        GROUP_BLOCKS="\n".join(group_blocks),
    )


def _grad_a_launcher(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
    scratch_bytes: int,
) -> str:
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_grad_a_launcher.cu.in",
        GROUP_COUNT=len(spec.groups),
        SCRATCH_BYTES=scratch_bytes,
        BYTES_PER_NODE=4 * group.inner,
        GROUP_INDEX=group_index,
        INNER=group.inner,
    ).rstrip()


@lru_cache(maxsize=192)
def _generate_uvu_backward_cuda(
    spec: UVUSpec,
    config: CodegenConfig,
    compute_grad_x: bool,
    include_sh_grad: bool,
    compute_grad_phi: bool,
    compute_grad_radial_linear: bool,
) -> str:
    edge_width = 16 if max(group.dim_out for group in spec.groups) >= 5 else 32
    embedding_tile = min(8, spec.phi_dim)
    kernels = []
    if compute_grad_x:
        kernels.append(_source_kernel(spec))
    if include_sh_grad and compute_grad_phi:
        kernel_name = "sobek_uvu_edge_grad"
    elif include_sh_grad:
        kernel_name = "sobek_uvu_edge_grad_sh"
    elif compute_grad_phi:
        kernel_name = "sobek_uvu_edge_grad_phi"
    else:
        kernel_name = ""
    if kernel_name:
        kernels.append(
            _edge_kernel(
                spec,
                edge_width=edge_width,
                compute_sh_grad=include_sh_grad,
                compute_phi_grad=compute_grad_phi,
                kernel_name=kernel_name,
            )
        )
    edge_grad_launches = (
        render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/backward_edge_launch.cu.in",
            KERNEL_NAME=kernel_name,
        ).rstrip()
        if kernel_name
        else ""
    )

    retained_grad_a_launcher = ""
    if compute_grad_radial_linear:
        kernels.append(_retained_grad_a_kernel(spec))
        grad_a_launchers = []
        for group_index, group in enumerate(spec.groups):
            kernels.append(
                _contracted_grad_a_aggregate_kernel(
                    spec,
                    group,
                    group_index,
                    embedding_tile,
                )
            )
            kernels.append(_grad_a_kernel(spec, group, group_index))
            grad_a_launchers.append(
                _grad_a_launcher(
                    spec,
                    group,
                    group_index,
                    config.receiver_scratch_bytes,
                )
            )
        retained_arguments = ", ".join(
            f"receiver_aggregates[{index}].data_ptr<float>()"
            for index in range(len(spec.groups))
        )
        retained_grad_a_launcher = render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/backward_retained_dispatch.cu.in",
            GROUP_COUNT=len(spec.groups),
            RETAINED_ARGUMENTS=retained_arguments,
            GRAD_A_LAUNCHERS="\n".join(grad_a_launchers),
        ).rstrip()

    source_grad_x_launch = ""
    if compute_grad_x:
        source_grad_x_launch = (
            "  sobek_uvu_source_grad_x<<<sobek_sm_count * 4, 256, 0, stream>>>(\n"
            "      grad_out.data_ptr<float>(), sh.data_ptr<float>(), "
            "phi.data_ptr<float>(),\n"
            "      radial_linear.data_ptr<float>(), rows.data_ptr<int64_t>(),\n"
            "      source_perm.data_ptr<int64_t>(), "
            "source_row_ptr.data_ptr<int64_t>(),\n"
            "      x.size(0), grad_x.data_ptr<float>());"
        )
    launcher = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/backward_launcher.cu.in",
        SOURCE_GRAD_X_LAUNCH=source_grad_x_launch,
        EDGE_GRAD_LAUNCHES=edge_grad_launches,
        RETAINED_GRAD_A_LAUNCHER=retained_grad_a_launcher,
    )
    return cuda_translation_unit(tuple(kernels), launcher)


@lru_cache(maxsize=192)
def generate_uvu_backward_cuda(
    tp_layout: UVUSpec,
    *,
    compute_grad_x: bool = True,
    include_sh_grad: bool,
    compute_grad_phi: bool = True,
    compute_grad_radial_linear: bool = True,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> str:
    return _generate_uvu_backward_cuda(
        tp_layout,
        config,
        compute_grad_x,
        include_sh_grad,
        compute_grad_phi,
        compute_grad_radial_linear,
    )


__all__ = ["generate_uvu_backward_cuda"]
