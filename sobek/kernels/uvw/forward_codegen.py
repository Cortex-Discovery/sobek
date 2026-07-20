"""Emit the UVW forward CUDA translation unit from a prepared layout."""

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
from sobek.kernels.config import (
    DEFAULT_CODEGEN_CONFIG,
    CodegenConfig,
    configure_cuda_gemm_precision,
)
from sobek.kernels.uvw.spec import (
    ReceiverGroup,
    ReceiverPath,
    UVWSpec,
)


_TEMPLATE_PACKAGE = "sobek.kernels.uvw"
def _coupling_fragment(
    spec: UVWSpec,
    path: ReceiverPath,
    *,
    m_out: int | None = None,
) -> str:
    coupling = CudaFragment()
    for term in path.terms:
        if m_out is not None and term.m_out != m_out:
            continue
        accumulator = "coupled" if m_out is None else f"coupled_{m_out}"
        predicate = f"if (m_out == {term.m_out}) " if m_out is None else ""
        x_index = feature_index(
            "src",
            spec.x_dim,
            path.in_start,
            path.in_channels,
            term.m_in,
            "input",
        )
        sh_index = path.sh_start + term.m_sh
        coefficient = cuda_float(path.path_weight * term.coefficient)
        coupling.line(
            "{predicate}{accumulator} += x[{x_index}] * "
            "sh[edge * {sh_dim} + {sh_index}] * {coefficient};",
            predicate=predicate,
            accumulator=accumulator,
            x_index=x_index,
            sh_dim=spec.sh_dim,
            sh_index=sh_index,
            coefficient=coefficient,
        )
    return coupling.render()


def _phi_update_fragment(
    spec: UVWSpec,
    accumulator_couplings: tuple[tuple[str, str], ...],
    *,
    vectorize_phi: bool,
) -> str:
    updates = CudaFragment()
    if vectorize_phi and spec.phi_dim % 4 == 0:
        for vector in range(spec.phi_dim // 4):
            updates.line(
                "const float4 phi_vector_{vector} = "
                "reinterpret_cast<const float4*>(phi + edge * "
                "{phi_dim})[{vector}];",
                vector=vector,
                phi_dim=spec.phi_dim,
            )
            for accumulator, coupled in accumulator_couplings:
                for lane, component in enumerate(("x", "y", "z", "w")):
                    updates.line(
                        "{accumulator}[{emb}] += phi_vector_{vector}."
                        "{component} * {coupled};",
                        accumulator=accumulator,
                        emb=vector * 4 + lane,
                        vector=vector,
                        component=component,
                        coupled=coupled,
                    )
        return updates.render()

    for accumulator, coupled in accumulator_couplings:
        for emb in range(spec.phi_dim):
            updates.line(
                "{accumulator}[{emb}] += phi[edge * {phi_dim} + {emb}] "
                "* {coupled};",
                accumulator=accumulator,
                emb=emb,
                phi_dim=spec.phi_dim,
                coupled=coupled,
            )
    return updates.render()


def _store_fragment(
    spec: UVWSpec,
    group: ReceiverGroup,
    path: ReceiverPath,
    m_outs: tuple[int | str, ...],
) -> str:
    stores = CudaFragment()
    for m_out in m_outs:
        accumulator = "values" if m_out == "m_out" else f"values_{m_out}"
        for emb in range(spec.phi_dim):
            inner_index = path.inner_offset + emb * path.in_channels
            stores.line(
                "aggregate[(local_node * {dim_out} + {m_out}) * {inner} + "
                "{inner_index} + input] = {accumulator}[{emb}];",
                dim_out=group.dim_out,
                m_out=m_out,
                inner=group.inner,
                inner_index=inner_index,
                accumulator=accumulator,
                emb=emb,
            )
    return stores.render()


def _aggregate_path(
    spec: UVWSpec,
    group: ReceiverGroup,
    path: ReceiverPath,
    input_start: int,
    *,
    vectorize_phi: bool,
) -> str:
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_aggregate_path.cu.in",
        INPUT_START=input_start,
        INPUT_END=input_start + path.in_channels,
        PHI_DIM=spec.phi_dim,
        COUPLING=indent_cuda(_coupling_fragment(spec, path), 8),
        PHI_UPDATES=indent_cuda(
            _phi_update_fragment(
                spec,
                (("values", "coupled"),),
                vectorize_phi=vectorize_phi,
            ),
            8,
        ),
        STORES=indent_cuda(
            _store_fragment(spec, group, path, ("m_out",)),
            6,
        ),
    ).rstrip()


def _aggregate_kernel(
    spec: UVWSpec,
    group: ReceiverGroup,
    group_index: int,
    *,
    vectorize_phi: bool,
) -> str:
    total_inputs = sum(path.in_channels for path in group.paths)
    path_blocks = []
    input_start = 0
    for path in group.paths:
        path_blocks.append(
            _aggregate_path(
                spec,
                group,
                path,
                input_start,
                vectorize_phi=vectorize_phi,
            )
        )
        input_start += path.in_channels
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_aggregate.cu.in",
        GROUP_INDEX=group_index,
        WORK_PER_NODE=group.dim_out * total_inputs,
        TOTAL_INPUTS=total_inputs,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _mout_aggregate_path(
    spec: UVWSpec,
    group: ReceiverGroup,
    path: ReceiverPath,
    input_start: int,
    m_outs: tuple[int, ...],
    *,
    vectorize_phi: bool,
) -> str:
    declarations = CudaFragment()
    coupling = CudaFragment()
    for m_out in m_outs:
        declarations.line(
            "float values_{m_out}[{phi_dim}] = {{0.0f}};",
            m_out=m_out,
            phi_dim=spec.phi_dim,
        )
        coupling.line("float coupled_{m_out} = 0.0f;", m_out=m_out)
        coupling.extend(_coupling_fragment(spec, path, m_out=m_out).splitlines())
    accumulator_couplings = tuple(
        (f"values_{m_out}", f"coupled_{m_out}") for m_out in m_outs
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_mout_path.cu.in",
        INPUT_START=input_start,
        INPUT_END=input_start + path.in_channels,
        VALUE_DECLARATIONS=indent_cuda(declarations.render(), 6),
        COUPLING=indent_cuda(coupling.render(), 8),
        PHI_UPDATES=indent_cuda(
            _phi_update_fragment(
                spec,
                accumulator_couplings,
                vectorize_phi=vectorize_phi,
            ),
            8,
        ),
        STORES=indent_cuda(
            _store_fragment(spec, group, path, m_outs),
            6,
        ),
    ).rstrip()


def _mout_aggregate_kernels(
    spec: UVWSpec,
    group: ReceiverGroup,
    group_index: int,
    *,
    vectorize_phi: bool,
) -> str:
    total_inputs = sum(path.in_channels for path in group.paths)
    kernels = []
    for start in range(0, group.dim_out, 4):
        m_outs = tuple(range(start, min(start + 4, group.dim_out)))
        path_blocks = []
        input_start = 0
        for path in group.paths:
            path_blocks.append(
                _mout_aggregate_path(
                    spec,
                    group,
                    path,
                    input_start,
                    m_outs,
                    vectorize_phi=vectorize_phi,
                )
            )
            input_start += path.in_channels
        kernels.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/forward_mout_aggregate.cu.in",
                GROUP_INDEX=group_index,
                M_OUT_SUFFIX="_".join(str(m_out) for m_out in m_outs),
                TOTAL_INPUTS=total_inputs,
                PATH_BLOCKS="\n".join(path_blocks),
            ).rstrip()
        )
    return "\n\n".join(kernels)


def _group_pack_kernel(
    spec: UVWSpec,
    group: ReceiverGroup,
    group_index: int,
) -> str:
    path_blocks = []
    for path in group.paths:
        start = path.inner_offset * group.out_channels
        path_width = path.in_channels * group.out_channels
        path_blocks.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/forward_pack_path.cu.in",
                START=start,
                END=start + spec.phi_dim * path_width,
                PATH_WIDTH=path_width,
                WEIGHT_NUMEL=spec.weight_numel,
                WEIGHT_OFFSET=path.weight_offset,
            ).rstrip()
        )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_pack.cu.in",
        GROUP_INDEX=group_index,
        PACKED_ELEMENTS=group.inner * group.out_channels,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _add_kernel(
    spec: UVWSpec,
    group: ReceiverGroup,
    group_index: int,
) -> str:
    out_index = feature_index(
        "(node_start + local_node)",
        spec.out_dim,
        group.out_start,
        group.out_channels,
        "m_out",
        "cout",
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_add.cu.in",
        GROUP_INDEX=group_index,
        OUTPUTS_PER_NODE=group.dim_out * group.out_channels,
        OUT_CHANNELS=group.out_channels,
        DIM_OUT=group.dim_out,
        OUT_INDEX=out_index,
    )


def _specialized_aggregate_launches(
    group: ReceiverGroup,
    group_index: int,
) -> str:
    specialized_launches = []
    for start in range(0, group.dim_out, 4):
        m_outs = range(start, min(start + 4, group.dim_out))
        specialized_launches.append(
            render_cuda_template(
                _TEMPLATE_PACKAGE,
                "templates/forward_specialized_launch.cu.in",
                GROUP_INDEX=group_index,
                M_OUT_SUFFIX="_".join(str(m_out) for m_out in m_outs),
            ).rstrip()
        )
    return "\n".join(specialized_launches)


def _group_launcher(
    group: ReceiverGroup,
    group_index: int,
    scratch_bytes: int,
    mout_specialized: bool,
) -> str:
    bytes_per_node = 4 * group.dim_out * (group.inner + group.out_channels)
    aggregate_launch = (
        _specialized_aggregate_launches(group, group_index)
        if mout_specialized
        else render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/forward_aggregate_launch.cu.in",
            GROUP_INDEX=group_index,
        ).rstrip()
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_group_launcher.cu.in",
        GROUP_INDEX=group_index,
        SCRATCH_BYTES=scratch_bytes,
        BYTES_PER_NODE=bytes_per_node,
        DIM_OUT=group.dim_out,
        INNER=group.inner,
        OUT_CHANNELS=group.out_channels,
        AGGREGATE_LAUNCH=aggregate_launch,
    ).rstrip()


@lru_cache(maxsize=96)
def _generate_forward_cuda(
    spec: UVWSpec,
    config: CodegenConfig,
) -> str:
    vectorize_phi = spec.phi_dim % 4 == 0
    max_dim_out = max(group.dim_out for group in spec.groups)
    specialized_groups = {
        index
        for index, group in enumerate(spec.groups)
        if max_dim_out >= 5 and group.dim_out >= 3
    }
    kernels = []
    group_launchers = []
    for group_index, group in enumerate(spec.groups):
        mout_specialized = group_index in specialized_groups
        if mout_specialized:
            kernels.append(
                _mout_aggregate_kernels(
                    spec,
                    group,
                    group_index,
                    vectorize_phi=vectorize_phi,
                )
            )
        else:
            kernels.append(
                _aggregate_kernel(
                    spec,
                    group,
                    group_index,
                    vectorize_phi=vectorize_phi,
                )
            )
        kernels.append(_group_pack_kernel(spec, group, group_index))
        kernels.append(_add_kernel(spec, group, group_index))
        group_launchers.append(
            _group_launcher(
                group,
                group_index,
                config.receiver_scratch_bytes,
                mout_specialized,
            )
        )
    launcher = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_launcher.cu.in",
        OUT_DIM=spec.out_dim,
        GROUP_LAUNCHERS="\n".join(group_launchers),
    )
    return configure_cuda_gemm_precision(
        cuda_translation_unit(tuple(kernels), launcher),
        config,
    )


def generate_uvw_forward_cuda(
    tp_layout: UVWSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> str:
    """Render the receiver-owned UVW forward specialization."""

    spec = tp_layout
    return _generate_forward_cuda(spec, config)


__all__ = ["generate_uvw_forward_cuda"]
