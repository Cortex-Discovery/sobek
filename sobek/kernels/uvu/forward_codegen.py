"""Emit the tied-channel UVU forward CUDA translation unit."""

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
from sobek.kernels.uvu.aggregate_codegen import generate_uvu_aggregate_kernel
from sobek.kernels.uvu.spec import UVUGroup, UVUPath, UVUSpec


_TEMPLATE_PACKAGE = "sobek.kernels.uvu"
def _add_kernel(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
) -> str:
    path_updates = CudaFragment()
    for path in group.paths:
        path_updates.line(
            "value += aggregate[(row * {inner}) + {inner_offset} + "
            "emb * {channels} + channel] * radial_linear[emb * "
            "{weight_numel} + {weight_offset} + channel];",
            inner=group.inner,
            inner_offset=path.inner_offset,
            channels=path.channels,
            weight_numel=spec.weight_numel,
            weight_offset=path.weight_offset,
        )
    out_index = feature_index(
        "(node_start + local_node)",
        spec.out_dim,
        group.out_start,
        group.channels,
        "m_out",
        "channel",
    )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_add.cu.in",
        GROUP_INDEX=group_index,
        OUTPUTS_PER_NODE=group.dim_out * group.channels,
        CHANNELS=group.channels,
        DIM_OUT=group.dim_out,
        PHI_DIM=spec.phi_dim,
        PATH_UPDATES=indent_cuda(path_updates.render(), 6),
        OUT_INDEX=out_index,
    )


def _direct_path(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
    path: UVUPath,
) -> str:
    radial = CudaFragment()
    coupled_declarations = CudaFragment()
    angular = CudaFragment()
    value_updates = CudaFragment()
    for emb in range(spec.phi_dim):
        radial.line(
            "radial += phi[edge * {phi_dim} + {emb}] * "
            "radial_linear[{weight_index} + channel];",
            phi_dim=spec.phi_dim,
            emb=emb,
            weight_index=emb * spec.weight_numel + path.weight_offset,
        )
    for m_out in range(group.dim_out):
        coupled_declarations.line(
            "float coupled_{m_out} = 0.0f;", m_out=m_out
        )
        value_updates.line(
            "value_{group_index}_{m_out} += radial * coupled_{m_out};",
            group_index=group_index,
            m_out=m_out,
        )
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
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_direct_path.cu.in",
        RADIAL=indent_cuda(radial.render(), 8),
        COUPLED_DECLARATIONS=indent_cuda(
            coupled_declarations.render(), 8
        ),
        ANGULAR=indent_cuda(angular.render(), 8),
        VALUE_UPDATES=indent_cuda(value_updates.render(), 8),
    ).rstrip()


def _direct_kernel(
    spec: UVUSpec,
    groups: tuple[tuple[int, UVUGroup], ...],
    kernel_name: str,
) -> str:
    group = groups[0][1]
    channel_tiles = (group.channels + 31) // 32
    work_count = f"node_count * {channel_tiles}"
    work_decode = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_direct_decode.cu.in",
        CHANNEL_TILES=channel_tiles,
    ).rstrip()

    value_declarations = CudaFragment()
    stores = CudaFragment()
    path_blocks = []
    for group_index, direct_group in groups:
        for m_out in range(direct_group.dim_out):
            value_declarations.line(
                "float value_{group_index}_{m_out} = 0.0f;",
                group_index=group_index,
                m_out=m_out,
            )
            stores.line(
                "out[{out_index}] = value_{group_index}_{m_out};",
                out_index=feature_index(
                    "node",
                    spec.out_dim,
                    direct_group.out_start,
                    direct_group.channels,
                    m_out,
                    "channel",
                ),
                group_index=group_index,
                m_out=m_out,
            )
        path_blocks.extend(
            _direct_path(spec, direct_group, group_index, path)
            for path in direct_group.paths
        )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_direct.cu.in",
        KERNEL_NAME=kernel_name,
        WORK_COUNT=work_count,
        WORK_DECODE=work_decode,
        CHANNELS=group.channels,
        VALUE_DECLARATIONS=indent_cuda(value_declarations.render(), 6),
        EDGE_BOUNDS="",
        EDGE_START="row_ptr[node]",
        EDGE_END="row_ptr[node + 1]",
        PATH_BLOCKS="\n".join(path_blocks),
        STORES=indent_cuda(stores.render(), 6),
    )


def _group_launcher(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
    scratch_bytes: int,
) -> str:
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_group_launcher.cu.in",
        GROUP_COUNT=len(spec.groups),
        GROUP_INDEX=group_index,
        SCRATCH_BYTES=scratch_bytes,
        BYTES_PER_NODE=4 * group.dim_out * group.inner,
        DIM_OUT=group.dim_out,
        INNER=group.inner,
        AGGREGATE_LAUNCH=render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/forward_group_aggregate_launch.cu.in",
            GROUP_INDEX=group_index,
        ).rstrip(),
    ).rstrip()


@lru_cache(maxsize=96)
def _generate_uvu_forward_cuda(
    spec: UVUSpec,
    config: CodegenConfig,
) -> str:
    embedding_tile = min(8, spec.phi_dim)
    kernels = []
    group_launchers = []
    for group_index, group in enumerate(spec.groups):
        kernels.append(
            generate_uvu_aggregate_kernel(
                spec, group, group_index, embedding_tile
            )
        )
        kernels.append(_add_kernel(spec, group, group_index))
        group_launchers.append(
            _group_launcher(
                spec,
                group,
                group_index,
                config.receiver_scratch_bytes,
            )
        )

    indexed_groups = tuple(enumerate(spec.groups))
    kernels.append(_direct_kernel(spec, indexed_groups, "fused"))

    launcher = render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/forward_launcher.cu.in",
        OUT_DIM=spec.out_dim,
        DIRECT_LAUNCH=render_cuda_template(
            _TEMPLATE_PACKAGE,
            "templates/forward_direct_launch.cu.in",
            KERNEL_NAME="fused",
            OUTPUT="out",
        ).rstrip(),
        GROUP_LAUNCHERS="\n".join(group_launchers),
    )
    return cuda_translation_unit(tuple(kernels), launcher)


@lru_cache(maxsize=96)
def generate_uvu_forward_cuda(
    tp_layout: UVUSpec,
    config: CodegenConfig = DEFAULT_CODEGEN_CONFIG,
) -> str:
    return _generate_uvu_forward_cuda(tp_layout, config)


__all__ = ["generate_uvu_forward_cuda"]
