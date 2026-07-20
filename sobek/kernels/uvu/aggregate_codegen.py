"""Shared UVU receiver-aggregate CUDA emitters."""

from __future__ import annotations

from sobek.kernels.codegen.source import (
    CudaFragment,
    cuda_float,
    feature_index,
    indent_cuda,
    render_cuda_template,
)
from sobek.kernels.uvu.spec import UVUGroup, UVUPath, UVUSpec


_TEMPLATE_PACKAGE = "sobek.kernels.uvu"


def _angular_updates(spec: UVUSpec, path: UVUPath, m_out: int) -> str:
    updates = CudaFragment()
    for term in path.terms:
        if term.m_out != m_out:
            continue
        x_index = feature_index(
            "src",
            spec.x_dim,
            path.in_start,
            path.channels,
            term.m_in,
            "channel",
        )
        updates.line(
            "coupled += x[{x_index}] * sh[edge * {sh_dim} + {sh_index}] "
            "* {coefficient};",
            x_index=x_index,
            sh_dim=spec.sh_dim,
            sh_index=path.sh_start + term.m_sh,
            coefficient=cuda_float(path.path_weight * term.coefficient),
        )
    return updates.render()


def generate_uvu_angular_switch(spec: UVUSpec, path: UVUPath) -> str:
    cases = []
    for m_out in range(max(term.m_out for term in path.terms) + 1):
        updates = _angular_updates(spec, path, m_out)
        if updates:
            cases.append(
                render_cuda_template(
                    _TEMPLATE_PACKAGE,
                    "templates/angular_case.cu.in",
                    M_OUT=m_out,
                    UPDATES=indent_cuda(updates, 10),
                ).rstrip()
            )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/angular_switch.cu.in",
        CASES="\n".join(cases),
    ).rstrip()


def _magnetic_path(
    spec: UVUSpec,
    group: UVUGroup,
    path: UVUPath,
    path_index: int,
    embedding_tile: int,
) -> str:
    declarations = CudaFragment()
    coupled_declarations = CudaFragment()
    angular = CudaFragment()
    updates = CudaFragment()
    stores = CudaFragment()
    for m_out in range(group.dim_out):
        coupled_declarations.line(
            "float coupled_{m_out} = 0.0f;", m_out=m_out
        )
        for local_emb in range(embedding_tile):
            declarations.line(
                "float value_{m_out}_{local_emb} = 0.0f;",
                m_out=m_out,
                local_emb=local_emb,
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

    vectorized_phi = spec.phi_dim % 4 == 0
    phi_loads = CudaFragment()
    if vectorized_phi:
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
                    embedding_tile=embedding_tile,
                    offset=offset,
                    phi_dim=spec.phi_dim,
                )
            else:
                phi_loads.line(
                    "const float4 phi_vector_{vector} = "
                    "reinterpret_cast<const float4*>(phi + edge * "
                    "{phi_dim} + embedding_tile * "
                    "{embedding_tile})[{vector}];",
                    vector=vector,
                    embedding_tile=embedding_tile,
                    phi_dim=spec.phi_dim,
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

    for m_out in range(group.dim_out):
        for local_emb in range(embedding_tile):
            component = f"embedding_tile * {embedding_tile} + {local_emb}"
            updates.line(
                "if ({component} < {phi_dim}) value_{m_out}_{local_emb} += "
                "{phi_value} * coupled_{m_out};",
                component=component,
                phi_dim=spec.phi_dim,
                m_out=m_out,
                local_emb=local_emb,
                phi_value=phi_values[local_emb],
            )
            stores.line(
                "if ({component} < {phi_dim}) aggregate[(local_node * "
                "{dim_out} + {m_out}) * {inner} + {inner_offset} + "
                "({component}) * {channels} + channel] = "
                "value_{m_out}_{local_emb};",
                component=component,
                phi_dim=spec.phi_dim,
                dim_out=group.dim_out,
                m_out=m_out,
                inner=group.inner,
                inner_offset=path.inner_offset,
                channels=path.channels,
                local_emb=local_emb,
            )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/magnetic_aggregate_path.cu.in",
        PATH_INDEX=path_index,
        CHANNELS=path.channels,
        DECLARATIONS=indent_cuda(declarations.render(), 6),
        COUPLED_DECLARATIONS=indent_cuda(coupled_declarations.render(), 8),
        ANGULAR=indent_cuda(angular.render(), 8),
        PHI_LOADS=indent_cuda(phi_loads.render(), 8),
        UPDATES=indent_cuda(updates.render(), 8),
        STORES=indent_cuda(stores.render(), 6),
    ).rstrip()


def _generate_uvu_magnetic_aggregate_kernel(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
    embedding_tile: int,
) -> str:
    channel_tiles = (group.channels + 31) // 32
    embedding_tiles = (spec.phi_dim + embedding_tile - 1) // embedding_tile
    path_blocks = tuple(
        _magnetic_path(
            spec,
            group,
            path,
            path_index,
            embedding_tile,
        )
        for path_index, path in enumerate(group.paths)
    )
    work_per_node = len(group.paths) * embedding_tiles * channel_tiles
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/magnetic_aggregate.cu.in",
        GROUP_INDEX=group_index,
        WORK_PER_NODE=work_per_node,
        CHANNEL_TILES=channel_tiles,
        EMBEDDING_TILES=embedding_tiles,
        PATH_BLOCKS="\n".join(path_blocks),
    )


def _aggregate_path(
    spec: UVUSpec,
    group: UVUGroup,
    path: UVUPath,
    path_index: int,
) -> str:
    updates = CudaFragment()
    stores = CudaFragment()
    for emb in range(spec.phi_dim):
        updates.line(
            "values[{emb}] += phi[edge * {phi_dim} + {emb}] * coupled;",
            emb=emb,
            phi_dim=spec.phi_dim,
        )
        stores.line(
            "aggregate[(local_node * {dim_out} + m_out) * {inner} + "
            "{inner_index} + channel] = values[{emb}];",
            dim_out=group.dim_out,
            inner=group.inner,
            inner_index=path.inner_offset + emb * path.channels,
            emb=emb,
        )
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/aggregate_path.cu.in",
        PATH_INDEX=path_index,
        CHANNELS=path.channels,
        PHI_DIM=spec.phi_dim,
        ANGULAR_SWITCH=indent_cuda(generate_uvu_angular_switch(spec, path), 8),
        UPDATES=indent_cuda(updates.render(), 8),
        STORES=indent_cuda(stores.render(), 6),
    ).rstrip()


def generate_uvu_aggregate_kernel(
    spec: UVUSpec,
    group: UVUGroup,
    group_index: int,
    embedding_tile: int,
) -> str:
    embedding_tiles = (spec.phi_dim + embedding_tile - 1) // embedding_tile
    if group.dim_out > embedding_tiles:
        return _generate_uvu_magnetic_aggregate_kernel(
            spec,
            group,
            group_index,
            embedding_tile,
        )
    channel_tiles = (group.channels + 31) // 32
    path_blocks = tuple(
        _aggregate_path(spec, group, path, path_index)
        for path_index, path in enumerate(group.paths)
    )
    path_channel_tiles = len(group.paths) * channel_tiles
    return render_cuda_template(
        _TEMPLATE_PACKAGE,
        "templates/aggregate.cu.in",
        GROUP_INDEX=group_index,
        WORK_PER_NODE=group.dim_out * path_channel_tiles,
        PATH_CHANNEL_TILES=path_channel_tiles,
        CHANNEL_TILES=channel_tiles,
        PATH_BLOCKS="\n".join(path_blocks),
    )


__all__ = [
    "generate_uvu_angular_switch",
    "generate_uvu_aggregate_kernel",
]
