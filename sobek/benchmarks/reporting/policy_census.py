"""Reconstruct resolved generated-kernel policy from benchmark artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch

from sobek.benchmarks.cases import BenchmarkCase, workload_instructions
from sobek.benchmarks.reporting.artifacts import read_records
from sobek.kernels.config import CodegenConfig
from sobek.kernels.uvu.double_backward_codegen import (
    _resolve_double_backward_plan as _resolve_uvu_double_backward_plan,
)
from sobek.kernels.uvu.spec import lower_uvu_spec
from sobek.kernels.uvw.derivative_plan import receiver_derivative_plan
from sobek.kernels.uvw.backward_codegen import _resolve_backward_plan
from sobek.kernels.uvw.double_backward_codegen import (
    _resolve_double_backward_plan as _resolve_uvw_double_backward_plan,
)
from sobek.kernels.uvw.source_codegen import SourceArchitecture
from sobek.kernels.uvw.scratch import (
    common_source_chunk_candidate,
    receiver_aggregate_indices,
    receiver_source_chunk_nodes,
)
from sobek.kernels.uvw.spec import lower_uvw_spec
from sobek.nn.tpconv.tpconvproblem import TPConvProblem


def policy_census_record(
    record: dict,
    *,
    sm_count: int | None = None,
) -> dict:
    case = BenchmarkCase.from_dict(record["case"])
    workload = case.workload
    raw_config = record.get("sobek_codegen_config") or record.get(
        "protocol", {}
    ).get("codegen_config")
    if raw_config is None:
        raise ValueError(f"Record {record['case_id']} has no CodegenConfig.")
    active_fields = CodegenConfig.__dataclass_fields__
    config_data = {
        name: value
        for name, value in raw_config.items()
        if name in active_fields
    }
    config = CodegenConfig(**config_data)
    problem = TPConvProblem.from_specs(
        workload.node_irreps,
        workload.sh_irreps,
        workload.out_irreps,
        phi_dim=workload.phi_dim,
        instructions=workload_instructions(workload),
    )
    lower = (
        lower_uvu_spec
        if problem.connection_mode == "uvu"
        else lower_uvw_spec
    )
    layout = lower(problem, torch.device("cpu"), torch.float32)
    node_count = workload.node_count
    edge_count = record.get("E", workload.edge_count)
    assert node_count is not None
    assert edge_count is not None
    common = {
        "case_id": record["case_id"],
        "workload": workload.name,
        "mode": case.mode,
        "connection_mode": layout.connection_mode,
        "node_count": node_count,
        "edge_count": edge_count,
        "average_degree": edge_count / node_count,
        "codegen_config": raw_config,
    }
    if layout.connection_mode == "uvu":
        return common | {
            "resolved_policy": _uvu_census(
                layout,
                case.mode,
                node_count,
                config,
                sm_count,
            )
        }
    return common | {
        "resolved_policy": _uvw_census(
            layout,
            case.mode,
            node_count,
            config,
        )
    }


def write_policy_census(
    inputs: Iterable[Path],
    output: Path | None,
    *,
    sm_count: int | None = None,
) -> int:
    rows = [
        policy_census_record(record, sm_count=sm_count)
        for record in read_records(inputs)
        if record.get("backend") == "sobek"
        or record.get("case", {}).get("implementation") == "sobek"
    ]
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if output is None:
        print(text, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    return 0


def _uvw_census(
    layout,
    mode,
    node_count,
    config,
) -> dict:
    groups = layout.groups
    retained = receiver_aggregate_indices(node_count, 4, groups, config)
    receiver_aggregates = tuple(
        torch.empty(1) if index in retained else torch.empty(0)
        for index in range(len(groups))
    )
    backward = _resolve_backward_plan(groups, layout.phi_dim, True)
    common_chunk_nodes = receiver_source_chunk_nodes(
        node_count, groups, config
    )
    direct_work, reassociated_work = SourceArchitecture.angular_work(
        groups, layout.phi_dim
    )
    max_dim_out = max(group.dim_out for group in groups)
    forward_specialized = [
        index
        for index, group in enumerate(groups)
        if max_dim_out >= 5 and group.dim_out >= 3
    ]
    result = {
        "receiver_phi_vectorized": backward.vectorize_receiver_phi,
        "retained_receiver_groups": list(retained),
        "forward_mout_specialized_groups": forward_specialized,
        "common_source_chunk_candidate": common_source_chunk_candidate(
            node_count, groups, config
        ),
        "common_source_chunks": common_chunk_nodes is not None,
        "common_source_chunk_nodes": common_chunk_nodes,
        "staged_source_pair_min_channels": (
            backward.staged_source_pair_min_channels
        ),
        "edge_subwarp": backward.edge_subwarp,
        "specialized_grad_a_groups": list(
            backward.specialized_group_aggregates
        ),
        "source_launch": {
            "blocks_per_sm": backward.source_launch.blocks_per_sm,
            "threads": backward.source_launch.threads,
        },
        "source_inputs": [
            {
                "executor": policy.executor,
                "channel_tile": policy.channel_tile,
                "edge_width": policy.edge_width,
                "reassociate_angular": policy.reassociate_angular,
                "common_phi_loop": policy.common_phi_loop,
            }
            for policy in backward.source_inputs
        ],
        "angular_work": {
            "direct": direct_work,
            "reassociated": reassociated_work,
            "direct_over_reassociated": direct_work / reassociated_work,
        },
    }
    if mode != "double_backward":
        return result
    plan = receiver_derivative_plan(
        groups,
        active_dx=True,
        active_dsh=True,
        active_dphi=True,
        active_dA=True,
        node_count=node_count,
        element_size=4,
        scratch_bytes=config.receiver_scratch_bytes,
        common_group_chunk=False,
    )
    double_backward = _resolve_uvw_double_backward_plan(
        groups, layout.phi_dim, plan
    )
    return result | {
        "double_backward": {
            "adjoint_state_layout": double_backward.adjoint_state_layout,
            "pair_source_paths": double_backward.pair_source_paths,
            "edge_widths": list(double_backward.edge_widths),
            "source_launch": {
                "blocks_per_sm": double_backward.source_launch.blocks_per_sm,
                "threads": double_backward.source_launch.threads,
            },
        }
    }


def _uvu_census(
    layout,
    mode,
    node_count,
    config,
    sm_count,
) -> dict:
    spec = layout
    receiver_bytes = 4 * node_count * sum(
        group.dim_out * group.inner for group in spec.groups
    )
    retains_aggregates = receiver_bytes <= config.receiver_scratch_bytes
    channel_tiles = (spec.groups[0].channels + 31) // 32
    receiver_warps = node_count * channel_tiles
    policy = _resolve_uvu_double_backward_plan(spec, config)
    return {
        "retains_all_receiver_aggregates": retains_aggregates,
        "direct_forward_sector_route": "fused",
        "retained_forward_group_routes": ["general"] * len(spec.groups),
        "backward_edge_route": "fused",
        "double_backward_grad_grad_out_route": "directional",
        "receiver_warps": receiver_warps,
        "sm_count": sm_count,
        "edge_width": policy.edge_width,
        "embedding_tile": policy.embedding_tile,
        "source_path_batch_widths": [
            list(source.path_batch_widths) for source in policy.source_inputs
        ],
        "grad_a_group_batches": [
            list(batch) for batch in policy.grad_a_group_batches
        ],
    }


__all__ = ["policy_census_record", "write_policy_census"]
