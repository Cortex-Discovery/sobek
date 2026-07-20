from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

import torch
from e3nn.o3 import spherical_harmonics
from torch import Tensor

from sobek.benchmarks.cases import (
    BenchmarkCase,
    scale_case_graph_count,
    workload_instructions,
)
from sobek.nn.tpconv.tpconvproblem import TPConvProblem


@dataclass
class WorkloadData:
    case: BenchmarkCase
    metadata: TPConvProblem
    edge_index: Tensor
    sender_perm: Tensor
    source_perm: Tensor
    receiver_ptr: Tensor
    source_ptr: Tensor
    graph_stats: dict
    x: Tensor
    sh: Tensor
    phi: Tensor
    radial_linear: Tensor
    positions: Tensor
    radial_weight: Tensor
    radial_bias: Tensor

    def differentiable_inputs(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.x, self.sh, self.phi, self.radial_linear


def torch_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def generate_workload(case: BenchmarkCase, device: torch.device | str) -> WorkloadData:
    workload = case.workload
    device = torch.device(device)
    dtype = torch_dtype(case.dtype)
    metadata = TPConvProblem.from_specs(
        workload.node_irreps,
        workload.sh_irreps,
        workload.out_irreps,
        phi_dim=workload.phi_dim,
        instructions=workload_instructions(workload),
    )
    feature_generator = torch.Generator(device="cpu").manual_seed(
        workload.seed + case.seed
    )
    graph_seed = workload.graph_parameter.get("graph_seed")
    graph_generator = (
        feature_generator
        if graph_seed is None
        else torch.Generator(device="cpu").manual_seed(int(graph_seed))
    )
    positions_cpu = _generate_positions(workload, graph_generator)
    (
        edge_index_cpu,
        sender_perm_cpu,
        receiver_ptr_cpu,
        source_ptr_cpu,
        graph_stats,
    ) = _prepare_graph_topology(
        workload, positions_cpu, graph_generator
    )
    edge_index = edge_index_cpu.to(device)
    sender_perm = sender_perm_cpu.to(device)
    source_perm = sender_perm
    receiver_ptr = receiver_ptr_cpu.to(device)
    source_ptr = source_ptr_cpu.to(device)
    x = torch.randn(
        workload.node_count,
        metadata.node_irreps.dim,
        generator=feature_generator,
        dtype=dtype,
    ).to(device)
    positions = positions_cpu.to(device=device, dtype=dtype)
    vectors = positions.index_select(0, edge_index[0]) - positions.index_select(
        0, edge_index[1]
    )
    if not workload.graph_parameter.get("true_displacements", 0):
        vectors = vectors + torch.tensor(
            [0.173, -0.117, 0.091], device=device, dtype=dtype
        )
    sh = spherical_harmonics(
        str(metadata.sh_irreps),
        vectors,
        normalize=True,
        normalization="component",
    )
    radial_weight = torch.randn(
        4,
        workload.phi_dim,
        generator=feature_generator,
        dtype=dtype,
    ).to(device)
    radial_bias = torch.randn(
        workload.phi_dim,
        generator=feature_generator,
        dtype=dtype,
    ).to(device)
    phi = phi_from_vectors(vectors, radial_weight, radial_bias)
    radial_linear = torch.randn(
        workload.phi_dim,
        metadata.weight_numel,
        generator=feature_generator,
        dtype=dtype,
    ).to(device)
    return WorkloadData(
        case=case,
        metadata=metadata,
        edge_index=edge_index,
        sender_perm=sender_perm,
        source_perm=source_perm,
        receiver_ptr=receiver_ptr,
        source_ptr=source_ptr,
        graph_stats=graph_stats,
        x=x,
        sh=sh,
        phi=phi,
        radial_linear=radial_linear,
        positions=positions,
        radial_weight=radial_weight,
        radial_bias=radial_bias,
    )


def prepare_workload_topology(case: BenchmarkCase) -> dict:
    workload = case.workload
    feature_generator = torch.Generator(device="cpu").manual_seed(
        workload.seed + case.seed
    )
    graph_seed = workload.graph_parameter.get("graph_seed")
    graph_generator = (
        feature_generator
        if graph_seed is None
        else torch.Generator(device="cpu").manual_seed(int(graph_seed))
    )
    positions = _generate_positions(workload, graph_generator)
    *_, graph_stats = _prepare_graph_topology(
        workload,
        positions,
        graph_generator,
    )
    return graph_stats


def _prepare_graph_topology(
    workload,
    positions: Tensor,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor, Tensor, dict]:
    cache_path = _prepared_topology_cache_path(workload, positions)
    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        return (
            cached["edge_index"],
            cached["sender_perm"],
            cached["receiver_ptr"],
            cached["source_ptr"],
            cached["graph_stats"],
        )

    edge_index, graph_stats = _generate_edges(workload, positions, generator)
    sender_key = (
        edge_index[0].to(torch.int64) << 32
    ) | edge_index[1].to(torch.int64)
    sender_perm = torch.argsort(sender_key)
    receiver_ptr = _segment_ptr(edge_index[1], workload.node_count)
    source_ptr = _segment_ptr(
        edge_index.index_select(1, sender_perm)[0],
        workload.node_count,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".tmp")
        torch.save(
            {
                "edge_index": edge_index,
                "sender_perm": sender_perm,
                "receiver_ptr": receiver_ptr,
                "source_ptr": source_ptr,
                "graph_stats": graph_stats,
            },
            temporary,
        )
        temporary.replace(cache_path)
    return edge_index, sender_perm, receiver_ptr, source_ptr, graph_stats


def _prepared_topology_cache_path(workload, positions: Tensor) -> Path | None:
    cache_dir = os.environ.get("SOBEK_RADIUS_GRAPH_CACHE")
    if (
        cache_dir is None
        or workload.graph_mode != "radius"
        or not workload.graph_parameter.get("exact_edge_count", 0)
        or workload.graph_count != 1
    ):
        return None
    position_digest = hashlib.sha256(
        positions.contiguous().numpy().tobytes()
    ).hexdigest()[:16]
    degree = float(workload.graph_parameter["target_degree"])
    return Path(cache_dir) / (
        f"prepared_radius_v1_n{workload.nodes_per_graph}_d{degree:g}_"
        f"{position_digest}.pt"
    )


def generate_repeated_workload(
    case: BenchmarkCase,
    device: torch.device | str,
) -> WorkloadData:
    workload = case.workload
    if workload.edge_order != "sorted":
        raise ValueError("Repeated capacity batches require sorted edges.")
    graph_count = workload.graph_count
    base_case = scale_case_graph_count(case, 1)
    base = generate_workload(base_case, device)
    if graph_count == 1:
        base.case = case
        base.graph_stats["batch_generation"] = "repeated_single_graph"
        return base

    node_count = workload.nodes_per_graph
    edge_count = base.edge_index.shape[1]
    graph_offsets = torch.arange(graph_count, device=base.edge_index.device)

    edge_index = base.edge_index.repeat(1, graph_count)
    edge_index.view(2, graph_count, edge_count).add_(
        graph_offsets.view(1, graph_count, 1) * node_count
    )
    sender_perm = base.sender_perm.repeat(graph_count)
    sender_perm.view(graph_count, edge_count).add_(
        graph_offsets.view(graph_count, 1) * edge_count
    )

    receiver_ptr = torch.empty(
        graph_count * node_count + 1,
        dtype=torch.long,
        device=base.receiver_ptr.device,
    )
    receiver_ptr[:-1].view(graph_count, node_count).copy_(base.receiver_ptr[:-1])
    receiver_ptr[:-1].view(graph_count, node_count).add_(
        graph_offsets.view(graph_count, 1) * edge_count
    )
    receiver_ptr[-1] = graph_count * edge_count
    source_ptr = torch.empty_like(receiver_ptr)
    source_ptr[:-1].view(graph_count, node_count).copy_(base.source_ptr[:-1])
    source_ptr[:-1].view(graph_count, node_count).add_(
        graph_offsets.view(graph_count, 1) * edge_count
    )
    source_ptr[-1] = graph_count * edge_count

    x = base.x.repeat(graph_count, 1)
    positions = base.positions.repeat(graph_count, 1)
    sh = base.sh.repeat(graph_count, 1)
    phi = base.phi.repeat(graph_count, 1)
    graph_stats = dict(base.graph_stats)
    graph_stats.update(
        {
            "graph_count": graph_count,
            "B": graph_count,
            "V": graph_count * node_count,
            "E": graph_count * edge_count,
            "batch_generation": "repeated_single_graph",
        }
    )
    return WorkloadData(
        case=case,
        metadata=base.metadata,
        edge_index=edge_index,
        sender_perm=sender_perm,
        source_perm=sender_perm,
        receiver_ptr=receiver_ptr,
        source_ptr=source_ptr,
        graph_stats=graph_stats,
        x=x,
        sh=sh,
        phi=phi,
        radial_linear=base.radial_linear,
        positions=positions,
        radial_weight=base.radial_weight,
        radial_bias=base.radial_bias,
    )


def coordinate_vectors(data: WorkloadData) -> Tensor:
    vectors = data.positions.index_select(0, data.edge_index[0]) - data.positions.index_select(
        0, data.edge_index[1]
    )
    if data.case.workload.graph_parameter.get("true_displacements", 0):
        return vectors
    return vectors + vectors.new_tensor([0.173, -0.117, 0.091])


def spherical_harmonic_features(metadata: TPConvProblem, vectors: Tensor) -> Tensor:
    return spherical_harmonics(
        str(metadata.sh_irreps),
        vectors,
        normalize=True,
        normalization="component",
    )


def phi_from_vectors(vectors: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    distances = vectors.square().sum(dim=1, keepdim=True).sqrt()
    radial_basis = torch.cat(
        (distances, distances.square(), torch.exp(-distances), torch.cos(distances)),
        dim=1,
    )
    return torch.nn.functional.silu(radial_basis @ weight + bias)


def _generate_positions(workload, generator: torch.Generator) -> Tensor:
    chunks = []
    for graph_index in range(workload.graph_count):
        n = workload.nodes_per_graph
        density = 0.06
        radius = (3.0 * n / (4.0 * torch.pi * density)) ** (1.0 / 3.0)
        directions = torch.randn(n, 3, generator=generator)
        directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-6)
        coords = directions * radius * torch.rand(n, 1, generator=generator).pow(1.0 / 3.0)
        chunks.append(coords + torch.tensor([graph_index * 1000.0, 0.0, 0.0]))
    return torch.cat(chunks, dim=0).to(torch.float32)


def _generate_edges(workload, positions: Tensor, generator: torch.Generator) -> tuple[Tensor, dict]:
    edge_chunks = []
    radius_cutoff = None
    for graph_index in range(workload.graph_count):
        start = graph_index * workload.nodes_per_graph
        stop = start + workload.nodes_per_graph
        local_positions = positions[start:stop]
        if workload.graph_mode != "radius":
            raise ValueError(f"Unknown graph mode '{workload.graph_mode}'.")
        if workload.graph_parameter.get("exact_edge_count", 0):
            radius_cutoff, local_edge_index = _exact_radius_edge_index(
                local_positions,
                float(workload.graph_parameter["target_degree"]),
                cache_max_degree=workload.graph_parameter.get(
                    "cache_max_degree"
                ),
            )
            edge_chunks.append(local_edge_index + start)
            continue
        radius_cutoff, local_edges = _radius_edges(
            local_positions,
            float(workload.graph_parameter["target_degree"]),
        )
        edge_chunks.append(
            torch.tensor(local_edges, dtype=torch.long).t().contiguous() + start
        )
    edge_index = (
        torch.cat(edge_chunks, dim=1)
        if edge_chunks
        else torch.empty((2, 0), dtype=torch.long)
    )
    src = edge_index[0]
    dst = edge_index[1]
    if workload.edge_order == "sorted":
        order = torch.argsort((dst.to(torch.int64) << 32) | src.to(torch.int64))
    else:
        order = torch.randperm(edge_index.shape[1], generator=generator)
    edge_index = edge_index.index_select(1, order)
    bidirectional_by_construction = bool(
        workload.graph_mode == "radius"
        and workload.graph_parameter.get("exact_edge_count", 0)
    )
    _validate_edge_index(
        edge_index,
        require_bidirectional=bool(
            workload.graph_parameter.get("require_bidirectional", 1)
        ),
        bidirectional_by_construction=bidirectional_by_construction,
    )
    return edge_index, _graph_stats(
        workload,
        edge_index,
        radius_cutoff,
        bidirectional_by_construction=bidirectional_by_construction,
    )


def _radius_edges(positions: Tensor, target_degree: float) -> tuple[float, list[tuple[int, int]]]:
    n = positions.shape[0]
    distance = torch.cdist(positions, positions)
    distance.fill_diagonal_(float("inf"))
    low = 0.0
    high = float(distance[distance.isfinite()].max().item())
    best_radius = high
    best_edges: list[tuple[int, int]] = []
    best_error = float("inf")
    for _ in range(24):
        radius = (low + high) / 2.0
        mask = distance <= radius
        degree = float(mask.sum().item()) / n
        error = abs(degree - target_degree)
        if error < best_error:
            best_error = error
            best_radius = radius
            rows, cols = mask.nonzero(as_tuple=True)
            best_edges = [(int(col), int(row)) for row, col in zip(rows, cols)]
        if degree < target_degree:
            low = radius
        else:
            high = radius
    return best_radius, best_edges


def _exact_radius_edge_index(
    positions: Tensor,
    target_degree: float,
    *,
    cache_max_degree: float | int | str | None = None,
) -> tuple[float, Tensor]:
    n = positions.shape[0]
    directed_edge_count = round(n * target_degree)
    if directed_edge_count % 2:
        raise ValueError(
            "Exact bidirectional radius graphs require an even edge count."
        )
    undirected_edge_count = directed_edge_count // 2
    maximum_pairs = n * (n - 1) // 2
    if not 0 <= undirected_edge_count <= maximum_pairs:
        raise ValueError("Requested radius edge count exceeds the complete graph.")
    if undirected_edge_count == 0:
        return 0.0, torch.empty((2, 0), dtype=torch.long)
    cache_dir = os.environ.get("SOBEK_RADIUS_GRAPH_CACHE")
    maximum_degree = (
        target_degree
        if cache_dir is None or cache_max_degree is None
        else float(cache_max_degree)
    )
    maximum_edge_count = round(n * maximum_degree) // 2
    if maximum_edge_count < undirected_edge_count:
        raise ValueError("Cached radius degree is below the requested degree.")
    if maximum_edge_count > maximum_pairs:
        raise ValueError("Cached radius degree exceeds the complete graph.")

    cache_path = None
    cached = None
    if cache_dir is not None:
        position_digest = hashlib.sha256(
            positions.contiguous().numpy().tobytes()
        ).hexdigest()[:16]
        cache_path = Path(cache_dir) / (
            f"radius_n{n}_d{maximum_degree:g}_{position_digest}.pt"
        )
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)

    if cached is None:
        pairs = torch.triu_indices(n, n, offset=1)
        distances = (
            positions.index_select(0, pairs[0])
            - positions.index_select(0, pairs[1])
        ).square().sum(dim=1)
        order = torch.argsort(distances, stable=True)[:maximum_edge_count]
        selected = pairs.index_select(1, order).contiguous()
        selected_distances = distances.index_select(0, order).contiguous()
        cached = {
            "pairs": selected,
            "distances": selected_distances,
        }
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(".tmp")
            torch.save(cached, temporary)
            temporary.replace(cache_path)

    selected = cached["pairs"][:, :undirected_edge_count]
    selected_distances = cached["distances"][:undirected_edge_count]
    cutoff = float(selected_distances[-1].sqrt().item())
    return cutoff, torch.cat((selected, selected.flip(0)), dim=1)


def _graph_stats(
    workload,
    edge_index: Tensor,
    radius_cutoff: float | None,
    *,
    bidirectional_by_construction: bool = False,
) -> dict:
    degrees = torch.bincount(edge_index[1], minlength=workload.node_count).to(torch.float32)
    sorted_degrees = torch.sort(degrees).values
    p95_index = min(degrees.numel() - 1, int(0.95 * (degrees.numel() - 1)))
    if bidirectional_by_construction:
        missing_reverse_edges = 0
    else:
        edge_pairs = set(map(tuple, edge_index.t().tolist()))
        missing_reverse_edges = sum(
            1 for src, dst in edge_pairs if (dst, src) not in edge_pairs
        )
    graph_parameter = dict(workload.graph_parameter)
    if radius_cutoff is not None:
        graph_parameter["measured_cutoff"] = radius_cutoff
    return {
        "graph_mode": workload.graph_mode,
        "graph_parameter": graph_parameter,
        "graph_count": workload.graph_count,
        "nodes_per_graph": workload.nodes_per_graph,
        "B": workload.graph_count,
        "N": workload.nodes_per_graph,
        "V": workload.node_count,
        "E": edge_index.shape[1],
        "average_degree": float(degrees.mean().item()),
        "degree_std": float(degrees.std(unbiased=False).item()) if degrees.numel() else 0.0,
        "max_degree": int(degrees.max().item()) if degrees.numel() else 0,
        "median_degree": float(degrees.median().item()) if degrees.numel() else 0.0,
        "p95_degree": float(sorted_degrees[p95_index].item()) if degrees.numel() else 0.0,
        "self_edges": int((edge_index[0] == edge_index[1]).sum().item()),
        "missing_reverse_edges": missing_reverse_edges,
        "receiver_sorted": True,
        "source_sorted_available": True,
    }


def _validate_edge_index(
    edge_index: Tensor,
    *,
    require_bidirectional: bool = True,
    bidirectional_by_construction: bool = False,
) -> None:
    if bool((edge_index[0] == edge_index[1]).any()):
        raise ValueError("Generated graph contains self edges.")
    if not require_bidirectional or bidirectional_by_construction:
        return
    edge_pairs = set(map(tuple, edge_index.t().tolist()))
    missing_reverse_edges = [
        (src, dst)
        for src, dst in edge_pairs
        if (dst, src) not in edge_pairs
    ]
    if missing_reverse_edges:
        src, dst = missing_reverse_edges[0]
        raise ValueError(
            "Generated graph contains non-bidirectional edges; "
            f"missing reverse edge for ({src}, {dst})."
        )


def _segment_ptr(sorted_nodes: Tensor, node_count: int) -> Tensor:
    counts = torch.bincount(sorted_nodes.detach().cpu(), minlength=node_count)
    return torch.cat((torch.zeros(1, dtype=torch.long), torch.cumsum(counts, dim=0)))
