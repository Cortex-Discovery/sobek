from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import Iterable, Literal

from e3nn.o3 import Irreps

from sobek.nn.tpconv.tpconvproblem import TPConvProblem

Implementation = Literal["e3nn", "openeq", "sobek"]
Mode = Literal[
    "forward",
    "backward_no_sh",
    "backward",
    "double_backward",
]
DTypeName = Literal["float32", "bfloat16", "float16"]
GraphMode = Literal["radius"]
ConnectionMode = Literal["uvw", "uvu"]

MODE_ORDER: tuple[Mode, ...] = (
    "forward",
    "backward_no_sh",
    "backward",
)
PASS_TYPES: tuple[Mode, ...] = MODE_ORDER
DEFAULT_PASS_TYPES: tuple[Mode, ...] = ("forward", "backward")

_DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


@dataclass(frozen=True)
class Workload:
    name: str
    graph_mode: GraphMode
    graph_count: int
    nodes_per_graph: int
    node_irreps: str
    sh_irreps: str
    out_irreps: str
    phi_dim: int
    graph_parameter: dict[str, float | int | str]
    seed: int = 0
    edge_order: Literal["sorted", "unsorted"] = "sorted"
    node_count: int | None = None
    edge_count: int | None = None

    def __post_init__(self) -> None:
        if self.graph_count <= 0:
            raise ValueError("graph_count must be positive.")
        if self.nodes_per_graph <= 1:
            raise ValueError("nodes_per_graph must be greater than one.")
        if self.phi_dim <= 0:
            raise ValueError("phi_dim must be positive.")
        node_count = self.graph_count * self.nodes_per_graph
        if self.node_count is None:
            object.__setattr__(self, "node_count", node_count)
        elif self.node_count != node_count:
            raise ValueError("node_count must equal graph_count * nodes_per_graph.")
        edge_count = self._target_edge_count()
        if self.edge_count is None:
            object.__setattr__(self, "edge_count", edge_count)
        elif self.edge_count < 0:
            raise ValueError("edge_count must be non-negative.")

    def _target_edge_count(self) -> int:
        if self.graph_mode == "radius":
            return round(
                self.graph_count
                * self.nodes_per_graph
                * float(self.graph_parameter["target_degree"])
            )
        raise ValueError(f"Unknown graph mode '{self.graph_mode}'.")

    @property
    def average_degree(self) -> float:
        assert self.edge_count is not None
        assert self.node_count is not None
        return self.edge_count / self.node_count

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class UVUWorkload(Workload):
    connection_mode: Literal["uvu"] = "uvu"


@dataclass(frozen=True)
class GraphSpec:
    graph_mode: GraphMode
    nodes_per_graph: int
    graph_count: int
    graph_parameter: dict[str, float | int | str] | None = None


@dataclass(frozen=True)
class WorkloadSpec:
    node_irreps: str
    graph: GraphSpec
    phi_dim: int
    connection_mode: ConnectionMode = "uvw"

    def __post_init__(self) -> None:
        if self.connection_mode not in ("uvw", "uvu"):
            raise ValueError("connection_mode must be 'uvw' or 'uvu'.")


@dataclass(frozen=True)
class BenchmarkSuite:
    name: str
    workloads: tuple[WorkloadSpec, ...]
    dtype: DTypeName = "float32"
    implementations: tuple[Implementation, ...] = ("e3nn", "openeq", "sobek")
    modes: tuple[Mode, ...] = PASS_TYPES

    @property
    def weight_numels(self) -> list[int]:
        return [
            _weight_numel(node_irreps, phi_dim, connection_mode)
            for node_irreps, phi_dim, connection_mode in _suite_irrep_layouts(self)
        ]

@dataclass(frozen=True)
class BenchmarkCase:
    workload: Workload
    implementation: Implementation
    mode: Mode
    dtype: DTypeName = "float32"
    seed: int = 0
    suite_name: str = "custom"

    @property
    def case_id(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(encoded.encode("ascii")).hexdigest()[:12]
        return (
            f"{self.suite_name}-{self.workload.name}-{self.implementation}-"
            f"{self.mode}-{self.dtype}-{digest}"
        )

    def to_dict(self) -> dict:
        result = asdict(self)
        result["case_id"] = self.case_id
        result["backend"] = self.implementation
        result["pass_type"] = self.mode
        result["plot_metadata"] = case_plot_metadata(self)
        return result

    @classmethod
    def from_dict(cls, value: dict) -> "BenchmarkCase":
        value = dict(value)
        value.pop("case_id", None)
        value.pop("backend", None)
        value.pop("pass_type", None)
        value.pop("plot_metadata", None)
        workload_value = value["workload"]
        workload_type = (
            UVUWorkload
            if workload_value.get("connection_mode") == "uvu"
            else Workload
        )
        value["workload"] = workload_type(**workload_value)
        return cls(**value)


def scale_case_graph_count(case: BenchmarkCase, graph_count: int) -> BenchmarkCase:
    workload = case.workload
    old_batch = f"_b{workload.graph_count}_"
    if old_batch not in workload.name:
        raise ValueError("Workload name does not contain its graph-count identity.")
    scaled_workload = replace(
        workload,
        name=workload.name.replace(old_batch, f"_b{graph_count}_", 1),
        graph_count=graph_count,
        node_count=None,
        edge_count=None,
    )
    return replace(case, workload=scaled_workload)


def scale_case_radius_degree(
    case: BenchmarkCase,
    target_degree: int,
) -> BenchmarkCase:
    workload = case.workload
    if workload.graph_mode != "radius":
        raise ValueError("Degree scaling requires a radius workload.")
    old_degree = f"_d{workload.graph_parameter['target_degree']}"
    if old_degree not in workload.name:
        raise ValueError("Workload name does not contain its degree identity.")
    graph_parameter = dict(workload.graph_parameter)
    graph_parameter["target_degree"] = target_degree
    scaled_workload = replace(
        workload,
        name=workload.name.replace(old_degree, f"_d{target_degree}", 1),
        graph_parameter=graph_parameter,
        node_count=None,
        edge_count=None,
    )
    return replace(case, workload=scaled_workload)


def suite_names() -> tuple[str, ...]:
    return tuple(_SUITES)


def get_suite(name: str) -> Iterable[BenchmarkCase]:
    try:
        suite = _SUITES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown benchmark suite '{name}'.") from exc
    return _suite_cases(suite)


def case_plot_metadata(case: BenchmarkCase) -> dict:
    workload = case.workload
    instructions = workload_instructions(workload)
    metadata = TPConvProblem.from_specs(
        workload.node_irreps,
        workload.sh_irreps,
        workload.out_irreps,
        phi_dim=workload.phi_dim,
        instructions=instructions,
    )
    multiplicities = _multiplicities(workload.node_irreps)
    c_total = metadata.node_irreps.dim
    scalar_count = multiplicities[0]
    assert workload.edge_count is not None
    dtype_bytes = _DTYPE_BYTES[case.dtype]
    return {
        "suite_name": case.suite_name,
        "seed": case.seed,
        "backend": case.implementation,
        "pass_type": case.mode,
        "requires_grad_sh": case.mode in ("backward", "double_backward"),
        "graph_mode": workload.graph_mode,
        "B": workload.graph_count,
        "N": workload.nodes_per_graph,
        "V": workload.node_count,
        "E": workload.edge_count,
        "graph_parameter": workload.graph_parameter,
        "L_max": _l_max(workload.node_irreps),
        "irreps_in": str(metadata.node_irreps),
        "irreps_out": str(metadata.out_irreps),
        "irreps_edge": str(metadata.sh_irreps),
        "i": multiplicities[0],
        "j": multiplicities[1],
        "k": multiplicities[2],
        "l": multiplicities[3],
        "C_total": c_total,
        "scalar_fraction": scalar_count / c_total,
        "path_count": len(metadata.paths),
        "N_w": metadata.weight_numel,
        "K": workload.phi_dim,
        "dtype": case.dtype,
        "connection_mode": workload_connection_mode(workload),
        "M_W_bytes": workload.edge_count * metadata.weight_numel * dtype_bytes,
        "M_msg_bytes": workload.edge_count * metadata.out_irreps.dim * dtype_bytes,
    }


def _suite_cases(
    suite: BenchmarkSuite,
) -> Iterable[BenchmarkCase]:
    for spec in suite.workloads:
        graph = spec.graph
        graph_parameter = dict(graph.graph_parameter or {})
        workload = _workload(
            suite.name,
            graph.graph_mode,
            graph.graph_count,
            graph.nodes_per_graph,
            spec.node_irreps,
            spec.phi_dim,
            graph_parameter,
            spec.connection_mode,
        )
        for implementation, mode in product(
            suite.implementations, suite.modes
        ):
            yield BenchmarkCase(
                workload=workload,
                implementation=implementation,
                mode=mode,
                dtype=suite.dtype,
                seed=workload.seed,
                suite_name=suite.name,
            )


def _workload(
    suite_name: str,
    graph_mode: str,
    graph_count: int,
    nodes_per_graph: int,
    node_irreps: str,
    phi_dim: int,
    graph_parameter: dict,
    connection_mode: ConnectionMode = "uvw",
) -> Workload:
    irreps = Irreps(node_irreps)
    sh_irreps = Irreps.spherical_harmonics(irreps.lmax)
    graph_name = _graph_name(graph_mode, graph_count, nodes_per_graph, graph_parameter)
    profile_name = _profile_name(irreps)
    name = f"{suite_name}_{profile_name}_{graph_name}_K{phi_dim}"
    seed = int(hashlib.sha256(name.encode("ascii")).hexdigest()[:8], 16)
    workload_type = UVUWorkload if connection_mode == "uvu" else Workload
    return workload_type(
        name=name,
        graph_mode=graph_mode,
        graph_count=graph_count,
        nodes_per_graph=nodes_per_graph,
        node_irreps=node_irreps,
        sh_irreps=str(sh_irreps),
        out_irreps=node_irreps,
        phi_dim=phi_dim,
        graph_parameter=graph_parameter,
        seed=seed,
    )


def _suite_irrep_layouts(
    suite: BenchmarkSuite,
) -> list[tuple[str, int, ConnectionMode]]:
    layouts = []
    seen = set()
    for spec in suite.workloads:
        key = (spec.node_irreps, spec.phi_dim, spec.connection_mode)
        if key in seen:
            continue
        seen.add(key)
        layouts.append(key)
    return layouts


def _l_max(irreps: str) -> int:
    return Irreps(irreps).lmax


def _multiplicities(irreps: str) -> tuple[int, int, int, int]:
    values = [0, 0, 0, 0]
    for multiplicity, irrep in Irreps(irreps):
        if irrep.l < 4:
            values[irrep.l] = multiplicity
    return tuple(values)


def _weight_numel(
    node_irreps: str,
    phi_dim: int,
    connection_mode: ConnectionMode = "uvw",
) -> int:
    sh_irreps = str(Irreps.spherical_harmonics(Irreps(node_irreps).lmax))
    return TPConvProblem.from_specs(
        node_irreps,
        sh_irreps,
        node_irreps,
        phi_dim=phi_dim,
        instructions=(
            homogeneous_uvu_instructions(node_irreps, sh_irreps)
            if connection_mode == "uvu"
            else None
        ),
    ).weight_numel


def homogeneous_uvu_instructions(
    node_irreps: str,
    sh_irreps: str,
) -> list[tuple]:
    node = Irreps(node_irreps)
    sh = Irreps(sh_irreps)
    return [
        (i_in, i_sh, i_out, "uvu", True)
        for i_in, (_, ir_in) in enumerate(node)
        for i_sh, (_, ir_sh) in enumerate(sh)
        for i_out, (_, ir_out) in enumerate(node)
        if ir_in.p * ir_sh.p == ir_out.p
        and abs(ir_in.l - ir_sh.l) <= ir_out.l <= ir_in.l + ir_sh.l
    ]


def workload_connection_mode(workload: Workload) -> ConnectionMode:
    return "uvu" if isinstance(workload, UVUWorkload) else "uvw"


def workload_instructions(workload: Workload) -> list[tuple] | None:
    if not isinstance(workload, UVUWorkload):
        return None
    return homogeneous_uvu_instructions(
        workload.node_irreps,
        workload.sh_irreps,
    )


def _profile_name(irreps: Irreps) -> str:
    return f"l{irreps.lmax}_" + "_".join(str(multiplicity) for multiplicity, _ in irreps)


def _graph_name(
    graph_mode: str,
    graph_count: int,
    nodes_per_graph: int,
    graph_parameter: dict,
) -> str:
    if graph_mode != "radius":
        raise ValueError(f"Unknown graph mode '{graph_mode}'.")
    return (
        f"radius_b{graph_count}_n{nodes_per_graph}_"
        f"d{graph_parameter['target_degree']}"
    )

MINIMAL_SUITE = BenchmarkSuite(
    name="minimal",
    workloads=tuple(
        WorkloadSpec(profile, graph, 16)
        for profile, graph in product(
            (
                "16x0e",
                "32x0e + 8x1o",
                "32x0e + 16x1o + 8x2e",
                "64x0e + 16x1o + 4x2e + 4x3o",
            ),
            (
                GraphSpec(
                    "radius",
                    64,
                    graph_count=1,
                    graph_parameter={"target_degree": 8},
                ),
                GraphSpec(
                    "radius",
                    64,
                    graph_count=1,
                    graph_parameter={"target_degree": 32},
                ),
            ),
        )
    ),
)

_SCALING_PROFILES = (
    "128x0e + 64x1o",
    "128x0e + 64x1o + 64x2e",
    "128x0e + 64x1o + 64x2e + 64x3o",
)

_SCALING_GRAPHS = (
    GraphSpec(
        "radius",
        2_048,
        graph_count=1,
        graph_parameter={
            "target_degree": 4,
            "exact_edge_count": 1,
            "cache_max_degree": 1023,
            "graph_seed": 20260712,
            "true_displacements": 1,
            "curve_kind": "density",
        },
    ),
    GraphSpec(
        "radius",
        128,
        graph_count=1,
        graph_parameter={
            "target_degree": 32,
            "exact_edge_count": 1,
            "cache_max_degree": 32,
            "graph_seed": 20260712,
            "true_displacements": 1,
            "curve_kind": "batch",
        },
    ),
)

SCALING_SUITE = BenchmarkSuite(
    name="scaling",
    workloads=tuple(
        WorkloadSpec(profile, graph, 16)
        for profile, graph in product(
            _SCALING_PROFILES,
            _SCALING_GRAPHS,
        )
    ),
    implementations=("openeq", "sobek"),
    modes=("forward", "backward", "double_backward"),
)

_THROUGHPUT_PROFILES = (
    "32x0e + 16x1o",
    "32x0e + 32x1o",
    "32x0e + 16x1o + 16x2e",
    "32x0e + 32x1o + 32x2e",
    "32x0e + 16x1o + 16x2e + 16x3o",
    "32x0e + 32x1o + 32x2e + 32x3o",
    "64x0e + 32x1o",
    "64x0e + 64x1o",
    "64x0e + 32x1o + 32x2e",
    "64x0e + 64x1o + 64x2e",
    "64x0e + 32x1o + 32x2e + 32x3o",
    "64x0e + 64x1o + 64x2e + 64x3o",
    "128x0e + 64x1o",
    "128x0e + 128x1o",
    "128x0e + 64x1o + 64x2e",
    "128x0e + 64x1o + 64x2e + 64x3o",
)

_MATCHED_THROUGHPUT_GRAPH = GraphSpec(
    "radius",
    128,
    graph_count=1,
    graph_parameter={
        "target_degree": 32,
        "exact_edge_count": 1,
        "cache_max_degree": 32,
        "graph_seed": 20260712,
        "true_displacements": 1,
    },
)

THROUGHPUT_SUITE = BenchmarkSuite(
    name="throughput",
    workloads=tuple(
        WorkloadSpec(profile, _MATCHED_THROUGHPUT_GRAPH, 16)
        for profile in _THROUGHPUT_PROFILES
    ),
    implementations=("openeq", "sobek"),
    modes=("forward", "backward", "double_backward"),
)

_UVU_THROUGHPUT_PROFILES = (
    "256x0e + 256x1o",
    "128x0e + 128x1o + 128x2e",
    "64x0e + 64x1o + 64x2e + 64x3o",
    "512x0e + 512x1o",
    "256x0e + 256x1o + 256x2e",
    "128x0e + 128x1o + 128x2e + 128x3o",
    "1024x0e + 1024x1o",
    "512x0e + 512x1o + 512x2e",
    "256x0e + 256x1o + 256x2e + 256x3o",
)

UVU_THROUGHPUT_SUITE = BenchmarkSuite(
    name="uvu-throughput",
    workloads=tuple(
        WorkloadSpec(profile, _MATCHED_THROUGHPUT_GRAPH, 16, "uvu")
        for profile in _UVU_THROUGHPUT_PROFILES
    ),
    implementations=("openeq", "sobek"),
    modes=("forward", "backward", "double_backward"),
)

_SUITES: dict[str, BenchmarkSuite] = {
    suite.name: suite
    for suite in (
        MINIMAL_SUITE,
        SCALING_SUITE,
        THROUGHPUT_SUITE,
        UVU_THROUGHPUT_SUITE,
    )
}
