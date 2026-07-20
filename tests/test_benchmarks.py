from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path

import pytest
import torch

from sobek.benchmarks.reporting.artifacts import EnvironmentFingerprint, append_record, make_record, read_records
from sobek.benchmarks.reporting.policy_census import policy_census_record
from sobek.benchmarks.cases import (
    BenchmarkCase,
    SCALING_SUITE,
    THROUGHPUT_SUITE,
    UVU_THROUGHPUT_SUITE,
    UVUWorkload,
    Workload,
    case_plot_metadata,
    get_suite,
    homogeneous_uvu_instructions,
    scale_case_graph_count,
    scale_case_radius_degree,
    suite_names,
    workload_connection_mode,
)
from sobek.benchmarks.reporting.workload_estimate import (
    UVUWorkloadEstimate,
    UVWWorkloadEstimate,
    estimate_policy_workload,
)
from sobek.benchmarks.cli import main
from sobek.benchmarks.cli import _parser
from sobek.benchmarks.protocols.execution import (
    _filter_cases,
    _validate_captured_against_torch,
    _validation_should_skip,
    _validation_skip_reason,
)
from sobek.benchmarks.workloads import (
    _exact_radius_edge_index,
    coordinate_vectors,
    generate_repeated_workload,
    generate_workload,
    prepare_workload_topology,
    spherical_harmonic_features,
)
from sobek.benchmarks.measure import MeasurementConfig
from sobek.benchmarks.reporting.progress import (
    BENCHMARK_RESULTS_DIR,
    benchmark_output_path,
    case_summary,
    render_progressbar,
    render_status,
    status_csv_path,
    write_status_csv,
)
from sobek.benchmarks.runners import PreparedRunner, prepare_runner
from sobek.benchmarks.specializations import (
    first_backward_contract,
    first_backward_specialization_cases,
)
from sobek.nn.tpconv.irreps import to_ir_mul
from sobek.nn.tpconv.tpconvproblem import TPConvProblem
from sobek.benchmarks.validate import ValidationResult, validate_case
from sobek.kernels import CodegenConfig
from sobek.kernels.uvu.spec import lower_uvu_spec
from sobek.kernels.uvw.spec import lower_uvw_spec


def test_paper_suites_have_stable_unique_roundtrippable_case_ids() -> None:
    all_cases: dict[str, BenchmarkCase] = {}
    assert suite_names() == (
        "minimal",
        "scaling",
        "throughput",
        "uvu-throughput",
    )
    for suite_name in suite_names():
        cases = tuple(islice(get_suite(suite_name), 300))
        assert cases
        for case in cases:
            assert BenchmarkCase.from_dict(case.to_dict()) == case
            assert case.case_id not in all_cases
            all_cases[case.case_id] = case


def test_policy_workload_estimate_separates_contract_and_graph_work() -> None:
    l2 = "64x0e + 64x1o + 64x2e"
    l3 = "64x0e + 64x1o + 64x2e + 64x3o"
    sh_l2 = "1x0e + 1x1o + 1x2e"
    sh_l3 = "1x0e + 1x1o + 1x2e + 1x3o"

    uvw_l2 = lower_uvw_spec(
        TPConvProblem.from_specs(l2, sh_l2, l2, phi_dim=16),
        torch.device("cpu"),
        torch.float32,
    )
    uvw_l3 = lower_uvw_spec(
        TPConvProblem.from_specs(l3, sh_l3, l3, phi_dim=16),
        torch.device("cpu"),
        torch.float32,
    )
    uvw_l2_work = estimate_policy_workload(
        uvw_l2,
        2_048,
        2_048 * 64,
        receiver_scratch_bytes=128 * 2**20,
    )
    uvw_l3_work = estimate_policy_workload(
        uvw_l3,
        2_048,
        2_048 * 64,
        receiver_scratch_bytes=128 * 2**20,
    )
    assert isinstance(uvw_l2_work, UVWWorkloadEstimate)
    assert isinstance(uvw_l3_work, UVWWorkloadEstimate)
    assert uvw_l2_work.path_count == 11
    assert uvw_l3_work.path_count == 23
    assert not uvw_l2_work.reassociation_exposes_parallel_executor
    assert uvw_l3_work.reassociation_exposes_parallel_executor
    assert (
        uvw_l3_work.weighted_angular_direct_sites
        > uvw_l2_work.weighted_angular_direct_sites
    )
    assert uvw_l3_work.avoided_source_channel_edges > 0
    assert not uvw_l2_work.common_source_candidate
    assert not uvw_l2_work.common_source_route_active
    assert uvw_l2_work.common_source_chunk_count == 0
    assert uvw_l3_work.common_source_candidate
    assert uvw_l3_work.common_source_route_active
    assert uvw_l3_work.common_source_chunk_nodes == 194
    assert uvw_l3_work.common_source_chunk_count == 11
    assert any(group.chunk_nodes < 2_048 for group in uvw_l3_work.groups)

    uvw_l3_m32 = lower_uvw_spec(
        TPConvProblem.from_specs(
            "32x0e + 32x1o + 32x2e + 32x3o",
            sh_l3,
            "32x0e + 32x1o + 32x2e + 32x3o",
            phi_dim=16,
        ),
        torch.device("cpu"),
        torch.float32,
    )
    uvw_l3_two_chunks = estimate_policy_workload(
        uvw_l3_m32,
        904,
        904 * 64,
        receiver_scratch_bytes=128 * 2**20,
    )
    assert isinstance(uvw_l3_two_chunks, UVWWorkloadEstimate)
    assert uvw_l3_two_chunks.common_source_candidate
    assert uvw_l3_two_chunks.common_source_route_active
    assert uvw_l3_two_chunks.common_source_chunk_nodes == 388
    assert uvw_l3_two_chunks.common_source_chunk_count == 3

    uvu_l2 = lower_uvu_spec(
        TPConvProblem.from_specs(
            l2,
            sh_l2,
            l2,
            phi_dim=16,
            instructions=homogeneous_uvu_instructions(l2, sh_l2),
        ),
        torch.device("cpu"),
        torch.float32,
    )
    uvu_l3 = lower_uvu_spec(
        TPConvProblem.from_specs(
            l3,
            sh_l3,
            l3,
            phi_dim=16,
            instructions=homogeneous_uvu_instructions(l3, sh_l3),
        ),
        torch.device("cpu"),
        torch.float32,
    )
    uvu_l2_work = estimate_policy_workload(
        uvu_l2, 2_048, 2_048 * 64, sm_count=170
    )
    uvu_l3_work = estimate_policy_workload(
        uvu_l3, 2_048, 2_048 * 64, sm_count=170
    )
    assert isinstance(uvu_l2_work, UVUWorkloadEstimate)
    assert isinstance(uvu_l3_work, UVUWorkloadEstimate)
    assert uvu_l3_work.fused_edge_body_sites > uvu_l2_work.fused_edge_body_sites
    assert (
        uvu_l3_work.forward_edge_body_sites_per_receiver
        > uvu_l2_work.forward_edge_body_sites_per_receiver
    )
    assert uvu_l3_work.receiver_warps_per_sm == pytest.approx(4096 / 170)
    assert uvu_l3_work.row_work == 256


def test_policy_census_resolves_uvw_and_uvu_routes() -> None:
    uvw_case = next(
        case
        for case in get_suite("scaling")
        if case.implementation == "sobek"
        and case.mode == "double_backward"
        and case.workload.average_degree == 32
    )
    uvw = policy_census_record(
        {
            "case_id": uvw_case.case_id,
            "case": uvw_case.to_dict(),
            "sobek_codegen_config": asdict(CodegenConfig()),
            "E": uvw_case.workload.edge_count,
        }
    )
    assert uvw["resolved_policy"]["receiver_phi_vectorized"]
    assert "double_backward" in uvw["resolved_policy"]

    uvu_case = next(
        case
        for case in get_suite("uvu-throughput")
        if case.implementation == "sobek" and case.mode == "backward"
    )
    uvu = policy_census_record(
        {
            "case_id": uvu_case.case_id,
            "case": uvu_case.to_dict(),
            "sobek_codegen_config": asdict(CodegenConfig()),
            "E": uvu_case.workload.edge_count,
        },
        sm_count=10,
    )
    assert set(uvu["resolved_policy"]["retained_forward_group_routes"]) == {
        "general"
    }
    assert uvu["resolved_policy"]["backward_edge_route"] == "fused"
    assert uvu["resolved_policy"]["direct_forward_sector_route"] == "fused"


def test_torch_validation_reference_uses_streaming_runner() -> None:
    case = replace(
        next(
            case
            for case in get_suite("minimal")
            if case.implementation == "sobek" and case.mode == "forward"
        ),
        implementation="torch",
    )

    result = validate_case(case, "cpu", reference="torch")

    assert result.passed
    assert result.reference == "torch"


def test_captured_outputs_validate_without_second_actual_runner() -> None:
    case = replace(
        next(
            case
            for case in get_suite("minimal")
            if case.implementation == "sobek" and case.mode == "forward"
        ),
        implementation="torch",
    )
    runner = prepare_runner(case, generate_workload(case, "cpu"))
    actual = {
        name: value.detach().to(dtype=torch.float32)
        for name, value in runner.canonicalize_values(runner.run().values).items()
    }

    result = _validate_captured_against_torch(case, "cpu", actual)

    assert result.passed
    assert result.reference == "torch"


def test_uvu_throughput_suite_has_three_ordered_width_bands() -> None:
    cases = tuple(get_suite("uvu-throughput"))
    profiles = tuple(spec.node_irreps for spec in UVU_THROUGHPUT_SUITE.workloads)

    assert len(cases) == 9 * 2 * 3
    assert UVU_THROUGHPUT_SUITE.weight_numels == [
        1_024,
        1_408,
        1_472,
        2_048,
        2_816,
        2_944,
        4_096,
        5_632,
        5_888,
    ]
    assert [
        sum(
            int(block.split("x", 1)[0])
            * (2 * int(block.split("x", 1)[1][0]) + 1)
            for block in profile.split(" + ")
        )
        for profile in profiles
    ] == [
        1_024,
        1_152,
        1_024,
        2_048,
        2_304,
        2_048,
        4_096,
        4_608,
        4_096,
    ]
    assert all(isinstance(case.workload, UVUWorkload) for case in cases)
    assert {
        (
            case.workload.nodes_per_graph,
            case.workload.average_degree,
            workload_connection_mode(case.workload),
        )
        for case in cases
    } == {(128, 32.0, "uvu")}


def test_first_backward_specialization_matrix_is_six_matched_edge_cells() -> None:
    cases = first_backward_specialization_cases()

    assert len(cases) == 6
    assert {case.workload.node_irreps for case in cases} == {
        "128x0e + 64x1o",
        "128x0e + 64x1o + 64x2e",
        "128x0e + 64x1o + 64x2e + 64x3o",
    }
    assert {
        (
            case.workload.graph_parameter["curve_kind"],
            case.workload.nodes_per_graph,
            case.workload.graph_count,
            case.workload.graph_parameter["target_degree"],
        )
        for case in cases
    } == {
        ("density", 2_048, 1, 128),
        ("batch", 128, 64, 32),
    }
    assert {case.workload.edge_count for case in cases} == {262_144}


def test_first_backward_specialization_contracts_are_complementary() -> None:
    fixed = first_backward_contract("fixed_geometry_first")
    frozen = first_backward_contract("frozen_weights_force_first")

    assert fixed.requested_gradients == ("grad_x", "grad_phi", "grad_a")
    assert fixed.omitted_gradients == ("grad_sh",)
    assert frozen.requested_gradients == ("grad_x", "grad_sh", "grad_phi")
    assert frozen.omitted_gradients == ("grad_a",)


@pytest.mark.parametrize("suite", ("scaling", "uvu-throughput"))
def test_codegen_runner_canonicalizes_second_node_gradient(suite: str) -> None:
    case = next(
        case
        for case in get_suite(suite)
        if case.implementation == "sobek"
        and case.mode == "double_backward"
    )
    data = generate_workload(case, "cpu")
    runner = object.__new__(PreparedRunner)
    runner.case = case
    runner.data = data
    native = to_ir_mul(data.x, data.metadata.node_irreps)

    values = runner.canonicalize_values({"grad2_x": native})

    assert torch.equal(values["grad2_x"], data.x)


def test_minimal_suite_is_a_radius_only_smoke_contract() -> None:
    cases = tuple(get_suite("minimal"))
    workloads = {case.workload.name: case.workload for case in cases}

    assert len(cases) == 72
    assert Counter(case.implementation for case in cases) == {
        "e3nn": 24,
        "openeq": 24,
        "sobek": 24,
    }
    assert {case.mode for case in cases} == {
        "forward",
        "backward_no_sh",
        "backward",
    }
    assert {workload.graph_mode for workload in workloads.values()} == {"radius"}
    assert {workload.average_degree for workload in workloads.values()} == {8, 32}
    assert {workload.phi_dim for workload in workloads.values()} == {16}


def test_coordinate_features_accept_internal_irrep_metadata() -> None:
    metadata = TPConvProblem.from_specs(
        "2x0e", "1x0e + 1x1o", "2x0e + 1x1o", phi_dim=2
    )
    vectors = torch.randn(4, 3, requires_grad=True)

    features = spherical_harmonic_features(metadata, vectors)
    torch.autograd.grad(features.square().sum(), vectors)

    assert features.shape == (4, metadata.sh_irreps.dim)


def test_benchmark_run_order_is_grouped_for_monitoring() -> None:
    class Args:
        implementations = None
        modes = None
        dtypes = None
        workloads = None
        include_e3nn = False

    for suite_name in suite_names():
        cases = list(_filter_cases(get_suite(suite_name), Args()))
        first_workload = cases[0].workload.name
        grouped_cases = [
            case for case in cases if case.workload.name == first_workload
        ]
        modes = [case.mode for case in grouped_cases if case.implementation == "openeq"]

        assert cases[: len(grouped_cases)] == grouped_cases
        if not modes:
            assert {case.implementation for case in grouped_cases} == {"sobek"}
            continue
        assert [case.implementation for case in grouped_cases] == (
            ["openeq"] * len(modes) + ["sobek"] * len(modes)
        )
        assert [case.mode for case in grouped_cases[: len(modes)]] == modes
        assert [case.mode for case in grouped_cases[len(modes) :]] == modes


def test_benchmark_cli_excludes_e3nn_unless_opted_in(capsys) -> None:
    result = main(["list", "--suite", "minimal"])

    assert result == 0
    output = capsys.readouterr().out
    assert "\te3nn\t" not in output
    assert "\topeneq\t" in output
    assert "\tsobek\t" in output

    result = main(["list", "--suite", "minimal", "--include-e3nn"])

    assert result == 0
    output = capsys.readouterr().out
    assert "\te3nn\t" in output


def test_isolated_gradient_timing_is_opt_in() -> None:
    assert MeasurementConfig().measure_isolated_gradients is False
    args = _parser().parse_args(
        [
            "run",
            "--suite",
            "minimal",
            "--output",
            "minimal.jsonl",
            "--measure-isolated-gradients",
        ]
    )
    assert args.measure_isolated_gradients is True


def test_benchmark_cli_does_not_expose_monitor_or_report() -> None:
    subcommands = _parser()._subparsers._group_actions[0].choices

    assert "monitor" not in subcommands
    assert "report" not in subcommands


def test_case_plot_metadata_contains_required_plot_axes() -> None:
    case = next(
        case
        for case in get_suite("minimal")
        if case.implementation == "sobek" and case.workload.graph_mode == "radius"
    )
    metadata = case_plot_metadata(case)

    assert metadata["backend"] == "sobek"
    assert metadata["pass_type"] in {"forward", "backward_no_sh", "backward"}
    assert metadata["graph_mode"] == "radius"
    assert metadata["B"] == case.workload.graph_count
    assert metadata["N"] == case.workload.nodes_per_graph
    assert metadata["V"] == case.workload.node_count
    assert metadata["E"] == case.workload.edge_count
    assert metadata["N_w"] > 0
    assert metadata["M_W_bytes"] == metadata["E"] * metadata["N_w"] * 4
    assert metadata["M_msg_bytes"] > 0
    assert 0.0 < metadata["scalar_fraction"] <= 1.0


def test_radius_graph_generation_records_measured_statistics() -> None:
    selected = []
    for case in get_suite("minimal"):
        if case.mode != "forward" or case.implementation != "sobek":
            continue
        selected.append(case)

    assert selected
    for case in selected:
        data = generate_workload(case, "cpu")
        stats = data.graph_stats
        pairs = set(map(tuple, data.edge_index.t().tolist()))
        assert stats["graph_mode"] == "radius"
        assert stats["V"] == case.workload.node_count
        assert stats["E"] == data.edge_index.shape[1]
        assert stats["self_edges"] == 0
        assert stats["missing_reverse_edges"] == 0
        assert stats["average_degree"] > 0
        assert stats["max_degree"] >= stats["median_degree"]
        assert all((dst, src) in pairs for src, dst in pairs)
        assert data.receiver_ptr.shape == (case.workload.node_count + 1,)
        assert data.source_ptr.shape == (case.workload.node_count + 1,)


def test_repeated_workload_generation_offsets_one_base_graph() -> None:
    case = next(
        case
        for case in get_suite("minimal")
        if case.implementation == "sobek"
        and case.mode == "forward"
    )
    base = generate_workload(case, "cpu")
    scaled_case = scale_case_graph_count(case, 3)
    repeated = generate_repeated_workload(scaled_case, "cpu")
    nodes = case.workload.nodes_per_graph
    edges = base.edge_index.shape[1]

    for graph_index in range(3):
        edge_slice = slice(graph_index * edges, (graph_index + 1) * edges)
        node_slice = slice(graph_index * nodes, (graph_index + 1) * nodes)
        torch.testing.assert_close(
            repeated.edge_index[:, edge_slice] - graph_index * nodes,
            base.edge_index,
        )
        torch.testing.assert_close(repeated.x[node_slice], base.x)
        torch.testing.assert_close(repeated.sh[edge_slice], base.sh)
        torch.testing.assert_close(repeated.phi[edge_slice], base.phi)
        torch.testing.assert_close(
            repeated.sender_perm[edge_slice] - graph_index * edges,
            base.sender_perm,
        )
        torch.testing.assert_close(
            repeated.receiver_ptr[
                graph_index * nodes : (graph_index + 1) * nodes + 1
            ]
            - graph_index * edges,
            base.receiver_ptr,
        )
        torch.testing.assert_close(
            repeated.source_ptr[
                graph_index * nodes : (graph_index + 1) * nodes + 1
            ]
            - graph_index * edges,
            base.source_ptr,
        )

    assert repeated.case is scaled_case
    assert repeated.graph_stats["batch_generation"] == "repeated_single_graph"
    assert repeated.graph_stats["B"] == 3
    assert repeated.graph_stats["V"] == 3 * nodes
    assert repeated.graph_stats["E"] == 3 * edges


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_repeated_workload_runs_as_identical_disjoint_graphs() -> None:
    case = next(
        case
        for case in get_suite("minimal")
        if case.implementation == "sobek"
        and case.mode == "forward"
        and case.workload.edge_order == "sorted"
    )
    case = scale_case_graph_count(case, 3)
    data = generate_repeated_workload(case, "cuda")
    out = prepare_runner(case, data).run().values["out"]
    graph_outputs = out.view(
        case.workload.graph_count,
        case.workload.nodes_per_graph,
        -1,
    )

    torch.testing.assert_close(graph_outputs[1], graph_outputs[0])
    torch.testing.assert_close(graph_outputs[2], graph_outputs[0])


def test_scaling_templates_are_bidirectional_radius_graphs() -> None:
    cases = {
        case.workload.graph_parameter["curve_kind"]: case
        for case in get_suite("scaling")
        if case.implementation == "sobek"
        and case.mode == "forward"
        and case.workload.node_irreps == "128x0e + 64x1o"
    }

    assert SCALING_SUITE.modes == (
        "forward",
        "backward",
        "double_backward",
    )
    density = generate_workload(cases["density"], "cpu")
    batch = generate_workload(cases["batch"], "cpu")

    assert density.edge_index.shape[1] == 8192
    assert batch.edge_index.shape[1] == 4096
    assert density.graph_stats["missing_reverse_edges"] == 0
    assert batch.graph_stats["missing_reverse_edges"] == 0
    assert density.graph_stats["degree_std"] > 0
    assert batch.graph_stats["degree_std"] > 0
    assert density.graph_stats["graph_parameter"]["graph_seed"] == 20260712
    assert batch.graph_stats["graph_parameter"]["graph_seed"] == 20260712
    expected_vectors = density.positions.index_select(0, density.edge_index[0]) - (
        density.positions.index_select(0, density.edge_index[1])
    )
    torch.testing.assert_close(coordinate_vectors(density), expected_vectors)


def test_radius_degree_scaling_preserves_fixed_node_count() -> None:
    case = next(
        case
        for case in get_suite("scaling")
        if case.implementation == "sobek"
        and case.mode == "forward"
        and case.workload.graph_parameter["curve_kind"] == "density"
    )

    scaled = scale_case_radius_degree(case, 64)

    assert scaled.workload.graph_count == 1
    assert scaled.workload.node_count == 2048
    assert scaled.workload.edge_count == 2048 * 64
    assert "_d64" in scaled.workload.name

    maximum_degree = scale_case_radius_degree(case, 1023)
    assert maximum_degree.workload.edge_count == 2048 * 1023


def test_paper_throughput_suite_is_constrained_and_matched() -> None:
    cases = tuple(get_suite("throughput"))
    profiles = {case.workload.node_irreps for case in cases}

    assert len(profiles) == 16
    assert Counter(
        max(int(block.split("x", 1)[1][0]) for block in profile.split(" + "))
        for profile in profiles
    ) == {1: 6, 2: 5, 3: 5}
    assert len(cases) == 16 * 2 * 3
    assert THROUGHPUT_SUITE.modes == (
        "forward",
        "backward",
        "double_backward",
    )
    assert THROUGHPUT_SUITE.weight_numels == [
        2_304,
        4_096,
        4_608,
        11_264,
        8_192,
        23_552,
        9_216,
        16_384,
        18_432,
        45_056,
        32_768,
        94_208,
        36_864,
        65_536,
        73_728,
        131_072,
    ]
    assert all(
        int(profile.split("x", 1)[0]) >= 32 for profile in profiles
    )
    maximum_multiplicities = [
        max(
            int(block.split("x", 1)[0])
            for block in spec.node_irreps.split(" + ")
        )
        for spec in THROUGHPUT_SUITE.workloads
    ]
    assert maximum_multiplicities == sorted(maximum_multiplicities)
    assert {
        (
            case.workload.graph_mode,
            case.workload.nodes_per_graph,
            case.workload.average_degree,
        )
        for case in cases
    } == {("radius", 128, 32.0)}


def test_scaling_uses_requested_profiles_and_scaling_graphs() -> None:
    cases = tuple(get_suite("scaling"))

    assert {case.workload.node_irreps for case in cases} == {
        "128x0e + 64x1o",
        "128x0e + 64x1o + 64x2e",
        "128x0e + 64x1o + 64x2e + 64x3o",
    }
    assert len(cases) == 3 * 2 * 2 * 3
    assert SCALING_SUITE.modes == (
        "forward",
        "backward",
        "double_backward",
    )
    assert {
        case.workload.graph_parameter["curve_kind"] for case in cases
    } == {"density", "batch"}


def test_exact_radius_topology_cache_reuses_maximum_degree_order(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("SOBEK_RADIUS_GRAPH_CACHE", str(tmp_path))
    positions = torch.randn(32, 3, generator=torch.Generator().manual_seed(7))

    _, degree4 = _exact_radius_edge_index(
        positions,
        4,
        cache_max_degree=16,
    )
    _, degree8 = _exact_radius_edge_index(
        positions,
        8,
        cache_max_degree=16,
    )

    assert degree4.shape == (2, 32 * 4)
    assert degree8.shape == (2, 32 * 8)
    assert len(tuple(tmp_path.glob("*.pt"))) == 1


def test_prepared_radius_cache_stores_sorted_topology(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("SOBEK_RADIUS_GRAPH_CACHE", str(tmp_path))
    workload = Workload(
        name="cache_radius_b1_n32_d4",
        graph_mode="radius",
        graph_count=1,
        nodes_per_graph=32,
        node_irreps="2x0e + 2x1o",
        sh_irreps="1x0e + 1x1o",
        out_irreps="2x0e + 2x1o",
        phi_dim=4,
        graph_parameter={
            "target_degree": 4,
            "exact_edge_count": 1,
            "cache_max_degree": 16,
            "graph_seed": 7,
            "true_displacements": 1,
        },
    )
    case = BenchmarkCase(workload, "sobek", "forward")

    stats = prepare_workload_topology(case)
    first = generate_workload(case, "cpu")
    second = generate_workload(case, "cpu")

    assert stats["E"] == 32 * 4
    assert stats["missing_reverse_edges"] == 0
    assert torch.equal(first.edge_index, second.edge_index)
    assert torch.equal(first.sender_perm, second.sender_perm)
    assert torch.equal(first.receiver_ptr, second.receiver_ptr)
    assert torch.equal(first.source_ptr, second.source_ptr)
    assert len(tuple(tmp_path.glob("prepared_*.pt"))) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_benchmark_status_is_renderable_and_writes_csv_snapshot(tmp_path: Path) -> None:
    case = next(case for case in get_suite("minimal") if case.implementation == "sobek")
    path = tmp_path / "run.csv"
    workload = case.workload.name
    value = {
        "completed": 3,
        "total": 10,
        "elapsed_seconds": 12.0,
        "stage": "timing",
        "status_counts": {"ok": 2, "skipped_by_policy": 1},
        "current": case_summary(case),
        "latest": {
            "status": "ok",
            "workload": case.workload.name,
            "implementation": case.implementation,
            "mode": case.mode,
            "timing": {"median_ms": 1.25},
        },
        "comparison_implementations": ["sobek", "openeq"],
        "comparison_modes": ["forward", "backward_no_sh"],
        "comparisons": [
            {
                "workload": workload,
                "results": {
                    "sobek": {
                        "forward": {
                            "status": "ok",
                            "timing": {"median_ms": 1.0, "cold_ms": 2.5},
                            "memory": {"incremental_peak_allocated_bytes": 2**20},
                        },
                        "backward_no_sh": {
                            "status": "ok",
                            "timing": {"median_ms": 2.0, "cold_ms": 3.5},
                        },
                    },
                    "openeq": {
                        "forward": {
                            "status": "ok",
                            "timing": {"median_ms": 4.0, "cold_ms": 5.0},
                        },
                        "backward_no_sh": {
                            "status": "ok",
                            "timing": {"median_ms": 8.0, "cold_ms": 9.0},
                        },
                    }
                },
            }
        ],
        "finished": True,
    }
    write_status_csv(path, value)
    rendered = render_status(value)
    progressbar = render_progressbar(value)
    csv_text = path.read_text(encoding="utf-8")

    assert "3/10 (30.0%)" in rendered
    assert "stage=timing" in rendered
    assert "stage=timing" in progressbar
    assert case.mode in progressbar
    assert "configuration" in rendered
    assert "sobek no_sh" in rendered
    assert "no_sh ratio" in rendered
    assert workload.replace("minimal_", "") in rendered
    assert "minimal_" not in rendered.split("RECENT CONFIGURATION COMPARISONS", 1)[1]
    assert "0.2500" in rendered
    assert csv_text.startswith("workload_key\tstatus\tupdated_utc\tsobek_fw\tsobek_bw_no_sh\topeneq_fw\topeneq_bw_no_sh")
    assert "sobek_over_openeq_fw\tsobek_over_openeq_bw_no_sh" in csv_text
    assert "0.25\t0.25" in csv_text
    assert not path.with_suffix(".csv.tmp").exists()


def test_benchmark_status_hides_partial_comparisons() -> None:
    value = {
        "completed": 1,
        "total": 2,
        "stage": "timing",
        "comparison_implementations": ["sobek", "openeq", "e3nn"],
        "comparisons": [
            {
                "workload": "minimal_l1_32_8_radius_b4_n128_d16_K32",
                "results": {
                    "sobek": {
                        "forward": {"status": "ok", "timing": {"median_ms": 1.0}},
                        "backward": {"status": "ok", "timing": {"median_ms": 2.0}},
                    },
                    "openeq": {
                        "forward": {"status": "ok", "timing": {"median_ms": 4.0}},
                        "backward": {"status": "ok", "timing": {"median_ms": 8.0}},
                    },
                },
            }
        ],
    }

    rendered = render_status(value)

    assert "No completed configurations" in rendered
    assert "l1_32_8_radius_b4_n128_d16_K32" not in rendered


def test_relative_benchmark_outputs_use_results_directory(tmp_path: Path) -> None:
    assert benchmark_output_path(Path("minimal.jsonl")) == (
        BENCHMARK_RESULTS_DIR / "minimal.jsonl"
    )
    assert benchmark_output_path(Path("benchmark_results/minimal.jsonl")) == (
        BENCHMARK_RESULTS_DIR / "minimal.jsonl"
    )
    assert benchmark_output_path(tmp_path / "absolute.jsonl") == tmp_path / "absolute.jsonl"
    assert status_csv_path(tmp_path / "minimal.jsonl") == tmp_path / "minimal.csv"


def test_records_include_flat_plot_schema(tmp_path: Path) -> None:
    case = next(
        case
        for case in get_suite("minimal")
        if case.implementation == "sobek" and case.mode == "forward"
    )
    environment = EnvironmentFingerprint(
        git_commit="abc",
        git_dirty=False,
        python="3.12",
        os="linux",
        cpu="cpu",
        torch=torch.__version__,
        cuda=None,
        driver=None,
        cgen=None,
        openequivariance=None,
        gpu_name=None,
        gpu_uuid=None,
        compute_capability=None,
    )
    validation = ValidationResult(True, "sobek", 0.0, 0.0, 0.0, ("out",))
    protocol = {"codegen_config": {"receiver_scratch_bytes": 1024}}
    record = make_record(
        case,
        environment=environment,
        status="ok",
        protocol=protocol,
        timing={
            "median_ms": 1.0,
            "mean_ms": 1.1,
            "std_ms": 0.1,
            "min_ms": 0.9,
            "max_ms": 1.2,
            "warmup_count": 5,
            "sample_count": 20,
        },
        memory={"peak_allocated_bytes": 4096, "peak_reserved_bytes": 8192},
        validation=validation.to_dict(),
        execution={"graph": {"average_degree": 2.0, "max_degree": 4}},
    )
    path = tmp_path / "results.jsonl"
    append_record(path, record)
    records = read_records((path,))

    assert records[0]["backend"] == "sobek"
    assert records[0]["runtime_ms_median"] == 1.0
    assert records[0]["correctness_passed"] is True
    assert records[0]["M_W_bytes"] > 0
    assert records[0]["materializes_edge_weights"] is False
    assert records[0]["edge_weight_workspace_bytes"] == 0


def test_validation_skip_policy_only_skips_explicit_or_non_default_dtype() -> None:
    e3nn_case = next(case for case in get_suite("minimal") if case.implementation == "e3nn")
    sobek_case = next(case for case in get_suite("minimal") if case.implementation == "sobek")

    assert not _validation_should_skip(e3nn_case, False)
    assert not _validation_should_skip(sobek_case, False)
    assert _validation_should_skip(e3nn_case, True)
    assert "validation skipped" in _validation_skip_reason(e3nn_case, True)


def test_benchmark_cli_exposes_codegen_options_and_throughput_defaults() -> None:
    run_args = _parser().parse_args(
        [
            "run",
            "--suite",
            "minimal",
            "--output",
            "result.jsonl",
            "--codegen-option",
            "gemm=tf32",
            "--codegen-option",
            "receiver_scratch_bytes=67108864",
        ]
    )
    assert run_args.codegen_option == [
        "gemm=tf32",
        "receiver_scratch_bytes=67108864",
    ]
    throughput_args = _parser().parse_args(
        ["matched", "--output", "throughput.jsonl"]
    )
    assert throughput_args.modes == "forward,backward"
