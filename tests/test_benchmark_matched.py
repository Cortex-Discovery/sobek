from __future__ import annotations

from _benchmark_capacity_test_support import (
    MeasurementConfig,
    Path,
    ProbeResult,
    _case,
    _environment,
    _is_cuda_oom,
    _matched_openeq_capacity,
    _matched_openeq_graph_count,
    _openeq_capacity,
    _parser,
    _record_oe_throughput_capacity,
    _throughput_oe_capacity_key,
    _throughput_protocol,
    benchmark_cli,
    pytest,
    replace,
    scale_case_graph_count,
    torch,
)

def test_throughput_cli_defaults() -> None:
    args = _parser().parse_args(["matched", "--output", "throughput.jsonl"])

    assert args.command == "matched"
    assert args.device == "cuda"
    assert args.implementations == "sobek,openeq"
    assert args.modes == "forward,backward"
    assert args.max_graphs == 65_536
    assert args.confirmation_attempts == 2
    assert args.capacity_cache == Path(
        "benchmark_results/throughput_capacity_cache.json"
    )
    assert args.vram_budget_gb is None
    assert not args.refresh_capacity
    assert not args.no_resume
    assert not args.capacity_only
    assert not args.memory_only
    assert not args.precompile_only
    assert args.capacity_results is None
    assert args.capacity_probe_timeout_seconds == 120.0
    assert args.capacity_probe_protocol == "sustained-timing"


def test_throughput_memory_only_and_capacity_only_are_exclusive() -> None:
    with pytest.raises(SystemExit):
        _parser().parse_args(
            [
                "matched",
                "--output",
                "throughput.jsonl",
                "--capacity-only",
                "--memory-only",
            ]
        )

    with pytest.raises(SystemExit):
        _parser().parse_args(
            [
                "matched",
                "--output",
                "throughput.jsonl",
                "--precompile-only",
                "--memory-only",
            ]
        )


def test_matched_precompile_uses_exact_openeq_graph_count(
    tmp_path: Path,
    monkeypatch,
) -> None:
    sobek_case = _case()
    openeq_case = replace(sobek_case, implementation="openeq")
    oe_record = {
        "case": openeq_case.to_dict(),
        "status": "ok",
        "maximum_graph_count": 7,
        "largest_successful_probe": 7,
        "capacity_censored": False,
    }
    capacity_records = {
        benchmark_cli._capacity_artifact_key(oe_record): oe_record
    }
    calls = []

    def compile_worker(case, device, *, operation, **kwargs):
        calls.append((case.implementation, operation, case.workload.graph_count))
        return {
            "status": "success",
            "realized_edge_count": case.workload.edge_count,
            "node_count": case.workload.node_count,
            "graph": {"batch_generation": "repeated_single_graph"},
            "preparation_ms": 1.0,
            "environment": _environment().to_dict(),
        }

    monkeypatch.setattr(benchmark_cli, "_capacity_worker_call", compile_worker)
    monkeypatch.setattr(
        benchmark_cli, "_vram_budget_bytes", lambda device, requested: 32 * 1024**3
    )
    args = type(
        "Args",
        (),
        {
            "output": tmp_path / "precompile.jsonl",
            "vram_budget_gb": None,
            "capacity_probe_timeout_seconds": 120.0,
        },
    )()

    result = benchmark_cli._throughput_precompile_cases(
        args,
        device=torch.device("cpu"),
        environment=_environment(),
        completed=set(),
        base_cases=(sobek_case,),
        capacity_records=capacity_records,
    )

    assert result == 0
    assert calls == [("sobek", "compile", 7)]
    record = benchmark_cli.read_records((args.output,))[0]
    assert record["record_type"] == "compile_warmup"
    assert record["maximum_graph_count"] == 7
    assert record["timing"] is None


def test_throughput_protocol_records_receiver_order_contract() -> None:
    protocol = _throughput_protocol(
        completion_key="completion",
        cache_path=Path("capacity.json"),
        cache_key="cache",
        vram_budget_bytes=32 * 1024**3,
        max_graphs=65_536,
        confirmation_attempts=2,
        probe_protocol="execution",
        measurement=MeasurementConfig(),
    )

    assert protocol["capacity_protocol_version"] == 4
    assert (
        protocol["capacity_selection_strategy"]
        == "openeq_exact_matched_graph_count"
    )
    assert (
        protocol["graph_layout_contract"]
        == "receiver_sorted_with_sender_perm"
    )


def test_failed_openeq_capacity_record_does_not_seed_sobek_cap() -> None:
    sobek_case = _case()
    openeq_case = replace(sobek_case, implementation="openeq")
    graph_counts = {}

    _record_oe_throughput_capacity(
        graph_counts,
        {
            "case": openeq_case.to_dict(),
            "status": "failed",
            "maximum_graph_count": None,
            "largest_successful_probe": 64,
        },
    )

    assert _throughput_oe_capacity_key(sobek_case) not in graph_counts


def test_scaled_openeq_capacity_record_matches_base_sobek_case() -> None:
    sobek_case = _case()
    openeq_case = replace(
        scale_case_graph_count(sobek_case, 61),
        implementation="openeq",
    )
    graph_counts = {}

    _record_oe_throughput_capacity(
        graph_counts,
        {
            "case": openeq_case.to_dict(),
            "status": "ok",
            "base_workload_name": sobek_case.workload.name,
            "maximum_graph_count": 61,
            "largest_successful_probe": 61,
        },
    )

    assert graph_counts[_throughput_oe_capacity_key(sobek_case)] == 61


def test_openeq_capacity_refines_and_confirms_exact_maximum() -> None:
    calls = []

    def probe(count: int) -> ProbeResult:
        calls.append(count)
        return ProbeResult("success" if count <= 15 else "oom")

    result = _openeq_capacity(
        probe=probe,
        max_graphs=65_536,
        confirmation_attempts=2,
    )

    assert calls == [1, 2, 4, 8, 16, 12, 14, 15, 15, 15]
    assert result.maximum_graph_count == 15
    assert result.largest_successful_probe == 15
    assert result.smallest_oom_graph_count == 16
    assert result.confirmation_count == 2


def test_openeq_capacity_does_not_accept_worker_failure() -> None:
    def probe(count: int) -> ProbeResult:
        if count < 8:
            return ProbeResult("success")
        return ProbeResult(
            "failed",
            "worker timed out",
            {"failure_classification": "worker_timeout"},
        )

    result = _openeq_capacity(
        probe=probe,
        max_graphs=64,
        confirmation_attempts=2,
    )

    assert result.maximum_graph_count is None
    assert result.largest_successful_probe == 4
    assert result.failure_classification == "worker_timeout"


def test_matched_capacity_recognizes_allocator_api_oom() -> None:
    error = RuntimeError(
        "aten::new_empty: CUDA error: API call failed because memory is exhausted"
    )

    assert _is_cuda_oom(error)


def test_matched_capacity_recognizes_cublas_handle_allocation_oom() -> None:
    error = RuntimeError(
        "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"
    )

    assert _is_cuda_oom(error)


def test_matched_openeq_capacity_records_selected_batch() -> None:
    cap = {
        "implementation": "openeq",
        "matching_graph_count": 32,
        "requested_max_graphs": 65_536,
    }

    result = _matched_openeq_capacity(32, cap)

    assert result.maximum_graph_count == 32
    assert result.search_trace == (
        {
            "graph_count": 32,
            "phase": "matched_openeq_exact",
            "status": "selected",
            "failure_reason": None,
            "details": cap,
        },
    )


def test_matched_throughput_times_both_backends_at_oe_artifact_batch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    sobek_case = _case()
    openeq_case = replace(sobek_case, implementation="openeq")
    oe_record = {
        "case": openeq_case.to_dict(),
        "status": "ok",
        "maximum_graph_count": 4,
        "largest_successful_probe": 4,
        "capacity_censored": True,
    }
    capacity_records = {
        benchmark_cli._capacity_artifact_key(oe_record): oe_record
    }
    calls = []

    def timing_worker(case, device, *, operation, **kwargs):
        calls.append((case.implementation, operation, case.workload.graph_count))
        return {
            "status": "success",
            "timing": {"median_ms": 1.0},
            "realized_edge_count": case.workload.edge_count,
            "graph": {"batch_generation": "repeated_single_graph"},
            "preparation_ms": 1.0,
            "environment": _environment().to_dict(),
        }

    monkeypatch.setattr(benchmark_cli, "_capacity_worker_call", timing_worker)
    args = type(
        "Args",
        (),
        {
            "output": tmp_path / "throughput.jsonl",
            "capacity_cache": tmp_path / "capacity_cache.json",
            "capacity_only": False,
            "capacity_results": tmp_path / "oe_lower_bounds.jsonl",
            "capacity_probe_timeout_seconds": 120.0,
            "capacity_probe_protocol": "execution",
            "max_graphs": 65_536,
            "confirmation_attempts": 2,
            "no_resume": False,
        },
    )()

    result = benchmark_cli._throughput_matched_cases(
        args,
        device=torch.device("cpu"),
        environment=_environment(),
        vram_budget_bytes=32 * 1024**3,
        measurement=MeasurementConfig(
            min_samples=1,
            max_samples=1,
            min_sample_ms=0.0,
        ),
        completed=set(),
        base_cases=(openeq_case, sobek_case),
        capacity_records=capacity_records,
    )

    assert result == 0
    assert calls == [
        ("openeq", "timing", 4),
        ("sobek", "timing", 4),
    ]
    records = benchmark_cli.read_records((args.output,))
    assert records[1]["capacity_source"] == "matched_openeq_exact"
    assert records[1]["oe_batch_multiplier"] == 1


def test_throughput_memory_pass_reuses_exact_matched_timing_records(
    tmp_path: Path,
    monkeypatch,
) -> None:
    sobek_case = _case()
    openeq_case = replace(sobek_case, implementation="openeq")
    source_records = {}
    for base_case in (openeq_case, sobek_case):
        scaled_case = scale_case_graph_count(base_case, 4)
        record = {
            "schema_version": 1,
            "case_id": scaled_case.case_id,
            "timestamp_utc": "2026-07-14T00:00:00+00:00",
            "case": scaled_case.to_dict(),
            "environment": _environment().to_dict(),
            "status": "ok",
            "protocol": {
                "benchmark": "capacity_constrained_throughput",
                "completion_key": f"timing-{base_case.implementation}",
            },
            "timing": {"median_ms": 2.0},
            "validation": {"passed": True},
            "execution": {},
            "base_workload_name": base_case.workload.name,
            "maximum_graph_count": 4,
            "capacity_censored": base_case.implementation == "openeq",
            "realized_edge_count": scaled_case.workload.edge_count,
            "realized_edges_per_second": 1_000_000.0,
        }
        source_records[benchmark_cli._capacity_artifact_key(record)] = record

    calls = []

    def memory_worker(case, device, *, operation, **kwargs):
        calls.append((case.implementation, operation, case.workload.graph_count))
        return {
            "status": "success",
            "memory": {
                "peak_allocated_bytes": 3 * 2**30,
                "peak_reserved_bytes": 4 * 2**30,
            },
            "realized_edge_count": case.workload.edge_count,
            "graph": {"batch_generation": "repeated_single_graph"},
            "preparation_ms": 1.0,
            "environment": _environment().to_dict(),
        }

    monkeypatch.setattr(benchmark_cli, "_capacity_worker_call", memory_worker)
    args = type("Args", (), {"output": tmp_path / "memory.jsonl"})()

    result = benchmark_cli._throughput_memory_cases(
        args,
        device=torch.device("cpu"),
        vram_budget_bytes=32 * 1024**3,
        completed=set(),
        base_cases=(openeq_case, sobek_case),
        throughput_records=source_records,
    )

    assert result == 0
    assert calls == [
        ("openeq", "memory", 4),
        ("sobek", "memory", 4),
    ]
    records = benchmark_cli.read_records((args.output,))
    assert len(records) == 2
    assert all(record["timing"] == {"median_ms": 2.0} for record in records)
    assert all(record["peak_allocated_bytes"] == 3 * 2**30 for record in records)
    assert all(
        record["protocol"]["memory_measurement"]
        == "fresh_process_exact_matched_graph_count"
        for record in records
    )
    assert records[0]["capacity_censored"] is True


def test_sobek_throughput_uses_exact_matching_openeq_batch() -> None:
    sobek_case = _case()
    graph_counts = {_throughput_oe_capacity_key(sobek_case): 64}

    max_graphs, cap = _matched_openeq_graph_count(
        sobek_case,
        requested_max_graphs=65_536,
        oe_capacity_graph_counts=graph_counts,
    )

    assert max_graphs == 64
    assert cap == {
        "implementation": "openeq",
        "matching_graph_count": 64,
        "requested_max_graphs": 65_536,
    }


def test_capacity_artifact_phase_is_reused_without_reprobing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    sobek_case = _case()
    openeq_case = replace(sobek_case, implementation="openeq")
    capacity_output = tmp_path / "capacity.jsonl"
    capacity_cache = tmp_path / "capacity_cache.json"
    capacity_calls = []

    def capacity_worker(case, device, *, operation, **kwargs):
        capacity_calls.append((case.implementation, operation, case.workload.graph_count))
        assert operation == "probe"
        count = case.workload.graph_count
        limit = 4
        return {
            "status": "success" if count <= limit else "oom",
            "failure_reason": None if count <= limit else "CUDA out of memory",
            "environment": _environment().to_dict(),
            "node_count": case.workload.node_count,
            "realized_edge_count": case.workload.edge_count,
            "failure_classification": "gpu_oom" if count > limit else None,
        }

    monkeypatch.setattr(benchmark_cli, "_capacity_worker_call", capacity_worker)
    args = type(
        "Args",
        (),
        {
            "output": capacity_output,
            "capacity_cache": capacity_cache,
            "capacity_only": True,
            "capacity_results": None,
            "capacity_probe_timeout_seconds": 120.0,
            "capacity_probe_protocol": "execution",
            "max_graphs": 64,
            "confirmation_attempts": 2,
            "no_resume": False,
        },
    )()
    measurement = MeasurementConfig(min_samples=1, max_samples=1, min_sample_ms=0.0)

    result = benchmark_cli._throughput_matched_cases(
        args,
        device=torch.device("cpu"),
        environment=_environment(),
        vram_budget_bytes=32 * 1024**3,
        measurement=measurement,
        completed=set(),
        base_cases=(openeq_case, sobek_case),
        capacity_records={},
    )

    records = benchmark_cli.read_records((capacity_output,))
    assert (result, [(record["status"], record.get("failure_reason")) for record in records]) == (
        0,
        [("ok", None)],
    )
    assert [record["maximum_graph_count"] for record in records] == [4]
    assert all(record["record_type"] == "capacity" for record in records)
    assert all(call[0] == "openeq" for call in capacity_calls)
    assert capacity_cache.exists()

    timing_output = tmp_path / "throughput.jsonl"
    timing_calls = []

    def timing_worker(case, device, *, operation, **kwargs):
        timing_calls.append((case.implementation, operation, case.workload.graph_count))
        assert operation == "timing"
        return {
            "status": "success",
            "timing": {"median_ms": 1.0},
            "realized_edge_count": case.workload.edge_count,
            "graph": {"batch_generation": "repeated_single_graph"},
            "preparation_ms": 1.0,
            "environment": _environment().to_dict(),
        }

    monkeypatch.setattr(benchmark_cli, "_capacity_worker_call", timing_worker)
    args.output = timing_output
    args.capacity_only = False
    args.capacity_results = capacity_output
    capacity_records = {
        benchmark_cli._capacity_artifact_key(record): record
        for record in records
    }

    result = benchmark_cli._throughput_matched_cases(
        args,
        device=torch.device("cpu"),
        environment=_environment(),
        vram_budget_bytes=32 * 1024**3,
        measurement=measurement,
        completed=set(),
        base_cases=(openeq_case, sobek_case),
        capacity_records=capacity_records,
    )

    assert result == 0
    assert timing_calls == [
        ("openeq", "timing", 4),
        ("sobek", "timing", 4),
    ]


def test_sustained_capacity_search_uses_full_timing_protocol(
    tmp_path: Path,
    monkeypatch,
) -> None:
    openeq_case = replace(_case(), implementation="openeq")
    measurement = MeasurementConfig(
        warmup_iterations=1,
        warmup_ms=0.0,
        min_samples=1,
        max_samples=1,
        min_sample_ms=0.0,
    )
    calls = []

    def capacity_worker(case, device, *, operation, **kwargs):
        calls.append((operation, kwargs.get("measurement"), case.workload.graph_count))
        count = case.workload.graph_count
        return {
            "status": "success" if count <= 2 else "oom",
            "failure_reason": None if count <= 2 else "CUDA out of memory",
            "environment": _environment().to_dict(),
            "node_count": case.workload.node_count,
            "realized_edge_count": case.workload.edge_count,
            "failure_classification": "gpu_oom" if count > 2 else None,
        }

    monkeypatch.setattr(benchmark_cli, "_capacity_worker_call", capacity_worker)
    args = type(
        "Args",
        (),
        {
            "output": tmp_path / "capacity.jsonl",
            "capacity_cache": tmp_path / "capacity_cache.json",
            "capacity_only": True,
            "capacity_results": None,
            "capacity_probe_timeout_seconds": 120.0,
            "capacity_probe_protocol": "sustained-timing",
            "max_graphs": 4,
            "confirmation_attempts": 1,
            "no_resume": False,
        },
    )()

    result = benchmark_cli._throughput_matched_cases(
        args,
        device=torch.device("cpu"),
        environment=_environment(),
        vram_budget_bytes=32 * 1024**3,
        measurement=measurement,
        completed=set(),
        base_cases=(openeq_case,),
        capacity_records={},
    )

    assert result == 0
    assert calls
    assert all(operation == "timing" for operation, _, _ in calls)
    assert all(probe_measurement == measurement for _, probe_measurement, _ in calls)
    record = benchmark_cli.read_records((args.output,))[0]
    assert record["maximum_graph_count"] == 2
    assert record["protocol"]["capacity_probe_protocol"] == "sustained-timing"
