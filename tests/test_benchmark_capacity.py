from __future__ import annotations

from _benchmark_capacity_test_support import (
    CapacityProbeError,
    DEFAULT_CODEGEN_CONFIG,
    MeasurementConfig,
    Path,
    ProbeResult,
    _cache_entry,
    _capacity_record_fields,
    _case,
    _environment,
    _result,
    asdict,
    cached_capacity_entry,
    capacity_cache_key,
    capacity_identity,
    get_suite,
    pytest,
    read_capacity_cache,
    replace,
    resolve_capacity,
    scale_case_graph_count,
    search_capacity,
    throughput_completion_key,
    throughput_metrics,
    update_capacity_cache,
)

def test_scaling_recomputes_batch_counts_and_identity() -> None:
    case = _case()
    scaled = scale_case_graph_count(case, 3)

    assert scaled.workload.graph_count == 3
    assert scaled.workload.node_count == 3 * case.workload.nodes_per_graph
    assert scaled.workload.edge_count == 3 * case.workload.edge_count
    assert "_b3_" in scaled.workload.name
    assert "_b1_" not in scaled.workload.name
    assert scaled.case_id != case.case_id
    assert scaled.to_dict()["plot_metadata"]["B"] == 3


def test_scaling_preserves_every_non_batch_property() -> None:
    case = _case()
    scaled = scale_case_graph_count(case, 7)
    original_case = asdict(case)
    scaled_case = asdict(scaled)
    original_workload = original_case.pop("workload")
    scaled_workload = scaled_case.pop("workload")

    assert scaled_case == original_case
    for field in ("name", "graph_count", "node_count", "edge_count"):
        original_workload.pop(field)
        scaled_workload.pop(field)
    assert scaled_workload == original_workload


def test_capacity_search_finds_exact_exponential_binary_boundary() -> None:
    result = search_capacity(
        lambda count: ProbeResult("success" if count <= 13 else "oom"),
        max_graphs=64,
        confirmation_attempts=2,
    )

    assert result.maximum_graph_count == 13
    assert result.largest_successful_probe == 13
    assert result.smallest_oom_graph_count == 14
    assert result.confirmation_count == 2
    assert not result.censored


def test_capacity_search_boundary_at_one() -> None:
    result = search_capacity(
        lambda count: ProbeResult("success" if count == 1 else "oom"),
        max_graphs=32,
        confirmation_attempts=2,
    )

    assert result.maximum_graph_count == 1
    assert result.smallest_oom_graph_count == 2
    assert result.confirmation_count == 2


def test_capacity_search_oom_at_one() -> None:
    result = search_capacity(
        lambda count: ProbeResult("oom", "CUDA out of memory"),
        max_graphs=32,
        confirmation_attempts=2,
    )

    assert result.maximum_graph_count is None
    assert result.largest_successful_probe is None
    assert result.smallest_oom_graph_count == 1
    assert result.failure_classification == "gpu_oom"


def test_capacity_search_successful_cap_is_censored() -> None:
    result = search_capacity(
        lambda count: ProbeResult("success"),
        max_graphs=10,
        confirmation_attempts=2,
    )

    assert result.maximum_graph_count == 10
    assert result.smallest_oom_graph_count is None
    assert result.censored


def test_capacity_confirmation_failure_moves_boundary_down() -> None:
    calls: dict[int, int] = {}

    def probe(count: int) -> ProbeResult:
        calls[count] = calls.get(count, 0) + 1
        if count > 7:
            return ProbeResult("oom")
        if count == 7 and calls[count] > 1:
            return ProbeResult("oom", "confirmation OOM")
        return ProbeResult("success")

    result = search_capacity(
        probe,
        max_graphs=32,
        confirmation_attempts=2,
    )

    assert result.maximum_graph_count == 6
    assert result.smallest_oom_graph_count == 7
    assert result.confirmation_count == 2
    assert any(
        item["phase"] == "confirmation"
        and item["graph_count"] == 7
        and item["status"] == "oom"
        for item in result.search_trace
    )


def test_non_oom_capacity_failure_aborts() -> None:
    def probe(count: int) -> ProbeResult:
        if count == 4:
            return ProbeResult("failed", "compiler error")
        return ProbeResult("success")

    with pytest.raises(CapacityProbeError, match="compiler error"):
        search_capacity(probe, max_graphs=16, confirmation_attempts=2)


def test_throughput_metrics_use_realized_edges() -> None:
    metrics = throughput_metrics(
        graph_count=4,
        node_count=512,
        realized_edge_count=1_500,
        median_ms=2.0,
    )

    assert metrics == {
        "graphs_per_second": 2_000.0,
        "nodes_per_second": 256_000.0,
        "realized_edges_per_second": 750_000.0,
    }


def test_completion_keys_include_search_timing_and_codegen_settings() -> None:
    case = _case()
    base = dict(
        base_case=case,
        vram_budget_bytes=24 * 1024**3,
        max_graphs=128,
        confirmation_attempts=2,
        probe_protocol="execution",
        measurement=MeasurementConfig(),
        codegen_config=DEFAULT_CODEGEN_CONFIG,
    )
    key = throughput_completion_key(**base)

    assert throughput_completion_key(**base) == key
    assert throughput_completion_key(**(base | {"max_graphs": 256})) != key
    assert throughput_completion_key(
        **(base | {"confirmation_attempts": 3})
    ) != key
    assert throughput_completion_key(
        **(base | {"measurement": MeasurementConfig(min_samples=21)})
    ) != key
    assert throughput_completion_key(
        **(base | {"probe_protocol": "sustained-timing"})
    ) != key
    changed_codegen = replace(
        DEFAULT_CODEGEN_CONFIG,
        receiver_scratch_bytes=DEFAULT_CODEGEN_CONFIG.receiver_scratch_bytes + 1,
    )
    assert throughput_completion_key(
        **(base | {"codegen_config": changed_codegen})
    ) != key


def test_equal_capacity_configurations_and_budgets_have_equal_keys() -> None:
    identity = capacity_identity(
        _case(),
        vram_budget_bytes=24 * 1024**3,
        environment=_environment(),
        codegen_config=DEFAULT_CODEGEN_CONFIG,
        probe_protocol="execution",
        measurement=MeasurementConfig(),
    )

    assert capacity_cache_key(identity) == capacity_cache_key(dict(identity))


def test_capacity_key_changes_for_capacity_relevant_configuration() -> None:
    case = _case()
    environment = _environment()

    def key(value, *, budget=24 * 1024**3, codegen=DEFAULT_CODEGEN_CONFIG):
        return capacity_cache_key(
            capacity_identity(
                value,
                vram_budget_bytes=budget,
                environment=environment,
                codegen_config=codegen,
                probe_protocol="execution",
                measurement=MeasurementConfig(),
            )
        )

    baseline = key(case)
    other_workload = next(
        value
        for value in get_suite("throughput")
        if value.implementation == "sobek"
        and value.mode == "forward"
        and value.workload.name != case.workload.name
    )
    changed_codegen = replace(
        DEFAULT_CODEGEN_CONFIG,
        receiver_scratch_bytes=DEFAULT_CODEGEN_CONFIG.receiver_scratch_bytes + 1,
    )

    assert key(case, budget=16 * 1024**3) != baseline
    assert key(replace(case, implementation="openeq")) != baseline
    assert key(replace(case, mode="backward")) != baseline
    assert key(replace(case, dtype="float16")) != baseline
    assert key(other_workload) != baseline
    assert key(case, codegen=changed_codegen) != baseline


def test_timing_configuration_does_not_affect_capacity_key() -> None:
    identity = capacity_identity(
        _case(),
        vram_budget_bytes=24 * 1024**3,
        environment=_environment(),
        codegen_config=DEFAULT_CODEGEN_CONFIG,
        probe_protocol="execution",
        measurement=MeasurementConfig(),
    )
    first = MeasurementConfig()
    second = MeasurementConfig(min_samples=99, warmup_ms=999.0)

    assert first != second
    assert identity["capacity_probe_measurement"] is None
    assert capacity_cache_key(identity) == capacity_cache_key(identity)


def test_sustained_capacity_key_includes_timing_configuration() -> None:
    base = dict(
        case=_case(),
        vram_budget_bytes=24 * 1024**3,
        environment=_environment(),
        codegen_config=DEFAULT_CODEGEN_CONFIG,
        probe_protocol="sustained-timing",
    )
    first = capacity_cache_key(
        capacity_identity(**base, measurement=MeasurementConfig())
    )
    second = capacity_cache_key(
        capacity_identity(
            **base,
            measurement=MeasurementConfig(min_samples=99, warmup_ms=999.0),
        )
    )

    assert first != second


def test_valid_cache_hit_skips_all_search_probes() -> None:
    def probe(_: int) -> ProbeResult:
        raise AssertionError("valid cache hit must not probe")

    resolution = resolve_capacity(
        cached_entry=_cache_entry(),
        probe=probe,
        max_graphs=64,
        confirmation_attempts=2,
        refresh=False,
    )

    assert resolution.source == "cache"
    assert resolution.result.maximum_graph_count == 4


def test_refresh_capacity_forces_a_new_search() -> None:
    calls = []

    def probe(count: int) -> ProbeResult:
        calls.append(count)
        return ProbeResult("success" if count <= 3 else "oom")

    resolution = resolve_capacity(
        cached_entry=_cache_entry(),
        probe=probe,
        max_graphs=16,
        confirmation_attempts=2,
        refresh=True,
    )

    assert calls
    assert resolution.source == "searched"
    assert resolution.result.maximum_graph_count == 3


def test_censored_cache_entry_does_not_suppress_searching() -> None:
    calls = []

    def probe(count: int) -> ProbeResult:
        calls.append(count)
        return ProbeResult("success" if count <= 6 else "oom")

    resolution = resolve_capacity(
        cached_entry=_cache_entry(oom=None, censored=True),
        probe=probe,
        max_graphs=16,
        confirmation_attempts=2,
        refresh=False,
    )

    assert calls
    assert resolution.source == "searched"
    assert resolution.result.maximum_graph_count == 6


def test_insufficiently_confirmed_cache_gets_missing_confirmations() -> None:
    calls = []

    def probe(count: int) -> ProbeResult:
        calls.append(count)
        return ProbeResult("success")

    resolution = resolve_capacity(
        cached_entry=_cache_entry(confirmations=1),
        probe=probe,
        max_graphs=16,
        confirmation_attempts=3,
        refresh=False,
    )

    assert calls == [4, 4]
    assert resolution.source == "cache"
    assert resolution.result.confirmation_count == 3


def test_failed_cached_confirmation_invalidates_and_searches_below() -> None:
    calls = []

    def probe(count: int) -> ProbeResult:
        calls.append(count)
        if count >= 4:
            return ProbeResult("oom")
        return ProbeResult("success")

    resolution = resolve_capacity(
        cached_entry=_cache_entry(confirmations=1),
        probe=probe,
        max_graphs=16,
        confirmation_attempts=2,
        refresh=False,
    )

    assert calls[0] == 4
    assert resolution.source == "searched"
    assert resolution.result.maximum_graph_count == 3
    assert resolution.result.smallest_oom_graph_count == 4


def test_capacity_cache_update_preserves_other_budgets_and_entries(tmp_path: Path) -> None:
    path = tmp_path / "capacity.json"
    update_capacity_cache(
        path,
        vram_budget_bytes=16,
        cache_key="first",
        entry={"maximum_graph_count": 1},
    )
    update_capacity_cache(
        path,
        vram_budget_bytes=24,
        cache_key="second",
        entry={"maximum_graph_count": 2},
    )
    update_capacity_cache(
        path,
        vram_budget_bytes=16,
        cache_key="third",
        entry={"maximum_graph_count": 3},
    )
    cache = read_capacity_cache(path)

    assert cached_capacity_entry(
        cache, vram_budget_bytes=16, cache_key="first"
    )["maximum_graph_count"] == 1
    assert cached_capacity_entry(
        cache, vram_budget_bytes=16, cache_key="third"
    )["maximum_graph_count"] == 3
    assert cached_capacity_entry(
        cache, vram_budget_bytes=24, cache_key="second"
    )["maximum_graph_count"] == 2


def test_capacity_cache_is_replaced_atomically(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "capacity.json"
    replacements = []
    original_replace = __import__("os").replace

    def observed_replace(source, destination):
        source = Path(source)
        destination = Path(destination)
        assert source.exists()
        assert source.parent == destination.parent
        replacements.append((source, destination))
        original_replace(source, destination)

    monkeypatch.setattr("sobek.benchmarks.capacity.os.replace", observed_replace)
    update_capacity_cache(
        path,
        vram_budget_bytes=24,
        cache_key="key",
        entry={"maximum_graph_count": 2},
    )

    assert len(replacements) == 1
    assert replacements[0][1] == path
    assert not replacements[0][0].exists()


def test_timing_record_fields_distinguish_searched_and_cached_capacity() -> None:
    base = _case()
    scaled = scale_case_graph_count(base, 4)
    common = (
        base,
        scaled,
        _result(),
        Path("capacity.json"),
        "key",
        24,
        {"gpu_name": "Test GPU"},
        "2026-07-10T00:00:00+00:00",
    )
    searched = _capacity_record_fields(
        common[0], common[1], common[2], "searched", *common[3:]
    )
    cached = _capacity_record_fields(
        common[0], common[1], common[2], "cache", *common[3:]
    )

    assert searched["capacity_source"] == "searched"
    assert cached["capacity_source"] == "cache"
