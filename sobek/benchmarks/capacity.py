from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from sobek.benchmarks.reporting.artifacts import EnvironmentFingerprint
from sobek.benchmarks.cases import BenchmarkCase
from sobek.benchmarks.measure import MeasurementConfig
from sobek.kernels import CodegenConfig


CAPACITY_CACHE_SCHEMA_VERSION = 1
CAPACITY_PROTOCOL_VERSION = 4


@dataclass(frozen=True)
class ProbeResult:
    status: Literal["success", "oom", "failed"]
    reason: str | None = None
    details: dict | None = None


@dataclass(frozen=True)
class CapacitySearchResult:
    maximum_graph_count: int | None
    largest_successful_probe: int | None
    smallest_oom_graph_count: int | None
    censored: bool
    confirmation_count: int
    search_trace: tuple[dict, ...]
    failure_classification: str | None = None
    failure_reason: str | None = None


@dataclass(frozen=True)
class CapacityResolution:
    result: CapacitySearchResult
    source: Literal["searched", "cache"]
    discovery_environment: dict | None
    discovery_timestamp_utc: str | None


class CapacityProbeError(RuntimeError):
    def __init__(
        self,
        graph_count: int,
        result: ProbeResult,
        *,
        trace: tuple[dict, ...] = (),
    ) -> None:
        super().__init__(
            f"Capacity probe at graph_count={graph_count} failed: "
            f"{result.reason or result.status}"
        )
        self.graph_count = graph_count
        self.result = result
        self.trace = trace


def search_capacity(
    probe: Callable[[int], ProbeResult],
    *,
    max_graphs: int,
    confirmation_attempts: int,
    known_oom_upper: int | None = None,
) -> CapacitySearchResult:
    if max_graphs < 1:
        raise ValueError("max_graphs must be at least one.")
    if confirmation_attempts < 1:
        raise ValueError("confirmation_attempts must be at least one.")
    if known_oom_upper is not None and known_oom_upper <= 1:
        raise ValueError("known_oom_upper must be greater than one.")

    trace: list[dict] = []
    search_successes: set[int] = set()
    all_successes: set[int] = set()
    oom_counts: set[int] = set()
    if known_oom_upper is not None:
        oom_counts.add(known_oom_upper)

    def run_probe(graph_count: int, phase: str) -> ProbeResult:
        result = probe(graph_count)
        trace.append(
            {
                "graph_count": graph_count,
                "phase": phase,
                "status": result.status,
                "failure_reason": result.reason,
                "details": result.details,
            }
        )
        if result.status == "success":
            all_successes.add(graph_count)
            if phase != "confirmation":
                search_successes.add(graph_count)
        elif result.status == "oom":
            oom_counts.add(graph_count)
        else:
            raise CapacityProbeError(graph_count, result, trace=tuple(trace))
        return result

    first = run_probe(1, "search")
    if first.status == "oom":
        return CapacitySearchResult(
            maximum_graph_count=None,
            largest_successful_probe=None,
            smallest_oom_graph_count=1,
            censored=False,
            confirmation_count=0,
            search_trace=tuple(trace),
            failure_classification="gpu_oom",
            failure_reason=first.reason,
        )

    low = 1
    upper = known_oom_upper
    growth_limit = max_graphs if upper is None else min(max_graphs, upper - 1)
    candidate = min(2, growth_limit)
    while low < growth_limit:
        result = run_probe(candidate, "search")
        if result.status == "oom":
            upper = candidate
            break
        low = candidate
        if low == growth_limit:
            break
        candidate = min(candidate * 2, growth_limit)

    if upper is not None:
        while low + 1 < upper:
            middle = (low + upper) // 2
            result = run_probe(middle, "search")
            if result.status == "success":
                low = middle
            else:
                upper = middle

    while True:
        confirmed = 0
        confirmation_failed = False
        for _ in range(confirmation_attempts):
            result = run_probe(low, "confirmation")
            if result.status == "oom":
                confirmation_failed = True
                break
            confirmed += 1
        if not confirmation_failed:
            censored = upper is None and low == max_graphs
            return CapacitySearchResult(
                maximum_graph_count=low,
                largest_successful_probe=max(all_successes),
                smallest_oom_graph_count=min(oom_counts) if oom_counts else None,
                censored=censored,
                confirmation_count=confirmed,
                search_trace=tuple(trace),
            )

        upper = low
        search_successes.discard(low)
        lower_candidates = [value for value in search_successes if value < upper]
        if not lower_candidates:
            return CapacitySearchResult(
                maximum_graph_count=None,
                largest_successful_probe=max(all_successes),
                smallest_oom_graph_count=min(oom_counts),
                censored=False,
                confirmation_count=0,
                search_trace=tuple(trace),
                failure_classification="gpu_oom",
                failure_reason="No graph count passed fresh-process confirmation.",
            )
        low = max(lower_candidates)
        while low + 1 < upper:
            middle = (low + upper) // 2
            result = run_probe(middle, "search")
            if result.status == "success":
                low = middle
            else:
                upper = middle


def capacity_identity(
    case: BenchmarkCase,
    *,
    vram_budget_bytes: int,
    environment: EnvironmentFingerprint | dict,
    codegen_config: CodegenConfig | dict,
    probe_protocol: str,
    measurement: MeasurementConfig,
) -> dict:
    environment_dict = (
        environment.to_dict()
        if isinstance(environment, EnvironmentFingerprint)
        else dict(environment)
    )
    codegen_dict = (
        asdict(codegen_config)
        if isinstance(codegen_config, CodegenConfig)
        else dict(codegen_config)
    )
    workload = case.workload.to_dict()
    for field in ("name", "graph_count", "node_count", "edge_count"):
        workload.pop(field)
    identity = {
        "capacity_protocol_version": CAPACITY_PROTOCOL_VERSION,
        "workload": workload,
        "workload_seed": case.workload.seed,
        "case_seed": case.seed,
        "implementation": case.implementation,
        "pass_type": case.mode,
        "dtype": case.dtype,
        "gpu_name": environment_dict.get("gpu_name"),
        "compute_capability": environment_dict.get("compute_capability"),
        "vram_budget_bytes": vram_budget_bytes,
        "capacity_probe_protocol": probe_protocol,
        "capacity_probe_measurement": (
            measurement.to_dict()
            if probe_protocol == "sustained-timing"
            else None
        ),
        "torch_version": environment_dict.get("torch"),
        "cuda_version": environment_dict.get("cuda"),
        "openequivariance_version": (
            environment_dict.get("openequivariance")
            if case.implementation == "openeq"
            else None
        ),
        "sobek_git_commit": (
            environment_dict.get("git_commit")
            if case.implementation == "sobek"
            else None
        ),
        "sobek_codegen_config": codegen_dict if case.implementation == "sobek" else None,
    }
    return identity


def capacity_cache_key(identity: dict) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def throughput_completion_key(
    base_case: BenchmarkCase,
    *,
    vram_budget_bytes: int,
    max_graphs: int,
    confirmation_attempts: int,
    probe_protocol: str,
    measurement: MeasurementConfig,
    codegen_config: CodegenConfig | dict,
) -> str:
    codegen_dict = (
        asdict(codegen_config)
        if isinstance(codegen_config, CodegenConfig)
        else dict(codegen_config)
    )
    identity = {
        "base_case_id": base_case.case_id,
        "capacity_protocol_version": CAPACITY_PROTOCOL_VERSION,
        "vram_budget_bytes": vram_budget_bytes,
        "max_graphs": max_graphs,
        "confirmation_attempts": confirmation_attempts,
        "capacity_probe_protocol": probe_protocol,
        "measurement": measurement.to_dict(),
        "codegen_config": codegen_dict,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def throughput_metrics(
    *,
    graph_count: int,
    node_count: int,
    realized_edge_count: int,
    median_ms: float,
) -> dict[str, float]:
    seconds = median_ms / 1000.0
    return {
        "graphs_per_second": graph_count / seconds,
        "nodes_per_second": node_count / seconds,
        "realized_edges_per_second": realized_edge_count / seconds,
    }


def read_capacity_cache(path: Path | str) -> dict:
    path = Path(path)
    if not path.exists():
        return {"schema_version": CAPACITY_CACHE_SCHEMA_VERSION, "budgets": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != CAPACITY_CACHE_SCHEMA_VERSION:
        raise ValueError("Unsupported throughput capacity-cache schema version.")
    if not isinstance(value.get("budgets"), dict):
        raise ValueError("Invalid throughput capacity cache.")
    return value


def cached_capacity_entry(
    cache: dict,
    *,
    vram_budget_bytes: int,
    cache_key: str,
) -> dict | None:
    return cache.get("budgets", {}).get(str(vram_budget_bytes), {}).get(cache_key)


def update_capacity_cache(
    path: Path | str,
    *,
    vram_budget_bytes: int,
    cache_key: str,
    entry: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        cache = read_capacity_cache(path)
        budget = cache["budgets"].setdefault(str(vram_budget_bytes), {})
        budget[cache_key] = entry
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=path.name + ".",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(cache, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()


def capacity_cache_entry(
    *,
    identity: dict,
    result: CapacitySearchResult,
    environment: dict | None,
    timestamp_utc: str | None = None,
) -> dict:
    return {
        "identity": identity,
        "maximum_graph_count": result.maximum_graph_count,
        "largest_successful_probe": result.largest_successful_probe,
        "smallest_oom_graph_count": result.smallest_oom_graph_count,
        "confirmation_count": result.confirmation_count,
        "censored": result.censored,
        "search_trace": list(result.search_trace),
        "environment": environment,
        "timestamp_utc": timestamp_utc or datetime.now(timezone.utc).isoformat(),
    }


def resolve_capacity(
    *,
    cached_entry: dict | None,
    probe: Callable[[int], ProbeResult],
    max_graphs: int,
    confirmation_attempts: int,
    refresh: bool,
) -> CapacityResolution:
    reusable = _reusable_cache_entry(cached_entry)
    cached_confirmation_trace: list[dict] = []
    known_oom_upper = None
    if reusable and not refresh:
        assert cached_entry is not None
        maximum = cached_entry["maximum_graph_count"]
        missing = max(0, confirmation_attempts - cached_entry["confirmation_count"])
        for _ in range(missing):
            result = probe(maximum)
            cached_confirmation_trace.append(
                {
                    "graph_count": maximum,
                    "phase": "cache_confirmation",
                    "status": result.status,
                    "failure_reason": result.reason,
                    "details": result.details,
                }
            )
            if result.status == "failed":
                raise CapacityProbeError(
                    maximum,
                    result,
                    trace=tuple(cached_confirmation_trace),
                )
            if result.status == "oom":
                if maximum == 1:
                    failed = CapacitySearchResult(
                        maximum_graph_count=None,
                        largest_successful_probe=1,
                        smallest_oom_graph_count=1,
                        censored=False,
                        confirmation_count=0,
                        search_trace=tuple(cached_confirmation_trace),
                        failure_classification="gpu_oom",
                        failure_reason=(
                            result.reason
                            or "graph_count=1 failed cached fresh-process confirmation."
                        ),
                    )
                    return CapacityResolution(
                        result=failed,
                        source="searched",
                        discovery_environment=(result.details or {}).get("environment"),
                        discovery_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    )
                known_oom_upper = maximum
                break
        else:
            trace = tuple(cached_entry.get("search_trace", ())) + tuple(
                cached_confirmation_trace
            )
            result = CapacitySearchResult(
                maximum_graph_count=maximum,
                largest_successful_probe=max(
                    cached_entry.get("largest_successful_probe") or maximum,
                    maximum,
                ),
                smallest_oom_graph_count=cached_entry["smallest_oom_graph_count"],
                censored=False,
                confirmation_count=cached_entry["confirmation_count"] + missing,
                search_trace=trace,
            )
            return CapacityResolution(
                result=result,
                source="cache",
                discovery_environment=cached_entry.get("environment"),
                discovery_timestamp_utc=cached_entry.get("timestamp_utc"),
            )

    result = search_capacity(
        probe,
        max_graphs=max_graphs,
        confirmation_attempts=confirmation_attempts,
        known_oom_upper=known_oom_upper,
    )
    if cached_confirmation_trace:
        result = CapacitySearchResult(
            maximum_graph_count=result.maximum_graph_count,
            largest_successful_probe=result.largest_successful_probe,
            smallest_oom_graph_count=result.smallest_oom_graph_count,
            censored=result.censored,
            confirmation_count=result.confirmation_count,
            search_trace=tuple(cached_confirmation_trace) + result.search_trace,
            failure_classification=result.failure_classification,
            failure_reason=result.failure_reason,
        )
    return CapacityResolution(
        result=result,
        source="searched",
        discovery_environment=_last_probe_environment(result.search_trace),
        discovery_timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )


def _reusable_cache_entry(entry: dict | None) -> bool:
    if not entry or entry.get("censored"):
        return False
    maximum = entry.get("maximum_graph_count")
    smallest_oom = entry.get("smallest_oom_graph_count")
    return (
        isinstance(maximum, int)
        and isinstance(smallest_oom, int)
        and smallest_oom > maximum
        and entry.get("confirmation_count", 0) > 0
    )


def _last_probe_environment(trace: tuple[dict, ...]) -> dict | None:
    for item in reversed(trace):
        if item.get("details") and item["details"].get("environment"):
            return item["details"]["environment"]
    return None
