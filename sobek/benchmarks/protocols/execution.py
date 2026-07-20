from __future__ import annotations

from collections import Counter
import gc
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch

from sobek.benchmarks.reporting.artifacts import (
    SCHEMA_VERSION,
    append_record,
    environment_fingerprint,
    make_record,
    read_records,
)
from sobek.benchmarks.cases import (
    DEFAULT_PASS_TYPES,
    MODE_ORDER,
    BenchmarkCase,
    get_suite,
    scale_case_graph_count,
)
from sobek.benchmarks.workloads import (
    generate_repeated_workload,
    generate_workload,
)
from sobek.benchmarks.measure import (
    MeasurementConfig,
    measure_memory,
    measure_sort,
    measure_timing,
    profile_torch,
)
from sobek.benchmarks.reporting.progress import (
    benchmark_output_path,
    case_summary,
    render_progressbar,
    status_csv_path,
    write_status_csv,
)
from sobek.benchmarks.runners import UnsupportedCase, prepare_runner
from sobek.benchmarks.capacity import (
    CAPACITY_PROTOCOL_VERSION,
    CapacityProbeError,
    CapacitySearchResult,
    ProbeResult,
    cached_capacity_entry,
    capacity_cache_entry,
    capacity_cache_key,
    capacity_identity,
    read_capacity_cache,
    resolve_capacity,
    search_capacity,
    throughput_completion_key,
    throughput_metrics,
    update_capacity_cache,
)
from sobek.benchmarks.validate import (
    ValidationResult,
    compare_cpu_results,
    skipped_validation_result,
    validate_case,
)
from sobek.kernels import CodegenConfig, DEFAULT_CODEGEN_CONFIG
from sobek.reference import strict_fp32_reference_mode


_CODEGEN_CONFIG = DEFAULT_CODEGEN_CONFIG


def configure_codegen(config: CodegenConfig) -> None:
    global _CODEGEN_CONFIG
    _CODEGEN_CONFIG = config
    os.environ["SOBEK_CODEGEN_CONFIG"] = json.dumps(asdict(_CODEGEN_CONFIG))


def list_cases(args) -> int:
    return _list(args)


def run_suite(args, raw_argv: list[str]) -> int:
    if args.precompile_only:
        return _precompile_suite(args)
    if os.environ.get("SOBEK_BENCHMARK_RUN_WORKER") != "1":
        return _supervise_run(raw_argv, args)
    return _run(args)


def run_matched(args) -> int:
    return _throughput(args)


def run_profile(args) -> int:
    return _profile(args)


def run_replay(args) -> int:
    return _replay(args)


def run_worker(args) -> int:
    return {
        "_memory-worker": _memory_worker,
        "_cold-worker": _cold_worker,
        "_validation-worker": _validation_worker,
        "_capacity-worker": _capacity_worker,
    }[args.command](args)


def _list(args) -> int:
    for case in _filter_cases(
        get_suite(args.suite), args
    ):
        print(f"{case.case_id}\t{case.implementation}\t{case.mode}\t{case.dtype}")
    return 0


def _precompile_suite(args) -> int:
    args.output = benchmark_output_path(args.output)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("Compile warmup requires an available CUDA device.")
    environment = environment_fingerprint(device)
    cases = tuple(_filter_cases(get_suite(args.suite), args))
    completed = set() if args.no_resume else _completed_run_keys(args.output)
    failures = 0
    for index, case in enumerate(cases, 1):
        print(
            f"precompile {index}/{len(cases)} {case.workload.name} "
            f"{case.implementation} {case.mode}",
            file=sys.stderr,
            flush=True,
        )
        completion_key = f"{_run_completion_key(case)}-precompile"
        if completion_key in completed:
            continue
        try:
            runner = prepare_runner(case, generate_workload(case, device))
            runner.run()
            torch.cuda.synchronize(device)
            record = make_record(
                case,
                environment=environment,
                status="ok",
                protocol={
                    "benchmark": "compile_warmup",
                    "completion_key": completion_key,
                    "codegen_config": asdict(_CODEGEN_CONFIG),
                    "timing_skipped": True,
                    "memory_skipped": True,
                },
                validation=skipped_validation_result(
                    "Compile warmup executes one synchronized call without validation."
                ).to_dict(),
            )
        except Exception as exc:
            failures += 1
            message = f"{type(exc).__name__}: {exc}"
            record = make_record(
                case,
                environment=environment,
                status="oom" if _is_cuda_oom(exc) else "failed",
                protocol={
                    "benchmark": "compile_warmup",
                    "completion_key": completion_key,
                    "codegen_config": asdict(_CODEGEN_CONFIG),
                    "timing_skipped": True,
                    "memory_skipped": True,
                },
                validation=skipped_validation_result(
                    "Compile warmup failed before validation."
                ).to_dict(),
                failure_reason=message,
            )
        record["record_type"] = "compile_warmup"
        append_record(args.output, record)
        if record["status"] == "ok":
            completed.add(completion_key)
        if "runner" in locals():
            del runner
        gc.collect()
        torch.cuda.empty_cache()
    return 1 if failures else 0


def _throughput(args) -> int:
    args.output = benchmark_output_path(args.output)
    if args.memory_only and args.capacity_results is None:
        raise SystemExit("--memory-only requires --capacity-results.")
    if args.memory_only and any(
        path.resolve() == args.output.resolve() for path in args.capacity_results
    ):
        raise SystemExit("--memory-only output must differ from --capacity-results.")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("The throughput benchmark requires an available CUDA device.")
    if args.max_graphs < 1:
        raise SystemExit("--max-graphs must be at least one.")
    if args.confirmation_attempts < 1:
        raise SystemExit("--confirmation-attempts must be at least one.")
    if args.capacity_probe_timeout_seconds <= 0:
        raise SystemExit("--capacity-probe-timeout-seconds must be positive.")
    environment = environment_fingerprint(device)
    vram_budget_bytes = _vram_budget_bytes(device, args.vram_budget_gb)
    measurement = MeasurementConfig(
        warmup_iterations=args.warmup_iterations,
        warmup_ms=args.warmup_ms,
        min_samples=args.min_samples,
        max_samples=args.max_samples,
        min_sample_ms=args.min_sample_ms,
    )
    completed = set() if args.no_resume else _completed_throughput_keys(args.output)
    capacity_records = {}
    if args.capacity_results is not None:
        for path in args.capacity_results:
            if not path.exists():
                raise SystemExit(f"Capacity results do not exist: {path}")
            for record in read_records((path,)):
                capacity_records[_capacity_artifact_key(record)] = record
    base_cases = tuple(_filter_cases(get_suite(args.suite), args))
    if args.precompile_only:
        if args.capacity_results is None:
            raise SystemExit("--precompile-only requires --capacity-results.")
        return _throughput_precompile_cases(
            args,
            device=device,
            environment=environment,
            completed=completed,
            base_cases=base_cases,
            capacity_records=capacity_records,
        )
    if args.memory_only:
        return _throughput_memory_cases(
            args,
            device=device,
            vram_budget_bytes=vram_budget_bytes,
            completed=completed,
            base_cases=base_cases,
            throughput_records=capacity_records,
        )
    return _throughput_matched_cases(
        args,
        device=device,
        environment=environment,
        vram_budget_bytes=vram_budget_bytes,
        measurement=measurement,
        completed=completed,
        base_cases=base_cases,
        capacity_records=capacity_records,
    )


def _throughput_precompile_cases(
    args,
    *,
    device: torch.device,
    environment,
    completed: set[str],
    base_cases: tuple[BenchmarkCase, ...],
    capacity_records: dict[tuple[str, str, str, str, str], dict],
) -> int:
    oe_graph_counts = {}
    for record in capacity_records.values():
        _record_oe_throughput_capacity(oe_graph_counts, record)
    failures = 0
    for index, base_case in enumerate(base_cases, 1):
        source = capacity_records.get(_capacity_case_key(base_case))
        graph_count = None if source is None else source.get("maximum_graph_count")
        if base_case.implementation == "sobek":
            graph_count = oe_graph_counts.get(
                _throughput_oe_capacity_key(base_case), graph_count
            )
        identity = {
            "case_id": base_case.case_id,
            "graph_count": graph_count,
            "codegen_config": asdict(_CODEGEN_CONFIG),
        }
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        completion_key = f"{base_case.case_id}-precompile-{digest}"
        if completion_key in completed:
            continue
        print(
            f"precompile {index}/{len(base_cases)} "
            f"{base_case.workload.name} {base_case.implementation} {base_case.mode}",
            file=sys.stderr,
            flush=True,
        )
        if not isinstance(graph_count, int) or graph_count < 1:
            failures += 1
            record = make_record(
                base_case,
                environment=environment,
                status="failed",
                protocol={
                    "benchmark": "compile_warmup",
                    "completion_key": completion_key,
                    "timing_skipped": True,
                    "memory_skipped": True,
                },
                validation=skipped_validation_result(
                    "Compile warmup has no usable capacity artifact."
                ).to_dict(),
                failure_reason="No valid exact graph count in --capacity-results.",
            )
            record["record_type"] = "compile_warmup"
            append_record(args.output, record)
            continue
        scaled_case = scale_case_graph_count(base_case, graph_count)
        value = _capacity_worker_call(
            scaled_case,
            device,
            operation="compile",
            vram_budget_bytes=_vram_budget_bytes(device, args.vram_budget_gb),
            timeout_seconds=args.capacity_probe_timeout_seconds,
        )
        status = "ok" if value["status"] == "success" else value["status"]
        failures += status != "ok"
        record = make_record(
            scaled_case,
            environment=environment,
            status=status,
            protocol={
                "benchmark": "compile_warmup",
                "completion_key": completion_key,
                "codegen_config": asdict(_CODEGEN_CONFIG),
                "exact_capacity_graph_count": graph_count,
                "timing_skipped": True,
                "memory_skipped": True,
            },
            validation=skipped_validation_result(
                "Compile warmup executes one synchronized call without validation."
            ).to_dict(),
            execution=(
                {
                    "graph": value["graph"],
                    "node_count": value["node_count"],
                    "realized_edge_count": value["realized_edge_count"],
                    "preparation_ms": value["preparation_ms"],
                }
                if status == "ok"
                else None
            ),
            failure_reason=value.get("failure_reason"),
        )
        record["record_type"] = "compile_warmup"
        record["maximum_graph_count"] = graph_count
        record["worker_environment"] = value.get("environment")
        append_record(args.output, record)
        if record["status"] == "ok":
            completed.add(completion_key)
    return 1 if failures else 0


def _throughput_memory_cases(
    args,
    *,
    device: torch.device,
    vram_budget_bytes: int,
    completed: set[str],
    base_cases: tuple[BenchmarkCase, ...],
    throughput_records: dict[tuple[str, str, str, str, str], dict],
) -> int:
    failures = 0
    oe_graph_counts = {}
    for record in throughput_records.values():
        _record_oe_throughput_capacity(oe_graph_counts, record)
    for index, base_case in enumerate(base_cases, 1):
        source = throughput_records.get(_capacity_case_key(base_case))
        failure_reason = _matched_throughput_source_error(
            base_case,
            source,
            oe_graph_counts,
        )
        graph_count = None if source is None else source.get("maximum_graph_count")
        completion_key = _throughput_memory_completion_key(
            base_case,
            graph_count=graph_count,
            source_record=source,
            vram_budget_bytes=vram_budget_bytes,
        )
        if completion_key in completed:
            continue
        print(
            f"throughput memory {index}/{len(base_cases)} "
            f"{base_case.workload.name} {base_case.implementation} "
            f"{base_case.mode}",
            file=sys.stderr,
            flush=True,
        )
        if failure_reason is not None:
            failures += 1
            append_record(
                args.output,
                _throughput_memory_failure_record(
                    base_case,
                    source,
                    completion_key=completion_key,
                    failure_reason=failure_reason,
                ),
            )
            continue

        scaled_case = scale_case_graph_count(base_case, graph_count)
        measured = _capacity_worker_call(
            scaled_case,
            device,
            operation="memory",
            vram_budget_bytes=vram_budget_bytes,
        )
        if measured["status"] != "success":
            failures += 1
            append_record(
                args.output,
                _throughput_memory_failure_record(
                    base_case,
                    source,
                    completion_key=completion_key,
                    failure_reason=measured.get("failure_reason"),
                    status=(
                        "oom"
                        if measured["status"] == "oom"
                        else measured["status"]
                    ),
                    failure_classification=measured.get(
                        "failure_classification",
                        "memory_measurement_failed",
                    ),
                    worker_environment=measured.get("environment"),
                ),
            )
            continue

        source_edge_count = source.get("realized_edge_count")
        measured_edge_count = measured["realized_edge_count"]
        if (
            source_edge_count is not None
            and measured_edge_count != source_edge_count
        ):
            failures += 1
            append_record(
                args.output,
                _throughput_memory_failure_record(
                    base_case,
                    source,
                    completion_key=completion_key,
                    failure_reason=(
                        "Fresh-process memory workload changed realized edge "
                        f"count: timing={source_edge_count}, "
                        f"memory={measured_edge_count}."
                    ),
                    failure_classification="workload_mismatch",
                    worker_environment=measured.get("environment"),
                ),
            )
            continue

        now = datetime.now(timezone.utc).isoformat()
        record = dict(source)
        protocol = dict(source["protocol"])
        protocol.update(
            {
                "completion_key": completion_key,
                "memory_measurement": "fresh_process_exact_matched_graph_count",
                "memory_measurement_skipped_timing": True,
                "memory_vram_budget_bytes": vram_budget_bytes,
            }
        )
        memory = measured["memory"]
        record.update(
            {
                "timestamp_utc": now,
                "timing_timestamp_utc": source.get("timestamp_utc"),
                "memory_timestamp_utc": now,
                "protocol": protocol,
                "memory": memory,
                "peak_allocated_bytes": memory["peak_allocated_bytes"],
                "peak_reserved_bytes": memory["peak_reserved_bytes"],
                "memory_worker_environment": measured["environment"],
                "memory_preparation_ms": measured["preparation_ms"],
                "memory_realized_edge_count": measured_edge_count,
                "memory_graph": measured["graph"],
                "record_type": "capacity_throughput_with_memory",
            }
        )
        append_record(args.output, record)
    return 1 if failures else 0


def _matched_throughput_source_error(
    base_case: BenchmarkCase,
    source: dict | None,
    oe_graph_counts: dict[tuple[str, str, str, str], int],
) -> str | None:
    if source is None:
        return "No matching record exists in --capacity-results."
    if source.get("status") != "ok":
        return "The matching --capacity-results record is not successful."
    if (source.get("protocol") or {}).get("benchmark") != (
        "capacity_constrained_throughput"
    ):
        return "The matching record is not a capacity-throughput timing record."
    if source.get("timing") is None:
        return "The matching capacity-throughput record has no timing payload."
    graph_count = source.get("maximum_graph_count")
    if not isinstance(graph_count, int) or graph_count < 1:
        return "The matching capacity-throughput record has no valid graph count."
    recorded_graph_count = source.get("case", {}).get("workload", {}).get(
        "graph_count"
    )
    if recorded_graph_count != graph_count:
        return (
            "The timing case graph count does not match maximum_graph_count: "
            f"case={recorded_graph_count}, maximum={graph_count}."
        )
    if base_case.implementation == "sobek":
        oe_graph_count = oe_graph_counts.get(_throughput_oe_capacity_key(base_case))
        if oe_graph_count != graph_count:
            return (
                "Sobek timing is not at the exact matching OpenEquivariance "
                f"graph count: sobek={graph_count}, openeq={oe_graph_count}."
            )
    return None


def _throughput_memory_completion_key(
    base_case: BenchmarkCase,
    *,
    graph_count,
    source_record: dict | None,
    vram_budget_bytes: int,
) -> str:
    payload = {
        "base_case_id": base_case.case_id,
        "graph_count": graph_count,
        "source_completion_key": (source_record or {}).get("protocol", {}).get(
            "completion_key"
        ),
        "vram_budget_bytes": vram_budget_bytes,
        "codegen_config": asdict(_CODEGEN_CONFIG),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return f"{base_case.case_id}-capacity-memory-{digest}"


def _throughput_memory_failure_record(
    base_case: BenchmarkCase,
    source: dict | None,
    *,
    completion_key: str,
    failure_reason: str | None,
    status: str = "failed",
    failure_classification: str = "invalid_capacity_throughput_source",
    worker_environment: dict | None = None,
) -> dict:
    if source is None:
        record = {
            "schema_version": SCHEMA_VERSION,
            "case_id": base_case.case_id,
            "case": base_case.to_dict(),
            "protocol": {},
        }
    else:
        record = dict(source)
    protocol = dict(record.get("protocol") or {})
    protocol.update(
        {
            "benchmark": "capacity_constrained_throughput",
            "completion_key": completion_key,
            "memory_measurement": "fresh_process_exact_matched_graph_count",
        }
    )
    record.update(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "protocol": protocol,
            "memory": None,
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
            "failure_classification": failure_classification,
            "failure_reason": failure_reason,
            "memory_worker_environment": worker_environment,
            "record_type": "capacity_memory_failure",
        }
    )
    return record


def _throughput_matched_cases(
    args,
    *,
    device: torch.device,
    environment,
    vram_budget_bytes: int,
    measurement: MeasurementConfig,
    completed: set[str],
    base_cases: tuple[BenchmarkCase, ...],
    capacity_records: dict[tuple[str, str, str, str, str], dict],
) -> int:
    oe_capacity_graph_counts = {}
    if not args.no_resume and args.output.exists():
        for record in read_records((args.output,)):
            _record_oe_throughput_capacity(oe_capacity_graph_counts, record)
    for record in capacity_records.values():
        _record_oe_throughput_capacity(oe_capacity_graph_counts, record)
    failures = 0
    for index, base_case in enumerate(base_cases, 1):
        if args.capacity_only and base_case.implementation == "sobek":
            continue
        if base_case.implementation == "sobek":
            effective_max_graphs, max_graphs_cap = _matched_openeq_graph_count(
                base_case,
                requested_max_graphs=args.max_graphs,
                oe_capacity_graph_counts=oe_capacity_graph_counts,
            )
        else:
            effective_max_graphs = args.max_graphs
            max_graphs_cap = None
        completion_key = throughput_completion_key(
            base_case,
            vram_budget_bytes=vram_budget_bytes,
            max_graphs=effective_max_graphs,
            confirmation_attempts=args.confirmation_attempts,
            probe_protocol=args.capacity_probe_protocol,
            measurement=measurement,
            codegen_config=_CODEGEN_CONFIG,
        )
        if completion_key in completed:
            continue
        print(
            f"throughput {index}/{len(base_cases)} "
            f"{base_case.workload.name} {base_case.implementation} {base_case.mode}",
            file=sys.stderr,
            flush=True,
        )
        identity = capacity_identity(
            base_case,
            vram_budget_bytes=vram_budget_bytes,
            environment=environment,
            codegen_config=_CODEGEN_CONFIG,
            probe_protocol=args.capacity_probe_protocol,
            measurement=measurement,
        )
        cache_key = capacity_cache_key(identity)

        capacity_record = capacity_records.get(_capacity_case_key(base_case))
        if base_case.implementation == "sobek" and max_graphs_cap is not None:
            capacity = _matched_openeq_capacity(
                max_graphs_cap["matching_graph_count"],
                max_graphs_cap,
            )
            capacity_source = "matched_openeq_exact"
            worker_environment = None
        elif capacity_record is not None:
            capacity = _capacity_result_from_record(capacity_record)
            capacity_source = "capacity_artifact"
            worker_environment = capacity_record.get(
                "capacity_discovery_environment"
            )
        elif args.capacity_results is not None:
            capacity = CapacitySearchResult(
                maximum_graph_count=None,
                largest_successful_probe=None,
                smallest_oom_graph_count=None,
                censored=False,
                confirmation_count=0,
                search_trace=(),
                failure_classification="missing_capacity_artifact",
                failure_reason=(
                    "No matching record exists in --capacity-results."
                ),
            )
            capacity_source = "capacity_artifact"
            worker_environment = None
        else:
            def probe(graph_count: int) -> ProbeResult:
                scaled_case = scale_case_graph_count(base_case, graph_count)
                operation = (
                    "timing"
                    if args.capacity_probe_protocol == "sustained-timing"
                    else "probe"
                )
                value = _capacity_worker_call(
                    scaled_case,
                    device,
                    operation=operation,
                    vram_budget_bytes=vram_budget_bytes,
                    measurement=(
                        measurement if operation == "timing" else None
                    ),
                    timeout_seconds=args.capacity_probe_timeout_seconds,
                )
                return ProbeResult(
                    value["status"],
                    value.get("failure_reason"),
                    {
                        key: value[key]
                        for key in (
                            "environment",
                            "realized_edge_count",
                            "node_count",
                            "graph",
                            "preparation_ms",
                            "probe_execution_ms",
                            "failure_classification",
                        )
                        if key in value
                    },
                )

            if base_case.implementation == "openeq":
                capacity = _openeq_capacity(
                    probe=probe,
                    max_graphs=effective_max_graphs,
                    confirmation_attempts=args.confirmation_attempts,
                )
                capacity_source = "openeq_exact"
                worker_environment = next(
                    (
                        (item.get("details") or {}).get("environment")
                        for item in reversed(capacity.search_trace)
                        if (item.get("details") or {}).get("environment") is not None
                    ),
                    None,
                )
            else:
                capacity = CapacitySearchResult(
                    maximum_graph_count=None,
                    largest_successful_probe=None,
                    smallest_oom_graph_count=None,
                    censored=False,
                    confirmation_count=0,
                    search_trace=(),
                    failure_classification="missing_openeq_capacity",
                    failure_reason=(
                        "Sobek throughput requires a successful matching "
                        "OpenEquivariance capacity record."
                    ),
                )
                capacity_source = "matched_openeq_exact"
                worker_environment = None

            if base_case.implementation == "openeq":
                entry = capacity_cache_entry(
                    identity=identity,
                    result=capacity,
                    environment=worker_environment,
                )
                entry["capacity_source"] = capacity_source
                update_capacity_cache(
                    args.capacity_cache,
                    vram_budget_bytes=vram_budget_bytes,
                    cache_key=cache_key,
                    entry=entry,
                )

        if (
            capacity.maximum_graph_count is None
            and capacity.failure_classification
            == "missing_openeq_capacity"
        ):
            failures += 1
            record = _throughput_failure_record(
                base_case,
                environment=environment,
                completion_key=completion_key,
                cache_path=args.capacity_cache,
                cache_key=cache_key,
                vram_budget_bytes=vram_budget_bytes,
                max_graphs=effective_max_graphs,
                max_graphs_cap=max_graphs_cap,
                confirmation_attempts=args.confirmation_attempts,
                probe_protocol=args.capacity_probe_protocol,
                measurement=measurement,
                status="failed",
                failure_classification=capacity.failure_classification,
                failure_reason=capacity.failure_reason,
                capacity=capacity,
                capacity_source=capacity_source,
                worker_environment=None,
            )
            append_record(args.output, record)
            continue

        if capacity.maximum_graph_count is None:
            failures += 1
            status = (
                "oom"
                if capacity.failure_classification == "gpu_oom"
                else "failed"
            )
            record = _throughput_failure_record(
                base_case,
                environment=environment,
                completion_key=completion_key,
                cache_path=args.capacity_cache,
                cache_key=cache_key,
                vram_budget_bytes=vram_budget_bytes,
                max_graphs=effective_max_graphs,
                max_graphs_cap=max_graphs_cap,
                confirmation_attempts=args.confirmation_attempts,
                probe_protocol=args.capacity_probe_protocol,
                measurement=measurement,
                status=status,
                failure_classification=capacity.failure_classification or "gpu_oom",
                failure_reason=capacity.failure_reason,
                capacity=capacity,
                capacity_source=capacity_source,
                worker_environment=worker_environment,
            )
            append_record(args.output, record)
            _record_oe_throughput_capacity(oe_capacity_graph_counts, record)
            continue

        scaled_case = scale_case_graph_count(
            base_case,
            capacity.maximum_graph_count,
        )
        if args.capacity_only:
            protocol = _throughput_protocol(
                completion_key=completion_key,
                cache_path=args.capacity_cache,
                cache_key=cache_key,
                vram_budget_bytes=vram_budget_bytes,
                max_graphs=effective_max_graphs,
                max_graphs_cap=max_graphs_cap,
                confirmation_attempts=args.confirmation_attempts,
                probe_protocol=args.capacity_probe_protocol,
                measurement=measurement,
            )
            protocol["benchmark"] = "capacity_discovery"
            record = make_record(
                base_case,
                environment=environment,
                status="ok",
                protocol=protocol,
                validation=skipped_validation_result(
                    "Capacity discovery does not retain a throughput sample."
                ).to_dict(),
            )
            record["record_type"] = "capacity"
            record.update(
                _capacity_record_fields(
                    base_case,
                    scaled_case,
                    capacity,
                    capacity_source,
                    args.capacity_cache,
                    cache_key,
                    vram_budget_bytes,
                    worker_environment,
                    None,
                )
            )
            if max_graphs_cap is not None:
                record["oe_reference_graph_count"] = max_graphs_cap[
                    "matching_graph_count"
                ]
                record["oe_batch_multiplier"] = (
                    capacity.maximum_graph_count
                    // max_graphs_cap["matching_graph_count"]
                )
            append_record(args.output, record)
            _record_oe_throughput_capacity(oe_capacity_graph_counts, record)
            continue

        timed = _capacity_worker_call(
            scaled_case,
            device,
            operation="timing",
            vram_budget_bytes=vram_budget_bytes,
            measurement=measurement,
        )
        if timed["status"] != "success":
            failures += 1
            record = _throughput_failure_record(
                base_case,
                environment=environment,
                completion_key=completion_key,
                cache_path=args.capacity_cache,
                cache_key=cache_key,
                vram_budget_bytes=vram_budget_bytes,
                max_graphs=effective_max_graphs,
                max_graphs_cap=max_graphs_cap,
                confirmation_attempts=args.confirmation_attempts,
                probe_protocol=args.capacity_probe_protocol,
                measurement=measurement,
                status="oom" if timed["status"] == "oom" else timed["status"],
                failure_classification=timed.get("failure_classification", "timing_failed"),
                failure_reason=timed.get("failure_reason"),
                capacity=capacity,
                capacity_source=capacity_source,
                worker_environment=timed.get("environment"),
            )
            append_record(args.output, record)
            _record_oe_throughput_capacity(oe_capacity_graph_counts, record)
            continue

        timing = timed["timing"]
        realized_edge_count = timed["realized_edge_count"]
        metrics = throughput_metrics(
            graph_count=scaled_case.workload.graph_count,
            node_count=scaled_case.workload.node_count,
            realized_edge_count=realized_edge_count,
            median_ms=timing["median_ms"],
        )
        protocol = _throughput_protocol(
            completion_key=completion_key,
            cache_path=args.capacity_cache,
            cache_key=cache_key,
            vram_budget_bytes=vram_budget_bytes,
            max_graphs=effective_max_graphs,
            max_graphs_cap=max_graphs_cap,
            confirmation_attempts=args.confirmation_attempts,
            probe_protocol=args.capacity_probe_protocol,
            measurement=measurement,
        )
        validation = skipped_validation_result(
            "Matched-capacity throughput times both backends at the exact "
            "OpenEquivariance graph count; peer correctness is provided by "
            "the corresponding validated suite run."
        )
        record = make_record(
            scaled_case,
            environment=environment,
            status="ok",
            protocol=protocol,
            timing=timing,
            validation=validation.to_dict(),
            execution={
                "graph": timed["graph"],
                "graph_count": scaled_case.workload.graph_count,
                "node_count": scaled_case.workload.node_count,
                "realized_edge_count": realized_edge_count,
                "preparation_ms": timed["preparation_ms"],
                "receiver_sorted_input": True,
                "sender_perm_precomputed": True,
            },
        )
        record.update(
            _capacity_record_fields(
                base_case,
                scaled_case,
                capacity,
                capacity_source,
                args.capacity_cache,
                cache_key,
                vram_budget_bytes,
                worker_environment,
                None,
            )
        )
        if max_graphs_cap is not None:
            record["oe_reference_graph_count"] = max_graphs_cap[
                "matching_graph_count"
            ]
            record["oe_batch_multiplier"] = (
                capacity.maximum_graph_count
                // max_graphs_cap["matching_graph_count"]
            )
        record["realized_edge_count"] = realized_edge_count
        record.update(metrics)
        record["timing_worker_environment"] = timed["environment"]
        append_record(args.output, record)
        _record_oe_throughput_capacity(oe_capacity_graph_counts, record)
    return 1 if failures else 0


def _openeq_capacity(
    *,
    probe,
    max_graphs: int,
    confirmation_attempts: int,
) -> CapacitySearchResult:
    try:
        return search_capacity(
            probe,
            max_graphs=max_graphs,
            confirmation_attempts=confirmation_attempts,
        )
    except CapacityProbeError as exc:
        successes = [
            item["graph_count"]
            for item in exc.trace
            if item["status"] == "success"
        ]
        details = exc.result.details or {}
        return CapacitySearchResult(
            maximum_graph_count=None,
            largest_successful_probe=max(successes, default=None),
            smallest_oom_graph_count=None,
            censored=False,
            confirmation_count=0,
            search_trace=exc.trace,
            failure_classification=(
                details.get("failure_classification")
                or "capacity_probe_failed"
            ),
            failure_reason=exc.result.reason,
        )


def _matched_openeq_capacity(
    graph_count: int,
    max_graphs_cap: dict,
) -> CapacitySearchResult:
    return CapacitySearchResult(
        maximum_graph_count=graph_count,
        largest_successful_probe=graph_count,
        smallest_oom_graph_count=None,
        censored=False,
        confirmation_count=0,
        search_trace=(
            {
                "graph_count": graph_count,
                "phase": "matched_openeq_exact",
                "status": "selected",
                "failure_reason": None,
                "details": max_graphs_cap,
            },
        ),
    )


def _throughput_oe_capacity_key(case: BenchmarkCase) -> tuple[str, str, str, str]:
    return (case.suite_name, case.workload.name, case.mode, case.dtype)


def _capacity_case_key(
    case: BenchmarkCase,
) -> tuple[str, str, str, str, str]:
    return (
        case.implementation,
        case.suite_name,
        case.workload.name,
        case.mode,
        case.dtype,
    )


def _capacity_artifact_key(record: dict) -> tuple[str, str, str, str, str]:
    case = record["case"]
    workload_name = record.get("base_workload_name") or case["workload"]["name"]
    return (
        case["implementation"],
        case["suite_name"],
        workload_name,
        case["mode"],
        case["dtype"],
    )


def _capacity_result_from_record(record: dict) -> CapacitySearchResult:
    return CapacitySearchResult(
        maximum_graph_count=record.get("maximum_graph_count"),
        largest_successful_probe=record.get("largest_successful_probe"),
        smallest_oom_graph_count=record.get("smallest_oom_graph_count"),
        censored=record.get("capacity_censored", False),
        confirmation_count=record.get("capacity_confirmation_count", 0),
        search_trace=tuple(record.get("capacity_search_trace", ())),
        failure_classification=record.get("failure_classification"),
        failure_reason=record.get("failure_reason"),
    )


def _record_oe_throughput_capacity(
    graph_counts: dict[tuple[str, str, str, str], int],
    record: dict,
) -> None:
    if record.get("status") != "ok":
        return
    case = record.get("case", {})
    if case.get("implementation") != "openeq":
        return
    count = record.get("maximum_graph_count")
    if not isinstance(count, int) or count < 1:
        return
    workload = case.get("workload", {})
    workload_name = record.get("base_workload_name") or workload.get("name")
    key = (
        case.get("suite_name"),
        workload_name,
        case.get("mode"),
        case.get("dtype"),
    )
    if all(isinstance(item, str) and item for item in key):
        graph_counts[key] = count


def _matched_openeq_graph_count(
    case: BenchmarkCase,
    *,
    requested_max_graphs: int,
    oe_capacity_graph_counts: dict[tuple[str, str, str, str], int],
) -> tuple[int, dict | None]:
    if case.implementation != "sobek":
        return requested_max_graphs, None
    oe_graphs = oe_capacity_graph_counts.get(_throughput_oe_capacity_key(case))
    if oe_graphs is None:
        return requested_max_graphs, None
    return oe_graphs, {
        "implementation": "openeq",
        "matching_graph_count": oe_graphs,
        "requested_max_graphs": requested_max_graphs,
    }


def _throughput_protocol(
    *,
    completion_key: str,
    cache_path: Path,
    cache_key: str,
    vram_budget_bytes: int,
    max_graphs: int,
    confirmation_attempts: int,
    probe_protocol: str,
    measurement: MeasurementConfig,
    max_graphs_cap: dict | None = None,
) -> dict:
    protocol = measurement.to_dict() | {
        "benchmark": "capacity_constrained_throughput",
        "description": (
            "OpenEquivariance capacity uses exponential bracketing and exact "
            "integer binary refinement; both backends are timed at that exact "
            "OpenEquivariance graph count."
        ),
        "capacity_selection_strategy": "openeq_exact_matched_graph_count",
        "capacity_protocol_version": CAPACITY_PROTOCOL_VERSION,
        "graph_layout_contract": "receiver_sorted_with_sender_perm",
        "codegen_config": asdict(_CODEGEN_CONFIG),
        "max_graphs": max_graphs,
        "confirmation_attempts": confirmation_attempts,
        "capacity_probe_protocol": probe_protocol,
        "vram_budget_bytes": vram_budget_bytes,
        "capacity_cache_path": str(cache_path),
        "capacity_cache_key": cache_key,
        "validation_skipped": True,
        "completion_key": completion_key,
    }
    if max_graphs_cap is not None:
        protocol["max_graphs_cap"] = max_graphs_cap
    return protocol


def _capacity_record_fields(
    base_case: BenchmarkCase,
    scaled_case: BenchmarkCase,
    capacity,
    source: str,
    cache_path: Path,
    cache_key: str,
    vram_budget_bytes: int,
    discovery_environment: dict | None,
    discovery_timestamp_utc: str | None,
) -> dict:
    return {
        "base_case_id": base_case.case_id,
        "base_workload_name": base_case.workload.name,
        "scaled_maximum_case": scaled_case.to_dict(),
        "maximum_graph_count": capacity.maximum_graph_count,
        "maximum_node_count": scaled_case.workload.node_count,
        "largest_successful_probe": capacity.largest_successful_probe,
        "smallest_oom_graph_count": capacity.smallest_oom_graph_count,
        "oom_upper_boundary_observed": capacity.smallest_oom_graph_count is not None,
        "capacity_censored": capacity.censored,
        "capacity_confirmation_count": capacity.confirmation_count,
        "capacity_search_trace": list(capacity.search_trace),
        "capacity_source": source,
        "capacity_cache_path": str(cache_path),
        "capacity_cache_key": cache_key,
        "vram_budget_bytes": vram_budget_bytes,
        "capacity_discovery_environment": discovery_environment,
        "capacity_discovery_timestamp_utc": discovery_timestamp_utc,
    }


def _throughput_failure_record(
    base_case: BenchmarkCase,
    *,
    environment,
    completion_key: str,
    cache_path: Path,
    cache_key: str,
    vram_budget_bytes: int,
    max_graphs: int,
    confirmation_attempts: int,
    probe_protocol: str,
    measurement: MeasurementConfig,
    status: str,
    failure_classification: str,
    failure_reason: str | None,
    capacity=None,
    capacity_source: str = "searched",
    worker_environment: dict | None = None,
    max_graphs_cap: dict | None = None,
) -> dict:
    protocol = _throughput_protocol(
        completion_key=completion_key,
        cache_path=cache_path,
        cache_key=cache_key,
        vram_budget_bytes=vram_budget_bytes,
        max_graphs=max_graphs,
        max_graphs_cap=max_graphs_cap,
        confirmation_attempts=confirmation_attempts,
        probe_protocol=probe_protocol,
        measurement=measurement,
    )
    record = make_record(
        base_case,
        environment=environment,
        status=status,
        protocol=protocol,
        validation=skipped_validation_result(
            "Matched-capacity throughput did not produce a timed batch."
        ).to_dict(),
        failure_reason=failure_reason,
    )
    record.update(
        {
            "base_case_id": base_case.case_id,
            "base_workload_name": base_case.workload.name,
            "capacity_source": capacity_source,
            "capacity_cache_path": str(cache_path),
            "capacity_cache_key": cache_key,
            "vram_budget_bytes": vram_budget_bytes,
            "failure_classification": failure_classification,
            "worker_environment": worker_environment,
        }
    )
    if capacity is not None:
        record.update(
            {
                "maximum_graph_count": capacity.maximum_graph_count,
                "largest_successful_probe": capacity.largest_successful_probe,
                "smallest_oom_graph_count": capacity.smallest_oom_graph_count,
                "capacity_censored": capacity.censored,
                "capacity_confirmation_count": capacity.confirmation_count,
                "capacity_search_trace": list(capacity.search_trace),
            }
        )
    return record


def _completed_throughput_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        record.get("protocol", {}).get("completion_key")
        for record in read_records((path,))
        if record.get("status") == "ok"
        and record.get("protocol", {}).get("completion_key")
    }


def _vram_budget_bytes(device: torch.device, requested_gb: float | None) -> int:
    index = torch.cuda.current_device() if device.index is None else device.index
    total = torch.cuda.get_device_properties(index).total_memory
    normalized_total = total // (1024**2) * (1024**2)
    if requested_gb is None:
        return normalized_total
    if requested_gb <= 0:
        raise SystemExit("--vram-budget-gb must be positive.")
    requested = round(requested_gb * 1024**3)
    if requested > normalized_total:
        raise SystemExit("--vram-budget-gb cannot exceed detected device VRAM.")
    return requested


def _run(args) -> int:
    if args.modes is None:
        args.modes = ",".join(DEFAULT_PASS_TYPES)
    args.output = benchmark_output_path(args.output)
    status_snapshot_path = status_csv_path(args.output)
    device = torch.device(args.device)
    validation_cache: dict[str, ValidationResult] = {}
    if not args.no_resume and args.output.exists():
        for record in read_records((args.output,)):
            regime_id = record.get("protocol", {}).get("validation_regime_id")
            validation = record.get("validation")
            if regime_id and validation:
                validation_cache[regime_id] = ValidationResult.from_dict(validation)

    def selected_cases():
        return _filter_cases(
            get_suite(args.suite), args
        )

    completed = set() if args.no_resume else _completed_run_keys(args.output)
    cases = selected_cases()
    total = sum(_run_completion_key(case) not in completed for case in cases)
    cases = selected_cases()
    started_epoch = time.time()
    progress = {
        "schema_version": 1,
        "suite": args.suite,
        "output": str(args.output),
        "started_epoch": started_epoch,
        "completed": 0,
        "total": total,
        "stage": "starting",
        "status_counts": {},
        "current": None,
        "latest": None,
        "history": [],
        "comparisons": [],
        "comparison_implementations": _comparison_implementations(args),
        "comparison_modes": _comparison_modes(args),
        "finished": False,
    }
    progressbar_columns = 0

    def update_progress(*, write_csv: bool = False) -> None:
        nonlocal progressbar_columns
        if write_csv:
            write_status_csv(status_snapshot_path, progress)
        line = render_progressbar(progress)
        padding = max(0, progressbar_columns - len(line))
        print(line + (" " * padding), end="", file=sys.stderr, flush=True)
        progressbar_columns = len(line)

    update_progress(write_csv=True)
    environment = environment_fingerprint(device)
    config = MeasurementConfig(
        warmup_iterations=args.warmup_iterations,
        warmup_ms=args.warmup_ms,
        min_samples=args.min_samples,
        max_samples=args.max_samples,
        min_sample_ms=args.min_sample_ms,
        measure_isolated_gradients=args.measure_isolated_gradients,
    )
    measure_case_memory = args.memory or args.suite == "memory"
    failures = 0
    status_counts: Counter[str] = Counter()
    completed_run = 0
    pending_validations: dict[str, dict] = {}

    def append_completed_record(record: dict) -> None:
        nonlocal completed_run
        append_record(args.output, record)
        completed_run += 1
        status_counts[record["status"]] += 1
        progress.update(
            completed=completed_run,
            stage="complete",
            status_counts=dict(status_counts),
            latest=_progress_result(record),
        )
        progress["history"] = [progress["latest"], *progress["history"]][:3]
        _update_comparisons(progress, record)
        update_progress(write_csv=True)

    for run_order_index, case in enumerate(cases):
        completion_key = _run_completion_key(case)
        if completion_key in completed:
            continue
        skip_validation = _validation_should_skip(case, args.skip_validation)
        validation_regime = (
            _skipped_validation_regime(case)
            if skip_validation
            else _validation_regime(case, args.validation_reference)
        )
        validation_regime_id = hashlib.sha256(
            json.dumps(validation_regime, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()[:16]
        protocol = config.to_dict() | {
            "device": str(device),
            "codegen_config": asdict(_CODEGEN_CONFIG),
            "precision": _precision_protocol(case, skip_validation),
            "validation_reference": args.validation_reference,
            "validation_skipped": skip_validation,
            "validation_after_timing": not skip_validation,
            "completion_key": completion_key,
            "validation_regime": validation_regime,
            "validation_regime_id": validation_regime_id,
            "validation_cached": False,
            "allow_validation_failures": args.allow_validation_failures,
            "fresh_process_memory": measure_case_memory,
            "fresh_process_cold": args.cold,
            "run_order_index": run_order_index,
            "randomized_run_order": False,
            "randomized_run_order_seed": None,
        }
        validation = skipped_validation_result(
            _validation_skip_reason(case, args.skip_validation)
        ) if skip_validation else None
        cpu_outputs = None
        try:
            progress["stage"] = "setup"
            progress["current"] = case_summary(case)
            update_progress()
            data = generate_workload(case, device)
            runner = prepare_runner(case, data)
            progress["stage"] = "timing"
            update_progress()
            timing = measure_timing(runner, config)
            if not skip_validation:
                progress["stage"] = "capture"
                update_progress()
                cpu_outputs = _capture_cpu_outputs(runner)
            if measure_case_memory:
                progress["stage"] = "memory"
                update_progress()
            memory = _worker_call("_memory-worker", case, device) if measure_case_memory else None
            degrees = torch.bincount(
                data.edge_index[1],
                minlength=case.workload.node_count,
            )
            dtype_bytes = data.x.element_size()
            materialized_weights = data.edge_index.shape[1] * data.metadata.weight_numel * dtype_bytes
            materialized_messages = data.edge_index.shape[1] * data.metadata.out_irreps.dim * dtype_bytes
            execution = {
                "graph": data.graph_stats,
                "path_count": len(data.metadata.paths),
                "weight_numel": data.metadata.weight_numel,
                "node_dim": data.metadata.node_irreps.dim,
                "sh_dim": data.metadata.sh_irreps.dim,
                "out_dim": data.metadata.out_irreps.dim,
                "receiver_sorted_input": case.workload.edge_order == "sorted",
                "sender_perm_precomputed": case.workload.edge_order == "sorted",
                "sort_median_ms": measure_sort(data, config),
                "average_degree": data.edge_index.shape[1] / case.workload.node_count,
                "M_W_bytes": materialized_weights,
                "M_msg_bytes": materialized_messages,
                "max_degree": degrees.max().item(),
                "zero_in_degree_nodes": (degrees == 0).sum().item(),
                "realized_self_edge_fraction": (
                    (data.edge_index[0] == data.edge_index[1]).float().mean().item()
                    if case.workload.edge_count
                    else 0.0
                ),
                "graph_count": case.workload.graph_count,
            }
            if args.cold:
                execution["cold_process"] = _worker_call("_cold-worker", case, device)
            record = make_record(
                case,
                environment=environment,
                status="ok",
                protocol=protocol,
                timing=timing,
                memory=memory,
                validation=validation.to_dict() if validation is not None else None,
                execution=execution,
            )
        except UnsupportedCase as exc:
            record = make_record(
                case,
                environment=environment,
                status="skipped_by_policy",
                protocol=protocol,
                validation=(
                    validation
                    or skipped_validation_result(f"Unsupported case: {exc}")
                ).to_dict(),
                failure_reason=str(exc),
            )
        except Exception as exc:
            failures += 1
            message = f"{type(exc).__name__}: {exc}"
            status = "oom" if "out of memory" in message.lower() else "compile_failed"
            record = make_record(
                case,
                environment=environment,
                status=status,
                protocol=protocol,
                validation=(
                    validation
                    or skipped_validation_result(f"Execution failed before validation: {message}")
                ).to_dict(),
                failure_reason=message,
            )
        finally:
            if "runner" in locals():
                del runner
            if "data" in locals():
                del data
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
        if skip_validation or record["status"] != "ok":
            append_completed_record(record)
            continue
        progress["stage"] = "validation"
        update_progress()
        if args.validation_reference == "torch":
            validation_was_cached = validation_regime_id in validation_cache
            validation = validation_cache.get(validation_regime_id)
            if validation is None:
                validation = _validate_captured_against_torch(
                    case,
                    device,
                    cpu_outputs,
                )
                validation_cache[validation_regime_id] = validation
            record["protocol"]["validation_cached"] = validation_was_cached
            status = "ok" if validation.passed else "validation_failed_timed"
            if status != "ok" and not args.allow_validation_failures:
                failures += 1
            append_completed_record(
                _record_with_validation(
                    record,
                    validation,
                    status=status,
                    failure_reason=None if validation.passed else validation.reason,
                )
            )
            continue
        pending = pending_validations.setdefault(
            validation_regime_id,
            {
                "required": _validation_required_implementations(args),
                "records": {},
                "outputs": {},
                "cases": {},
            },
        )
        pending["records"][case.implementation] = record
        pending["outputs"][case.implementation] = cpu_outputs
        pending["cases"][case.implementation] = case
        if _pending_validation_complete(pending):
            for finalized_record in _finalize_pending_validation(
                pending,
                allow_validation_failures=args.allow_validation_failures,
            ):
                if (
                    finalized_record["status"] == "validation_failed_timed"
                    and not args.allow_validation_failures
                ):
                    failures += 1
                append_completed_record(finalized_record)
            del pending_validations[validation_regime_id]
    for pending in pending_validations.values():
        for finalized_record in _finalize_incomplete_pending_validation(pending):
            failures += 1
            append_completed_record(finalized_record)
    progress.update(
        stage="finished",
        current=None,
        finished=True,
        elapsed_seconds=time.time() - started_epoch,
    )
    update_progress(write_csv=True)
    print(file=sys.stderr)
    return 1 if failures else 0


def _profile(args) -> int:
    cases = {
        case.case_id: case
        for case in get_suite(args.suite)
    }
    if args.case not in cases:
        raise SystemExit(f"Case '{args.case}' is not in suite '{args.suite}'.")
    case = cases[args.case]
    if args.level != "torch":
        replay = (
            sys.executable,
            "-m",
            "sobek.benchmarks.cli",
            "replay",
            "--suite",
            args.suite,
            "--case",
            args.case,
            "--device",
            args.device,
            *_replay_codegen_args(args),
        )
        if args.level == "nsys":
            command = ("nsys", "profile", "-o", str(args.output), *replay)
        else:
            command = (
                "ncu",
                "--set",
                "full",
                "--target-processes",
                "all",
                "-o",
                str(args.output),
                *replay,
            )
        print(shlex.join(command))
        return 0
    runner = prepare_runner(case, generate_workload(case, args.device))
    profile_torch(runner, args.output)
    print(args.output)
    return 0


def _replay(args) -> int:
    cases = {
        case.case_id: case
        for case in get_suite(args.suite)
    }
    if args.case not in cases:
        raise SystemExit(f"Case '{args.case}' is not in suite '{args.suite}'.")
    runner = prepare_runner(cases[args.case], generate_workload(cases[args.case], args.device))
    for _ in range(3):
        runner.run()
    if runner.data.x.is_cuda:
        torch.cuda.synchronize(runner.data.x.device)
        with torch.autograd.profiler.emit_nvtx():
            runner.run()
        torch.cuda.synchronize(runner.data.x.device)
    else:
        runner.run()
    return 0


def _supervise_run(argv: list[str], args) -> int:
    environment = {**os.environ, "SOBEK_BENCHMARK_RUN_WORKER": "1"}
    process = subprocess.Popen(
        (sys.executable, "-m", "sobek.benchmarks.cli", *argv),
        env=environment,
        start_new_session=True,
    )
    try:
        return process.wait()
    except KeyboardInterrupt:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return 130


def _progress_result(record: dict) -> dict:
    case = record["case"]
    workload = case["workload"]
    timing = record.get("timing") or {}
    memory = record.get("memory") or {}
    return {
        "workload": case["workload"]["name"],
        "implementation": case["implementation"],
        "mode": case["mode"],
        "status": record["status"],
        "timing": {
            key: timing[key]
            for key in ("median_ms", "cold_ms")
            if key in timing
        },
        "memory": {
            "incremental_peak_allocated_bytes": memory[
                "incremental_peak_allocated_bytes"
            ]
        }
        if "incremental_peak_allocated_bytes" in memory
        else None,
        "failure_reason": record.get("failure_reason"),
        "parameters": {
            "node_irreps": workload["node_irreps"],
            "graph_count": workload["graph_count"],
            "nodes_per_graph": workload["nodes_per_graph"],
            "edge_count": workload["edge_count"],
        },
    }


def _update_comparisons(progress: dict, record: dict) -> None:
    result = _progress_result(record)
    workload = result["workload"]
    comparisons = progress["comparisons"]
    comparison = next(
        (value for value in comparisons if value["workload"] == workload),
        None,
    )
    if comparison is None:
        comparison = {"workload": workload, "results": {}}
    else:
        comparisons.remove(comparison)
    implementation_results = comparison["results"].setdefault(
        result["implementation"],
        {},
    )
    implementation_results[result["mode"]] = result
    comparisons.insert(0, comparison)
    del comparisons[64:]


def _comparison_implementations(args) -> list[str]:
    implementations = _split(args.implementations)
    if implementations is None:
        implementations = {"openeq", "sobek"}
        if args.include_e3nn:
            implementations.add("e3nn")
        ordered = ("sobek", "openeq", "e3nn")
    else:
        ordered = ("sobek", "openeq", "e3nn")
    return [
        implementation
        for implementation in ordered
        if implementation in implementations
    ]


def _comparison_modes(args) -> list[str]:
    explicit_modes = _split(args.modes)
    if explicit_modes is not None:
        return [
            mode
            for mode in (*MODE_ORDER, "double_backward")
            if mode in explicit_modes
        ]
    return list(DEFAULT_PASS_TYPES)


def _validation_required_implementations(args) -> tuple[str, ...]:
    return tuple(_comparison_implementations(args))


def _capture_cpu_outputs(runner) -> dict:
    result = runner.canonicalize_values(runner.run().values)
    if runner.data.x.is_cuda:
        torch.cuda.synchronize(runner.data.x.device)
    return {
        name: value.detach().to(device="cpu", dtype=torch.float32)
        for name, value in result.items()
    }


def _validate_captured_against_torch(
    case: BenchmarkCase,
    device: torch.device | str,
    actual_outputs: dict,
) -> ValidationResult:
    reference_case = replace(case, implementation="torch")
    try:
        with strict_fp32_reference_mode():
            reference_runner = prepare_runner(
                reference_case,
                generate_workload(reference_case, device),
            )
            expected_outputs = _capture_cpu_outputs(reference_runner)
    except UnsupportedCase as exc:
        return ValidationResult(
            False,
            "torch",
            0.0,
            0.0,
            0.0,
            (),
            unsupported=True,
            reason=str(exc),
        )
    except Exception as exc:
        return ValidationResult(
            False,
            "torch",
            0.0,
            0.0,
            0.0,
            (),
            reason=f"Validation execution failed: {type(exc).__name__}: {exc}",
        )
    return compare_cpu_results(
        case,
        actual_outputs,
        expected_outputs,
        "torch",
    )


def _pending_validation_complete(pending: dict) -> bool:
    return all(
        implementation in pending["records"]
        for implementation in pending["required"]
    )


def _finalize_pending_validation(
    pending: dict,
    *,
    allow_validation_failures: bool,
) -> list[dict]:
    required = pending["required"]
    records = pending["records"]
    outputs = pending["outputs"]
    cases = pending["cases"]
    if len(required) < 2:
        validation = skipped_validation_result(
            "post-timing validation requires at least two selected backends."
        )
        return [
            _record_with_validation(record, validation, status="ok")
            for record in records.values()
        ]
    reference_implementation = "openeq" if "openeq" in required else required[0]
    reference_outputs = outputs[reference_implementation]
    finalized = []
    for implementation in required:
        validation = compare_cpu_results(
            cases[implementation],
            outputs[implementation],
            reference_outputs,
            f"{reference_implementation}_cpu_post_timing",
        )
        status = "ok" if validation.passed else "validation_failed_timed"
        finalized.append(
            _record_with_validation(
                records[implementation],
                validation,
                status=status,
                failure_reason=None if validation.passed else validation.reason,
            )
        )
    return finalized


def _finalize_incomplete_pending_validation(pending: dict) -> list[dict]:
    missing = sorted(
        implementation
        for implementation in pending["required"]
        if implementation not in pending["records"]
    )
    validation = ValidationResult(
        False,
        "cpu_post_timing",
        0.0,
        0.0,
        0.0,
        (),
        reason=f"Missing backend outputs for post-timing validation: {', '.join(missing)}",
    )
    return [
        _record_with_validation(
            record,
            validation,
            status="validation_failed_timed",
            failure_reason=validation.reason,
        )
        for record in pending["records"].values()
    ]


def _record_with_validation(
    record: dict,
    validation: ValidationResult,
    *,
    status: str,
    failure_reason: str | None = None,
) -> dict:
    validation_dict = validation.to_dict()
    return {
        **record,
        "status": status,
        "validation": validation_dict,
        "failure_reason": failure_reason,
        "correctness_max_abs": validation_dict["max_abs_error"],
        "correctness_max_rel": validation_dict["max_rel_error"],
        "correctness_rms": validation_dict["rms_error"],
        "correctness_passed": validation_dict["passed"],
    }


def _completed_run_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        record.get("protocol", {}).get("completion_key") or record["case_id"]
        for record in read_records((path,))
        if record["status"] in ("ok", "skipped_by_policy", "validation_failed_timed", "oom", "timeout", "compile_failed")
    }


def _run_completion_key(case: BenchmarkCase) -> str:
    identity = {
        "case_id": case.case_id,
        "codegen_config": asdict(_CODEGEN_CONFIG),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("ascii")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"{case.case_id}-codegen-{digest}"


def _precision_protocol(case: BenchmarkCase, validation_skipped: bool) -> dict:
    comparison_dtype = "float32"
    return {
        "case_dtype": case.dtype,
        "default_comparison_dtype": comparison_dtype,
        "reference_equivalence": case.dtype == comparison_dtype
        and not validation_skipped,
        "non_default_dtype_coverage": (
            "no_error_only" if case.dtype != comparison_dtype else None
        ),
    }


def _replay_codegen_args(args) -> tuple[str, ...]:
    values: list[str] = []
    for option in args.codegen_option:
        values.extend(("--codegen-option", option))
    return tuple(values)


def _validation_regime(case: BenchmarkCase, reference: str) -> dict:
    workload = case.workload
    regime = {
        "reference": reference,
        "node_irreps": workload.node_irreps,
        "sh_irreps": workload.sh_irreps,
        "out_irreps": workload.out_irreps,
        "phi_dim": workload.phi_dim,
        "dtype": case.dtype,
        "mode": case.mode,
        "edge_order": workload.edge_order,
        "average_degree": workload.edge_count / workload.node_count,
        "codegen_config": asdict(_CODEGEN_CONFIG),
    }
    if reference == "torch":
        regime["implementation"] = case.implementation
    if case.mode in ("backward", "double_backward"):
        regime["edge_count"] = workload.edge_count
    return regime


def _skipped_validation_regime(case: BenchmarkCase) -> dict:
    workload = case.workload
    return {
        "reference": "skipped",
        "implementation": case.implementation,
        "node_irreps": workload.node_irreps,
        "sh_irreps": workload.sh_irreps,
        "out_irreps": workload.out_irreps,
        "phi_dim": workload.phi_dim,
        "dtype": case.dtype,
        "mode": case.mode,
        "edge_order": workload.edge_order,
        "average_degree": workload.edge_count / workload.node_count,
        "codegen_config": asdict(_CODEGEN_CONFIG),
    }


def _memory_worker(args) -> int:
    case = BenchmarkCase.from_dict(json.loads(args.case_json))
    runner = prepare_runner(case, generate_workload(case, args.device))
    print("SOBEK_WORKER_RESULT=" + json.dumps(measure_memory(runner), sort_keys=True))
    return 0


def _cold_worker(args) -> int:
    case = BenchmarkCase.from_dict(json.loads(args.case_json))
    device = torch.device(args.device)
    setup_start = time.perf_counter()
    runner = prepare_runner(case, generate_workload(case, device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    setup_ms = (time.perf_counter() - setup_start) * 1000.0
    run_start = time.perf_counter()
    runner.run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    run_ms = (time.perf_counter() - run_start) * 1000.0
    print(
        "SOBEK_WORKER_RESULT="
        + json.dumps({"setup_ms": setup_ms, "first_run_ms": run_ms}, sort_keys=True)
    )
    return 0


def _validation_worker(args) -> int:
    case = BenchmarkCase.from_dict(json.loads(args.case_json))
    result = validate_case(case, args.device, reference=args.reference)
    print("SOBEK_WORKER_RESULT=" + json.dumps(result.to_dict(), sort_keys=True))
    return 0


def _capacity_worker(args) -> int:
    case = BenchmarkCase.from_dict(json.loads(args.case_json))
    device = torch.device(args.device)
    environment = None
    try:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Capacity workers require an available CUDA device.")
        environment = _capacity_worker_environment(device, args.vram_budget_bytes)
        preparation_start = time.perf_counter()
        data = generate_repeated_workload(case, device)
        runner = prepare_runner(case, data)
        torch.cuda.synchronize(device)
        preparation_ms = (
            time.perf_counter() - preparation_start
        ) * 1000.0
        if args.operation == "compile":
            runner.run()
            torch.cuda.synchronize(device)
            result = {
                "status": "success",
                "node_count": case.workload.node_count,
                "realized_edge_count": data.edge_index.shape[1],
                "graph": data.graph_stats,
                "preparation_ms": preparation_ms,
                "environment": environment,
            }
        elif args.operation == "probe":
            execution_start = time.perf_counter()
            for _ in range(3):
                runner.run()
                torch.cuda.synchronize(device)
            probe_execution_ms = (
                time.perf_counter() - execution_start
            ) * 1000.0
            result = {
                "status": "success",
                "node_count": case.workload.node_count,
                "realized_edge_count": data.edge_index.shape[1],
                "graph": data.graph_stats,
                "preparation_ms": preparation_ms,
                "probe_execution_ms": probe_execution_ms,
                "environment": environment,
            }
        elif args.operation == "timing":
            if args.measurement_json is None:
                raise ValueError("Timing capacity workers require --measurement-json.")
            measurement = MeasurementConfig(**json.loads(args.measurement_json))
            timing = measure_timing(runner, measurement)
            realized_edge_count = data.edge_index.shape[1]
            seconds = timing["median_ms"] / 1000.0
            timing["ns_per_edge"] = timing["median_ms"] * 1e6 / max(
                1, realized_edge_count
            )
            timing["edges_per_second"] = realized_edge_count / seconds
            result = {
                "status": "success",
                "node_count": case.workload.node_count,
                "realized_edge_count": realized_edge_count,
                "graph": data.graph_stats,
                "preparation_ms": preparation_ms,
                "timing": timing,
                "environment": environment,
            }
        elif args.operation == "memory":
            memory = measure_memory(runner)
            result = {
                "status": "success",
                "node_count": case.workload.node_count,
                "realized_edge_count": data.edge_index.shape[1],
                "graph": data.graph_stats,
                "preparation_ms": preparation_ms,
                "memory": memory,
                "environment": environment,
            }
    except torch.cuda.OutOfMemoryError as exc:
        result = {
            "status": "oom",
            "failure_classification": "gpu_oom",
            "failure_reason": f"{type(exc).__name__}: {exc}",
        }
    except UnsupportedCase as exc:
        result = {
            "status": "failed",
            "failure_classification": "unsupported",
            "failure_reason": str(exc),
        }
    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            result = {
                "status": "oom",
                "failure_classification": "gpu_oom",
                "failure_reason": f"RuntimeError: {exc}",
            }
        else:
            message = f"RuntimeError: {exc}"
            result = {
                "status": "failed",
                "failure_classification": (
                    "compilation_failed"
                    if "compil" in message.lower()
                    else "worker_failed"
                ),
                "failure_reason": message,
            }
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        result = {
            "status": "failed",
            "failure_classification": (
                "compilation_failed"
                if "compil" in message.lower()
                else "worker_failed"
            ),
            "failure_reason": message,
        }
    if environment is not None:
        result["environment"] = environment
    print("SOBEK_WORKER_RESULT=" + json.dumps(result, sort_keys=True))
    return 0


def _capacity_worker_environment(device: torch.device, vram_budget_bytes: int) -> dict:
    index = torch.cuda.current_device() if device.index is None else device.index
    properties = torch.cuda.get_device_properties(index)
    total_memory = properties.total_memory
    if vram_budget_bytes > total_memory:
        raise ValueError("VRAM budget exceeds physical device memory.")
    if vram_budget_bytes < total_memory:
        torch.cuda.set_per_process_memory_fraction(
            vram_budget_bytes / total_memory,
            index,
        )
    free_memory, runtime_total = torch.cuda.mem_get_info(index)
    fingerprint = environment_fingerprint(device).to_dict()
    return fingerprint | {
        "physical_total_memory_bytes": total_memory,
        "free_memory_bytes_at_worker_start": free_memory,
        "runtime_total_memory_bytes_at_worker_start": runtime_total,
        "vram_budget_bytes": vram_budget_bytes,
    }


def _is_cuda_oom(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return (
        "out of memory" in message
        and ("cuda" in message or "cublas" in message or "cudnn" in message)
    ) or (
        "cublas_status_alloc_failed" in message
    ) or (
        "aten::new_empty" in message and "api call failed" in message
    )


def _capacity_worker_call(
    case: BenchmarkCase,
    device: torch.device,
    *,
    operation: str,
    vram_budget_bytes: int,
    measurement: MeasurementConfig | None = None,
    timeout_seconds: float | None = None,
) -> dict:
    extra_args = (
        "--operation",
        operation,
        "--vram-budget-bytes",
        str(vram_budget_bytes),
    )
    if measurement is not None:
        extra_args += (
            "--measurement-json",
            json.dumps(measurement.to_dict(), separators=(",", ":")),
        )
    try:
        return _worker_call(
            "_capacity-worker",
            case,
            device,
            extra_args=extra_args,
            timeout_seconds=timeout_seconds,
        )
    except TimeoutError as exc:
        return {
            "status": "failed",
            "failure_classification": "worker_timeout",
            "failure_reason": str(exc),
        }


def _validation_should_skip(case: BenchmarkCase, explicit_skip: bool) -> bool:
    return explicit_skip or case.dtype != "float32"


def _validation_skip_reason(case: BenchmarkCase, explicit_skip: bool) -> str:
    if explicit_skip:
        return "validation skipped by --skip-validation"
    return f"{case.dtype} benchmark cases are no-error coverage only."


def _worker_call(
    command: str,
    case: BenchmarkCase,
    device: torch.device,
    *,
    extra_args: tuple[str, ...] = (),
    timeout_seconds: float | None = None,
) -> dict:
    process = subprocess.Popen(
        (
            sys.executable,
            "-m",
            "sobek.benchmarks.cli",
            command,
            "--case-json",
            json.dumps(case.to_dict(), separators=(",", ":")),
            "--device",
            str(device),
            *extra_args,
        ),
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise TimeoutError(
            f"Benchmark worker exceeded {timeout_seconds:g} seconds."
        )
    except KeyboardInterrupt:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    marker = "SOBEK_WORKER_RESULT="
    for line in reversed(stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker) :])
    raise RuntimeError(
        f"Benchmark worker failed with code {process.returncode}: {stderr.strip()}"
    )


def _filter_cases(cases: Iterable[BenchmarkCase], args) -> Iterable[BenchmarkCase]:
    implementation_filter = _split(getattr(args, "implementations", None))
    filters = {
        "implementation": implementation_filter,
        "mode": _split(getattr(args, "modes", None)),
        "dtype": _split(getattr(args, "dtypes", None)),
    }
    workloads = _split(getattr(args, "workloads", None))
    include_e3nn = getattr(args, "include_e3nn", False)
    for case in cases:
        if (
            not include_e3nn
            and implementation_filter is None
            and case.implementation == "e3nn"
        ):
            continue
        if workloads is not None and case.workload.name not in workloads:
            continue
        if not all(
            values is None or getattr(case, field) in values
            for field, values in filters.items()
        ):
            continue
        yield case


def _split(value: str | None) -> set[str] | None:
    return None if value is None else set(value.split(","))
