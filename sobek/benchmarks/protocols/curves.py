from __future__ import annotations

import gc
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from sobek.benchmarks.reporting.artifacts import (
    append_record,
    environment_fingerprint,
    make_record,
    read_records,
)
from sobek.benchmarks.cases import (
    BenchmarkCase,
    get_suite,
    scale_case_graph_count,
    scale_case_radius_degree,
)
from sobek.benchmarks.workloads import (
    generate_repeated_workload,
    prepare_workload_topology,
)
from sobek.benchmarks.measure import MeasurementConfig, measure_memory, measure_timing
from sobek.benchmarks.runners import UnsupportedCase, prepare_runner
from sobek.benchmarks.capacity import throughput_metrics
from sobek.benchmarks.validate import skipped_validation_result
from sobek.kernels import CodegenConfig


DEFAULT_GRAPH_COUNTS = (
    2,
    3,
    5,
    8,
    13,
    23,
    38,
    64,
    108,
    181,
    304,
    # 511 x 128 x 32 = 2,093,056 edges, just below the density endpoint.
    511,
)
DEFAULT_DENSITY_DEGREES = (
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1023,
)
PROTOCOL_VERSION = 1
CURVE_SUITES = (
    "scaling",
    "uvu-throughput",
)
_WORKER_RESULT = "SOBEK_THROUGHPUT_CURVE_RESULT="


def run_curves(args, config: CodegenConfig) -> int:
    return _campaign(args, config)


def run_curve_worker(args) -> int:
    return _worker(args)


def _campaign(args, config: CodegenConfig) -> int:
    if args.output is None and not (args.dry_run or args.prepare_topologies):
        raise SystemExit(
            "--output is required unless --dry-run or --prepare-topologies is used."
        )
    if args.oom_confirmations < 1:
        raise SystemExit("--oom-confirmations must be positive.")
    if args.worker_timeout_seconds <= 0:
        raise SystemExit("--worker-timeout-seconds must be positive.")
    if args.capacity_log_points is not None:
        if args.capacity_log_points < 2:
            raise SystemExit("--capacity-log-points must be at least two.")
        if not args.capacity_results:
            raise SystemExit(
                "--capacity-log-points requires --capacity-results."
            )
    elif args.suite == "uvu-throughput":
        raise SystemExit(
            "The uvu-throughput suite requires --capacity-log-points and "
            "--capacity-results."
        )
    graph_counts = _parse_graph_counts(args.graph_counts)
    density_degrees = _parse_graph_counts(args.density_degrees)
    os.environ["SOBEK_CODEGEN_CONFIG"] = json.dumps(asdict(config))
    measurement = MeasurementConfig(
        warmup_iterations=args.warmup_iterations,
        warmup_ms=args.warmup_ms,
        min_samples=args.min_samples,
        max_samples=args.max_samples,
        min_sample_ms=args.min_sample_ms,
    )
    base_cases = _selected_base_cases(args)
    capacity_references = (
        _openeq_capacity_references(args.capacity_results)
        if args.capacity_log_points is not None
        else {}
    )
    if args.prepare_topologies:
        if os.environ.get("SOBEK_RADIUS_GRAPH_CACHE") is None:
            raise SystemExit(
                "--prepare-topologies requires SOBEK_RADIUS_GRAPH_CACHE."
            )
        prepared = set()
        for base_case in base_cases:
            curve_kind = _curve_kind(base_case, args)
            scale_values = density_degrees if curve_kind == "density" else (1,)
            for scale_value in scale_values:
                case = (
                    scale_case_radius_degree(base_case, scale_value)
                    if curve_kind == "density"
                    else scale_case_graph_count(base_case, scale_value)
                )
                topology_key = (
                    case.workload.nodes_per_graph,
                    case.workload.graph_parameter["target_degree"],
                    case.workload.graph_parameter.get("graph_seed"),
                )
                if topology_key in prepared:
                    continue
                prepared.add(topology_key)
                start = time.perf_counter()
                stats = prepare_workload_topology(case)
                elapsed = time.perf_counter() - start
                print(
                    f"{case.workload.name}\tE={stats['E']}\t"
                    f"{elapsed:.3f}s"
                )
        return 0
    if args.dry_run:
        for case in base_cases:
            curve_kind = _curve_kind(case, args)
            if curve_kind == "capacity_fraction":
                reference = _capacity_reference(case, capacity_references)
                point_count = len(
                    _log_spaced_graph_counts(
                        reference["maximum_graph_count"],
                        args.capacity_log_points,
                    )
                )
            else:
                point_count = (
                    len(density_degrees)
                    if curve_kind == "density"
                    else len(graph_counts)
                )
            print(
                f"{case.workload.name}\t{case.implementation}\t{case.mode}\t"
                f"{curve_kind}\t{point_count} points"
            )
        return 0

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("The throughput-curve campaign requires CUDA.")
    assert args.output is not None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    environment = environment_fingerprint(device)
    prior = [] if args.no_resume or not args.output.exists() else read_records((args.output,))
    completed = _completed_records(prior)

    failures = 0
    for curve_index, base_case in enumerate(base_cases, 1):
        curve_kind = _curve_kind(base_case, args)
        capacity_reference = None
        if curve_kind == "capacity_fraction":
            capacity_reference = _capacity_reference(
                base_case, capacity_references
            )
            scale_values = _log_spaced_graph_counts(
                capacity_reference["maximum_graph_count"],
                args.capacity_log_points,
            )
        else:
            scale_values = (
                density_degrees if curve_kind == "density" else graph_counts
            )
        print(
            f"curve {curve_index}/{len(base_cases)} {base_case.workload.name} "
            f"{base_case.implementation} {base_case.mode} {curve_kind}",
            file=sys.stderr,
            flush=True,
        )
        for scale_value in scale_values:
            case = (
                scale_case_radius_degree(base_case, scale_value)
                if curve_kind == "density"
                else scale_case_graph_count(base_case, scale_value)
            )
            if curve_kind == "capacity_fraction":
                graph_parameter = dict(case.workload.graph_parameter)
                graph_parameter["curve_kind"] = curve_kind
                case = replace(
                    case,
                    workload=replace(
                        case.workload,
                        graph_parameter=graph_parameter,
                    ),
                )
            completion_key = _completion_key(
                case,
                measurement=measurement,
                config=config,
            )
            previous = completed.get(completion_key)
            if previous is not None:
                if previous.get("status") == "oom" and previous.get("oom_confirmed"):
                    break
                continue

            value = _worker_call(
                case,
                device=device,
                measurement=measurement,
                timeout_seconds=args.worker_timeout_seconds,
                precompile_only=args.precompile_only,
            )
            attempts = [value]
            while (
                not args.precompile_only
                and value["status"] == "oom"
                and len(attempts) < args.oom_confirmations
            ):
                value = _worker_call(
                    case,
                    device=device,
                    measurement=measurement,
                    timeout_seconds=args.worker_timeout_seconds,
                    precompile_only=False,
                )
                attempts.append(value)

            oom_confirmed = all(item["status"] == "oom" for item in attempts)
            if attempts[-1]["status"] == "success":
                value = attempts[-1]
                if args.precompile_only:
                    record = _precompile_record(
                        case,
                        value=value,
                        environment=environment,
                        config=config,
                        completion_key=completion_key,
                    )
                else:
                    record = _success_record(
                        case,
                        value=value,
                        environment=environment,
                        measurement=measurement,
                        config=config,
                        completion_key=completion_key,
                        attempt_count=len(attempts),
                    )
            else:
                value = attempts[-1]
                status = "oom" if oom_confirmed else "failed"
                if status == "failed":
                    failures += 1
                record = _failure_record(
                    case,
                    value=value,
                    status=status,
                    environment=environment,
                    measurement=measurement,
                    config=config,
                    completion_key=completion_key,
                    attempt_count=len(attempts),
                    oom_confirmed=oom_confirmed,
                )
            if capacity_reference is not None:
                record["protocol"]["capacity_fraction_curve"] = True
                record["oe_reference_graph_count"] = capacity_reference[
                    "maximum_graph_count"
                ]
                record["oe_capacity_censored"] = capacity_reference[
                    "capacity_censored"
                ]
                record["oe_capacity_fraction"] = (
                    case.workload.graph_count
                    / capacity_reference["maximum_graph_count"]
                )
            append_record(args.output, record)
            completed[completion_key] = record
            if record["status"] == "oom" and record["oom_confirmed"]:
                break
            if record["status"] == "failed":
                break
    return 1 if failures else 0


def _completed_records(prior: list[dict]) -> dict[str, dict]:
    return {
        record.get("protocol", {}).get("completion_key"): record
        for record in prior
        if record.get("protocol", {}).get("completion_key")
        and (
            record.get("status") == "ok"
            or (
                record.get("status") == "oom"
                and record.get("oom_confirmed")
            )
        )
    }


def _selected_base_cases(args) -> tuple[BenchmarkCase, ...]:
    implementations = set(args.implementations.split(","))
    modes = set(args.modes.split(","))
    if args.double_backward:
        modes.add("double_backward")
    workloads = None if args.workloads is None else set(args.workloads.split(","))
    capacity_fraction_curve = (
        getattr(args, "capacity_log_points", None) is not None
    )
    curve_kinds = (
        {"density", "batch"}
        if args.curve_kinds == "both"
        else {args.curve_kinds}
    )
    suite_cases = tuple(get_suite(args.suite))

    def selected(case: BenchmarkCase) -> bool:
        return (
            case.implementation in implementations
            and (
                capacity_fraction_curve
                or case.workload.graph_parameter["curve_kind"] in curve_kinds
            )
            and (workloads is None or case.workload.name in workloads)
        )

    cases = []
    for case in suite_cases:
        if not selected(case):
            continue
        if case.mode not in modes:
            continue
        cases.append(case)
    if args.double_backward and "double_backward" in modes:
        existing_case_ids = {case.case_id for case in cases}
        for case in suite_cases:
            if case.mode != "backward" or not selected(case):
                continue
            double_backward = replace(case, mode="double_backward")
            if double_backward.case_id not in existing_case_ids:
                cases.append(double_backward)
                existing_case_ids.add(double_backward.case_id)
    order = {"forward": 0, "backward": 1, "double_backward": 2}
    return tuple(
        sorted(
            cases,
            key=lambda case: (
                case.workload.name,
                case.implementation,
                order[case.mode],
            ),
        )
    )


def _curve_kind(case: BenchmarkCase, args) -> str:
    if args.capacity_log_points is not None:
        return "capacity_fraction"
    return case.workload.graph_parameter["curve_kind"]


def _openeq_capacity_references(paths: list[Path]) -> dict[tuple, dict]:
    references = {}
    for path in paths:
        if not path.exists():
            raise SystemExit(f"Capacity results do not exist: {path}")
        for record in read_records((path,)):
            case = record.get("case") or {}
            workload = case.get("workload") or {}
            if (
                record.get("status") != "ok"
                or case.get("implementation") != "openeq"
            ):
                continue
            graph_count = record.get("maximum_graph_count")
            if not isinstance(graph_count, int) or graph_count < 1:
                continue
            workload_name = record.get("base_workload_name") or workload.get(
                "name"
            )
            key = (
                case.get("suite_name"),
                workload_name,
                case.get("mode"),
                case.get("dtype"),
            )
            references[key] = {
                "maximum_graph_count": graph_count,
                "capacity_censored": record.get("capacity_censored", False),
            }
    return references


def _capacity_reference(
    case: BenchmarkCase,
    references: dict[tuple, dict],
) -> dict:
    key = (
        case.suite_name,
        case.workload.name,
        case.mode,
        case.dtype,
    )
    try:
        return references[key]
    except KeyError as exc:
        raise SystemExit(
            "No successful OpenEquivariance capacity exists for "
            f"{case.workload.name} {case.mode}."
        ) from exc


def _log_spaced_graph_counts(maximum_graph_count: int, points: int) -> tuple[int, ...]:
    if maximum_graph_count == 1:
        return (1,)
    counts = {
        round(maximum_graph_count ** (index / (points - 1)))
        for index in range(points)
    }
    counts.update((1, maximum_graph_count))
    return tuple(sorted(counts))


def _worker(args) -> int:
    case = BenchmarkCase.from_dict(json.loads(args.worker_case_json))
    measurement = MeasurementConfig(**json.loads(args.worker_measurement_json))
    device = torch.device(args.device)
    try:
        data = generate_repeated_workload(case, device)
        runner = prepare_runner(case, data)
        warm = runner.run()
        torch.cuda.synchronize(device)
        if not args.worker_precompile:
            warm.synchronized_scalars()
        del warm
        if args.worker_precompile:
            result = {
                "status": "success",
                "graph": data.graph_stats,
                "node_count": case.workload.node_count,
                "realized_edge_count": data.edge_index.shape[1],
                "environment": environment_fingerprint(device).to_dict(),
            }
            print(_WORKER_RESULT + json.dumps(result, sort_keys=True))
            return 0
        gc.collect()
        torch.cuda.empty_cache()
        memory = measure_memory(runner)
        timing = measure_timing(runner, measurement)
        result = {
            "status": "success",
            "timing": timing,
            "memory": memory,
            "graph": data.graph_stats,
            "node_count": case.workload.node_count,
            "realized_edge_count": data.edge_index.shape[1],
            "environment": environment_fingerprint(device).to_dict(),
        }
    except torch.cuda.OutOfMemoryError as exc:
        result = _oom_result(device, exc)
    except UnsupportedCase as exc:
        result = {
            "status": "failed",
            "failure_classification": "unsupported",
            "failure_reason": str(exc),
        }
    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            result = _oom_result(device, exc)
        else:
            result = {
                "status": "failed",
                "failure_classification": "worker_failed",
                "failure_reason": f"RuntimeError: {exc}",
            }
    except Exception as exc:
        result = {
            "status": "failed",
            "failure_classification": "worker_failed",
            "failure_reason": f"{type(exc).__name__}: {exc}",
        }
    print(_WORKER_RESULT + json.dumps(result, sort_keys=True))
    return 0


def _is_cuda_oom(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    if "out of memory" in message and (
        "cuda" in message or "cublas" in message or "cudnn" in message
    ):
        return True
    if "cublas_status_alloc_failed" in message:
        return True
    return (
        "aten::new_empty" in message
        and "api call failed" in message
    )


def _oom_result(device: torch.device, exc: Exception) -> dict:
    allocated = None
    reserved = None
    if device.type == "cuda" and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
    return {
        "status": "oom",
        "failure_classification": "gpu_oom",
        "failure_reason": f"{type(exc).__name__}: {exc}",
        "allocated_at_failure_bytes": allocated,
        "reserved_at_failure_bytes": reserved,
    }


def _worker_call(
    case: BenchmarkCase,
    *,
    device: torch.device,
    measurement: MeasurementConfig,
    timeout_seconds: float,
    precompile_only: bool = False,
) -> dict:
    precompile_args = ("--worker-precompile",) if precompile_only else ()
    process = subprocess.Popen(
        (
            sys.executable,
            "-m",
            "sobek.benchmarks.cli",
            "_curve-worker",
            "--device",
            str(device),
            "--worker-case-json",
            json.dumps(case.to_dict(), separators=(",", ":")),
            "--worker-measurement-json",
            json.dumps(measurement.to_dict(), separators=(",", ":")),
            *precompile_args,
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
        return {
            "status": "failed",
            "failure_classification": "worker_timeout",
            "failure_reason": (
                f"Worker exceeded {timeout_seconds:g} seconds."
            ),
        }
    marker_line = next(
        (line for line in reversed(stdout.splitlines()) if line.startswith(_WORKER_RESULT)),
        None,
    )
    if marker_line is None:
        return {
            "status": "failed",
            "failure_classification": "worker_failed",
            "failure_reason": (
                f"Worker exited with {process.returncode}: {stderr.strip()}"
            ),
        }
    return json.loads(marker_line[len(_WORKER_RESULT) :])


def _precompile_record(
    case: BenchmarkCase,
    *,
    value: dict,
    environment,
    config: CodegenConfig,
    completion_key: str,
) -> dict:
    record = make_record(
        case,
        environment=environment,
        status="ok",
        protocol={
            "benchmark": "compile_warmup",
            "completion_key": completion_key,
            "codegen_config": asdict(config),
            "fresh_process_per_point": True,
            "timing_skipped": True,
            "memory_skipped": True,
        },
        validation=skipped_validation_result(
            "Compile warmup executes one synchronized call without validation."
        ).to_dict(),
        execution={
            "graph": value["graph"],
            "node_count": value["node_count"],
            "realized_edge_count": value["realized_edge_count"],
        },
    )
    record["record_type"] = "compile_warmup"
    return record


def _protocol(
    *,
    measurement: MeasurementConfig,
    config: CodegenConfig,
    completion_key: str,
    attempt_count: int,
) -> dict:
    return {
        **measurement.to_dict(),
        "benchmark": "throughput_curves",
        "protocol_version": PROTOCOL_VERSION,
        "completion_key": completion_key,
        "codegen_config": asdict(config),
        "fresh_process_per_point": True,
        "memory_after_compile_warmup": True,
        "attempt_count": attempt_count,
    }


def _success_record(
    case: BenchmarkCase,
    *,
    value: dict,
    environment,
    measurement: MeasurementConfig,
    config: CodegenConfig,
    completion_key: str,
    attempt_count: int,
) -> dict:
    realized_edge_count = value["realized_edge_count"]
    protocol = _protocol(
        measurement=measurement,
        config=config,
        completion_key=completion_key,
        attempt_count=attempt_count,
    )
    record = make_record(
        case,
        environment=environment,
        status="ok",
        protocol=protocol,
        timing=value["timing"],
        memory=value["memory"],
        validation=skipped_validation_result(
            "Scaling curves use a separate graph-count-one correctness gate."
        ).to_dict(),
        execution={
            "graph": value["graph"],
            "graph_count": case.workload.graph_count,
            "node_count": value["node_count"],
            "realized_edge_count": realized_edge_count,
            "receiver_sorted_input": True,
            "sender_perm_precomputed": True,
            "M_W_bytes": value["memory"]["M_W_bytes"],
            "M_msg_bytes": value["memory"]["M_msg_bytes"],
        },
    )
    record.update(
        throughput_metrics(
            graph_count=case.workload.graph_count,
            node_count=value["node_count"],
            realized_edge_count=realized_edge_count,
            median_ms=value["timing"]["median_ms"],
        )
    )
    record.update(
        {
            "record_type": "throughput_curve_point",
            "curve_kind": case.workload.graph_parameter["curve_kind"],
            "realized_edge_count": realized_edge_count,
            "oom_confirmed": False,
            "worker_environment": value.get("environment"),
        }
    )
    return record


def _failure_record(
    case: BenchmarkCase,
    *,
    value: dict,
    status: str,
    environment,
    measurement: MeasurementConfig,
    config: CodegenConfig,
    completion_key: str,
    attempt_count: int,
    oom_confirmed: bool,
) -> dict:
    metadata = case.to_dict()["plot_metadata"]
    record = make_record(
        case,
        environment=environment,
        status=status,
        protocol=_protocol(
            measurement=measurement,
            config=config,
            completion_key=completion_key,
            attempt_count=attempt_count,
        ),
        validation=skipped_validation_result(
            "Failed scaling points cannot be numerically validated."
        ).to_dict(),
        execution={
            "graph_count": case.workload.graph_count,
            "node_count": case.workload.node_count,
            "realized_edge_count": case.workload.edge_count,
            "M_W_bytes": metadata["M_W_bytes"],
            "M_msg_bytes": metadata["M_msg_bytes"],
        },
        failure_reason=value.get("failure_reason"),
    )
    record.update(
        {
            "record_type": "throughput_curve_point",
            "curve_kind": case.workload.graph_parameter["curve_kind"],
            "realized_edge_count": case.workload.edge_count,
            "failure_classification": value.get("failure_classification"),
            "oom_confirmed": oom_confirmed,
            "allocated_at_failure_bytes": value.get(
                "allocated_at_failure_bytes"
            ),
            "reserved_at_failure_bytes": value.get(
                "reserved_at_failure_bytes"
            ),
        }
    )
    return record


def _completion_key(
    case: BenchmarkCase,
    *,
    measurement: MeasurementConfig,
    config: CodegenConfig,
) -> str:
    identity = {
        "protocol_version": PROTOCOL_VERSION,
        "case_id": case.case_id,
        "measurement": measurement.to_dict(),
        "codegen_config": asdict(config),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _parse_graph_counts(value: str) -> tuple[int, ...]:
    try:
        counts = tuple(dict.fromkeys(int(item) for item in value.split(",")))
    except ValueError as exc:
        raise SystemExit("--graph-counts must be comma-separated integers.") from exc
    if not counts or any(count <= 0 for count in counts):
        raise SystemExit("--graph-counts must contain positive integers.")
    if tuple(sorted(counts)) != counts:
        raise SystemExit("--graph-counts must be strictly increasing.")
    return counts

