from __future__ import annotations

import math
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from sobek.benchmarks.runners import PreparedRunner


@dataclass(frozen=True)
class MeasurementConfig:
    warmup_iterations: int = 10
    warmup_ms: float = 100.0
    min_samples: int = 20
    max_samples: int = 100
    min_sample_ms: float = 1000.0
    measure_isolated_gradients: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def measure_timing(
    runner: PreparedRunner,
    config: MeasurementConfig,
) -> dict:
    device = runner.data.x.device
    cold_start = time.perf_counter()
    runner.run()
    _synchronize(device)
    cold_ms = (time.perf_counter() - cold_start) * 1000.0

    warmup_start = time.perf_counter()
    warmup_count = 0
    while (
        warmup_count < config.warmup_iterations
        or (time.perf_counter() - warmup_start) * 1000.0 < config.warmup_ms
    ):
        runner.run()
        warmup_count += 1
    _synchronize(device)

    samples = _collect_samples(runner.run, device, config)
    measured_ms = sum(samples)
    ordered = sorted(samples)
    result = {
        "cold_ms": cold_ms,
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "std_ms": statistics.pstdev(samples) if len(samples) > 1 else 0.0,
        "p20_ms": _quantile(ordered, 0.2),
        "p80_ms": _quantile(ordered, 0.8),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "sample_count": len(samples),
        "warmup_count": warmup_count,
        "total_sample_ms": measured_ms,
        "ns_per_edge": statistics.median(samples) * 1e6 / max(1, runner.case.workload.edge_count),
        "edges_per_second": runner.case.workload.edge_count / (statistics.median(samples) / 1000.0),
    }
    if config.measure_isolated_gradients and runner.isolated_gradient_names():
        isolated_gradients_ms = {}
        for name in runner.isolated_gradient_names():
            call = lambda name=name: runner.run_isolated_gradient(name)
            isolated_warmup_start = time.perf_counter()
            isolated_warmup_count = 0
            while (
                isolated_warmup_count < config.warmup_iterations
                or (time.perf_counter() - isolated_warmup_start) * 1000.0
                < config.warmup_ms
            ):
                call()
                isolated_warmup_count += 1
            _synchronize(device)
            isolated_gradients_ms[name] = statistics.median(
                _collect_samples(call, device, config)
            )
        result["isolated_gradients_ms"] = isolated_gradients_ms
    return result


def measure_sort(data, config: MeasurementConfig) -> float | None:
    rows = data.edge_index[1]
    if rows.numel() <= 1 or not bool((rows[1:] < rows[:-1]).any()):
        return 0.0

    def sort_edges():
        order = torch.argsort(rows, stable=True)
        data.edge_index.index_select(1, order)
        data.sh.index_select(0, order)
        data.phi.index_select(0, order)

    samples = _collect_samples(sort_edges, data.x.device, config)
    return statistics.median(samples)


def measure_memory(runner: PreparedRunner) -> dict:
    device = runner.data.x.device
    if device.type != "cuda":
        raise ValueError("CUDA memory measurement requires a CUDA case.")
    torch.cuda.synchronize(device)
    before_allocated = torch.cuda.memory_allocated(device)
    before_reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    result = runner.run(capture_memory=True)
    result.synchronized_scalars()
    torch.cuda.synchronize(device)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    after_allocated = torch.cuda.memory_allocated(device)
    after_reserved = torch.cuda.memory_reserved(device)
    edge_count = runner.data.edge_index.shape[1]
    materialized_weights = (
        edge_count
        * runner.data.metadata.weight_numel
        * runner.data.x.element_size()
    )
    materialized_messages = (
        edge_count
        * runner.data.metadata.out_irreps.dim
        * runner.data.x.element_size()
    )
    return {
        "before_allocated_bytes": before_allocated,
        "before_reserved_bytes": before_reserved,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "after_allocated_bytes": after_allocated,
        "after_reserved_bytes": after_reserved,
        "incremental_peak_allocated_bytes": peak_allocated - before_allocated,
        "incremental_peak_reserved_bytes": peak_reserved - before_reserved,
        "M_W_bytes": materialized_weights,
        "M_msg_bytes": materialized_messages,
        "theoretical_edge_weights_bytes": materialized_weights,
        "component_snapshots": runner.memory_snapshots,
    }


def profile_torch(runner: PreparedRunner, output: Path | str) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if runner.data.x.is_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profiler:
        with torch.profiler.record_function(
            f"sobek::{runner.case.implementation}::{runner.case.mode}"
        ):
            runner.run()
        _synchronize(runner.data.x.device)
    profiler.export_chrome_trace(str(output))
    cuda_kernel_names = sorted(
        {
            event.name
            for event in profiler.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        }
    )
    generated_kernel_names = [
        name
        for name in cuda_kernel_names
        if "sobek_codegen" in name or name.endswith("_kernel")
    ]
    summary = {
        "case_id": runner.case.case_id,
        "cuda_kernel_launch_count": sum(
            1
            for event in profiler.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ),
        "cuda_kernel_names": cuda_kernel_names,
        "generated_cuda_kernel_count": len(generated_kernel_names),
        "generated_cuda_kernel_names": generated_kernel_names,
    }
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output


def _collect_samples(callable_, device: torch.device, config: MeasurementConfig) -> list[float]:
    samples: list[float] = []
    measured_ms = 0.0
    while len(samples) < config.max_samples and (
        len(samples) < config.min_samples or measured_ms < config.min_sample_ms
    ):
        sample = _measure_once(callable_, device)
        samples.append(sample)
        measured_ms += sample
    return samples


def _measure_once(callable_, device: torch.device) -> float:
    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        callable_()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)
    start_time = time.perf_counter()
    callable_()
    return (time.perf_counter() - start_time) * 1000.0


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _quantile(ordered: list[float], quantile: float) -> float:
    index = (len(ordered) - 1) * quantile
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    weight = index - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight
