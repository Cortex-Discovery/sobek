from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from importlib import metadata
from pathlib import Path
import shutil
from typing import Iterable

import torch

from sobek.benchmarks.cases import BenchmarkCase

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EnvironmentFingerprint:
    git_commit: str | None
    git_dirty: bool | None
    python: str
    os: str
    cpu: str
    torch: str
    cuda: str | None
    driver: str | None
    cgen: str | None
    openequivariance: str | None
    gpu_name: str | None
    gpu_uuid: str | None
    compute_capability: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def environment_fingerprint(device: torch.device | str) -> EnvironmentFingerprint:
    device = torch.device(device)
    git_commit = _git_output("rev-parse", "HEAD")
    dirty_output = _git_output("status", "--porcelain")
    gpu_name = None
    gpu_uuid = None
    compute_capability = None
    driver = None
    if device.type == "cuda" and torch.cuda.is_available():
        index = torch.cuda.current_device() if device.index is None else device.index
        properties = torch.cuda.get_device_properties(index)
        gpu_name = properties.name
        gpu_uuid = getattr(properties, "uuid", None)
        compute_capability = f"{properties.major}.{properties.minor}"
        driver = str(torch._C._cuda_getDriverVersion()) if hasattr(torch._C, "_cuda_getDriverVersion") else None
    return EnvironmentFingerprint(
        git_commit=git_commit,
        git_dirty=None if dirty_output is None else bool(dirty_output),
        python=sys.version.split()[0],
        os=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        driver=driver,
        cgen=_package_version("cgen"),
        openequivariance=_package_version("openequivariance"),
        gpu_name=gpu_name,
        gpu_uuid=str(gpu_uuid) if gpu_uuid is not None else None,
        compute_capability=compute_capability,
    )


def make_record(
    case: BenchmarkCase,
    *,
    environment: EnvironmentFingerprint,
    status: str,
    protocol: dict,
    timing: dict | None = None,
    memory: dict | None = None,
    validation: dict | None = None,
    execution: dict | None = None,
    failure_reason: str | None = None,
) -> dict:
    plot_metadata = case.to_dict().get("plot_metadata", {})
    timing = timing or {}
    memory = memory or {}
    validation = validation or {}
    execution = execution or {}
    graph = execution.get("graph", {})
    environment_value = environment.to_dict()
    environment_value["cuda_toolchain"] = cuda_toolchain_fingerprint()
    record = {
        "schema_version": SCHEMA_VERSION,
        "case_id": case.case_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "case": case.to_dict(),
        "environment": environment_value,
        "status": status,
        "protocol": protocol,
        "timing": timing or None,
        "memory": memory or None,
        "validation": validation or None,
        "execution": execution,
        "failure_reason": failure_reason,
    }
    record.update(plot_metadata)
    record.update(graph)
    if "M_W_bytes" in execution:
        record["M_W_bytes"] = execution["M_W_bytes"]
    if "M_msg_bytes" in execution:
        record["M_msg_bytes"] = execution["M_msg_bytes"]
    materializes_edge_weights = case.implementation in {
        "e3nn",
        "openeq",
        "oe_materialized",
        "oe_preexpanded",
        "expansion_only",
    }
    edge_weight_workspace_bytes = (
        record.get("M_W_bytes") if materializes_edge_weights else 0
    )
    record.update(
        {
            "materializes_edge_weights": materializes_edge_weights,
            "edge_weight_workspace_bytes": edge_weight_workspace_bytes,
            "runtime_ms_median": timing.get("median_ms"),
            "runtime_ms_mean": timing.get("mean_ms"),
            "runtime_ms_std": timing.get("std_ms"),
            "runtime_ms_min": timing.get("min_ms"),
            "runtime_ms_max": timing.get("max_ms"),
            "num_warmup": timing.get("warmup_count"),
            "num_samples": timing.get("sample_count"),
            "peak_allocated_bytes": memory.get("peak_allocated_bytes"),
            "peak_reserved_bytes": memory.get("peak_reserved_bytes"),
            "correctness_max_abs": validation.get("max_abs_error"),
            "correctness_max_rel": validation.get("max_rel_error"),
            "correctness_rms": validation.get("rms_error"),
            "correctness_passed": validation.get("passed"),
            "oom_message": failure_reason if status == "oom" else None,
            "compile_time_ms": timing.get("cold_ms"),
            "sobek_codegen_config": protocol.get("codegen_config")
            if case.implementation == "sobek"
            else None,
        }
    )
    return record


@lru_cache(maxsize=1)
def cuda_toolchain_fingerprint() -> dict:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc_path = _cuda_tool_path(cuda_home, "nvcc")
    ptxas_path = _cuda_tool_path(cuda_home, "ptxas")
    return {
        "cuda_home": cuda_home,
        "nvcc_path": nvcc_path,
        "nvcc_version": _tool_version(nvcc_path),
        "ptxas_path": ptxas_path,
        "ptxas_version": _tool_version(ptxas_path),
        "experiment_cuda_flags": os.environ.get(
            "SOBEK_CODEGEN_EXPERIMENT_CUDA_FLAGS"
        ),
        "experiment_smem_spilling": os.environ.get(
            "SOBEK_CODEGEN_EXPERIMENT_SMEM_SPILLING"
        ),
    }


def _cuda_tool_path(cuda_home: str | None, name: str) -> str | None:
    if cuda_home is not None:
        candidate = Path(cuda_home) / "bin" / name
        if candidate.is_file():
            return str(candidate.resolve())
    return shutil.which(name)


def _tool_version(path: str | None) -> str | None:
    if path is None:
        return None
    try:
        result = subprocess.run(
            (path, "--version"),
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or result.stderr.strip() or None


def append_record(path: Path | str, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_records(paths: Iterable[Path | str]) -> list[dict]:
    records: list[dict] = []
    for raw_path in paths:
        with Path(raw_path).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    if record.get("schema_version") != SCHEMA_VERSION:
                        raise ValueError("Unsupported benchmark artifact schema version.")
                    records.append(record)
    return records


def _git_output(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ("git", *args),
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip()


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
