from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from sobek.benchmarks.protocols import execution as benchmark_cli
from sobek.benchmarks.reporting.artifacts import EnvironmentFingerprint
from sobek.benchmarks.cases import get_suite, scale_case_graph_count
from sobek.benchmarks.protocols.execution import (
    _capacity_record_fields,
    _is_cuda_oom,
    _matched_openeq_capacity,
    _matched_openeq_graph_count,
    _openeq_capacity,
    _record_oe_throughput_capacity,
    _throughput_oe_capacity_key,
    _throughput_protocol,
)
from sobek.benchmarks.cli import _parser
from sobek.benchmarks.measure import MeasurementConfig
from sobek.benchmarks.capacity import (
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
from sobek.kernels import DEFAULT_CODEGEN_CONFIG


def _case():
    return next(
        case
        for case in get_suite("throughput")
        if case.implementation == "sobek" and case.mode == "forward"
    )


def _environment() -> EnvironmentFingerprint:
    return EnvironmentFingerprint(
        git_commit="abc123",
        git_dirty=False,
        python="3.12",
        os="test",
        cpu="cpu",
        torch="2.8.0",
        cuda="12.8",
        driver="570",
        cgen="2025.1",
        openequivariance="0.6.8",
        gpu_name="Test GPU",
        gpu_uuid="GPU-1",
        compute_capability="12.0",
    )


def _result(
    maximum: int = 4,
    *,
    oom: int | None = 5,
    confirmations: int = 2,
    censored: bool = False,
) -> CapacitySearchResult:
    return CapacitySearchResult(
        maximum_graph_count=maximum,
        largest_successful_probe=maximum,
        smallest_oom_graph_count=oom,
        censored=censored,
        confirmation_count=confirmations,
        search_trace=(),
    )


def _cache_entry(**kwargs) -> dict:
    return capacity_cache_entry(
        identity={"test": True},
        result=_result(**kwargs),
        environment={"gpu_name": "Test GPU"},
        timestamp_utc="2026-07-10T00:00:00+00:00",
    )
