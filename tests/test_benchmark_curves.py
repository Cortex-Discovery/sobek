from __future__ import annotations

from argparse import Namespace
import json
import signal
import subprocess

import pytest

from sobek.benchmarks.protocols import curves as throughput_curve_module
from sobek.benchmarks.cases import get_suite, scale_case_graph_count
from sobek.benchmarks.measure import MeasurementConfig
from sobek.benchmarks.protocols.curves import (
    DEFAULT_DENSITY_DEGREES,
    DEFAULT_GRAPH_COUNTS,
    _capacity_reference,
    _completed_records,
    _is_cuda_oom,
    _log_spaced_graph_counts,
    _openeq_capacity_references,
    _parse_graph_counts,
    _selected_base_cases,
)
from sobek.benchmarks.cli import _parser
from sobek.benchmarks.runners import PreparedRunner


def _args(*, double_backward: bool) -> Namespace:
    return Namespace(
        implementations="sobek,openeq",
        modes="forward,backward",
        curve_kinds="both",
        workloads=None,
        double_backward=double_backward,
        suite="scaling",
    )


def test_default_scaling_grid_has_two_passes_and_three_profiles() -> None:
    cases = _selected_base_cases(_args(double_backward=False))

    assert len(cases) == 24
    assert {case.mode for case in cases} == {"forward", "backward"}
    assert len({case.workload.node_irreps for case in cases}) == 3
    assert {case.workload.graph_mode for case in cases} == {"radius"}
    assert {
        case.workload.graph_parameter["curve_kind"] for case in cases
    } == {"density", "batch"}


def test_double_backward_is_explicitly_opt_in() -> None:
    cases = _selected_base_cases(_args(double_backward=True))

    assert len(cases) == 36
    assert {case.mode for case in cases} == {
        "forward",
        "backward",
        "double_backward",
    }


def test_double_backward_can_be_the_only_requested_pass() -> None:
    args = _args(double_backward=True)
    args.modes = "double_backward"

    cases = _selected_base_cases(args)

    assert len(cases) == 12
    assert {case.mode for case in cases} == {"double_backward"}


def test_curve_compile_warmup_is_explicit() -> None:
    args = _parser().parse_args(
        ["curves", "--output", "warmup.jsonl", "--precompile-only"]
    )

    assert args.precompile_only


def test_curve_worker_recognizes_cublas_handle_allocation_oom() -> None:
    error = RuntimeError(
        "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"
    )

    assert _is_cuda_oom(error)


def test_curve_worker_timeout_escalates_to_sigkill(monkeypatch) -> None:
    waits = []
    signals = []

    class TimeoutProcess:
        pid = 123

        def communicate(self, timeout):
            raise subprocess.TimeoutExpired("curve-worker", timeout)

        def wait(self, timeout=None):
            waits.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired("curve-worker", timeout)
            return -signal.SIGKILL

    monkeypatch.setattr(
        throughput_curve_module.subprocess,
        "Popen",
        lambda *args, **kwargs: TimeoutProcess(),
    )
    monkeypatch.setattr(
        throughput_curve_module.os,
        "killpg",
        lambda pid, value: signals.append((pid, value)),
    )
    case = next(iter(get_suite("scaling")))

    result = throughput_curve_module._worker_call(
        case,
        device="cuda",
        measurement=MeasurementConfig(),
        timeout_seconds=1,
    )

    assert result["failure_classification"] == "worker_timeout"
    assert waits == [5, None]
    assert signals == [(123, signal.SIGTERM), (123, signal.SIGKILL)]


def test_curve_graph_counts_are_strictly_increasing() -> None:
    assert len(DEFAULT_GRAPH_COUNTS) == 12
    assert len(DEFAULT_DENSITY_DEGREES) == 17
    assert DEFAULT_GRAPH_COUNTS == (
        2, 3, 5, 8, 13, 23, 38, 64, 108, 181, 304, 511,
    )
    assert DEFAULT_GRAPH_COUNTS[-1] * 128 * 32 == 2_093_056
    assert DEFAULT_GRAPH_COUNTS[-1] * 128 * 32 < 2_048 * 1_023
    assert DEFAULT_DENSITY_DEGREES == (
        4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
        768, 1023,
    )
    assert _parse_graph_counts("1,2,3,4") == (1, 2, 3, 4)
    assert _parse_graph_counts(",".join(map(str, DEFAULT_GRAPH_COUNTS))) == (
        DEFAULT_GRAPH_COUNTS
    )
    assert _parse_graph_counts(",".join(map(str, DEFAULT_DENSITY_DEGREES))) == (
        DEFAULT_DENSITY_DEGREES
    )
    with pytest.raises(SystemExit, match="strictly increasing"):
        _parse_graph_counts("1,4,2")
    with pytest.raises(SystemExit, match="positive"):
        _parse_graph_counts("0,1")


def test_uvu_capacity_fraction_curves_select_all_requested_modes() -> None:
    args = _args(double_backward=False)
    args.suite = "uvu-throughput"
    args.modes = "forward,backward,double_backward"
    args.capacity_log_points = 4

    cases = _selected_base_cases(args)

    assert len(cases) == 9 * 2 * 3
    assert {case.mode for case in cases} == {
        "forward",
        "backward",
        "double_backward",
    }
    assert _log_spaced_graph_counts(1000, 4) == (1, 10, 100, 1000)
    assert _log_spaced_graph_counts(2, 4) == (1, 2)


def test_capacity_fraction_uses_base_workload_oe_capacity(tmp_path) -> None:
    base = next(
        case
        for case in get_suite("uvu-throughput")
        if case.implementation == "openeq" and case.mode == "backward"
    )
    measured = scale_case_graph_count(base, 64)
    artifact = tmp_path / "capacity.jsonl"
    artifact.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "ok",
                "base_workload_name": base.workload.name,
                "maximum_graph_count": 64,
                "capacity_censored": False,
                "case": measured.to_dict(),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    references = _openeq_capacity_references([artifact])

    assert _capacity_reference(base, references) == {
        "maximum_graph_count": 64,
        "capacity_censored": False,
    }


def test_double_backward_runner_uses_mixed_first_gradient_cotangents() -> None:
    import torch

    runner = object.__new__(PreparedRunner)
    runner.case = Namespace(implementation="sobek")
    runner.x = torch.tensor([0.7], requires_grad=True)
    runner.sh = torch.tensor([1.1], requires_grad=True)
    runner.phi = torch.tensor([-0.8], requires_grad=True)
    runner.radial_linear = torch.tensor([0.9], requires_grad=True)
    runner._forward = lambda sh, phi: (
        runner.x * sh * phi * runner.radial_linear
    )
    runner._snapshot_memory = lambda name: None

    result = runner._run_double_backward()

    assert set(result.values) == {
        "out",
        "grad_x",
        "grad_sh",
        "grad_phi",
        "grad_a",
        "grad2_x",
        "grad2_sh",
        "grad2_phi",
        "grad2_a",
    }
    assert all(torch.isfinite(value).all() for value in result.values.values())


def test_curve_resume_retries_failures_but_keeps_success_and_confirmed_oom() -> None:
    records = [
        {
            "status": "ok",
            "protocol": {"completion_key": "ok"},
        },
        {
            "status": "oom",
            "oom_confirmed": True,
            "protocol": {"completion_key": "oom"},
        },
        {
            "status": "failed",
            "protocol": {"completion_key": "failed"},
        },
        {
            "status": "oom",
            "oom_confirmed": False,
            "protocol": {"completion_key": "unconfirmed"},
        },
    ]

    completed = _completed_records(records)

    assert set(completed) == {"ok", "oom"}


def test_stable_abi_allocation_failure_is_classified_as_oom() -> None:
    error = RuntimeError(
        'torch_call_dispatcher( "aten::new_empty", "", stack.data(), '
        "TORCH_ABI_VERSION) API call failed"
    )

    assert _is_cuda_oom(error)
