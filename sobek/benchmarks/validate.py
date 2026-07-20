from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from sobek.benchmarks.cases import BenchmarkCase
from sobek.benchmarks.workloads import generate_workload
from sobek.benchmarks.runners import UnsupportedCase, prepare_runner
from sobek.reference import strict_fp32_reference_mode


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    reference: str
    max_abs_error: float
    max_rel_error: float
    rms_error: float
    compared_values: tuple[str, ...]
    tolerance: tuple[float, float] = (5e-4, 5e-4)
    deterministic: bool = True
    unsupported: bool = False
    reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reference": self.reference,
            "max_abs_error": self.max_abs_error,
            "max_rel_error": self.max_rel_error,
            "rms_error": self.rms_error,
            "compared_values": list(self.compared_values),
            "tolerance": list(self.tolerance),
            "deterministic": self.deterministic,
            "unsupported": self.unsupported,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, value: dict) -> "ValidationResult":
        return cls(
            **{
                **value,
                "max_rel_error": value.get("max_rel_error", 0.0),
                "compared_values": tuple(value["compared_values"]),
                "tolerance": tuple(value.get("tolerance", (5e-4, 5e-4))),
            }
        )


def validate_case(
    case: BenchmarkCase,
    device: torch.device | str,
    *,
    reference: str = "peer",
) -> ValidationResult:
    if case.dtype != "float32":
        return skipped_validation_result(
            f"{case.dtype} benchmark cases are no-error coverage only."
        )
    if case.implementation == "expansion_only":
        return ValidationResult(True, "analytic", 0.0, 0.0, 0.0, ("weights",))
    if reference == "peer" and case.implementation in ("openeq", "sobek"):
        return _validate_peer_pair(case, device)
    if reference == "torch":
        reference_implementation = "torch"
    elif reference != "peer":
        raise ValueError(f"Unknown validation reference '{reference}'.")
    elif case.implementation in ("oe_preexpanded", "openeq", "oe_materialized"):
        reference_implementation = "sobek"
    elif case.implementation == "sobek":
        reference_implementation = "openeq"
    else:
        reference_implementation = "torch"
    reference_case = replace(case, implementation=reference_implementation)
    try:
        with strict_fp32_reference_mode():
            actual_runner = prepare_runner(case, generate_workload(case, device))
            expected_runner = prepare_runner(
                reference_case,
                generate_workload(reference_case, device),
            )
            actual = actual_runner.canonicalize_values(actual_runner.run().values)
            repeated = actual_runner.canonicalize_values(
                actual_runner.run().values
            )
            expected = expected_runner.canonicalize_values(
                expected_runner.run().values
            )
    except UnsupportedCase as exc:
        return ValidationResult(
            False,
            reference_implementation,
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
            reference_implementation,
            0.0,
            0.0,
            0.0,
            (),
            reason=f"Validation execution failed: {type(exc).__name__}: {exc}",
        )

    return _compare_results(
        case,
        actual,
        repeated,
        expected,
        None,
        reference_implementation,
    )


def _validate_peer_pair(
    case: BenchmarkCase,
    device: torch.device | str,
) -> ValidationResult:
    oe_case = replace(case, implementation="openeq")
    sobek_case = replace(case, implementation="sobek")
    try:
        with strict_fp32_reference_mode():
            oe_runner = prepare_runner(oe_case, generate_workload(oe_case, device))
            sobek_runner = prepare_runner(
                sobek_case,
                generate_workload(sobek_case, device),
            )
            oe = oe_runner.canonicalize_values(oe_runner.run().values)
            oe_repeated = oe_runner.canonicalize_values(
                oe_runner.run().values
            )
            sobek = sobek_runner.canonicalize_values(sobek_runner.run().values)
            sobek_repeated = sobek_runner.canonicalize_values(
                sobek_runner.run().values
            )
    except UnsupportedCase as exc:
        return ValidationResult(
            False,
            "openeq_sobek_peer",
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
            "openeq_sobek_peer",
            0.0,
            0.0,
            0.0,
            (),
            reason=f"Validation execution failed: {type(exc).__name__}: {exc}",
        )
    return _compare_results(
        case,
        oe,
        oe_repeated,
        sobek,
        sobek_repeated,
        "openeq_sobek_peer",
    )


def skipped_validation_result(reason: str) -> ValidationResult:
    return ValidationResult(
        True,
        "skipped",
        0.0,
        0.0,
        0.0,
        (),
        reason=reason,
    )


def compare_cpu_results(
    case: BenchmarkCase,
    actual: dict,
    expected: dict,
    reference: str,
) -> ValidationResult:
    return _compare_results(
        case,
        actual,
        actual,
        expected,
        None,
        reference,
    )


def _compare_results(
    case: BenchmarkCase,
    actual: dict,
    repeated: dict,
    expected: dict,
    expected_repeated: dict | None,
    reference: str,
) -> ValidationResult:
    names = tuple(sorted(actual.keys() & expected.keys()))
    if not names:
        return ValidationResult(
            False,
            reference,
            0.0,
            0.0,
            0.0,
            (),
            reason="No common outputs were available for validation.",
        )
    max_abs = 0.0
    max_rel = 0.0
    square_error = 0.0
    element_count = 0
    for name in names:
        difference = (actual[name].detach().float() - expected[name].detach().float()).abs()
        if difference.numel():
            max_abs = max(max_abs, difference.max().item())
            denominator = expected[name].detach().float().abs().clamp_min(1e-12)
            max_rel = max(max_rel, (difference / denominator).max().item())
            square_error += difference.square().sum().item()
            element_count += difference.numel()
    rms = (square_error / max(1, element_count)) ** 0.5
    tolerance = validation_tolerance(case)
    reference_close = all(
        torch.allclose(
            actual[name].detach().float(),
            expected[name].detach().float(),
            rtol=tolerance[0],
            atol=tolerance[1],
        )
        for name in names
    )
    actual_repeat_close = all(
        torch.allclose(
            actual[name].detach().float(),
            repeated[name].detach().float(),
            rtol=tolerance[0],
            atol=tolerance[1],
        )
        for name in names
    )
    expected_repeat_close = True
    deterministic = all(torch.equal(actual[name], repeated[name]) for name in names)
    if expected_repeated is not None:
        expected_repeat_close = all(
            torch.allclose(
                expected[name].detach().float(),
                expected_repeated[name].detach().float(),
                rtol=tolerance[0],
                atol=tolerance[1],
            )
            for name in names
        )
        deterministic = deterministic and all(
            torch.equal(expected[name], expected_repeated[name]) for name in names
        )
    passed = reference_close and actual_repeat_close and expected_repeat_close
    return ValidationResult(
        passed,
        reference,
        max_abs,
        max_rel,
        rms,
        names,
        tolerance,
        deterministic,
        False,
        None if passed else (
            "Repeated execution exceeded tolerance."
            if not actual_repeat_close or not expected_repeat_close
            else "Output or derivative tolerance was exceeded."
        ),
    )


def validation_tolerance(case: BenchmarkCase) -> tuple[float, float]:
    workload = case.workload
    average_degree = workload.edge_count / workload.node_count
    if workload.edge_count >= 32_768 or average_degree >= 32:
        return (2e-3, 2e-2)
    return (5e-4, 1e-3)
