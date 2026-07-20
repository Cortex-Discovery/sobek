from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import torch

from sobek.benchmarks.cases import (
    BenchmarkCase,
    get_suite,
    scale_case_graph_count,
    scale_case_radius_degree,
)
from sobek.benchmarks.workloads import WorkloadData
from sobek.benchmarks.runners import PreparedRunner, RunResult


FirstBackwardContractName = Literal[
    "fixed_geometry_first",
    "frozen_weights_force_first",
]


@dataclass(frozen=True)
class FirstBackwardContract:
    name: FirstBackwardContractName
    requested_gradients: tuple[str, ...]
    omitted_gradients: tuple[str, ...]


FIRST_BACKWARD_CONTRACTS = {
    "fixed_geometry_first": FirstBackwardContract(
        "fixed_geometry_first",
        ("grad_x", "grad_phi", "grad_a"),
        ("grad_sh",),
    ),
    "frozen_weights_force_first": FirstBackwardContract(
        "frozen_weights_force_first",
        ("grad_x", "grad_sh", "grad_phi"),
        ("grad_a",),
    ),
}


def first_backward_contract(name: str) -> FirstBackwardContract:
    try:
        return FIRST_BACKWARD_CONTRACTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown first-backward contract '{name}'.") from exc


def first_backward_specialization_cases() -> tuple[BenchmarkCase, ...]:
    cases = []
    for case in get_suite("scaling"):
        if case.implementation != "sobek" or case.mode != "backward":
            continue
        curve_kind = case.workload.graph_parameter["curve_kind"]
        if curve_kind == "density":
            case = scale_case_radius_degree(case, 128)
        elif curve_kind == "batch":
            case = scale_case_graph_count(case, 64)
        else:
            raise ValueError(f"Unknown scaling curve kind '{curve_kind}'.")
        cases.append(replace(case, suite_name="derivative-specializations"))
    return tuple(cases)


class FirstBackwardSpecializationRunner(PreparedRunner):
    def __init__(
        self,
        case: BenchmarkCase,
        data: WorkloadData,
        contract: FirstBackwardContract,
        *,
        generic: bool,
    ) -> None:
        self.contract = contract
        self.generic = generic
        super().__init__(case, data)

    def _prepare_leaves(self) -> None:
        super()._prepare_leaves()
        requested = (
            ("grad_x", "grad_sh", "grad_phi", "grad_a")
            if self.generic
            else self.contract.requested_gradients
        )
        self.x = self.x.detach().requires_grad_("grad_x" in requested)
        self.sh = self.sh.detach().requires_grad_("grad_sh" in requested)
        self.phi = self.phi.detach().requires_grad_("grad_phi" in requested)
        self.radial_linear = self.radial_linear.detach().requires_grad_(
            "grad_a" in requested
        )

    def _run_first_backward(self) -> RunResult:
        out = self._forward(self.sh, self.phi)
        requested = (
            ("grad_x", "grad_sh", "grad_phi", "grad_a")
            if self.generic
            else self.contract.requested_gradients
        )
        inputs = {
            "grad_x": self.x,
            "grad_sh": self.sh,
            "grad_phi": self.phi,
            "grad_a": self.radial_linear,
        }
        targets = tuple(inputs[name] for name in requested)
        with torch.profiler.record_function("sobek::backward"):
            gradients = torch.autograd.grad(out.square().mean(), targets)
        self._snapshot_memory("backward")
        return RunResult({"out": out, **dict(zip(requested, gradients))})


def prepare_first_backward_specialization_runner(
    case: BenchmarkCase,
    data: WorkloadData,
    contract: FirstBackwardContract,
    *,
    generic: bool,
) -> FirstBackwardSpecializationRunner:
    if case.implementation != "sobek" or case.mode != "backward":
        raise ValueError("Derivative specialization requires Sobek backward().")
    return FirstBackwardSpecializationRunner(
        case,
        data,
        contract,
        generic=generic,
    )


__all__ = [
    "FIRST_BACKWARD_CONTRACTS",
    "FirstBackwardContract",
    "FirstBackwardContractName",
    "FirstBackwardSpecializationRunner",
    "first_backward_contract",
    "first_backward_specialization_cases",
    "prepare_first_backward_specialization_runner",
]
