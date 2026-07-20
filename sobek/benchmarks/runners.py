from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
import torch
from torch import Tensor

from sobek.benchmarks.cases import BenchmarkCase, workload_instructions
from sobek.benchmarks.workloads import WorkloadData
from sobek.nn import TPConv
from sobek.nn.tpconv.irreps import to_ir_mul, to_mul_ir
from sobek.kernels import CodegenConfig, DEFAULT_CODEGEN_CONFIG
from sobek.reference import ReferenceTPConv
from sobek.reference.backend import get_backend, set_backend
from sobek.reference.openeq import open_equivariance_available
from sobek.reference.streaming_poc import torch_tpconv


class UnsupportedCase(RuntimeError):
    pass


@dataclass
class RunResult:
    values: dict[str, Tensor]

    def synchronized_scalars(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for name, value in self.values.items():
            result[name] = value.detach().float().square().mean().sqrt().item()
        return result


class PreparedRunner:
    def __init__(self, case: BenchmarkCase, data: WorkloadData) -> None:
        self.case = case
        self.data = data
        self.reference = self._build_reference()
        self._prepare_leaves()
        self.sobek = self._build_sobek()
        self._capture_memory = False
        self.memory_snapshots: dict[str, dict[str, int]] = {}

    def _build_reference(self) -> ReferenceTPConv | None:
        implementation = _runner_implementation(self.case.implementation)
        if implementation == "codegen":
            if not self.data.x.is_cuda:
                raise UnsupportedCase("Sobek's generated kernels require CUDA.")
        if not implementation.startswith("oe_"):
            if implementation != "e3nn":
                return None
            backend = "e3nn"
        else:
            backend = "openeq"
        if backend == "openeq" and not self.data.x.is_cuda:
            raise UnsupportedCase("OpenEquivariance benchmark variants require CUDA.")
        if backend == "openeq" and not open_equivariance_available():
            raise UnsupportedCase("OpenEquivariance is not installed.")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    "(?s).*Precompiled extension shared object not found.*"
                    "falling back to JIT compilation.*"
                ),
                category=UserWarning,
            )
            previous = get_backend()
            set_backend(backend)
            try:
                reference = ReferenceTPConv(
                    self.case.workload.node_irreps,
                    self.case.workload.sh_irreps,
                    self.case.workload.out_irreps,
                    phi_dim=self.case.workload.phi_dim,
                    instructions=workload_instructions(self.case.workload),
                ).to(device=self.data.x.device, dtype=self.data.x.dtype)
                if backend == "openeq":
                    import openequivariance as oeq

                    if not oeq.BUILT_EXTENSION:
                        raise UnsupportedCase(
                            "OpenEquivariance extension is unavailable: "
                            f"{oeq.BUILT_EXTENSION_ERROR}"
                        )
            except ImportError as exc:
                raise UnsupportedCase(f"{backend} reference could not be imported.") from exc
            finally:
                set_backend(previous)
        if reference.kernel._backend != backend:
            raise UnsupportedCase(f"{backend} backend could not be activated.")
        return reference

    def _build_sobek(self) -> TPConv | None:
        if _runner_implementation(self.case.implementation) != "codegen":
            return None
        raw_config = os.environ.get("SOBEK_CODEGEN_CONFIG")
        codegen_config = (
            DEFAULT_CODEGEN_CONFIG
            if raw_config is None
            else CodegenConfig(**json.loads(raw_config))
        )
        return TPConv(
            self.case.workload.node_irreps,
            self.case.workload.sh_irreps,
            self.case.workload.out_irreps,
            phi_dim=self.case.workload.phi_dim,
            instructions=workload_instructions(self.case.workload),
            internal_weights=False,
            codegen_config=codegen_config,
            feature_layout="ir_mul",
        )

    def _prepare_leaves(self) -> None:
        mode = self.case.mode
        x = self.data.x.detach()
        if _runner_implementation(self.case.implementation) == "codegen":
            x = to_ir_mul(x, self.data.metadata.node_irreps)
        self.x = x.requires_grad_(mode != "forward")
        self.sh = self.data.sh.detach().requires_grad_(
            mode in ("backward", "double_backward")
        )
        self.phi = self.data.phi.detach().requires_grad_(
            mode in ("backward_no_sh", "backward", "double_backward")
        )
        self.radial_linear = self.data.radial_linear.detach().requires_grad_(
            mode != "forward"
        )
        if _runner_implementation(self.case.implementation) == "oe_preexpanded":
            self.preexpanded_weights = (
                self.phi.detach() @ self.radial_linear.detach()
            ).requires_grad_(mode == "backward")
        else:
            self.preexpanded_weights = None

    def canonicalize_values(self, values: dict[str, Tensor]) -> dict[str, Tensor]:
        if _runner_implementation(self.case.implementation) != "codegen":
            return values
        result = dict(values)
        if "out" in result:
            result["out"] = to_mul_ir(
                result["out"], self.data.metadata.out_irreps
            )
        for name in ("grad_x", "grad2_x"):
            if name in result:
                result[name] = to_mul_ir(
                    result[name],
                    self.data.metadata.node_irreps,
                )
        return result

    def run(self, *, capture_memory: bool = False) -> RunResult:
        self._capture_memory = capture_memory
        self.memory_snapshots = {}
        self._snapshot_memory("start")
        mode = self.case.mode
        if _runner_implementation(self.case.implementation) == "expansion_only":
            result = self._run_expansion_only()
        elif mode == "forward":
            result = RunResult({"out": self._forward(self.sh, self.phi)})
        elif mode in ("backward_no_sh", "backward"):
            result = self._run_first_backward()
        elif mode == "double_backward":
            result = self._run_double_backward()
        else:
            raise UnsupportedCase(f"Unknown benchmark mode '{mode}'.")
        self._snapshot_memory("complete")
        self._capture_memory = False
        return result

    def isolated_gradient_names(self) -> tuple[str, ...]:
        if self.case.mode not in ("backward_no_sh", "backward"):
            return ()
        if _runner_implementation(self.case.implementation) == "expansion_only":
            return ("grad_phi", "grad_a")
        if _runner_implementation(self.case.implementation) == "oe_preexpanded":
            return ("grad_x", "grad_sh", "grad_weights")
        names = ("grad_x", "grad_phi", "grad_a")
        return names if self.case.mode == "backward_no_sh" else ("grad_x", "grad_sh", *names[1:])

    def run_isolated_gradient(self, name: str) -> RunResult:
        if name not in self.isolated_gradient_names():
            raise ValueError(f"Isolated gradient '{name}' is unavailable for this case.")
        if _runner_implementation(self.case.implementation) == "expansion_only":
            weights = self.phi @ self.radial_linear
            targets = {
                "grad_phi": self.phi,
                "grad_a": self.radial_linear,
            }
            gradient = torch.autograd.grad(weights.square().mean(), targets[name])[0]
            return RunResult({name: gradient})
        x = self.x if name == "grad_x" else self.x.detach()
        sh = self.sh if name == "grad_sh" else self.sh.detach()
        phi = (
            self.phi
            if name == "grad_phi"
            else self.phi.detach()
        )
        radial_linear = (
            self.radial_linear
            if name == "grad_a"
            else self.radial_linear.detach()
        )
        out = self._forward(
            sh,
            phi,
            x=x,
            radial_linear=radial_linear,
        )
        targets = {
            "grad_x": self.x,
            "grad_sh": self.sh,
            "grad_phi": self.phi,
            "grad_a": self.radial_linear,
            "grad_weights": self.preexpanded_weights,
        }
        gradient = torch.autograd.grad(out.square().mean(), targets[name])[0]
        return RunResult({name: gradient})

    def _run_expansion_only(self) -> RunResult:
        with torch.profiler.record_function("sobek::weight_expansion"):
            weights = self.phi @ self.radial_linear
        self._snapshot_memory("weight_expansion")
        if self.case.mode == "forward":
            return RunResult({"weights": weights})
        loss = weights.square().mean()
        with torch.profiler.record_function("sobek::backward"):
            gradients = torch.autograd.grad(
                loss,
                (self.phi, self.radial_linear),
            )
        values = {
            "weights": weights,
            "grad_phi": gradients[0],
            "grad_a": gradients[1],
        }
        self._snapshot_memory("backward")
        return RunResult(values)

    def _run_first_backward(self) -> RunResult:
        out = self._forward(self.sh, self.phi)
        loss = out.square().mean()
        if _runner_implementation(self.case.implementation) == "oe_preexpanded":
            targets = (self.x, self.sh, self.preexpanded_weights)
            names = ("grad_x", "grad_sh", "grad_weights")
        else:
            targets = (self.x, self.phi, self.radial_linear)
            names = ("grad_x", "grad_phi", "grad_a")
            if self.case.mode != "backward_no_sh":
                targets = (self.x, self.sh, self.phi, self.radial_linear)
                names = ("grad_x", "grad_sh", "grad_phi", "grad_a")
        with torch.profiler.record_function("sobek::backward"):
            gradients = torch.autograd.grad(loss, targets)
        self._snapshot_memory("backward")
        return RunResult({"out": out, **dict(zip(names, gradients))})

    def _run_double_backward(self) -> RunResult:
        if _runner_implementation(self.case.implementation) in (
            "expansion_only",
            "oe_preexpanded",
        ):
            raise UnsupportedCase(
                "Double backward requires fused radial TPConv inputs."
            )
        out = self._forward(self.sh, self.phi)
        targets = (self.x, self.sh, self.phi, self.radial_linear)
        names = ("x", "sh", "phi", "a")
        loss = out.square().mean()
        with torch.profiler.record_function("sobek::backward_create_graph"):
            first = torch.autograd.grad(loss, targets, create_graph=True)
        self._snapshot_memory("backward_create_graph")
        mixed_cotangent_loss = sum(
            gradient.square().mean() for gradient in first
        )
        with torch.profiler.record_function("sobek::double_backward"):
            second = torch.autograd.grad(mixed_cotangent_loss, targets)
        self._snapshot_memory("double_backward")
        return RunResult(
            {
                "out": out,
                **{
                    f"grad_{name}": gradient
                    for name, gradient in zip(names, first)
                },
                **{
                    f"grad2_{name}": gradient
                    for name, gradient in zip(names, second)
                },
            }
        )

    def _forward(
        self,
        sh: Tensor,
        phi: Tensor,
        *,
        x: Tensor | None = None,
        radial_linear: Tensor | None = None,
    ) -> Tensor:
        x = self.x if x is None else x
        radial_linear = self.radial_linear if radial_linear is None else radial_linear
        implementation = _runner_implementation(self.case.implementation)
        if implementation == "torch":
            return torch_tpconv(
                x,
                sh,
                phi,
                radial_linear,
                self.data.edge_index,
                metadata=self.data.metadata,
            )
        if implementation == "codegen":
            assert self.sobek is not None
            with torch.profiler.record_function("sobek::forward::codegen"):
                out = self.sobek(
                    x,
                    self.data.edge_index,
                    sh,
                    phi,
                    radial_linear=radial_linear,
                    sender_perm=(
                        self.data.sender_perm
                        if self.case.workload.edge_order == "sorted"
                        else None
                    ),
                )
            self._snapshot_memory("forward")
            return out
        if self.reference is None:
            raise RuntimeError("OE implementation is missing its reference module.")
        if self.case.workload.edge_order == "sorted":
            edge_index = self.data.edge_index
            sender_perm = self.data.sender_perm
        else:
            with torch.profiler.record_function("sobek::receiver_sort"):
                sh, phi, edge_index, sender_perm = _receiver_sorted(
                    sh, phi, self.data.edge_index,
                )
        if implementation == "oe_preexpanded":
            assert self.preexpanded_weights is not None
            weights = self.preexpanded_weights
            if edge_index.data_ptr() != self.data.edge_index.data_ptr():
                original_src = self.data.edge_index[0].to(torch.int64, copy=False)
                original_dst = self.data.edge_index[1].to(torch.int64, copy=False)
                order = torch.argsort((original_dst << 32) | original_src)
                weights = weights.index_select(0, order)
            with torch.profiler.record_function("sobek::forward::oe_preexpanded"):
                out = self.reference.kernel(
                    x, edge_index, sh, weights, sender_perm=sender_perm,
                )
            self._snapshot_memory("forward")
            return out
        with torch.profiler.record_function(f"sobek::forward::{implementation}"):
            out = self.reference(
                x, sh, phi, radial_linear, edge_index,
                sender_perm=sender_perm,
            )
        self._snapshot_memory("forward")
        return out

    @staticmethod
    def _clear_grads(targets: tuple[Tensor, ...]) -> None:
        for target in targets:
            target.grad = None

    def _snapshot_memory(self, name: str) -> None:
        if not self._capture_memory or not self.data.x.is_cuda:
            return
        device = self.data.x.device
        self.memory_snapshots[name] = {
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
        }


def prepare_runner(case: BenchmarkCase, data: WorkloadData) -> PreparedRunner:
    return PreparedRunner(case, data)


def _runner_implementation(implementation: str) -> str:
    return {
        "sobek": "codegen",
        "openeq": "oe_materialized",
        "e3nn": "e3nn",
    }.get(implementation, implementation)


def _receiver_sorted(
    sh: Tensor,
    phi: Tensor,
    edge_index: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    src = edge_index[0].to(torch.int64, copy=False)
    dst = edge_index[1].to(torch.int64, copy=False)
    row_key = (dst << 32) | src
    if row_key.numel() > 1 and bool((row_key[1:] < row_key[:-1]).any()):
        order = torch.argsort(row_key)
        sh = sh.index_select(0, order)
        phi = phi.index_select(0, order)
        edge_index = edge_index.index_select(1, order)
    src = edge_index[0].to(torch.int64, copy=False)
    dst = edge_index[1].to(torch.int64, copy=False)
    sender_key = (src << 32) | dst
    sender_perm = torch.argsort(sender_key)
    return sh, phi, edge_index, sender_perm
