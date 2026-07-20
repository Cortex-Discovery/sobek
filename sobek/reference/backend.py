from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import importlib
import logging

import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)

BACKEND = "openeq"

_HAS_OPENEQ: bool | None = None
_WARNED_OPENEQ_FALLBACK = False

DEFAULT_REFERENCE_DTYPE = torch.float32


def reference_comparison_dtype() -> torch.dtype:
    """Default dtype for Sobek reference comparisons."""

    return DEFAULT_REFERENCE_DTYPE


@contextmanager
def strict_fp32_reference_mode() -> Iterator[None]:
    """Temporarily configure PyTorch for float32 reference comparisons."""

    previous_precision = _get_float32_matmul_precision()

    cuda_matmul = getattr(
        getattr(torch.backends, "cuda", None), "matmul", None
    )
    previous_cuda_tf32 = (
        cuda_matmul.allow_tf32 if cuda_matmul is not None else None
    )
    cudnn_backend = getattr(torch.backends, "cudnn", None)
    previous_cudnn_tf32 = (
        cudnn_backend.allow_tf32 if cudnn_backend is not None else None
    )

    _set_float32_matmul_precision("highest")
    if cuda_matmul is not None:
        cuda_matmul.allow_tf32 = False
    if cudnn_backend is not None:
        cudnn_backend.allow_tf32 = False

    try:
        yield
    finally:
        if previous_precision is not None:
            _set_float32_matmul_precision(previous_precision)
        if previous_cuda_tf32 is not None:
            cuda_matmul.allow_tf32 = previous_cuda_tf32
        if previous_cudnn_tf32 is not None:
            cudnn_backend.allow_tf32 = previous_cudnn_tf32


def _get_float32_matmul_precision() -> str | None:
    if not hasattr(torch, "get_float32_matmul_precision"):
        return None
    try:
        return torch.get_float32_matmul_precision()
    except RuntimeError:
        return None


def _set_float32_matmul_precision(precision: str) -> None:
    if not hasattr(torch, "set_float32_matmul_precision"):
        return
    try:
        torch.set_float32_matmul_precision(precision)
    except RuntimeError:
        return


def _is_openeq_available() -> bool:
    global _HAS_OPENEQ
    if _HAS_OPENEQ is None:
        try:
            importlib.import_module("openequivariance")
            _HAS_OPENEQ = True
        except Exception:
            _HAS_OPENEQ = False
    return _HAS_OPENEQ


def set_backend(name: str) -> None:
    if name not in ("openeq", "e3nn"):
        raise ValueError(f"Unknown equivariant backend '{name}'.")
    global BACKEND
    BACKEND = name


def get_backend() -> str:
    global _WARNED_OPENEQ_FALLBACK
    if BACKEND not in ("openeq", "e3nn"):
        raise ValueError(f"Unknown equivariant backend '{BACKEND}'.")
    if BACKEND == "openeq" and not _is_openeq_available():
        if not _WARNED_OPENEQ_FALLBACK:
            logger.warning(
                "OpenEquivariance backend requested but openequivariance is not "
                "available. Falling back to e3nn."
            )
            _WARNED_OPENEQ_FALLBACK = True
        return "e3nn"
    return BACKEND


class ConvolutionKernel(nn.Module):
    """Dispatch the materialized reference convolution to the selected backend."""

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        *,
        instructions: list[tuple] | None = None,
        deterministic: bool = True,
        kahan: bool = False,
    ) -> None:
        super().__init__()
        backend = get_backend()
        if backend == "openeq":
            from sobek.reference.openeq.tpconv import (
                OpenEquivarianceMaterializedConvolution,
            )

            implementation = OpenEquivarianceMaterializedConvolution(
                irreps_in1,
                irreps_in2,
                irreps_out,
                instructions=instructions,
                deterministic=deterministic,
                kahan=kahan,
            )
        else:
            from sobek.reference.e3nn.tpconv import (
                E3nnMaterializedConvolution,
            )

            implementation = E3nnMaterializedConvolution(
                irreps_in1,
                irreps_in2,
                irreps_out,
                instructions=instructions,
            )
        self.implementation = implementation
        self.weight_numel = implementation.weight_numel
        self._backend = backend

    def prepare_external_weight_matrix(self, weights: Tensor) -> Tensor:
        return self.implementation.prepare_external_weight_matrix(weights)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        weights: Tensor,
        *,
        sender_perm: Tensor | None = None,
        weights_prepared: bool = False,
    ) -> Tensor:
        return self.implementation(
            x,
            edge_index,
            edge_attr,
            weights,
            sender_perm=sender_perm,
            weights_prepared=weights_prepared,
        )
