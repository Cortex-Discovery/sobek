from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


GemmPrecision = Literal["ieee", "tf32"]


@dataclass(frozen=True)
class CodegenConfig:
    """User-controlled execution resources and numerical mode."""

    receiver_scratch_bytes: int = 128 * 1024 * 1024
    gemm: GemmPrecision = "ieee"

    def __post_init__(self) -> None:
        if self.receiver_scratch_bytes <= 0:
            raise ValueError("receiver_scratch_bytes must be positive.")
        if self.gemm not in ("ieee", "tf32"):
            raise ValueError("gemm must be 'ieee' or 'tf32'.")


def configure_cuda_gemm_precision(
    source: str,
    config: CodegenConfig,
) -> str:
    if config.gemm == "ieee":
        return source
    return source.replace(
        "CUBLAS_COMPUTE_32F_PEDANTIC",
        "CUBLAS_COMPUTE_32F_FAST_TF32",
    )


DEFAULT_CODEGEN_CONFIG = CodegenConfig()
