"""Reference implementations used to validate Sobek kernels."""

from .openeq import open_equivariance_available
from .backend import (
    DEFAULT_REFERENCE_DTYPE,
    reference_comparison_dtype,
    strict_fp32_reference_mode,
)
from .tpconv import ReferenceTPConv

__all__ = [
    "DEFAULT_REFERENCE_DTYPE",
    "ReferenceTPConv",
    "open_equivariance_available",
    "reference_comparison_dtype",
    "strict_fp32_reference_mode",
]
