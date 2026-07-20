"""OpenEquivariance reference namespace with float32 comparison defaults."""

import importlib.util


def open_equivariance_available() -> bool:
    """Return whether the optional OpenEquivariance reference backend imports."""
    return importlib.util.find_spec("openequivariance") is not None


__all__ = [
    "open_equivariance_available",
]
