"""Shared reference-input validation."""

from __future__ import annotations

from torch import Tensor


def validate_phi_inputs(
    phi: Tensor,
    radial_linear: Tensor,
    *,
    edge_count: int,
    phi_dim: int,
    weight_numel: int,
) -> None:
    if phi.ndim != 2:
        raise ValueError("phi must have shape [E, K].")
    if radial_linear.ndim != 2:
        raise ValueError("radial_linear must have shape [K, W].")
    if phi.shape != (edge_count, phi_dim):
        raise ValueError("phi shape must match [edge_count, phi_dim].")
    if radial_linear.shape != (phi_dim, weight_numel):
        raise ValueError("radial_linear shape must match [phi_dim, W].")
