from __future__ import annotations

import importlib

import numpy as np
import torch
from torch import Tensor, nn


def _import_openeq():
    try:
        return importlib.import_module("openequivariance")
    except Exception as exc:  # pragma: no cover - optional runtime dependency
        raise ImportError(
            "The OpenEquivariance reference requires openequivariance."
        ) from exc


def _uvw_instructions(irreps_in1, irreps_in2, irreps_out) -> list[tuple]:
    return [
        (i_1, i_2, i_out, "uvw", True, 1.0)
        for i_1, (_, ir_1) in enumerate(irreps_in1)
        for i_2, (_, ir_2) in enumerate(irreps_in2)
        for i_out, (_, ir_out) in enumerate(irreps_out)
        if ir_out in ir_1 * ir_2
    ]


class OpenEquivarianceMaterializedConvolution(nn.Module):
    """OpenEquivariance convolution over materialized per-edge weights."""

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
        oeq = _import_openeq()
        if instructions is None:
            instructions = _uvw_instructions(irreps_in1, irreps_in2, irreps_out)
        problem = oeq.TPProblem(
            irreps_in1=irreps_in1,
            irreps_in2=irreps_in2,
            irreps_out=irreps_out,
            instructions=instructions,
            irrep_normalization="component",
            path_normalization="element",
            internal_weights=False,
            shared_weights=False,
            label="",
            irrep_dtype=np.float32,
            weight_dtype=np.float32,
        )
        self.tpconv = oeq.TensorProductConv(
            problem,
            deterministic=deterministic,
            kahan=kahan,
            torch_op=True,
            use_opaque=False,
        )
        self.weight_numel = problem.weight_numel
        weight_indices = torch.arange(self.weight_numel).reshape(1, -1)
        weight_permutation = self.tpconv.reorder_weights_from_e3nn(
            weight_indices,
            has_batch_dim=True,
        ).reshape(-1)
        self.register_buffer(
            "weight_permutation",
            weight_permutation,
            persistent=False,
        )

    def prepare_external_weight_matrix(self, weights: Tensor) -> Tensor:
        return weights.index_select(-1, self.weight_permutation)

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
        if sender_perm is None:
            raise ValueError(
                "OpenEquivariance deterministic convolution requires sender_perm."
            )
        if not weights_prepared:
            weights = self.tpconv.reorder_weights_from_e3nn(
                weights,
                has_batch_dim=True,
            )
        rows = edge_index[1]
        cols = edge_index[0]
        return self.tpconv(x, edge_attr, weights, rows, cols, sender_perm)
