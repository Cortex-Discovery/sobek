from __future__ import annotations

import importlib

from torch import Tensor, nn
from torch_geometric.utils import scatter


def _import_e3nn_o3():
    try:
        return importlib.import_module("e3nn.o3")
    except Exception as exc:  # pragma: no cover - optional runtime dependency
        raise ImportError(
            "The materialized Torch reference requires e3nn."
        ) from exc


def _uvw_instructions(irreps_in1, irreps_in2, irreps_out) -> list[tuple]:
    return [
        (i_1, i_2, i_out, "uvw", True, 1.0)
        for i_1, (_, ir_1) in enumerate(irreps_in1)
        for i_2, (_, ir_2) in enumerate(irreps_in2)
        for i_out, (_, ir_out) in enumerate(irreps_out)
        if ir_out in ir_1 * ir_2
    ]


class E3nnMaterializedConvolution(nn.Module):
    """Materialized e3nn tensor product followed by Torch scatter-add."""

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        *,
        instructions: list[tuple] | None = None,
    ) -> None:
        super().__init__()
        e3nn_o3 = _import_e3nn_o3()
        if instructions is None:
            instructions = _uvw_instructions(irreps_in1, irreps_in2, irreps_out)
        self.tp = e3nn_o3.TensorProduct(
            irreps_in1=irreps_in1,
            irreps_in2=irreps_in2,
            irreps_out=irreps_out,
            instructions=instructions,
            irrep_normalization="component",
            path_normalization="element",
            internal_weights=False,
            shared_weights=False,
        )
        self.weight_numel = self.tp.weight_numel

    def prepare_external_weight_matrix(self, weights: Tensor) -> Tensor:
        return weights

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
        del sender_perm, weights_prepared
        src, dst = edge_index
        messages = self.tp(x.index_select(0, src), edge_attr, weights)
        return scatter(messages, dst, dim=0, dim_size=x.shape[0], reduce="add")
