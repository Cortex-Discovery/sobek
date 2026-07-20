from __future__ import annotations

from e3nn.o3 import Irreps
from torch import Tensor, nn

from sobek.reference.backend import ConvolutionKernel
from sobek.reference._validation import validate_phi_inputs

from sobek.nn.tpconv.tpconvproblem import TPConvProblem


class ReferenceTPConv(nn.Module):
    """Materialized reference operator used for correctness checks."""

    def __init__(
        self,
        node_irreps: str | Irreps,
        sh_irreps: str | Irreps,
        out_irreps: str | Irreps,
        *,
        phi_dim: int,
        instructions: list[tuple] | None = None,
        deterministic: bool = True,
        kahan: bool = False,
    ) -> None:
        super().__init__()
        if not deterministic:
            raise ValueError("Sobek Phase 1 reference expects deterministic=True.")
        if kahan:
            raise ValueError("Sobek Phase 1 reference expects kahan=False.")

        self.kernel = ConvolutionKernel(
            Irreps(node_irreps),
            Irreps(sh_irreps),
            Irreps(out_irreps),
            instructions=instructions,
            deterministic=True,
            kahan=False,
        )
        self.metadata = TPConvProblem.from_specs(
            node_irreps,
            sh_irreps,
            out_irreps,
            phi_dim=phi_dim,
            weight_numel=self.kernel.weight_numel,
            instructions=instructions,
        )

    @property
    def weight_numel(self) -> int:
        return self.metadata.weight_numel

    def expand_weights(self, phi: Tensor, radial_linear: Tensor) -> Tensor:
        validate_phi_inputs(
            phi,
            radial_linear,
            edge_count=phi.shape[0],
            phi_dim=self.metadata.phi_dim,
            weight_numel=self.metadata.weight_numel,
        )
        return phi @ radial_linear

    def forward(
        self,
        x: Tensor,
        sh: Tensor,
        phi: Tensor,
        radial_linear: Tensor,
        edge_index: Tensor,
        *,
        sender_perm: Tensor | None = None,
    ) -> Tensor:
        validate_phi_inputs(
            phi,
            radial_linear,
            edge_count=edge_index.shape[1],
            phi_dim=self.metadata.phi_dim,
            weight_numel=self.metadata.weight_numel,
        )
        prepared_radial_linear = self.kernel.prepare_external_weight_matrix(
            radial_linear
        )
        weights = phi @ prepared_radial_linear
        return self.kernel(
            x,
            edge_index,
            sh,
            weights,
            sender_perm=sender_perm,
            weights_prepared=True,
        )
