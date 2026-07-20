from __future__ import annotations

import pytest
import torch

from sobek.nn import TPConv


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("rotation_seed", (1801, 1802))
@pytest.mark.parametrize(
    ("irreps_in", "irreps_sh", "irreps_out", "phi_dim"),
    (
        pytest.param(
            "2x0e + 1x1o",
            "1x0e + 1x1o",
            "1x0e + 2x1o + 1x2e",
            1,
            id="l1-unequal-io-k1",
        ),
        pytest.param(
            "2x0e + 1x1o + 1x2e",
            "1x0e + 1x1o + 1x2e",
            "1x0e + 2x1o + 1x2e",
            5,
            id="l2-unequal-io-k5",
        ),
        pytest.param(
            "1x0e + 1x1o + 1x2e + 1x3o + 1x4e",
            "1x0e + 1x1o + 1x2e + 1x3o + 1x4e",
            "2x0e + 1x1o + 1x2e + 1x3o + 1x4e",
            1,
            id="l4-unequal-io-k1",
        ),
    ),
)
def test_cuda_tpconv_is_equivariant_under_graph_rotation(
    irreps_in: str,
    irreps_sh: str,
    irreps_out: str,
    phi_dim: int,
    rotation_seed: int,
) -> None:
    from e3nn import o3

    torch.manual_seed(rotation_seed)
    module = TPConv(
        irreps_in,
        irreps_sh,
        irreps_out,
        phi_dim=phi_dim,
        internal_weights=False,
        feature_layout="mul_ir",
    )
    edge_index = torch.tensor(
        (
            (0, 1, 2, 3, 0, 2, 4, 1),
            (1, 2, 3, 4, 3, 0, 1, 4),
        ),
        device="cuda",
    )
    positions = torch.randn(5, 3, device="cuda")
    vectors = positions.index_select(0, edge_index[0]) - positions.index_select(
        0, edge_index[1]
    )
    x = torch.randn(5, module.problem.node_irreps.dim, device="cuda")
    phi = torch.randn(8, phi_dim, device="cuda")
    radial_linear = torch.randn(phi_dim, module.weight_numel, device="cuda")
    sh = o3.spherical_harmonics(
        irreps_sh,
        vectors,
        normalize=True,
        normalization="component",
    )

    rotation = o3.rand_matrix()
    input_rotation = o3.Irreps(irreps_in).D_from_matrix(rotation)
    output_rotation = o3.Irreps(irreps_out).D_from_matrix(rotation)
    rotation = rotation.to(device="cuda", dtype=x.dtype)
    input_rotation = input_rotation.to(device="cuda", dtype=x.dtype)
    output_rotation = output_rotation.to(device="cuda", dtype=x.dtype)
    rotated_positions = positions @ rotation.T
    rotated_vectors = rotated_positions.index_select(
        0, edge_index[0]
    ) - rotated_positions.index_select(0, edge_index[1])
    rotated_sh = o3.spherical_harmonics(
        irreps_sh,
        rotated_vectors,
        normalize=True,
        normalization="component",
    )

    out = module(x, edge_index, sh, phi, radial_linear=radial_linear)
    rotated_out = module(
        x @ input_rotation.T,
        edge_index,
        rotated_sh,
        phi,
        radial_linear=radial_linear,
    )

    torch.testing.assert_close(
        rotated_out,
        out @ output_rotation.T,
        rtol=1.5e-3,
        atol=1.5e-3,
    )
