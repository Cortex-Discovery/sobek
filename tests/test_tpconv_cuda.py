from __future__ import annotations

from _tpconv_test_support import (
    CodegenConfig,
    ReferenceTPConv,
    TPConv,
    TPConvGraph,
    e3nn_backend_for_reference_tests,
    pytest,
    torch,
    torch_tpconv,
)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("irreps_in", "irreps_sh", "irreps_out", "phi_dim"),
    (
        pytest.param(
            "2x0e + 1x1o",
            "1x0e + 1x1o",
            "1x0e + 2x1o + 1x2e",
            1,
            id="k1-unequal-io",
        ),
        pytest.param(
            "16x0e + 32x1o + 64x2e",
            "1x0e + 1x1o + 1x2e",
            "16x0e + 32x1o + 64x2e",
            17,
            id="k17-increasing-multiplicity",
        ),
        pytest.param(
            "2x0e + 1x1o",
            "1x0e + 1x1o",
            "1x0e + 2x1o + 1x2e",
            128,
            id="k128-unequal-io",
        ),
        pytest.param(
            "1x0e + 1x1o + 1x2e + 1x3o + 1x4e",
            "1x0e + 1x1o + 1x2e + 1x3o + 1x4e",
            "2x0e + 1x1o + 1x2e + 1x3o + 1x4e",
            1,
            id="l4-unequal-io",
        ),
    ),
)
def test_cuda_outside_publication_envelope_matches_torch_reference(
    irreps_in: str,
    irreps_sh: str,
    irreps_out: str,
    phi_dim: int,
) -> None:
    torch.manual_seed(1701 + phi_dim)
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
    base = (
        torch.randn(5, module.problem.node_irreps.dim, device="cuda"),
        torch.randn(8, module.problem.sh_irreps.dim, device="cuda"),
        torch.randn(8, phi_dim, device="cuda"),
        torch.randn(phi_dim, module.weight_numel, device="cuda"),
    )
    grad_out = torch.randn(5, module.problem.out_irreps.dim, device="cuda")

    def run(operator: str) -> tuple[torch.Tensor, ...]:
        inputs = tuple(value.detach().clone().requires_grad_() for value in base)
        if operator == "sobek":
            out = module(
                inputs[0],
                edge_index,
                inputs[1],
                inputs[2],
                radial_linear=inputs[3],
            )
        else:
            out = torch_tpconv(
                *inputs,
                edge_index,
                metadata=module.problem,
            )
        return out, *torch.autograd.grad(out, inputs, grad_out)

    actual = run("sobek")
    expected = run("torch")
    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(
            actual_value,
            expected_value,
            rtol=1.5e-3,
            atol=1.5e-3,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("include_sh", (False, True))
def test_cuda_tpconv_matches_reference_forward_and_backward(
    include_sh: bool,
) -> None:
    torch.manual_seed(14)
    specs = (
        "2x0e + 1x1o",
        "1x0e + 1x1o",
        "3x0e + 2x1o + 1x2e",
    )
    reference = ReferenceTPConv(*specs, phi_dim=3).to(device="cuda")
    module = TPConv(
        *specs,
        phi_dim=3,
        internal_weights=False,
        feature_layout="mul_ir",
    )
    edge_index = torch.tensor(
        [[0, 1, 2, 0, 2], [2, 0, 1, 1, 0]],
        dtype=torch.long,
        device="cuda",
    )
    graph = TPConvGraph(edge_index, num_nodes=3)
    values = (
        torch.randn(3, reference.metadata.node_irreps.dim, device="cuda"),
        torch.randn(5, reference.metadata.sh_irreps.dim, device="cuda"),
        torch.randn(5, 3, device="cuda"),
        torch.randn(3, reference.weight_numel, device="cuda"),
    )
    actual_inputs = tuple(
        value.detach().clone().requires_grad_(include_sh or index != 1)
        for index, value in enumerate(values)
    )
    expected_inputs = tuple(
        value.detach().clone().requires_grad_(include_sh or index != 1)
        for index, value in enumerate(values)
    )
    actual = module(
        actual_inputs[0],
        graph,
        actual_inputs[1],
        actual_inputs[2],
        radial_linear=actual_inputs[3],
    )
    expected = reference(*expected_inputs, edge_index)
    actual_targets = (
        actual_inputs
        if include_sh
        else (actual_inputs[0], actual_inputs[2], actual_inputs[3])
    )
    expected_targets = (
        expected_inputs
        if include_sh
        else (expected_inputs[0], expected_inputs[2], expected_inputs[3])
    )
    grad_out = torch.randn_like(actual)

    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    actual_grads = torch.autograd.grad(actual, actual_targets, grad_out)
    expected_grads = torch.autograd.grad(expected, expected_targets, grad_out)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(
            actual_grad, expected_grad, rtol=4e-4, atol=4e-4
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_staged_source_m_in_switch_matches_reference() -> None:
    torch.manual_seed(247)
    irreps = "4x0e + 4x1o + 4x2e"
    sh_irreps = "1x0e + 1x1o + 1x2e"
    reference = ReferenceTPConv(
        irreps, sh_irreps, irreps, phi_dim=16
    ).to(device="cuda")
    module = TPConv(
        irreps,
        sh_irreps,
        irreps,
        phi_dim=16,
        internal_weights=False,
        codegen_config=CodegenConfig(receiver_scratch_bytes=1),
        feature_layout="mul_ir",
    )
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 0, 2], [1, 2, 3, 0, 3, 1]],
        dtype=torch.long,
        device="cuda",
    )
    values = (
        torch.randn(4, reference.metadata.node_irreps.dim, device="cuda"),
        torch.randn(6, reference.metadata.sh_irreps.dim, device="cuda"),
        torch.randn(6, 16, device="cuda"),
        torch.randn(16, reference.weight_numel, device="cuda"),
    )
    actual_inputs = tuple(
        value.detach().clone().requires_grad_() for value in values
    )
    expected_inputs = tuple(
        value.detach().clone().requires_grad_() for value in values
    )
    actual = module(
        actual_inputs[0],
        edge_index,
        actual_inputs[1],
        actual_inputs[2],
        radial_linear=actual_inputs[3],
    )
    expected = reference(*expected_inputs, edge_index)
    grad_out = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, actual_inputs, grad_out)
    expected_grads = torch.autograd.grad(expected, expected_inputs, grad_out)

    torch.testing.assert_close(actual, expected, rtol=4e-4, atol=4e-4)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(
            actual_grad, expected_grad, rtol=8e-4, atol=8e-4
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("irreps", "include_sh"),
    (
        pytest.param(
            "32x0e + 32x1o + 32x2e + 32x3o", True, id="balanced"
        ),
        pytest.param(
            "16x0e + 16x1o + 8x2e + 4x3o", True, id="tapered"
        ),
        pytest.param(
            "16x0e + 16x1o + 8x2e + 4x3o", False, id="tapered-fixed-sh"
        ),
    ),
)
def test_cuda_l3_subwarp_matches_reference(
    irreps: str,
    include_sh: bool,
) -> None:
    torch.manual_seed(239)
    specs = (
        irreps,
        "1x0e + 1x1o + 1x2e + 1x3o",
        irreps,
    )
    reference = ReferenceTPConv(*specs, phi_dim=16).to(device="cuda")
    module = TPConv(
        *specs,
        phi_dim=16,
        internal_weights=False,
        codegen_config=CodegenConfig(receiver_scratch_bytes=1024 * 1024),
        feature_layout="mul_ir",
    )
    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 0, 2, 4, 1, 3, 5],
            [1, 2, 3, 4, 5, 0, 3, 5, 1, 4, 0, 2],
        ],
        dtype=torch.long,
        device="cuda",
    )
    values = (
        torch.randn(6, reference.metadata.node_irreps.dim, device="cuda"),
        torch.randn(12, reference.metadata.sh_irreps.dim, device="cuda"),
        torch.randn(12, 16, device="cuda"),
        torch.randn(16, reference.weight_numel, device="cuda"),
    )
    actual_inputs = tuple(
        value.detach().clone().requires_grad_(include_sh or index != 1)
        for index, value in enumerate(values)
    )
    expected_inputs = tuple(
        value.detach().clone().requires_grad_(include_sh or index != 1)
        for index, value in enumerate(values)
    )
    actual = module(
        actual_inputs[0],
        edge_index,
        actual_inputs[1],
        actual_inputs[2],
        radial_linear=actual_inputs[3],
    )
    expected = reference(*expected_inputs, edge_index)
    grad_out = torch.randn_like(actual)
    actual_targets = (
        actual_inputs
        if include_sh
        else (actual_inputs[0], actual_inputs[2], actual_inputs[3])
    )
    expected_targets = (
        expected_inputs
        if include_sh
        else (expected_inputs[0], expected_inputs[2], expected_inputs[3])
    )
    actual_grads = torch.autograd.grad(actual, actual_targets, grad_out)
    expected_grads = torch.autograd.grad(expected, expected_targets, grad_out)

    torch.testing.assert_close(actual, expected, rtol=4e-4, atol=4e-4)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(
            actual_grad, expected_grad, rtol=8e-4, atol=8e-4
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_l3_radial_only_backward_matches_reference() -> None:
    torch.manual_seed(246)
    irreps = "4x0e + 4x1o + 4x2e + 4x3o"
    sh_irreps = "1x0e + 1x1o + 1x2e + 1x3o"
    reference = ReferenceTPConv(
        irreps, sh_irreps, irreps, phi_dim=16
    ).to(device="cuda")
    module = TPConv(
        irreps,
        sh_irreps,
        irreps,
        phi_dim=16,
        internal_weights=False,
        codegen_config=CodegenConfig(receiver_scratch_bytes=1024 * 1024),
        feature_layout="mul_ir",
    )
    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 0, 2, 4, 1, 3, 5],
            [1, 2, 3, 4, 5, 0, 3, 5, 1, 4, 0, 2],
        ],
        dtype=torch.long,
        device="cuda",
    )
    x = torch.randn(6, reference.metadata.node_irreps.dim, device="cuda")
    sh = torch.randn(12, reference.metadata.sh_irreps.dim, device="cuda")
    phi = torch.randn(12, 16, device="cuda")
    actual_radial = torch.randn(
        16, reference.weight_numel, device="cuda", requires_grad=True
    )
    expected_radial = actual_radial.detach().clone().requires_grad_()
    grad_out = torch.randn(6, reference.metadata.out_irreps.dim, device="cuda")

    actual = module(
        x, edge_index, sh, phi, radial_linear=actual_radial
    )
    expected = reference(x, sh, phi, expected_radial, edge_index)
    actual_grad = torch.autograd.grad(actual, actual_radial, grad_out)[0]
    expected_grad = torch.autograd.grad(expected, expected_radial, grad_out)[0]

    torch.testing.assert_close(actual, expected, rtol=4e-4, atol=4e-4)
    torch.testing.assert_close(
        actual_grad, expected_grad, rtol=8e-4, atol=8e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_mout_specialized_forward_matches_reference() -> None:
    torch.manual_seed(181)
    irreps = "32x0e + 32x1o + 32x2e + 32x3o"
    sh_irreps = "1x0e + 1x1o + 1x2e + 1x3o"
    reference = ReferenceTPConv(irreps, sh_irreps, irreps, phi_dim=16).to(
        device="cuda"
    )
    module = TPConv(
        irreps,
        sh_irreps,
        irreps,
        phi_dim=16,
        internal_weights=False,
        feature_layout="mul_ir",
    )
    node_count = 256
    edge_count = node_count * 16
    edge_index = torch.stack(
        (
            torch.arange(edge_count, device="cuda") % node_count,
            torch.arange(node_count, device="cuda").repeat_interleave(16),
        )
    )
    x = torch.randn(node_count, reference.metadata.node_irreps.dim, device="cuda")
    sh = torch.randn(edge_count, reference.metadata.sh_irreps.dim, device="cuda")
    phi = torch.randn(edge_count, 16, device="cuda")
    radial_linear = torch.randn(16, reference.weight_numel, device="cuda")

    actual = module(x, edge_index, sh, phi, radial_linear=radial_linear)
    expected = reference(x, sh, phi, radial_linear, edge_index)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_backward_is_bitwise_deterministic() -> None:
    torch.manual_seed(15)
    module = TPConv(
        "2x0e + 1x1o",
        "1x0e + 1x1o",
        "3x0e + 2x1o + 1x2e",
        phi_dim=3,
        internal_weights=False,
        feature_layout="mul_ir",
    )
    edge_index = torch.tensor(
        [[0, 1, 2, 0, 2], [2, 0, 1, 1, 0]],
        dtype=torch.long,
        device="cuda",
    )
    base = (
        torch.randn(3, module.problem.node_irreps.dim, device="cuda"),
        torch.randn(5, module.problem.sh_irreps.dim, device="cuda"),
        torch.randn(5, 3, device="cuda"),
        torch.randn(3, module.weight_numel, device="cuda"),
    )
    grad_out = torch.randn(3, module.problem.out_irreps.dim, device="cuda")

    def run() -> tuple[torch.Tensor, ...]:
        inputs = tuple(value.detach().clone().requires_grad_(True) for value in base)
        out = module(
            inputs[0], edge_index, inputs[1], inputs[2], radial_linear=inputs[3]
        )
        return out, *torch.autograd.grad(out, inputs, grad_out)

    first = run()
    second = run()
    for first_value, second_value in zip(first, second):
        torch.testing.assert_close(first_value, second_value, rtol=0.0, atol=0.0)
