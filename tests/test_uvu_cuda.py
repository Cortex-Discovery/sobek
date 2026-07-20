from __future__ import annotations

from _tpconv_test_support import (
    CodegenConfig,
    TPConv,
    TPConvProblem,
    _homogeneous_uvu_instructions,
    _lower_problem,
    allocate_uvu_receiver_aggregates,
    e3nn_backend_for_reference_tests,
    pytest,
    to_ir_mul,
    torch,
    torch_tpconv,
)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("feature_layout", ("mul_ir", "ir_mul"))
def test_cuda_uvu_forward_matches_torch_reference(feature_layout: str) -> None:
    torch.manual_seed(157)
    spec = "2x0e + 2x1o + 2x2e"
    sh_spec = "1x0e + 1x1o + 1x2e"
    module = TPConv(
        spec,
        sh_spec,
        spec,
        phi_dim=3,
        instructions=_homogeneous_uvu_instructions(spec, sh_spec),
        internal_weights=False,
        feature_layout=feature_layout,
        codegen_config=CodegenConfig(receiver_scratch_bytes=1024),
    )
    edge_index = torch.tensor(
        [[0, 1, 2, 0, 2], [2, 0, 1, 1, 0]],
        dtype=torch.long,
        device="cuda",
    )
    x = torch.randn(3, module.problem.node_irreps.dim, device="cuda")
    sh = torch.randn(5, module.problem.sh_irreps.dim, device="cuda")
    phi = torch.randn(5, 3, device="cuda")
    radial_linear = torch.randn(
        3, module.problem.weight_numel, device="cuda"
    )
    expected = torch_tpconv(
        x,
        sh,
        phi,
        radial_linear,
        edge_index,
        metadata=module.problem,
    )
    if feature_layout == "ir_mul":
        x = to_ir_mul(x, module.problem.node_irreps)
        expected = to_ir_mul(expected, module.problem.out_irreps)

    actual = module(
        x,
        edge_index,
        sh,
        phi,
        radial_linear=radial_linear,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_uvu_dense_fused_forward_matches_torch() -> None:
    torch.manual_seed(173)
    spec = "2x0e + 2x1o + 2x2e + 2x3o"
    sh_spec = "1x0e + 1x1o + 1x2e + 1x3o"
    module = TPConv(
        spec,
        sh_spec,
        spec,
        phi_dim=3,
        instructions=_homogeneous_uvu_instructions(spec, sh_spec),
        internal_weights=False,
        feature_layout="mul_ir",
    )
    node_count = 128
    degree = 96
    rows = torch.arange(node_count, device="cuda").repeat_interleave(degree)
    local_edge = torch.arange(degree, device="cuda").repeat(node_count)
    cols = (rows * 17 + local_edge * 29 + 1).remainder(node_count)
    edge_index = torch.stack((cols, rows))
    x = torch.randn(node_count, module.problem.node_irreps.dim, device="cuda")
    sh = torch.randn(
        edge_index.shape[1], module.problem.sh_irreps.dim, device="cuda"
    )
    phi = torch.randn(edge_index.shape[1], 3, device="cuda")
    radial_linear = torch.randn(
        3, module.problem.weight_numel, device="cuda"
    )
    expected = torch_tpconv(
        x,
        sh,
        phi,
        radial_linear,
        edge_index,
        metadata=module.problem,
    )

    actual = module(
        x,
        edge_index,
        sh,
        phi,
        radial_linear=radial_linear,
    )
    repeated = module(
        x,
        edge_index,
        sh,
        phi,
        radial_linear=radial_linear,
    )

    assert torch.equal(actual, repeated)
    torch.testing.assert_close(actual, expected, rtol=8e-4, atol=8e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_uvu_full_backward_matches_torch_reference() -> None:
    torch.manual_seed(158)
    spec = "2x0e + 2x1o + 2x2e"
    sh_spec = "1x0e + 1x1o + 1x2e"
    module = TPConv(
        spec,
        sh_spec,
        spec,
        phi_dim=3,
        instructions=_homogeneous_uvu_instructions(spec, sh_spec),
        internal_weights=False,
        codegen_config=CodegenConfig(receiver_scratch_bytes=1024 * 1024),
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
        torch.randn(3, module.problem.weight_numel, device="cuda"),
    )
    grad_out = torch.randn(3, module.problem.out_irreps.dim, device="cuda")

    def run(operator: str):
        inputs = tuple(value.detach().clone().requires_grad_() for value in base)
        if operator == "torch":
            out = torch_tpconv(
                *inputs,
                edge_index,
                metadata=module.problem,
            )
        else:
            out = module(
                inputs[0],
                edge_index,
                inputs[1],
                inputs[2],
                radial_linear=inputs[3],
            )
        return out, *torch.autograd.grad(out, inputs, grad_out)

    actual = run("sobek")
    repeated = run("sobek")
    expected = run("torch")
    for actual_value, repeated_value, expected_value in zip(
        actual,
        repeated,
        expected,
    ):
        assert torch.equal(actual_value, repeated_value)
        torch.testing.assert_close(actual_value, expected_value, rtol=2e-4, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_uvu_chunked_backward_sender_perm_and_internal_weights() -> None:
    torch.manual_seed(159)
    spec = "4x0e + 4x1o + 4x2e"
    sh_spec = "1x0e + 1x1o + 1x2e"
    instructions = _homogeneous_uvu_instructions(spec, sh_spec)
    node_count = 8
    problem = TPConvProblem.from_specs(
        spec,
        sh_spec,
        spec,
        phi_dim=3,
        instructions=instructions,
    )
    layout = _lower_problem(problem, device="cuda", dtype=torch.float32)
    group_bytes_per_node = tuple(
        4 * group.dim_out * group.inner for group in layout.groups
    )
    module = TPConv(
        spec,
        sh_spec,
        spec,
        phi_dim=3,
        instructions=instructions,
        codegen_config=CodegenConfig(
            receiver_scratch_bytes=2 * max(group_bytes_per_node)
        ),
        feature_layout="mul_ir",
    ).to(device="cuda")
    probe = torch.empty(node_count, problem.node_irreps.dim, device="cuda")
    assert allocate_uvu_receiver_aggregates(
        probe, layout, module.codegen_config
    ) == ()

    rows = torch.arange(node_count, device="cuda").repeat_interleave(2)
    local = torch.arange(2, device="cuda").repeat(node_count)
    cols = (rows * 3 + local * 5 + 1).remainder(node_count)
    edge_index = torch.stack((cols, rows))
    sender_perm = torch.argsort(cols, stable=True)
    base = (
        torch.randn(node_count, problem.node_irreps.dim, device="cuda"),
        torch.randn(edge_index.shape[1], problem.sh_irreps.dim, device="cuda"),
        torch.randn(edge_index.shape[1], 3, device="cuda"),
    )
    grad_out = torch.randn(node_count, problem.out_irreps.dim, device="cuda")

    def run_sobek():
        inputs = tuple(value.detach().clone().requires_grad_() for value in base)
        out = module(
            inputs[0],
            edge_index,
            inputs[1],
            inputs[2],
            sender_perm=sender_perm,
        )
        return out, *torch.autograd.grad(
            out,
            (*inputs, module.radial_linear),
            grad_out,
        )

    expected_inputs = tuple(
        value.detach().clone().requires_grad_() for value in base
    )
    expected_out = torch_tpconv(
        *expected_inputs,
        module.radial_linear,
        edge_index,
        metadata=problem,
    )
    expected = (
        expected_out,
        *torch.autograd.grad(
            expected_out,
            (*expected_inputs, module.radial_linear),
            grad_out,
        ),
    )
    actual = run_sobek()
    repeated = run_sobek()
    for actual_value, repeated_value, expected_value in zip(
        actual, repeated, expected
    ):
        assert torch.equal(actual_value, repeated_value)
        torch.testing.assert_close(
            actual_value, expected_value, rtol=8e-4, atol=8e-4
        )



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_uvu_double_backward_matches_torch_reference() -> None:
    torch.manual_seed(164)
    spec = "2x0e + 2x1o + 2x2e"
    sh_spec = "1x0e + 1x1o + 1x2e"
    module = TPConv(
        spec,
        sh_spec,
        spec,
        phi_dim=12,
        instructions=_homogeneous_uvu_instructions(spec, sh_spec),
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
        torch.randn(5, 12, device="cuda"),
        torch.randn(12, module.problem.weight_numel, device="cuda"),
    )
    grad_out_base = torch.randn(
        3, module.problem.out_irreps.dim, device="cuda"
    )
    cotangents = tuple(torch.randn_like(value) for value in base)

    def run(operator: str):
        inputs = tuple(value.detach().requires_grad_(True) for value in base)
        grad_out = grad_out_base.detach().requires_grad_(True)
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
        first_gradients = torch.autograd.grad(
            out, inputs, grad_out, create_graph=True
        )
        return torch.autograd.grad(
            first_gradients,
            (grad_out, *inputs),
            cotangents,
            allow_unused=True,
        )

    actual = run("sobek")
    expected = run("torch")
    for actual_value, expected_value in zip(actual, expected):
        assert actual_value is not None
        assert expected_value is not None
        torch.testing.assert_close(
            actual_value, expected_value, rtol=8e-4, atol=8e-4
        )

    def run_partial(operator: str, selected_index: int):
        inputs = tuple(value.detach().requires_grad_(True) for value in base)
        grad_out = grad_out_base.detach().requires_grad_(True)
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
        first_gradients = torch.autograd.grad(
            out, inputs, grad_out, create_graph=True
        )
        return torch.autograd.grad(
            first_gradients[selected_index].square().mean(),
            (grad_out, *inputs),
            allow_unused=True,
        )

    for selected_index in (0, 3):
        actual = run_partial("sobek", selected_index)
        expected = run_partial("torch", selected_index)
        for actual_value, expected_value in zip(actual, expected):
            if expected_value is None:
                assert actual_value is None
            else:
                assert actual_value is not None
                torch.testing.assert_close(
                    actual_value,
                    expected_value,
                    rtol=8e-4,
                    atol=8e-4,
                )

    def run_loss(operator: str):
        inputs = tuple(value.detach().requires_grad_(True) for value in base)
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
        first_gradients = torch.autograd.grad(
            out.square().mean(), inputs, create_graph=True
        )
        second_gradients = torch.autograd.grad(
            sum(gradient.square().mean() for gradient in first_gradients),
            inputs,
        )
        return out, *first_gradients, *second_gradients

    actual = run_loss("sobek")
    expected = run_loss("torch")
    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(
            actual_value, expected_value, rtol=8e-4, atol=8e-4
        )
