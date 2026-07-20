from __future__ import annotations

from _tpconv_test_support import (
    CodegenConfig,
    TPConv,
    TPConvGraph,
    _homogeneous_uvu_instructions,
    e3nn_backend_for_reference_tests,
    pytest,
    torch,
)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_graph_uvu_matches_eager_double_backward() -> None:
    torch.manual_seed(160)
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
    graph = TPConvGraph(edge_index, num_nodes=3)
    values = (
        torch.randn(3, module.problem.node_irreps.dim, device="cuda"),
        torch.randn(5, module.problem.sh_irreps.dim, device="cuda"),
        torch.randn(5, 3, device="cuda"),
        torch.randn(3, module.problem.weight_numel, device="cuda"),
    )
    session = module.cuda_graph(
        values[0],
        graph,
        values[1],
        values[2],
        radial_linear=values[3],
        include_sh_grad=True,
        derivative_order=2,
        warmup=1,
    )
    grad_out_value = torch.randn(
        3, module.problem.out_irreps.dim, device="cuda"
    )
    cotangents = tuple(torch.randn_like(value) for value in values)

    def run(operator: str):
        inputs = tuple(value.detach().clone().requires_grad_() for value in values)
        grad_out = grad_out_value.detach().clone().requires_grad_()
        if operator == "graph":
            out = session(
                inputs[0],
                inputs[1],
                inputs[2],
                radial_linear=inputs[3],
            )
        else:
            out = module(
                inputs[0],
                edge_index,
                inputs[1],
                inputs[2],
                radial_linear=inputs[3],
            )
        first = torch.autograd.grad(out, inputs, grad_out, create_graph=True)
        second = torch.autograd.grad(
            first,
            (grad_out, *inputs),
            cotangents,
        )
        return out, *first, *second

    actual = run("graph")
    expected = run("eager")
    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(
            actual_value, expected_value, rtol=8e-4, atol=8e-4
        )

    session.x.copy_(values[0] + 0.25)
    replayed = session.replay().clone()
    replay_radial_linear = values[3].detach().requires_grad_()
    expected_replay = module(
        values[0] + 0.25,
        edge_index,
        values[1],
        values[2],
        radial_linear=replay_radial_linear,
    )
    torch.testing.assert_close(replayed, expected_replay, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("include_sh", (False, True))
def test_cuda_graph_tpconv_matches_eager_and_replays_mutated_inputs(
    include_sh: bool,
) -> None:
    torch.manual_seed(54)
    specs = (
        "4x0e + 2x1o",
        "1x0e + 1x1o",
        "4x0e + 2x1o",
    )
    module = TPConv(
        *specs,
        phi_dim=4,
        internal_weights=False,
        feature_layout="mul_ir",
    )
    edge_index = torch.tensor(
        [
            [0, 1, 0, 2, 2, 1, 3, 3],
            [1, 0, 2, 1, 0, 2, 0, 1],
        ],
        dtype=torch.long,
        device="cuda",
    )
    values = (
        torch.randn(4, module.problem.node_irreps.dim, device="cuda"),
        torch.randn(8, module.problem.sh_irreps.dim, device="cuda"),
        torch.randn(8, 4, device="cuda"),
        torch.randn(4, module.weight_numel, device="cuda"),
    )
    graph = TPConvGraph(edge_index, num_nodes=4)
    session = module.cuda_graph(
        values[0],
        graph,
        values[1],
        values[2],
        radial_linear=values[3],
        include_sh_grad=include_sh,
    )

    assert session.update_(
        x=values[0] + 0.25,
        sh=values[1] - 0.125,
    ) is session
    replayed = session.replay(
        phi=values[2] + 0.5,
        radial_linear=values[3] - 0.25,
        clone=True,
    )
    borrowed = session.replay()
    assert replayed.data_ptr() != borrowed.data_ptr()
    expected_replay = module(
        values[0] + 0.25,
        graph,
        values[1] - 0.125,
        values[2] + 0.5,
        radial_linear=values[3] - 0.25,
    )
    torch.testing.assert_close(replayed, expected_replay, rtol=0.0, atol=0.0)

    actual_inputs = tuple(
        value.detach().clone().requires_grad_(include_sh or index != 1)
        for index, value in enumerate(values)
    )
    expected_inputs = tuple(
        value.detach().clone().requires_grad_(include_sh or index != 1)
        for index, value in enumerate(values)
    )
    actual = session(
        actual_inputs[0],
        actual_inputs[1],
        actual_inputs[2],
        radial_linear=actual_inputs[3],
    )
    expected = module(
        expected_inputs[0],
        edge_index,
        expected_inputs[1],
        expected_inputs[2],
        radial_linear=expected_inputs[3],
    )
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
    actual_grads = torch.autograd.grad(actual, actual_targets, grad_out)
    expected_grads = torch.autograd.grad(expected, expected_targets, grad_out)

    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(
            actual_grad, expected_grad, rtol=4e-4, atol=4e-4
        )
    if not include_sh:
        inference_session = module.cuda_graph(
            values[0],
            graph,
            values[1],
            values[2],
            radial_linear=values[3],
            derivative_order=0,
            warmup=1,
        )
        assert inference_session.derivative_order == 0
        assert inference_session._receiver_aggregates == ()
        assert not hasattr(inference_session, "_backward_graph")
        with torch.no_grad():
            inference_out = inference_session(
                values[0] + 0.125,
                values[1],
                values[2],
                radial_linear=values[3],
            )
            expected_inference_out = module(
                values[0] + 0.125,
                graph,
                values[1],
                values[2],
                radial_linear=values[3],
            )
        torch.testing.assert_close(
            inference_out, expected_inference_out, rtol=0.0, atol=0.0
        )
        with pytest.raises(RuntimeError, match="captured for forward only"):
            inference_session(
                values[0].detach().requires_grad_(),
                values[1],
                values[2],
                radial_linear=values[3],
            )
    with pytest.raises(ValueError, match="expected x shape"):
        session(
            values[0][:-1],
            values[1],
            values[2],
            radial_linear=values[3],
        )
    if not include_sh:
        with pytest.raises(ValueError, match="without SH gradients"):
            session(
                values[0],
                values[1].detach().requires_grad_(True),
                values[2],
                radial_linear=values[3],
            )
    else:
        second_order_inputs = tuple(
            value.detach().clone().requires_grad_(True) for value in values
        )
        second_order_out = session(
            second_order_inputs[0],
            second_order_inputs[1],
            second_order_inputs[2],
            radial_linear=second_order_inputs[3],
        )
        with pytest.raises(NotImplementedError, match="first derivatives"):
            torch.autograd.grad(
                second_order_out,
                second_order_inputs,
                torch.randn_like(second_order_out),
                create_graph=True,
            )
        session.replay()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("include_sh", (False, True))
def test_cuda_graph_tpconv_double_backward_matches_eager(
    include_sh: bool,
) -> None:
    torch.manual_seed(161)
    specs = (
        "2x0e + 1x1o",
        "1x0e + 1x1o",
        "2x0e + 1x1o",
    )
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
        torch.randn(3, module.problem.node_irreps.dim, device="cuda"),
        torch.randn(5, module.problem.sh_irreps.dim, device="cuda"),
        torch.randn(5, 3, device="cuda"),
        torch.randn(3, module.weight_numel, device="cuda"),
    )
    session = module.cuda_graph(
        values[0],
        graph,
        values[1],
        values[2],
        radial_linear=values[3],
        include_sh_grad=include_sh,
        derivative_order=2,
        warmup=1,
    )

    def run(operator: str):
        inputs = tuple(
            value.detach().clone().requires_grad_(include_sh or index != 1)
            for index, value in enumerate(values)
        )
        grad_out = torch.randn(
            3,
            module.problem.out_irreps.dim,
            device="cuda",
            requires_grad=True,
        )
        if operator == "graph":
            out = session(
                inputs[0],
                inputs[1],
                inputs[2],
                radial_linear=inputs[3],
            )
        else:
            out = module(
                inputs[0],
                edge_index,
                inputs[1],
                inputs[2],
                radial_linear=inputs[3],
            )
        targets = inputs if include_sh else (inputs[0], inputs[2], inputs[3])
        first = torch.autograd.grad(out, targets, grad_out, create_graph=True)
        cotangents = tuple(torch.randn_like(value) for value in first)
        second = torch.autograd.grad(
            first,
            (grad_out, *targets),
            cotangents,
        )
        return out, first, second, grad_out, cotangents

    torch.manual_seed(162)
    actual_out, actual_first, actual_second, _, _ = run("graph")
    torch.manual_seed(162)
    expected_out, expected_first, expected_second, _, _ = run("eager")
    torch.testing.assert_close(actual_out, expected_out, rtol=3e-4, atol=3e-4)
    for actual, expected in zip(actual_first, expected_first):
        torch.testing.assert_close(actual, expected, rtol=5e-4, atol=5e-4)
    for actual, expected in zip(actual_second, expected_second):
        torch.testing.assert_close(actual, expected, rtol=8e-4, atol=8e-4)

    def run_partial(operator: str):
        inputs = tuple(
            value.detach().clone().requires_grad_(include_sh or index != 1)
            for index, value in enumerate(values)
        )
        grad_out = torch.randn(
            3,
            module.problem.out_irreps.dim,
            device="cuda",
            requires_grad=True,
        )
        if operator == "graph":
            out = session(
                inputs[0],
                inputs[1],
                inputs[2],
                radial_linear=inputs[3],
            )
        else:
            out = module(
                inputs[0],
                edge_index,
                inputs[1],
                inputs[2],
                radial_linear=inputs[3],
            )
        targets = inputs if include_sh else (inputs[0], inputs[2], inputs[3])
        first = torch.autograd.grad(out, targets, grad_out, create_graph=True)
        return torch.autograd.grad(
            first[0],
            (grad_out, *targets),
            torch.randn_like(first[0]),
            allow_unused=True,
            materialize_grads=True,
        )

    torch.manual_seed(163)
    actual_partial = run_partial("graph")
    torch.manual_seed(163)
    expected_partial = run_partial("eager")
    for actual, expected in zip(actual_partial, expected_partial):
        torch.testing.assert_close(actual, expected, rtol=8e-4, atol=8e-4)
    session.replay()
