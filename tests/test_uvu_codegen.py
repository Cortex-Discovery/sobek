from __future__ import annotations

from _tpconv_test_support import (
    CodegenConfig,
    ReferenceTPConv,
    TPConvProblem,
    _CodegenTPConv,
    _homogeneous_uvu_instructions,
    _lower_problem,
    _resolve_uvu_double_backward_plan,
    add_receiver_backward,
    allocate_receiver_aggregates,
    allocate_uvu_receiver_aggregates,
    e3nn_backend_for_reference_tests,
    generate_forward_cuda,
    generate_uvu_backward_cuda,
    generate_uvu_directional_backward_cuda,
    generate_uvu_directional_forward_cuda,
    generate_uvw_backward_cuda,
    importlib,
    inspect,
    parse_irreps,
    pytest,
    receiver_module,
    torch,
    torch_tpconv,
    uvu_aggregate_codegen_module,
    uvu_backward_codegen_module,
    uvu_db_codegen_module,
    uvu_forward_codegen_module,
)

def test_uvu_metadata_uses_compact_tied_channel_weights() -> None:
    problem = TPConvProblem.from_specs(
        "2x0e + 2x1o",
        "1x0e",
        "2x0e + 2x1o",
        phi_dim=4,
        instructions=[
            (0, 0, 0, "uvu", True),
            (1, 0, 1, "uvu", True),
        ],
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)

    assert problem.connection_mode == "uvu"
    assert problem.weight_numel == 4
    assert tuple(path.weight_offset for path in problem.paths) == (0, 2)
    assert tuple(path.weight_numel for path in problem.paths) == (2, 2)
    assert tuple(path.connection_mode for path in problem.paths) == (
        "uvu",
        "uvu",
    )
    assert layout.connection_mode == "uvu"
    assert tuple(
        (group.out_start, group.channels, group.dim_out)
        for group in layout.groups
    ) == (
        (0, 2, 1),
        (2, 2, 3),
    )


def test_uvu_normalization_counts_paths_per_tied_output_channel() -> None:
    problem = TPConvProblem.from_specs(
        "2x0e + 2x1o",
        "1x0e + 1x1o",
        "2x1o",
        phi_dim=2,
        instructions=[
            (0, 1, 0, "uvu", True),
            (1, 0, 0, "uvu", True),
        ],
    )

    expected = (3.0 / 2.0) ** 0.5
    assert tuple(path.path_weight for path in problem.paths) == pytest.approx(
        (expected, expected)
    )
    assert problem.weight_numel == 4


def test_uvu_metadata_rejects_mixed_and_untied_instructions() -> None:
    with pytest.raises(NotImplementedError, match="mixed"):
        TPConvProblem.from_specs(
            "2x0e",
            "1x0e",
            "2x0e",
            phi_dim=2,
            instructions=[
                (0, 0, 0, "uvu", True),
                (0, 0, 0, "uvw", True),
            ],
        )
    with pytest.raises(ValueError, match="equal input/output"):
        TPConvProblem.from_specs(
            "2x0e",
            "1x0e",
            "3x0e",
            phi_dim=2,
            instructions=[(0, 0, 0, "uvu", True)],
        )
    with pytest.raises(ValueError, match="matching multiplicity"):
        TPConvProblem.from_specs(
            "2x0e + 3x1o",
            "1x0e",
            "2x0e + 3x1o",
            phi_dim=2,
            instructions=[
                (0, 0, 0, "uvu", True),
                (1, 0, 1, "uvu", True),
            ],
        )
    with pytest.raises(ValueError, match="SH multiplicity one"):
        TPConvProblem.from_specs(
            "2x0e",
            "2x0e",
            "2x0e",
            phi_dim=2,
            instructions=[(0, 0, 0, "uvu", True)],
        )
    with pytest.raises(ValueError, match="weight_numel"):
        TPConvProblem.from_specs(
            "2x0e",
            "1x0e",
            "2x0e",
            phi_dim=2,
            weight_numel=4,
            instructions=[(0, 0, 0, "uvu", True)],
        )


def test_uvu_forward_source_is_native_tied_channel_and_atomic_free() -> None:
    problem = TPConvProblem.from_specs(
        "4x0e + 4x1o",
        "1x0e + 1x1o",
        "4x0e + 4x1o",
        phi_dim=4,
        instructions=[
            (0, 0, 0, "uvu", True),
            (0, 1, 1, "uvu", True),
            (1, 0, 1, "uvu", True),
            (1, 1, 0, "uvu", True),
        ],
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    spec = layout
    config = CodegenConfig(receiver_scratch_bytes=4096)
    source = generate_forward_cuda(layout, config)
    full_backward = generate_uvu_backward_cuda(
        layout,
        include_sh_grad=True,
        config=config,
    )
    fixed_sh_backward = generate_uvu_backward_cuda(
        layout,
        include_sh_grad=False,
        config=config,
    )
    x = torch.empty(16, problem.node_irreps.dim)
    retained = allocate_uvu_receiver_aggregates(x, layout, config)

    assert "{{" not in full_backward + fixed_sh_backward

    assert layout is spec
    assert len(spec.groups) == 2
    assert "sobek_uvu_aggregate" in source
    assert "One warp lane owns one tied UVU channel" in source
    assert "__global__" not in inspect.getsource(uvu_forward_codegen_module)
    assert "__global__" not in inspect.getsource(
        uvu_aggregate_codegen_module
    )
    assert "__global__" not in inspect.getsource(
        uvu_backward_codegen_module
    )
    assert "sobek_uvu_add" in source
    assert "sobek_uvu_direct" in source
    assert "sobek_uvu_direct_fused" in source
    assert "sobek_uvu_direct_paired" not in source
    assert "cols.numel() < x.size(0)" not in source
    assert "value_1_2 += radial * coupled_2" in source
    assert "const int embedding_tile = path_embedding" in source
    assert "switch (m_out)" in source
    assert "if (m_out ==" not in source
    assert "CUBLAS" not in source
    assert "atomicAdd(" not in source
    assert "edge_weight" not in source
    assert sum(value.nbytes for value in retained) <= 4096
    assert allocate_uvu_receiver_aggregates(
        x, layout, CodegenConfig(receiver_scratch_bytes=1)
    ) == ()
    assert "sobek_uvu_source_grad_x" in full_backward
    assert "sobek_uvu_edge_grad(" in full_backward
    assert "sobek_uvu_edge_grad_phi" not in full_backward
    assert "sobek_uvu_edge_grad_sh" not in full_backward
    assert "sobek_uvu_edge_grad_phi" in fixed_sh_backward
    assert "sobek_uvu_edge_grad_sh" not in fixed_sh_backward
    assert "sobek_uvu_grad_a" in full_backward
    assert "sobek_uvu_retained_grad_a" in full_backward
    assert "sobek_uvu_contracted_grad_a_aggregate" in full_backward
    assert "grad_sh_values" in full_backward
    assert "grad_sh_values" not in fixed_sh_backward
    assert "atomicAdd(" not in full_backward + fixed_sh_backward
    assert "edge_weight" not in full_backward + fixed_sh_backward


def test_first_backward_sources_omit_unrequested_derivatives() -> None:
    problem = TPConvProblem.from_specs(
        "2x0e + 2x1o",
        "1x0e + 1x1o",
        "2x0e + 2x1o",
        phi_dim=4,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    config = CodegenConfig()

    def uvw_source(mask: tuple[bool, bool, bool, bool]) -> str:
        return generate_uvw_backward_cuda(
            layout.phi_dim,
            layout.weight_numel,
            layout.x_dim,
            layout.sh_dim,
            layout.out_dim,
            groups,
            config.receiver_scratch_bytes,
            mask[1],
            mask[0],
            False,
            False,
            mask[3],
            compute_grad_phi=mask[2],
        )

    x_disabled = uvw_source((False, True, True, True))
    sh_disabled = uvw_source((True, False, True, True))
    phi_disabled = uvw_source((True, True, False, True))
    radial_disabled = uvw_source((True, True, True, False))
    radial_only = uvw_source((False, False, False, True))
    x_only = uvw_source((True, False, False, False))
    geometry_only = uvw_source((False, True, True, False))

    assert "sobek_si_fused_source_grad_x" not in x_disabled
    assert "sobek_si_grad_x_" not in x_disabled
    assert "grad_sh_values" not in sh_disabled
    assert "grad_phi_values" not in phi_disabled
    assert "sobek_si_group_aggregate_" not in radial_disabled
    assert "sobek_si_unpack_grad_a_" not in radial_disabled
    assert "auto grad_a" not in radial_disabled
    assert "sobek_si_fused_source_grad_x" not in radial_only
    assert "sobek_si_grad_x_" not in radial_only
    assert "sobek_si_edge_grad_" not in radial_only
    assert "auto grad_s" not in radial_only
    assert "sobek_si_edge_grad_" not in x_only
    assert "sobek_si_fused_source_grad_x" not in geometry_only
    assert "sobek_si_grad_x_" not in geometry_only

    full_default = generate_uvw_backward_cuda(
        layout.phi_dim,
        layout.weight_numel,
        layout.x_dim,
        layout.sh_dim,
        layout.out_dim,
        groups,
        CodegenConfig().receiver_scratch_bytes,
        True,
        True,
        False,
        False,
        True,
    )
    fixed_sh_default = generate_uvw_backward_cuda(
        layout.phi_dim,
        layout.weight_numel,
        layout.x_dim,
        layout.sh_dim,
        layout.out_dim,
        groups,
        CodegenConfig().receiver_scratch_bytes,
        False,
        True,
        False,
        False,
        True,
    )
    assert full_default == uvw_source((True, True, True, True))
    assert fixed_sh_default == uvw_source((True, False, True, True))


def test_radial_only_retention_dispatch_is_runtime_only() -> None:
    problem = TPConvProblem.from_specs(
        "4x0e + 2x1o",
        "1x0e + 1x1o",
        "4x0e + 2x1o",
        phi_dim=4,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    config = CodegenConfig(receiver_scratch_bytes=4096)

    def source(
        retained: tuple[int, ...], *, compute_grad_x: bool = False
    ) -> str:
        return generate_uvw_backward_cuda(
            layout.phi_dim,
            layout.weight_numel,
            layout.x_dim,
            layout.sh_dim,
            layout.out_dim,
            groups,
            config.receiver_scratch_bytes,
            False,
            compute_grad_x,
            False,
            False,
            True,
            compute_grad_phi=False,
            retained_group_aggregates=retained,
        )

    unretained = source(())
    retained = source(tuple(range(len(groups))))
    first_group = groups[0]
    unretained_bytes = (
        first_group.dim_out
        * (first_group.inner + first_group.out_channels)
        * 4
    )
    assert "sobek_si_group_aggregate_" in unretained
    assert unretained == retained
    assert "aggregate_retained" in retained
    assert "? receiver_aggregates[0]" in retained
    assert f"std::max<int64_t>({unretained_bytes}," in unretained
    assert source(tuple(range(len(groups))), compute_grad_x=True) == source(
        (), compute_grad_x=True
    )


def test_receiver_backward_passes_retained_aggregates_at_runtime(
    monkeypatch,
) -> None:
    problem = TPConvProblem.from_specs(
        "2x0e", "1x0e", "2x0e", phi_dim=2
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    x = torch.empty(2, problem.node_irreps.dim)
    sh = torch.empty(0, problem.sh_irreps.dim)
    phi = torch.empty(0, problem.phi_dim)
    radial_linear = torch.empty(problem.phi_dim, problem.weight_numel)
    grad_out = torch.empty(2, problem.out_irreps.dim)
    empty_index = torch.empty(0, dtype=torch.long)
    row_ptr = torch.zeros(3, dtype=torch.long)
    receiver_aggregates = allocate_receiver_aggregates(
        x, layout, CodegenConfig()
    )
    source_generation_calls = 0
    observed_aggregates = []
    observed_source_chunk_nodes = []

    def capture_source(*args, **kwargs):
        nonlocal source_generation_calls
        source_generation_calls += 1
        return ""

    class FakeExtension:
        def sobek_receiver_backward_cuda(self, *args):
            observed_source_chunk_nodes.append(args[-6])
            observed_aggregates.append(args[-1])
            return None

    monkeypatch.setattr(
        receiver_module, "generate_uvw_backward_cuda", capture_source
    )
    monkeypatch.setattr(
        receiver_module,
        "compile_cuda_extension",
        lambda *args, **kwargs: FakeExtension(),
    )

    add_receiver_backward(
        grad_out,
        x,
        sh,
        phi,
        radial_linear,
        empty_index,
        row_ptr,
        empty_index,
        empty_index,
        row_ptr,
        x.new_empty(0),
        sh.new_empty(0),
        phi.new_empty(0),
        torch.zeros_like(radial_linear),
        tp_layout=layout,
        include_sh_grad=False,
        include_grad_x=False,
        receiver_aggregates=receiver_aggregates,
        source_chunk_nodes=(None, 17),
        compute_grad_radial_linear=True,
        compute_grad_phi=False,
        config=CodegenConfig(),
    )

    assert source_generation_calls == 1
    assert observed_source_chunk_nodes == [[-1, 17]]
    assert observed_aggregates == [list(receiver_aggregates)]


def test_uvu_first_backward_sources_omit_unrequested_derivatives() -> None:
    problem = TPConvProblem.from_specs(
        "2x0e + 2x1o",
        "1x0e + 1x1o",
        "2x0e + 2x1o",
        phi_dim=4,
        instructions=[
            (0, 0, 0, "uvu", True),
            (0, 1, 1, "uvu", True),
            (1, 0, 1, "uvu", True),
            (1, 1, 0, "uvu", True),
        ],
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)

    def source(mask: tuple[bool, bool, bool, bool]) -> str:
        return generate_uvu_backward_cuda(
            layout,
            compute_grad_x=mask[0],
            include_sh_grad=mask[1],
            compute_grad_phi=mask[2],
            compute_grad_radial_linear=mask[3],
        )

    x_disabled = source((False, True, True, True))
    sh_disabled = source((True, False, True, True))
    phi_disabled = source((True, True, False, True))
    radial_disabled = source((True, True, True, False))
    radial_only = source((False, False, False, True))

    assert "sobek_uvu_source_grad_x" not in x_disabled
    assert "grad_sh_values" not in sh_disabled
    assert "grad_phi_values" not in phi_disabled
    assert "sobek_uvu_grad_a" not in radial_disabled
    assert "sobek_uvu_retained_grad_a" not in radial_disabled
    assert "sobek_uvu_contracted_grad_a_aggregate" not in radial_disabled
    assert "sobek_uvu_source_grad_x" not in radial_only
    assert "sobek_uvu_edge_grad" not in radial_only
    assert generate_uvu_backward_cuda(
        layout, include_sh_grad=True
    ) == source((True, True, True, True))
    assert generate_uvu_backward_cuda(
        layout, include_sh_grad=False
    ) == source((True, False, True, True))


@pytest.mark.parametrize(
    "mask",
    [
        tuple(bool(bits & (1 << index)) for index in range(4))
        for bits in range(1, 16)
    ],
)
def test_codegen_autograd_routes_exact_first_backward_mask(
    monkeypatch,
    mask: tuple[bool, bool, bool, bool],
) -> None:
    problem = TPConvProblem.from_specs(
        "1x0e", "1x0e", "1x0e", phi_dim=1
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    observed_masks = []

    def fake_forward(x, *args, **kwargs):
        return x.new_zeros((x.shape[0], layout.out_dim))

    def fake_backward(grad_out, x, sh, phi, radial_linear, *args, **kwargs):
        observed_masks.append(
            (
                kwargs["compute_grad_x"],
                kwargs["compute_grad_sh"],
                kwargs["compute_grad_phi"],
                kwargs["compute_grad_radial_linear"],
            )
        )
        return tuple(
            torch.ones_like(value) if requested else None
            for value, requested in zip(
                (x, sh, phi, radial_linear), observed_masks[-1]
            )
        )

    forward_module = importlib.import_module("sobek.kernels.forward")
    backward_module = importlib.import_module("sobek.kernels.backward")
    monkeypatch.setattr(forward_module, "forward", fake_forward)
    monkeypatch.setattr(backward_module, "_backward", fake_backward)

    x = torch.ones(2, 1, requires_grad=mask[0])
    sh = torch.ones(0, 1, requires_grad=mask[1])
    phi = torch.ones(0, 1, requires_grad=mask[2])
    radial_linear = torch.ones(1, 1, requires_grad=mask[3])
    empty = torch.empty(0, dtype=torch.long)
    row_ptr = torch.zeros(3, dtype=torch.long)
    out = _CodegenTPConv.apply(
        x,
        sh,
        phi,
        radial_linear,
        empty,
        row_ptr,
        empty,
        empty,
        row_ptr,
        (),
        (),
        layout,
        CodegenConfig(),
    )

    out.sum().backward()

    assert observed_masks == [mask]
    for value, requested in zip((x, sh, phi, radial_linear), mask):
        if requested:
            torch.testing.assert_close(value.grad, torch.ones_like(value))
        else:
            assert value.grad is None


def test_torch_uvu_reference_matches_e3nn_forward_and_first_gradients() -> None:
    torch.manual_seed(156)
    instructions = [
        (0, 1, 0, "uvu", True),
        (1, 0, 0, "uvu", True),
    ]
    metadata = TPConvProblem.from_specs(
        "2x0e + 2x1o",
        "1x0e + 1x1o",
        "2x1o",
        phi_dim=3,
        instructions=instructions,
    )
    reference = ReferenceTPConv(
        "2x0e + 2x1o",
        "1x0e + 1x1o",
        "2x1o",
        phi_dim=3,
        instructions=instructions,
    )
    edge_index = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]])
    base = (
        torch.randn(3, metadata.node_irreps.dim, dtype=torch.float64),
        torch.randn(4, metadata.sh_irreps.dim, dtype=torch.float64),
        torch.randn(4, 3, dtype=torch.float64),
        torch.randn(3, metadata.weight_numel, dtype=torch.float64),
    )
    grad_out = torch.randn(3, metadata.out_irreps.dim, dtype=torch.float64)

    def run(operator):
        inputs = tuple(value.detach().clone().requires_grad_() for value in base)
        if operator == "torch":
            out = torch_tpconv(*inputs, edge_index, metadata=metadata)
        else:
            out = reference(*inputs, edge_index)
        return out, *torch.autograd.grad(out, inputs, grad_out)

    actual = run("torch")
    expected = run("e3nn")
    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(actual_value, expected_value)


def test_uvu_high_magnetic_forward_source_uses_general_aggregate() -> None:
    spec = "2x0e + 2x1o + 2x2e"
    sh_spec = "1x0e + 1x1o + 1x2e"
    problem = TPConvProblem.from_specs(
        spec,
        sh_spec,
        spec,
        phi_dim=16,
        instructions=_homogeneous_uvu_instructions(spec, sh_spec),
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    source = generate_forward_cuda(layout)
    backward_source = generate_uvu_backward_cuda(
        layout,
        include_sh_grad=True,
    )
    directional_source = generate_uvu_directional_forward_cuda(layout)
    directional_backward_source = generate_uvu_directional_backward_cuda(
        layout
    )
    directional_policy = _resolve_uvu_double_backward_plan(
        layout, CodegenConfig()
    )
    chunk_spec = "2x0e + 2x1o + 2x2e + 2x3o"
    chunk_sh_spec = "1x0e + 1x1o + 1x2e + 1x3o"
    chunk_problem = TPConvProblem.from_specs(
        chunk_spec,
        chunk_sh_spec,
        chunk_spec,
        phi_dim=16,
        instructions=_homogeneous_uvu_instructions(
            chunk_spec, chunk_sh_spec
        ),
    )
    chunk_layout = _lower_problem(
        chunk_problem, device="cpu", dtype=torch.float32
    )
    chunk_source = generate_forward_cuda(chunk_layout)
    chunk_directional_source = generate_uvu_directional_forward_cuda(
        chunk_layout
    )
    chunk_directional_backward_source = generate_uvu_directional_backward_cuda(
        chunk_layout
    )

    assert "sobek_uvu_aggregate_2" in source
    assert "sobek_uvu_aggregate_path_fused" not in source
    assert "sobek_uvu_direct_fused" in source
    assert "sobek_uvu_direct_paired" not in source
    assert "sobek_uvu_direct_chunk_reduction" not in source
    assert "sobek_uvu_direct_fused" in chunk_source
    assert "sobek_uvu_direct_paired" not in chunk_source
    assert "sobek_uvu_direct_chunk_reduction" not in chunk_source
    assert "embedding_tile * 8" in source
    assert "const float4 phi_vector_0" in source
    assert "atomicAdd(" not in source
    assert "const int edge_lane = lane & 15" in backward_source
    assert "channel += 16" in backward_source
    assert "const float4 phi_vector_0" in backward_source
    assert "sobek_uvu_directional_fused" not in directional_source
    assert "sobek_uvu_directional_sector_0" in directional_source
    assert "sobek_uvu_directional_sector_1" in directional_source
    assert "sobek_uvu_directional_sector_2" not in directional_source
    assert "sobek_uvu_directional_sector_0_part_0" in chunk_directional_source
    assert "sobek_uvu_directional_sector_1_part_1" in chunk_directional_source
    assert "sobek_uvu_directional_sector_2_part_1" in chunk_directional_source
    assert "sobek_uvu_directional_sector_3_part_1" in chunk_directional_source
    assert "+= value_3_0" in chunk_directional_source
    assert "d_radial * coupled" in directional_source
    assert "sobek_uvu_directional_grad_x" in directional_backward_source
    assert "sobek_uvu_directional_edge_grad" in directional_backward_source
    assert "template <bool all_active>" in directional_source
    assert "template <bool all_active>" in directional_backward_source
    assert "sobek_uvu_directional_forward_impl<true>" in directional_source
    assert "sobek_uvu_directional_forward_impl<false>" in directional_source
    assert "sobek_uvu_directional_backward_impl<true>" in (
        directional_backward_source
    )
    assert "sobek_uvu_directional_backward_impl<false>" in (
        directional_backward_source
    )
    assert "__builtin_assume(active_dphi)" in directional_backward_source
    assert "const float path_adjoint" in directional_backward_source
    assert "path_adjoint * directional_input" in directional_backward_source
    assert "const float output_adjoint = grad_out" in directional_backward_source
    assert "float radial_1 = 0.0f" in directional_backward_source
    assert "const float phi_value_0" in directional_backward_source
    assert "const float radial_weight_1_0" in directional_backward_source
    assert "sobek_uvu_directional_aggregate_0_1" in directional_backward_source
    assert "sobek_uvu_directional_aggregate_2" in directional_backward_source
    assert "sobek_uvu_directional_aggregate_2_3" in (
        chunk_directional_backward_source
    )
    assert "sobek_uvu_directional_aggregate_2(" not in (
        chunk_directional_backward_source
    )
    assert "sobek_uvu_directional_grad_a_0_1" in (
        chunk_directional_backward_source
    )
    assert "sobek_uvu_directional_grad_a_2_3" in (
        chunk_directional_backward_source
    )
    assert "sobek_uvu_directional_grad_a_2" in directional_backward_source
    assert (
        "coupled_out_0 += grad_out_0_0 * coupled_0_0"
        in directional_backward_source
    )
    assert (
        "coupled_out += grad_out_0 * coupled_0"
        in directional_backward_source
    )
    assert "contracted_0 += value_0_0" not in directional_backward_source
    assert "aggregate[local_node *" in directional_backward_source
    assert "const float4 phi_vector_0" in directional_backward_source
    assert "const float4 d_phi_vector_0" in directional_backward_source
    assert "atomicAdd(" not in directional_backward_source
    assert directional_policy.edge_width == 16
    assert directional_policy.vectorize_phi
    assert directional_policy.embedding_tile == 8
    assert directional_policy.grad_a_group_batches == ((0, 1), (2,))
    assert tuple(
        group.kernel_name
        for group in directional_policy.directional_forward_groups
    ) == ("sector_0", "sector_1")
    assert "chr(10)" not in inspect.getsource(uvu_db_codegen_module)
    assert "__global__" not in inspect.getsource(
        uvu_db_codegen_module
    )

    k12_problem = TPConvProblem.from_specs(
        spec,
        sh_spec,
        spec,
        phi_dim=12,
        instructions=_homogeneous_uvu_instructions(spec, sh_spec),
    )
    k12_layout = _lower_problem(
        k12_problem, device="cpu", dtype=torch.float32
    )
    k12_source = generate_uvu_directional_backward_cuda(k12_layout)
    k12_forward_source = generate_forward_cuda(k12_layout)
    k12_backward_source = generate_uvu_backward_cuda(
        k12_layout, include_sh_grad=True
    )
    k12_policy = _resolve_uvu_double_backward_plan(
        k12_layout, CodegenConfig()
    )
    assert k12_policy.vectorize_phi
    assert "const float4 phi_vector_1" in k12_source
    assert "embedding_tile * 8 + 4 < 12" in k12_source
    assert "embedding_tile * 8 + 4 < 12" in k12_forward_source
    assert "embedding_tile * 8 + 4 < 12" in k12_backward_source
