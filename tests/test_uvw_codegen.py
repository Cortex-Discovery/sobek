from __future__ import annotations

from _tpconv_test_support import (
    CodegenConfig,
    LaunchGeometry,
    SourceArchitecture,
    TPConv,
    TPConvProblem,
    _generate_uvw_backward_cuda,
    _lower_problem,
    _resolve_backward_plan,
    _staged_source_path_batches,
    backward_codegen_module,
    e3nn_backend_for_reference_tests,
    forward_codegen_module,
    generate_double_backward_cuda,
    generate_forward_cuda,
    generate_uvw_backward_cuda,
    inspect,
    receiver_derivative_plan,
    receiver_source_chunk_nodes,
    replace,
    torch,
    uvw_shape,
)

def test_uvw_spec_is_cached_and_receiver_groups_cover_weights(
    monkeypatch,
) -> None:
    problem = TPConvProblem.from_specs(
        "33x0e + 2x1o",
        "1x0e + 1x1o",
        "35x0e + 3x1o + 2x2e",
        phi_dim=3,
    )
    from sobek.kernels.uvw import spec as uvw_spec_module

    uvw_spec_module.lower_uvw_spec.cache_clear()
    original = uvw_spec_module.sparse_cg_table
    calls = 0

    def counting_sparse_cg_table(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        uvw_spec_module, "sparse_cg_table", counting_sparse_cg_table
    )
    first = _lower_problem(problem, device="cpu", dtype=torch.float32)
    second = _lower_problem(problem, device=torch.device("cpu"), dtype=torch.float32)
    assert second is first
    assert calls == len(problem.paths)
    assert tuple(
        (group.out_start, group.out_channels, group.dim_out)
        for group in first.groups
    ) == (
        (0, 35, 1),
        (35, 3, 3),
        (44, 2, 5),
    )
    covered = sum(
        path.in_channels * group.out_channels
        for group in first.groups
        for path in group.paths
    )
    assert covered == first.weight_numel


def test_receiver_codegen_contains_static_runtime_bundle() -> None:
    problem = TPConvProblem.from_specs(
        "4x0e + 3x1o",
        "1x0e + 1x1o + 1x2e",
        "5x0e + 4x1o + 2x2e",
        phi_dim=4,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    config = CodegenConfig()

    forward_source = generate_forward_cuda(layout)
    backward_source = generate_uvw_backward_cuda(
        layout.phi_dim,
        layout.weight_numel,
        layout.x_dim,
        layout.sh_dim,
        layout.out_dim,
        groups,
        config.receiver_scratch_bytes,
        True,
        True,
        False,
        False,
        True,
    )

    assert forward_source.count("__global__ void sobek_receiver_add") == 3
    assert (
        "One thread owns (receiver, output magnetic component"
        in forward_source
    )
    assert "__global__" not in inspect.getsource(forward_codegen_module)
    assert "CUBLAS_COMPUTE_32F_PEDANTIC" in forward_source
    assert "reinterpret_cast<const float4*>" in forward_source
    assert "sobek_si_fused_source_grad_x" in backward_source
    assert "Source-CSR traversal fuses every compatible receiver group" in (
        backward_source
    )
    assert "__global__" not in inspect.getsource(backward_codegen_module)
    assert "void sobek_receiver_backward_cuda" not in inspect.getsource(
        backward_codegen_module
    )
    assert "Build the bounded receiver aggregate" in backward_source
    assert "Edge-owned derivative kernel" in backward_source
    assert "const int input_base" in backward_source
    assert "chunk_source_perms[0]" in backward_source
    assert "switch (m_in)" in backward_source
    assert "if (m_in ==" not in backward_source
    combined = forward_source + backward_source
    for obsolete in (
        "uvu",
        "staged",
        "source_major",
        "scalar_factorized",
        "atomicAdd(",
        "triton",
    ):
        assert obsolete not in combined

    l3_problem = TPConvProblem.from_specs(
        "2x0e + 2x1o + 2x2e + 2x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "2x0e + 2x1o + 2x2e + 2x3o",
        phi_dim=4,
    )
    l3_layout = _lower_problem(l3_problem, device="cpu", dtype=torch.float32)
    common_source = generate_uvw_backward_cuda(
        l3_layout.phi_dim,
        l3_layout.weight_numel,
        l3_layout.x_dim,
        l3_layout.sh_dim,
        l3_layout.out_dim,
        l3_layout.groups,
        config.receiver_scratch_bytes,
        True,
        True,
        True,
        False,
        True,
    )
    assert "node_start, node_count, x.size(0)" in common_source
    assert "auto grad_s_3" in common_source
    assert "sobek_si_fused_source_grad_x" in common_source

    tapered_problem = TPConvProblem.from_specs(
        "16x0e + 16x1o + 8x2e + 4x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "16x0e + 16x1o + 8x2e + 4x3o",
        phi_dim=4,
    )
    tapered_layout = _lower_problem(
        tapered_problem, device="cpu", dtype=torch.float32
    )
    tapered_source = generate_uvw_backward_cuda(
        tapered_layout.phi_dim,
        tapered_layout.weight_numel,
        tapered_layout.x_dim,
        tapered_layout.sh_dim,
        tapered_layout.out_dim,
        tapered_layout.groups,
        config.receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
    )
    assert "sobek_si_fused_source_grad_x" in tapered_source
    assert "sobek_si_cta_source_grad_x_" not in tapered_source
    assert "shared_angular[32]" not in tapered_source
    assert "atomicAdd(" not in common_source
    assert "atomicAdd(" not in tapered_source

    scalar_subwarp_source = generate_uvw_backward_cuda(
        tapered_layout.phi_dim,
        tapered_layout.weight_numel,
        tapered_layout.x_dim,
        tapered_layout.sh_dim,
        tapered_layout.out_dim,
        tapered_layout.groups,
        config.receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
        True,
        16,
        True,
    )
    assert "const int edge_lane = lane & 7;" in scalar_subwarp_source
    assert "const int channel_group = lane / 8;" in scalar_subwarp_source
    assert "offset > 0; offset /= 2" in scalar_subwarp_source
    assert "atomicAdd(" not in scalar_subwarp_source

    low_dim_subwarp_source = generate_uvw_backward_cuda(
        tapered_layout.phi_dim,
        tapered_layout.weight_numel,
        tapered_layout.x_dim,
        tapered_layout.sh_dim,
        tapered_layout.out_dim,
        tapered_layout.groups,
        config.receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
        True,
        16,
        3,
    )
    assert scalar_subwarp_source.count("const int edge_lane = lane & 7;") == 1
    assert low_dim_subwarp_source.count("const int edge_lane = lane & 7;") == 2

    high_dim_subwarp_source = generate_uvw_backward_cuda(
        tapered_layout.phi_dim,
        tapered_layout.weight_numel,
        tapered_layout.x_dim,
        tapered_layout.sh_dim,
        tapered_layout.out_dim,
        tapered_layout.groups,
        config.receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
        True,
        16,
        3,
        16,
    )
    assert high_dim_subwarp_source.count("const int edge_lane = lane & 7;") == 2
    assert high_dim_subwarp_source.count("const int edge_lane = lane & 15;") == 2


def test_receiver_source_channel_tile_respects_register_budget() -> None:
    assert SourceArchitecture.channel_tile(1) == 4
    assert SourceArchitecture.channel_tile(3) == 4
    assert SourceArchitecture.channel_tile(5) == 4
    assert SourceArchitecture.channel_tile(7) == 4
    assert SourceArchitecture.channel_tile(9) == 1


def test_uvw_backward_policy_captures_complete_shape_decision() -> None:
    problem = TPConvProblem.from_specs(
        "64x0e + 32x1o + 16x2e + 8x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "64x0e + 32x1o + 16x2e + 8x3o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    config = CodegenConfig(receiver_scratch_bytes=1024)
    policy = _resolve_backward_plan(
        groups=groups,
        phi_dim=layout.phi_dim,
        compute_grad_radial_linear=True,
    )
    shape = uvw_shape(groups)

    assert shape.group_count == 4
    assert max(group.dim_out for group in groups) == 7
    assert shape.input_multiplicities == frozenset((64, 32, 16, 8))
    assert policy.vectorize_receiver_phi
    assert len(policy.source_inputs) == len(shape.source_inputs)
    assert tuple(input_policy.channel_tile for input_policy in policy.source_inputs) == (
        16,
        16,
        4,
        4,
    )
    assert all(
        input_policy.executor == "subwarp"
        and input_policy.edge_width == 8
        and input_policy.reassociate_angular
        for input_policy in policy.source_inputs
    )
    assert tuple(
        input_policy.common_phi_loop for input_policy in policy.source_inputs
    ) == (False, False, True, True)
    assert policy.edge_subwarp
    assert policy.source_launch == LaunchGeometry(8, 128)
    assert replace(policy, vectorize_receiver_phi=False) != policy

    k17_policy = _resolve_backward_plan(
        groups=groups,
        phi_dim=17,
        compute_grad_radial_linear=True,
    )
    assert not k17_policy.vectorize_receiver_phi


def test_generated_sources_are_independent_of_runtime_graph_shape() -> None:
    problem = TPConvProblem.from_specs(
        "4x0e + 4x1o + 4x2e",
        "1x0e + 1x1o + 1x2e",
        "4x0e + 4x1o + 4x2e",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    config = CodegenConfig(receiver_scratch_bytes=4096)
    backward_policy = _resolve_backward_plan(
        groups=groups,
        phi_dim=layout.phi_dim,
        compute_grad_radial_linear=True,
    )
    backward_source = _generate_uvw_backward_cuda(
        layout.phi_dim,
        layout.weight_numel,
        layout.x_dim,
        layout.sh_dim,
        layout.out_dim,
        groups,
        config.receiver_scratch_bytes,
        True,
        True,
        True,
        backward_policy,
    )

    assert "use_common_source_chunks" in backward_source
    assert "All receiver groups share one bounded node chunk" in backward_source
    assert "const int64_t chunk_nodes = source_chunk_nodes[3];" in (
        backward_source
    )
    assert "One receiver group owns bounded grad-S" in backward_source

    sources = []
    for node_count, retained in ((8, ()), (2048, tuple(range(len(groups))))):
        plan = receiver_derivative_plan(
            groups,
            active_dx=True,
            active_dsh=True,
            active_dphi=True,
            active_dA=True,
            node_count=node_count,
            element_size=4,
            scratch_bytes=config.receiver_scratch_bytes,
            common_group_chunk=False,
            retained_primal_groups=retained,
        )
        sources.append(generate_double_backward_cuda(layout, plan))

    assert sources[0] == sources[1]
    double_backward_source = sources[0]
    assert "source_slot = 3;" in double_backward_source
    assert "const int64_t indexed_chunk_nodes = use_chunk_index" in (
        double_backward_source
    )
    assert "source_chunk_begin = use_chunk_index" in double_backward_source
    assert "node_start += derivative_chunk_nodes" in double_backward_source
    assert "parent_start" not in double_backward_source
    assert "sobek_db_aggregate_0_retained" in sources[0]
    assert "if (primal_retained)" in sources[0]


def test_source_low_dim_tile_policy_tracks_layout_structure() -> None:
    def groups(irreps: str):
        problem = TPConvProblem.from_specs(
            irreps,
            "1x0e + 1x1o + 1x2e + 1x3o",
            irreps,
            phi_dim=16,
        )
        layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
        return layout.groups

    l1 = groups("64x0e + 32x1o")
    l2 = groups("64x0e + 32x1o + 16x2e")
    equal_multiplicity_groups = groups("32x0e + 32x1o + 32x2e + 32x3o")
    varying_multiplicity_groups = groups("64x0e + 32x1o + 16x2e + 8x3o")

    l1_policy = SourceArchitecture.resolve(l1, 16)
    l2_policy = SourceArchitecture.resolve(l2, 16)
    equal_policy = SourceArchitecture.resolve(equal_multiplicity_groups, 16)
    varying_policy = SourceArchitecture.resolve(
        varying_multiplicity_groups, 16
    )
    assert l1_policy.low_dim_channel_tile == 32
    assert l2_policy.low_dim_channel_tile == 4
    assert equal_policy.low_dim_channel_tile == 4
    assert varying_policy.low_dim_channel_tile == 16
    assert l1_policy.subwarp_max_dim == 0
    assert l2_policy.subwarp_max_dim == 0
    assert equal_policy.subwarp_max_dim == 0
    assert varying_policy.subwarp_max_dim == 3
    assert equal_policy.high_dim_subwarp_width == 0
    assert varying_policy.high_dim_subwarp_width == 8
    assert l1_policy.launch_for(
        l1_policy.input_plans(l1)
    ) == LaunchGeometry(4, 256)
    assert l2_policy.launch_for(
        l2_policy.input_plans(l2)
    ) == LaunchGeometry(4, 256)
    assert equal_policy.launch_for(
        equal_policy.input_plans(equal_multiplicity_groups)
    ) == LaunchGeometry(4, 256)
    assert varying_policy.launch_for(
        varying_policy.input_plans(varying_multiplicity_groups)
    ) == LaunchGeometry(8, 128)
    assert equal_policy.uniform_subgroups
    assert SourceArchitecture.resolve(
        equal_multiplicity_groups, 2
    ).uniform_subgroups
    assert SourceArchitecture.resolve(
        equal_multiplicity_groups, 4
    ).uniform_subgroups
    assert not varying_policy.uniform_subgroups
    assert equal_policy.cta_shared
    assert SourceArchitecture.resolve(
        equal_multiplicity_groups, 64
    ).cta_shared
    assert not SourceArchitecture.resolve(
        equal_multiplicity_groups, 128
    ).cta_shared
    assert not varying_policy.cta_shared

    assert not _resolve_backward_plan(
        groups=l1,
        phi_dim=16,
        compute_grad_radial_linear=True,
    ).edge_subwarp
    assert _resolve_backward_plan(
        groups=l2,
        phi_dim=16,
        compute_grad_radial_linear=True,
    ).edge_subwarp
    assert _resolve_backward_plan(
        groups=equal_multiplicity_groups,
        phi_dim=16,
        compute_grad_radial_linear=True,
    ).edge_subwarp
    assert _resolve_backward_plan(
        groups=varying_multiplicity_groups,
        phi_dim=16,
        compute_grad_radial_linear=True,
    ).edge_subwarp

    direct, reassociated = SourceArchitecture.angular_work(l2, 16)
    assert direct > reassociated
    assert not l2_policy.reassociate_angular
    assert not SourceArchitecture.resolve(
        l2, 2
    ).reassociate_angular
    assert not SourceArchitecture.resolve(l2, 4).reassociate_angular
    assert equal_policy.reassociate_angular
    assert varying_policy.reassociate_angular
    assert (
        SourceArchitecture.cta_shared_bytes(
            equal_multiplicity_groups, 16
        )
        == 18_176
    )


def test_source_reassociation_exactly_tracks_parallel_executor() -> None:
    profiles = (
        "64x0e + 64x1o",
        "128x0e + 64x1o",
        "64x0e + 64x1o + 64x2e",
        "128x0e + 64x1o + 32x2e",
        "32x0e + 32x1o + 32x2e + 32x3o",
        "128x0e + 64x1o + 32x2e + 16x3o",
    )
    for irreps in profiles:
        problem = TPConvProblem.from_specs(
            irreps,
            "1x0e + 1x1o + 1x2e + 1x3o",
            irreps,
            phi_dim=16,
        )
        layout = _lower_problem(
            problem, device="cpu", dtype=torch.float32
        )
        groups = layout.groups
        architecture = SourceArchitecture.resolve(groups, 16)
        source_plans = architecture.input_plans(groups)
        assert architecture.reassociate_angular == any(
            plan.executor != "warp" for plan in source_plans
        )
        assert architecture.reassociate_angular == (len(groups) == 4)


def test_uniform_multiplicity_source_subgroups_preserve_logical_tiles() -> None:
    problem = TPConvProblem.from_specs(
        "32x0e + 32x1o + 32x2e + 32x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "32x0e + 32x1o + 32x2e + 32x3o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    source = generate_uvw_backward_cuda(
        layout.phi_dim,
        layout.weight_numel,
        layout.x_dim,
        layout.sh_dim,
        layout.out_dim,
        groups,
        CodegenConfig().receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
        True,
        4,
        0,
        0,
        SourceArchitecture.resolve(groups, layout.phi_dim).uniform_subgroups,
    )

    assert source.count("const int edge_lane = lane & 7;") == 4
    assert "const int channel_group = lane / 8;" in source
    assert "const int input_base = (input_warp - " in source
    assert " * 4\n        + channel_group * 1;" in source
    assert "atomicAdd(" not in source

    assert source.count("const float phi_value = __shfl_sync") == 4

    shared_source = generate_uvw_backward_cuda(
        layout.phi_dim,
        layout.weight_numel,
        layout.x_dim,
        layout.sh_dim,
        layout.out_dim,
        groups,
        CodegenConfig().receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
        True,
        4,
        0,
        0,
        True,
        (),
        True,
    )
    assert "__shared__ float source_phi[512];" in shared_source
    assert "__shared__ float source_angular[" in shared_source
    assert "source_phi[emb * 32 + edge_slot]" in shared_source
    assert shared_source.count("#pragma unroll 2") == 2 * shared_source.count(
        "const int64_t local_node = source_local_nodes[edge_slot];"
    )
    assert "__syncthreads();" in shared_source
    assert "const float phi_value = __shfl_sync" not in shared_source
    assert "atomicAdd(" not in shared_source

    tapered_problem = TPConvProblem.from_specs(
        "64x0e + 32x1o + 16x2e + 8x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "64x0e + 32x1o + 16x2e + 8x3o",
        phi_dim=16,
    )
    tapered_layout = _lower_problem(
        tapered_problem, device="cpu", dtype=torch.float32
    )
    tapered_groups = tapered_layout.groups
    tapered_source = generate_uvw_backward_cuda(
        tapered_layout.phi_dim,
        tapered_layout.weight_numel,
        tapered_layout.x_dim,
        tapered_layout.sh_dim,
        tapered_layout.out_dim,
        tapered_groups,
        CodegenConfig().receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
        True,
        16,
        3,
        8,
        False,
    )
    assert tapered_source.count("const int edge_lane = lane & 7;") == 4
    assert tapered_source.count("const float phi_value = __shfl_sync") == 12
    assert tapered_source.count("#pragma unroll 4") == 10
    assert tapered_source.count(
        "reinterpret_cast<const float4*>(grad_s_"
    ) == 40

    edge_subwarp_source = generate_uvw_backward_cuda(
        tapered_layout.phi_dim,
        tapered_layout.weight_numel,
        tapered_layout.x_dim,
        tapered_layout.sh_dim,
        tapered_layout.out_dim,
        tapered_groups,
        CodegenConfig().receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
        True,
        16,
        3,
        8,
        False,
        (),
        False,
        True,
    )
    assert edge_subwarp_source.count(
        "0xffffu << (edge_group * 16)"
    ) == 4
    assert "_wide(" not in edge_subwarp_source
    assert "_narrow(" not in edge_subwarp_source
    assert "atomicAdd(" not in edge_subwarp_source

    odd_problem = TPConvProblem.from_specs(
        "18x0e + 10x1o + 6x2e + 2x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "18x0e + 10x1o + 6x2e + 2x3o",
        phi_dim=16,
    )
    odd_layout = _lower_problem(
        odd_problem, device="cpu", dtype=torch.float32
    )
    odd_source = generate_uvw_backward_cuda(
        odd_layout.phi_dim,
        odd_layout.weight_numel,
        odd_layout.x_dim,
        odd_layout.sh_dim,
        odd_layout.out_dim,
        odd_layout.groups,
        CodegenConfig().receiver_scratch_bytes,
        True,
        True,
        True,
        True,
        True,
        True,
        16,
        3,
        8,
        False,
    )
    assert "reinterpret_cast<const float4*>(grad_s_" not in odd_source


def test_common_source_requires_high_path_scratch_overflow() -> None:
    balanced = TPConvProblem.from_specs(
        "4x0e + 4x1o + 4x2e + 4x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "4x0e + 4x1o + 4x2e + 4x3o",
        phi_dim=16,
    )
    balanced_layout = _lower_problem(
        balanced, device="cpu", dtype=torch.float32
    )
    groups = balanced_layout.groups
    config = CodegenConfig(receiver_scratch_bytes=512 * 1024)

    assert receiver_source_chunk_nodes(1, groups, config) is None
    assert receiver_source_chunk_nodes(1024, groups, config) is not None


def test_staged_source_path_pairing_is_static_when_eligible() -> None:
    problem = TPConvProblem.from_specs(
        "128x0e + 64x1o + 64x2e",
        "1x0e + 1x1o + 1x2e",
        "128x0e + 64x1o + 64x2e",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    config = CodegenConfig()
    assert _resolve_backward_plan(
        groups=groups,
        phi_dim=layout.phi_dim,
        compute_grad_radial_linear=True,
    ).staged_source_pair_min_channels == 64
    assert _resolve_backward_plan(
        groups=groups,
        phi_dim=32,
        compute_grad_radial_linear=True,
    ).staged_source_pair_min_channels == 64
    assert _resolve_backward_plan(
        groups=groups,
        phi_dim=33,
        compute_grad_radial_linear=True,
    ).staged_source_pair_min_channels == 0
    assert _staged_source_path_batches(groups[1], 64) == (
        (0,),
        (1, 2),
        (3,),
    )
    assert _staged_source_path_batches(groups[2], 64) == (
        (0,),
        (1,),
        (2, 3),
    )
    balanced = TPConvProblem.from_specs(
        "32x0e + 32x1o + 32x2e",
        "1x0e + 1x1o + 1x2e",
        "32x0e + 32x1o + 32x2e",
        phi_dim=16,
    )
    balanced_layout = _lower_problem(
        balanced, device="cpu", dtype=torch.float32
    )
    assert all(
        all(len(batch) == 1 for batch in _staged_source_path_batches(group, 64))
        for group in balanced_layout.groups
    )

    source = generate_uvw_backward_cuda(
        layout.phi_dim,
        layout.weight_numel,
        layout.x_dim,
        layout.sh_dim,
        layout.out_dim,
        groups,
        config.receiver_scratch_bytes,
        True,
        True,
        False,
        False,
        True,
        staged_source_pair_min_channels=64,
    )
    assert "sobek_si_grad_x_128_1_2" in source
    assert "sobek_si_grad_x_320_2_3" in source


def test_receiver_chunk_source_index_preserves_edge_order() -> None:
    module = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=1, internal_weights=False
    )
    edge_index = torch.tensor(
        [[0, 1, 0, 2, 1, 2], [0, 0, 1, 2, 3, 3]],
        dtype=torch.long,
    )

    graph = module._prepare_graph(edge_index, 4, None, (2,))
    (
        chunk_source_perm,
        chunk_source_nodes,
        chunk_source_edge_ptr,
        chunk_source_pair_ptr,
    ) = graph.source_chunks[0]

    assert graph.source_chunk_nodes == (2,)
    assert chunk_source_perm.tolist() == [0, 2, 1, 4, 3, 5]
    assert chunk_source_nodes.tolist() == [0, 1, 1, 2]
    assert chunk_source_edge_ptr.tolist() == [0, 2, 3, 4, 6]
    assert chunk_source_pair_ptr.tolist() == [0, 2, 4]
