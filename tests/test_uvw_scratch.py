from __future__ import annotations

from _tpconv_test_support import (
    CodegenConfig,
    LaunchGeometry,
    TPConv,
    TPConvGraph,
    TPConvProblem,
    _group_aggregate_kernel,
    _lower_problem,
    _resolve_backward_plan,
    _resolve_uvw_double_backward_plan,
    _use_retained_primal_chunk_plan,
    allocate_receiver_aggregates,
    db_codegen_module,
    e3nn_backend_for_reference_tests,
    generate_double_backward_cuda,
    generate_forward_cuda,
    generate_uvw_backward_cuda,
    inspect,
    receiver_aggregate_indices,
    receiver_derivative_plan,
    receiver_source_chunk_nodes,
    receiver_source_chunk_schedule,
    torch,
)

def test_tpconv_graph_reuses_prepared_topology_across_layers() -> None:
    edge_index = torch.tensor(
        [[2, 0, 1, 2], [1, 0, 1, 0]], dtype=torch.long
    )
    graph = TPConvGraph(edge_index, num_nodes=3)

    assert graph.edge_perm.tolist() == [1, 3, 0, 2]
    assert graph.edge_index.tolist() == [[0, 2, 2, 1], [0, 0, 1, 1]]
    assert graph.row_ptr.tolist() == [0, 2, 4, 4]
    assert graph.source_perm.tolist() == [0, 3, 1, 2]
    assert graph.source_row_ptr.tolist() == [0, 1, 2, 4]

    first = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=1, internal_weights=False
    )
    second = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=1, internal_weights=False
    )
    first_execution = first._prepare_graph(graph, 3, None, (2,))
    second_execution = second._prepare_graph(graph, 3, None, (2,))

    assert second_execution is first_execution
    assert first_execution.edge_index.data_ptr() == graph.edge_index.data_ptr()
    assert second_execution.edge_index.data_ptr() == graph.edge_index.data_ptr()
    assert (
        second_execution.source_chunks[0][0].data_ptr()
        == first_execution.source_chunks[0][0].data_ptr()
    )

    different_schedule = first._prepare_graph(graph, 3, None, (1,))
    repeated_schedule = second._prepare_graph(graph, 3, None, (1,))

    assert different_schedule is not first_execution
    assert repeated_schedule is different_schedule
    assert len(graph._prepared_executions) == 2


def test_tpconv_graph_bypasses_cache_for_inference_tensors() -> None:
    module = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=1, internal_weights=False
    )
    edge_index = torch.tensor(
        [[0, 1, 2, 0], [0, 0, 1, 2]], dtype=torch.long
    )
    cached = module._prepare_graph(edge_index, 3, None)

    with torch.inference_mode():
        inference_edge_index = edge_index.clone()
        inference_sender_perm = torch.argsort(
            inference_edge_index[0], stable=True
        )
        inference_graph = TPConvGraph(inference_edge_index, num_nodes=3)

    raw_prepared = module._prepare_graph(inference_edge_index, 3, None)
    sender_prepared = module._prepare_graph(
        edge_index, 3, inference_sender_perm
    )
    graph_prepared = module._prepare_graph(inference_graph, 3, None)
    second_module = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=1, internal_weights=False
    )
    repeated_graph_prepared = second_module._prepare_graph(
        inference_graph, 3, None
    )

    assert raw_prepared is not cached
    assert sender_prepared is not cached
    assert graph_prepared is not cached
    assert repeated_graph_prepared is graph_prepared
    assert module._prepared_graph is cached


def test_tpconv_graph_does_not_cache_topology_created_in_inference_mode() -> None:
    module = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=1, internal_weights=False
    )
    edge_index = torch.tensor(
        [[0, 1, 2, 0], [0, 0, 1, 2]], dtype=torch.long
    )

    with torch.inference_mode():
        first = module._prepare_graph(edge_index, 3, None)
        second = module._prepare_graph(edge_index, 3, None)

    assert first is not second
    assert module._graph_key is None
    assert module._prepared_graph is None


def test_tpconv_graph_separates_eager_and_inference_preparation() -> None:
    edge_index = torch.tensor(
        [[0, 1, 2, 0], [0, 0, 1, 2]], dtype=torch.long
    )
    graph = TPConvGraph(edge_index, num_nodes=3)
    first = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=1, internal_weights=False
    )
    second = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=1, internal_weights=False
    )

    eager = first._prepare_graph(graph, 3, None, (2,))
    with torch.inference_mode():
        inference = first._prepare_graph(graph, 3, None, (2,))
        repeated_inference = second._prepare_graph(graph, 3, None, (2,))
    repeated_eager = second._prepare_graph(graph, 3, None, (2,))

    assert inference is not eager
    assert repeated_inference is inference
    assert repeated_eager is eager
    assert len(graph._prepared_executions) == 2


def test_receiver_chunk_source_index_aligns_with_double_backward() -> None:
    problem = TPConvProblem.from_specs(
        "32x0e + 32x1o + 32x2e + 32x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "32x0e + 32x1o + 32x2e + 32x3o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups

    chunk_nodes = receiver_source_chunk_nodes(
        1024, groups, CodegenConfig()
    )

    assert chunk_nodes == 388
    assert receiver_source_chunk_nodes(
        904, groups, CodegenConfig()
    ) == 388
    assert receiver_source_chunk_nodes(
        1024,
        groups,
        CodegenConfig(receiver_scratch_bytes=64 * 1024 * 1024),
    ) == 194
    assert receiver_source_chunk_nodes(
        1024,
        groups,
        CodegenConfig(receiver_scratch_bytes=192 * 1024 * 1024),
    ) is None
    assert receiver_source_chunk_schedule(
        1024, groups, CodegenConfig()
    ) == (None, None, None, None, 388)
    assert receiver_source_chunk_schedule(
        1024,
        groups,
        CodegenConfig(),
        compute_grad_radial_linear=False,
    ) == (None, None, None, None, 388)


def test_varying_receiver_common_source_chunk_uses_configured_budget() -> None:
    problem = TPConvProblem.from_specs(
        "128x0e + 64x1o + 64x2e + 64x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "128x0e + 64x1o + 64x2e + 64x3o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups

    assert receiver_source_chunk_nodes(
        2048, groups, CodegenConfig()
    ) == 166
    assert receiver_source_chunk_nodes(
        2048,
        groups,
        CodegenConfig(receiver_scratch_bytes=64 * 1024 * 1024),
    ) == 74
    assert receiver_source_chunk_nodes(
        2048,
        groups,
        CodegenConfig(receiver_scratch_bytes=192 * 1024 * 1024),
    ) == 249


def test_receiver_aggregate_cache_is_bounded_by_scratch() -> None:
    problem = TPConvProblem.from_specs(
        "4x0e + 2x1o",
        "1x0e + 1x1o",
        "4x0e + 2x1o",
        phi_dim=4,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    x = torch.empty(128, problem.node_irreps.dim)
    config = CodegenConfig()

    aggregates = allocate_receiver_aggregates(x, layout, config)

    assert len(aggregates) == len(layout.groups)
    assert receiver_aggregate_indices(
        x.shape[0], x.element_size(), layout.groups, config
    ) == tuple(
        index
        for index, aggregate in enumerate(aggregates)
        if aggregate.numel() != 0
    )
    assert sum(value.nbytes for value in aggregates) <= config.receiver_scratch_bytes
    first_group = layout.groups[0]
    first_group_bytes = (
        x.shape[0]
        * first_group.dim_out
        * first_group.inner
        * x.element_size()
    )
    partial = allocate_receiver_aggregates(
        x,
        layout,
        CodegenConfig(receiver_scratch_bytes=first_group_bytes),
    )
    assert len(partial) == len(layout.groups)
    assert partial[0].numel() != 0
    assert all(value.numel() == 0 for value in partial[1:])
    assert allocate_receiver_aggregates(
        x, layout, CodegenConfig(receiver_scratch_bytes=1)
    ) == ()


def test_nonuniform_l3_receiver_aggregate_cache_maximizes_saved_work() -> None:
    problem = TPConvProblem.from_specs(
        "4x0e + 3x1o + 2x2e + 1x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "4x0e + 3x1o + 2x2e + 1x3o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    x = torch.empty(8, problem.node_irreps.dim)
    groups = layout.groups
    highest = groups[-1]
    highest_bytes = (
        x.shape[0]
        * highest.dim_out
        * highest.inner
        * x.element_size()
    )

    aggregates = allocate_receiver_aggregates(
        x,
        layout,
        CodegenConfig(receiver_scratch_bytes=highest_bytes),
    )

    retained = [
        index for index, value in enumerate(aggregates) if value.numel()
    ]
    assert retained == [0, 2]


def test_receiver_aggregate_cache_selects_highest_saved_work() -> None:
    problem = TPConvProblem.from_specs(
        "128x0e + 64x1o + 64x2e",
        "1x0e + 1x1o + 1x2e",
        "128x0e + 64x1o + 64x2e",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    x = torch.empty(8, problem.node_irreps.dim)
    groups = layout.groups
    middle_group = groups[1]
    middle_group_bytes = (
        x.shape[0]
        * middle_group.dim_out
        * middle_group.inner
        * x.element_size()
    )

    aggregates = allocate_receiver_aggregates(
        x,
        layout,
        CodegenConfig(receiver_scratch_bytes=middle_group_bytes),
    )

    retained = [
        index for index, value in enumerate(aggregates) if value.numel()
    ]
    assert retained == [1]


def test_group_aggregate_specialization_is_static() -> None:
    expected = {
        "32x0e + 32x1o + 32x2e + 32x3o": (1, 2, 3),
        "64x0e + 32x1o + 16x2e + 8x3o": (1, 2, 3),
    }
    config = CodegenConfig()
    for irreps, indices in expected.items():
        problem = TPConvProblem.from_specs(
            irreps,
            "1x0e + 1x1o + 1x2e + 1x3o",
            irreps,
            phi_dim=16,
        )
        layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
        groups = layout.groups

        assert _resolve_backward_plan(
            groups=groups,
            phi_dim=layout.phi_dim,
            compute_grad_radial_linear=True,
        ).specialized_group_aggregates == indices
        assert _resolve_backward_plan(
            groups=groups,
            phi_dim=layout.phi_dim,
            compute_grad_radial_linear=False,
        ).specialized_group_aggregates == ()

    kernel = _group_aggregate_kernel(
        groups[3],
        phi_dim=layout.phi_dim,
        x_dim=layout.x_dim,
        sh_dim=layout.sh_dim,
        vectorize_phi=True,
        fixed_m_out=0,
    )
    assert "sobek_si_group_aggregate_240_m0" in kernel
    assert "if (m_out ==" not in kernel

    forward_source = generate_forward_cuda(layout)
    assert "sobek_receiver_aggregate_1_m0_1_2" in forward_source
    assert "sobek_receiver_aggregate_3_m0_1_2_3" in forward_source
    assert "sobek_receiver_aggregate_3_m4_5_6" in forward_source
    assert "sobek_receiver_aggregate_3_m0(" not in forward_source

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
        True,
        True,
        specialized_group_aggregates=indices,
    )
    assert "sobek_si_group_aggregate_64_m0_1_2" in source
    assert "sobek_si_group_aggregate_240_m0_1_2_3" in source
    assert "sobek_si_group_aggregate_240_m4_5_6" in source
    assert "sobek_si_group_aggregate_240_m0(" not in source


def test_receiver_derivative_plan_tracks_states_outputs_and_chunks() -> None:
    problem = TPConvProblem.from_specs(
        "2x0e + 1x1o + 1x2e",
        "1x0e + 1x1o + 1x2e",
        "2x0e + 1x1o + 1x2e",
        phi_dim=3,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    plan = receiver_derivative_plan(
        groups,
        active_dx=True,
        active_dsh=False,
        active_dphi=True,
        active_dA=False,
        node_count=128,
        element_size=4,
        scratch_bytes=4096,
        common_group_chunk=True,
    )

    assert plan.required_dS
    assert plan.required_grad_S
    assert not plan.required_S
    assert not plan.required_dgrad_S
    assert plan.output_grad_x
    assert plan.output_grad_sh
    assert plan.output_grad_phi
    assert plan.output_grad_A
    assert len(plan.chunks) > 1 or plan.chunks[0].node_chunk_size < 128
    assert all(chunk.scratch_bytes <= 4096 for chunk in plan.chunks)

    source = generate_double_backward_cuda(layout, plan)
    assert "Receiver-owned primal and directional aggregate" in source
    assert "Edge-owned Hessian terms" in source
    assert "Source-CSR traversal contracts" in source
    assert "__global__" not in inspect.getsource(db_codegen_module)
    assert "void sobek_receiver_double_backward_cuda" not in inspect.getsource(
        db_codegen_module
    )
    assert "sobek_db_aggregate" in source
    assert "sobek_db_edge" in source
    assert "sobek_db_source" in source
    assert source.count("__global__ void sobek_db_pack_radial(") == 1
    assert source.count("__global__ void sobek_db_unpack_grad_a(") == 1
    assert "Execute the complete bounded UVW double-backward schedule" in source
    assert "int64_t operation" not in source
    assert "atomicAdd(" not in source
    assert "edge_weight" not in source


def test_receiver_derivative_plan_uses_scratch_fit_high_path_chunks() -> None:
    problem = TPConvProblem.from_specs(
        "4x0e + 4x1o + 4x2e + 4x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "4x0e + 4x1o + 4x2e + 4x3o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    plan = receiver_derivative_plan(
        groups,
        active_dx=True,
        active_dsh=True,
        active_dphi=True,
        active_dA=True,
        node_count=4096,
        element_size=4,
        scratch_bytes=128 * 1024 * 1024,
        common_group_chunk=False,
    )

    assert len(plan.chunks) == 3
    assert plan.chunks[0].group_start == 0
    assert plan.chunks[0].group_end == 2
    assert plan.chunks[0].node_chunk_size == 4096
    assert plan.chunks[-1].group_end == len(groups)
    assert plan.chunks[-1].node_chunk_size < 4096

    source = generate_double_backward_cuda(layout, plan, True)
    assert "const int input_base" in source
    assert "angular_3_" in source
    assert "dangular_3_" in source
    assert "const float4 phi_vector_0" in source
    assert "atomicAdd(" not in source


def test_receiver_derivative_plan_excludes_retained_primal_scratch() -> None:
    problem = TPConvProblem.from_specs(
        "32x0e + 32x1o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "32x0e + 32x1o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    common = dict(
        active_dx=True,
        active_dsh=True,
        active_dphi=True,
        active_dA=True,
        node_count=2048,
        element_size=4,
        scratch_bytes=128 * 1024 * 1024,
        common_group_chunk=False,
    )
    recomputed = receiver_derivative_plan(groups, **common)
    retained = receiver_derivative_plan(
        groups, retained_primal_groups=(0, 1), **common
    )

    assert len(recomputed.chunks) == 2
    assert len(retained.chunks) == 1
    assert retained.chunks[0].group_start == 0
    assert retained.chunks[0].group_end == 2
    assert retained.chunks[0].node_chunk_size == 2048
    assert _use_retained_primal_chunk_plan(
        retained, len(groups), 2048
    )
    assert not _use_retained_primal_chunk_plan(
        recomputed, len(groups), 2048
    )


def test_double_backward_fuses_only_complete_adjoint_state_contractions() -> None:
    problem = TPConvProblem.from_specs(
        "4x0e + 4x1o + 4x2e + 4x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "4x0e + 4x1o + 4x2e + 4x3o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    complete = receiver_derivative_plan(
        groups,
        active_dx=True,
        active_dsh=True,
        active_dphi=True,
        active_dA=True,
        node_count=64,
        element_size=4,
        scratch_bytes=128 * 1024 * 1024,
        common_group_chunk=True,
    )
    partial = receiver_derivative_plan(
        groups,
        active_dx=True,
        active_dsh=True,
        active_dphi=True,
        active_dA=False,
        node_count=64,
        element_size=4,
        scratch_bytes=128 * 1024 * 1024,
        common_group_chunk=True,
    )

    complete_policy = _resolve_uvw_double_backward_plan(
        groups=groups,
        phi_dim=layout.phi_dim,
        derivative_plan=complete,
    )
    partial_policy = _resolve_uvw_double_backward_plan(
        groups=groups,
        phi_dim=layout.phi_dim,
        derivative_plan=partial,
    )
    assert complete_policy.adjoint_state_layout == "interleaved"
    assert complete_policy.vectorize_adjoint_pairs
    assert partial_policy.adjoint_state_layout == "separate"
    assert not partial_policy.vectorize_adjoint_pairs
    assert complete_policy.pair_source_paths
    assert not partial_policy.pair_source_paths
    assert not _resolve_uvw_double_backward_plan(
        groups=groups[:1],
        phi_dim=layout.phi_dim,
        derivative_plan=complete,
    ).pair_source_paths
    source = generate_double_backward_cuda(
        layout,
        complete,
        vectorize_phi=True,
        fuse_adjoint_state=True,
    )
    assert "h_0_0_" in source
    assert "h_1_0_" in source
    first_group = groups[0]
    assert (
        f"S[(local_node * {first_group.dim_out} + m_out) * "
        f"{first_group.inner}"
    ) in source
    assert (
        f"dS[(local_node * {first_group.dim_out} + m_out) * "
        f"{first_group.inner}"
    ) in source
    assert f" + {first_group.inner}] * phi_value" in source
    assert "atomicAdd(" not in source
    assert "edge_weight" not in source
    interleaved_source = generate_double_backward_cuda(
        layout,
        complete,
        vectorize_phi=True,
        fuse_adjoint_state=True,
        interleave_adjoint_elements=True,
    )
    assert "const float2 adjoint_" in interleaved_source
    vector_source = generate_double_backward_cuda(
        layout,
        complete,
        vectorize_phi=True,
        fuse_adjoint_state=True,
        interleave_adjoint_elements=True,
        vectorize_adjoint_pairs=True,
    )
    assert "const float4 adjoint_pair_" in vector_source
    retained_source = generate_double_backward_cuda(
        layout,
        complete,
        vectorize_phi=True,
        fuse_adjoint_state=True,
        interleave_adjoint_elements=True,
        vectorize_adjoint_pairs=True,
        retained_primal_groups=(0,),
    )
    assert retained_source == vector_source
    retained_aggregate = retained_source.split(
        "__global__ void sobek_db_aggregate_0_retained(", 1
    )[1].split("__global__", 1)[0]
    assert "float values[" not in retained_aggregate
    assert "float d_values[" in retained_aggregate
    assert "if (primal_retained)" in retained_source


def test_fixed_sh_source_pairing_is_l2_only() -> None:
    def fixed_sh_plan(irreps: str):
        max_l = irreps.count("+")
        sh = " + ".join(
            f"1x{l}{'e' if l % 2 == 0 else 'o'}"
            for l in range(max_l + 1)
        )
        problem = TPConvProblem.from_specs(irreps, sh, irreps, phi_dim=16)
        layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
        groups = layout.groups
        plan = receiver_derivative_plan(
            groups,
            active_dx=True,
            active_dsh=False,
            active_dphi=True,
            active_dA=True,
            node_count=64,
            element_size=4,
            scratch_bytes=128 * 1024 * 1024,
            common_group_chunk=True,
        )
        return plan, groups

    l2_plan, l2_groups = fixed_sh_plan("32x0e + 32x1o + 32x2e")
    l3_plan, l3_groups = fixed_sh_plan(
        "32x0e + 32x1o + 32x2e + 32x3o"
    )

    assert _resolve_uvw_double_backward_plan(
        groups=l2_groups,
        phi_dim=16,
        derivative_plan=l2_plan,
    ).pair_source_paths
    assert not _resolve_uvw_double_backward_plan(
        groups=l3_groups,
        phi_dim=16,
        derivative_plan=l3_plan,
    ).pair_source_paths


def test_double_backward_source_geometry_requires_wide_varying_l3() -> None:
    def geometry(irreps: str) -> tuple[int, int]:
        problem = TPConvProblem.from_specs(
            irreps,
            "1x0e + 1x1o + 1x2e + 1x3o",
            irreps,
            phi_dim=16,
        )
        layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
        groups = layout.groups
        plan = receiver_derivative_plan(
            groups,
            active_dx=True,
            active_dsh=True,
            active_dphi=True,
            active_dA=True,
            node_count=64,
            element_size=4,
            scratch_bytes=128 * 1024 * 1024,
            common_group_chunk=True,
        )
        return _resolve_uvw_double_backward_plan(
            groups=groups,
            phi_dim=layout.phi_dim,
            derivative_plan=plan,
        ).source_launch

    assert geometry("128x0e + 64x1o + 64x2e + 64x3o") == LaunchGeometry(8, 256)
    assert geometry("64x0e + 64x1o + 64x2e + 64x3o") == LaunchGeometry(4, 256)
    assert geometry("32x0e + 32x1o + 32x2e + 32x3o") == LaunchGeometry(4, 256)
    assert geometry("128x0e + 64x1o + 64x2e") == LaunchGeometry(4, 256)


def test_double_backward_uses_current_nonuniform_l3_ownership() -> None:
    problem = TPConvProblem.from_specs(
        "8x0e + 4x1o + 4x2e + 4x3o",
        "1x0e + 1x1o + 1x2e + 1x3o",
        "8x0e + 4x1o + 4x2e + 4x3o",
        phi_dim=16,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    groups = layout.groups
    plan = receiver_derivative_plan(
        groups,
        active_dx=True,
        active_dsh=True,
        active_dphi=True,
        active_dA=True,
        node_count=64,
        element_size=4,
        scratch_bytes=128 * 1024 * 1024,
        common_group_chunk=True,
    )

    source = generate_double_backward_cuda(layout, plan, True)

    assert "const int edge_group = lane / 16;" in source
    assert "sobek_db_aggregate_3_m0_1" in source
    assert "sobek_db_aggregate_3_m6" in source
    assert "ordered_base += 8" in source
    assert "const int channel_group = lane / 8;" in source
    assert "sobek_sm_count * 8, 128" in source
    assert "#pragma unroll 4" in source
    assert "atomicAdd(" not in source
