from __future__ import annotations

import logging

from _tpconv_test_support import (
    CodegenConfig,
    CudaExtension,
    PREGENERATED_MAX_L,
    PREGENERATED_SPARSE_CG_TABLES,
    TPConv,
    TPConvProblem,
    _homogeneous_uvu_instructions,
    _lower_problem,
    _resolve_uvu_double_backward_plan,
    dense_cg_tensor,
    e3nn_backend_for_reference_tests,
    generate_forward_cuda,
    generate_uvu_backward_cuda,
    pytest,
    sparse_cg_table,
    torch,
)

@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("receiver_scratch_bytes", 0),
        ("gemm", "fast"),
    ),
)
def test_codegen_config_rejects_invalid_values(field: str, value) -> None:
    with pytest.raises(ValueError):
        CodegenConfig(**{field: value})


def test_codegen_config_contains_only_user_execution_choices() -> None:
    assert set(CodegenConfig.__dataclass_fields__) == {
        "receiver_scratch_bytes",
        "gemm",
    }


def test_structural_policy_is_frozen_in_generated_sources() -> None:
    uvw_problem = TPConvProblem.from_specs(
        "32x0e + 32x1o + 32x2e",
        "1x0e + 1x1o + 1x2e",
        "32x0e + 32x1o + 32x2e",
        phi_dim=12,
    )
    uvw_layout = _lower_problem(
        uvw_problem, device="cpu", dtype=torch.float32
    )
    uvw_source = generate_forward_cuda(uvw_layout)
    assert "cols.numel() >= 8192" not in uvw_source
    assert "sobek_receiver_aggregate_1_m0_1_2" in uvw_source
    assert "sobek_receiver_aggregate_2_m0_1_2_3" in uvw_source
    assert "sobek_receiver_aggregate_2_m4" in uvw_source
    assert "void sobek_receiver_aggregate_1(" not in uvw_source
    assert "void sobek_receiver_aggregate_2(" not in uvw_source

    uvu_specification = "8x0e + 8x1o + 8x2e"
    uvu_sh = "1x0e + 1x1o + 1x2e"
    uvu_problem = TPConvProblem.from_specs(
        uvu_specification,
        uvu_sh,
        uvu_specification,
        phi_dim=12,
        instructions=_homogeneous_uvu_instructions(
            uvu_specification, uvu_sh
        ),
    )
    uvu_layout = _lower_problem(
        uvu_problem, device="cpu", dtype=torch.float32
    )
    forward_source = generate_forward_cuda(uvu_layout)
    backward_source = generate_uvu_backward_cuda(
        uvu_layout,
        include_sh_grad=True,
    )
    policy = _resolve_uvu_double_backward_plan(
        uvu_layout, CodegenConfig()
    )
    assert "sobek_uvu_direct_fused" in forward_source
    assert "cols.numel() < x.size(0)" not in forward_source
    assert "sobek_sm_count * 4" in forward_source
    assert "sobek_uvu_aggregate_path_fused" not in forward_source
    assert "sobek_uvu_edge_grad(" in backward_source
    assert "sobek_uvu_edge_grad_phi" not in backward_source
    assert "sobek_uvu_edge_grad_sh" not in backward_source
    assert all(
        all(width in (1, 2) for width in input_policy.path_batch_widths)
        for input_policy in policy.source_inputs
    )
    assert policy.grad_a_group_batches == ((0, 1), (2,))


def test_tf32_codegen_remains_supported() -> None:
    problem = TPConvProblem.from_specs(
        "10x0e + 6x1o",
        "1x0e + 1x1o",
        "10x0e + 6x1o",
        phi_dim=4,
    )
    layout = _lower_problem(problem, device="cpu", dtype=torch.float32)
    source = generate_forward_cuda(layout, CodegenConfig(gemm="tf32"))
    assert "CUBLAS_COMPUTE_32F_FAST_TF32" in source
    assert "CUBLAS_COMPUTE_32F_PEDANTIC" not in source


def test_tpconv_resolves_global_and_explicit_gemm_precision() -> None:
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        module = TPConv("1x0e", "1x0e", "1x0e", phi_dim=1)
        assert module._resolved_codegen_config().gemm == "ieee"
        torch.set_float32_matmul_precision("high")
        assert module._resolved_codegen_config().gemm == "tf32"
        assert TPConv(
            "1x0e", "1x0e", "1x0e", phi_dim=1, gemm="tf32"
        )._resolved_codegen_config().gemm == "tf32"
    finally:
        torch.set_float32_matmul_precision(previous)


def test_cuda_extension_module_name_includes_architecture(
    monkeypatch, tmp_path
) -> None:
    from sobek.kernels import _runtime
    import torch.utils.cpp_extension as cpp_extension

    names = []

    def fake_load_inline(**kwargs):
        names.append(kwargs["name"])
        return kwargs["name"]

    monkeypatch.setattr(cpp_extension, "load_inline", fake_load_inline)
    monkeypatch.setattr(
        cpp_extension,
        "_get_build_directory",
        lambda name, verbose: str(tmp_path / name),
    )
    compile_uncached = _runtime._compile_cuda_extension.__wrapped__
    common = ("source", "declaration", "function", "test", ("-O3",))
    sm89 = compile_uncached(
        *common, ("-gencode=arch=compute_89,code=sm_89",)
    )
    sm120 = compile_uncached(
        *common, ("-gencode=arch=compute_120,code=sm_120",)
    )
    assert sm89 != sm120
    assert names == [sm89, sm120]


def test_cuda_extension_logs_uncached_compile_destination(
    monkeypatch, tmp_path, caplog
) -> None:
    from sobek.kernels import _runtime
    import torch.utils.cpp_extension as cpp_extension

    observed = {}

    def fake_load_inline(**kwargs):
        observed.update(kwargs)
        return kwargs["name"]

    monkeypatch.setattr(cpp_extension, "load_inline", fake_load_inline)
    monkeypatch.setattr(
        cpp_extension,
        "_get_build_directory",
        lambda name, verbose: str(tmp_path),
    )
    compile_uncached = _runtime._compile_cuda_extension.__wrapped__

    with caplog.at_level(logging.INFO, logger="sobek.kernels._runtime"):
        result = compile_uncached(
            "source",
            "declaration",
            "function",
            "uvw_backward",
            ("-O3",),
            ("-gencode=arch=compute_120,code=sm_120",),
        )

    target = tmp_path / f"{result}{cpp_extension.LIB_EXT}"
    assert observed["build_directory"] == str(tmp_path)
    assert (
        "Compiling UVW backward kernel for static specification "
        in caplog.text
    )
    assert f"into {target}" in caplog.text


def test_cuda_extension_does_not_log_disk_cache_hit(
    monkeypatch, tmp_path, caplog
) -> None:
    from sobek.kernels import _runtime
    import torch.utils.cpp_extension as cpp_extension

    def cached_build_directory(name, verbose):
        (tmp_path / f"{name}{cpp_extension.LIB_EXT}").touch()
        return str(tmp_path)

    monkeypatch.setattr(cpp_extension, "load_inline", lambda **kwargs: None)
    monkeypatch.setattr(
        cpp_extension, "_get_build_directory", cached_build_directory
    )
    compile_uncached = _runtime._compile_cuda_extension.__wrapped__

    with caplog.at_level(logging.INFO, logger="sobek.kernels._runtime"):
        compile_uncached(
            "source",
            "declaration",
            "function",
            "uvu_forward",
            ("-O3",),
            ("-gencode=arch=compute_120,code=sm_120",),
        )

    assert "Compiling UVU forward kernel" not in caplog.text


def test_cuda_extension_split_compile_threads_are_cache_keyed(monkeypatch) -> None:
    from sobek.kernels import _runtime
    import torch.utils.cpp_extension as cpp_extension

    observed = []
    monkeypatch.setenv("SOBEK_CODEGEN_NVCC_THREADS", "8")
    monkeypatch.setattr(
        cpp_extension,
        "_get_cuda_arch_flags",
        lambda flags: ("-gencode=arch=compute_120,code=sm_120",),
    )
    monkeypatch.setattr(
        _runtime,
        "_compile_cuda_extension",
        lambda *args: observed.append(args) or "extension",
    )

    result = _runtime.compile_cuda_extension(
        CudaExtension("source", "declaration", "function", "test")
    )

    assert result == "extension"
    assert observed[0][-2] == (
        "-O3",
        "--threads=8",
        "--split-compile=8",
    )


def test_cuda_extension_debug_path_dumps_exact_generated_source(
    monkeypatch,
    tmp_path,
) -> None:
    from sobek.kernels import _runtime

    extension = CudaExtension(
        "// generated CUDA\n__global__ void kernel() {}\n",
        "declaration",
        "function",
        "uvw_forward",
    )
    monkeypatch.delenv("SOBEK_CODEGEN_DEBUG_PATH", raising=False)
    assert _runtime._dump_generated_cuda(extension) is None
    assert tuple(tmp_path.iterdir()) == ()

    debug_path = tmp_path / "generated" / "cuda"
    monkeypatch.setenv("SOBEK_CODEGEN_DEBUG_PATH", str(debug_path))
    dumped = _runtime._dump_generated_cuda(extension)

    assert dumped is not None
    assert dumped.parent == debug_path
    assert dumped.name.startswith("uvw_forward_")
    assert not dumped.name.startswith("sobek_")
    assert dumped.suffix == ".cu"
    assert dumped.read_text(encoding="utf-8") == extension.source
    dumped.write_text("stale", encoding="utf-8")
    assert _runtime._dump_generated_cuda(extension) == dumped
    assert dumped.read_text(encoding="utf-8") == extension.source
    assert not tuple(debug_path.glob(".*.cu.*"))


def test_codegen_bindings_use_contract_and_pass_module_prefixes() -> None:
    from sobek.kernels.uvw.bindings import (
        BACKWARD_BINDING,
        DOUBLE_BACKWARD_BINDING,
        FORWARD_BINDING,
    )

    assert FORWARD_BINDING.module_prefix == "uvw_forward"
    assert BACKWARD_BINDING.module_prefix == "uvw_backward"
    assert DOUBLE_BACKWARD_BINDING.module_prefix == "uvw_double_backward"


def test_cg_tables_cover_l3_and_cache_fallbacks() -> None:
    assert PREGENERATED_MAX_L == 3
    assert (3, 3, 3) in PREGENERATED_SPARSE_CG_TABLES
    table = sparse_cg_table(1, 1, 2)
    dense = dense_cg_tensor(table, device="cpu", dtype=torch.float64)
    for term in table.as_terms():
        assert dense[term.m_in, term.m_sh, term.m_out].item() == pytest.approx(
            term.coefficient
        )
    assert sparse_cg_table(4, 1, 4) is sparse_cg_table(4, 1, 4)
