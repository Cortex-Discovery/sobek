from __future__ import annotations

from _tpconv_test_support import (
    TPConv,
    TPConvCUDAGraph,
    TPConvProblem,
    e3nn_backend_for_reference_tests,
    inspect,
    logging,
    parse_irreps,
    pytest,
    subprocess,
    sys,
    to_ir_mul,
    to_mul_ir,
    torch,
)

def test_irrep_parser_accepts_only_canonical_specs() -> None:
    string_irreps = parse_irreps("2x0e + 1x1o + 3x2e", "irreps")
    tuple_irreps = parse_irreps(
        ((2, (0, 1)), (1, (1, -1)), (3, (2, 1))),
        "irreps",
    )

    assert tuple_irreps == string_irreps
    assert str(tuple_irreps) == "2x0e + 1x1o + 3x2e"
    assert tuple_irreps.dim == 20
    for invalid in (
        "0x0e",
        "1x0E",
        "1x1o + 1x0e",
        "1x0e + 2x0e",
        ((1, (0, 0)),),
    ):
        with pytest.raises(ValueError):
            parse_irreps(invalid, "irreps")


def test_ir_mul_layout_adapter_round_trips_canonical_features() -> None:
    irreps = "2x0e + 2x1o"
    canonical = torch.arange(16).reshape(2, 8)

    ir_mul = to_ir_mul(canonical, irreps)

    assert ir_mul[0].tolist() == [0, 1, 2, 5, 3, 6, 4, 7]
    assert torch.equal(
        to_mul_ir(ir_mul, irreps),
        canonical,
    )


def test_tpconv_problem_rejects_noncanonical_metadata() -> None:
    with pytest.raises(ValueError, match="ascending l"):
        TPConvProblem.from_specs(
            "1x1o + 1x0e", "1x0e", "1x0e", phi_dim=2, weight_numel=1
        )
    with pytest.raises(ValueError, match="group each"):
        TPConvProblem.from_specs(
            "1x0e + 2x0e", "1x0e", "1x0e", phi_dim=2, weight_numel=1
        )
    with pytest.raises(NotImplementedError, match="UVU and UVW"):
        TPConvProblem.from_specs(
            "2x0e",
            "1x0e",
            "2x0e",
            phi_dim=2,
            instructions=[(0, 0, 0, "uuu", True)],
        )


def test_tpconv_public_interface_is_small_and_layout_explicit() -> None:
    import sobek.nn as nn_api

    assert nn_api.__all__ == [
        "TPConv",
        "TPConvCUDAGraph",
        "TPConvGraph",
        "to_ir_mul",
        "to_mul_ir",
    ]
    assert inspect.signature(TPConv).parameters["feature_layout"].default == (
        "ir_mul"
    )
    signature = inspect.signature(TPConv.forward)
    assert "graph" in signature.parameters
    assert "sender_perm" in signature.parameters
    assert "cuda_graph" in TPConv.__dict__
    assert TPConvCUDAGraph.__name__ == "TPConvCUDAGraph"
    assert inspect.signature(TPConv.cuda_graph).parameters[
        "derivative_order"
    ].default == 1


def test_tpconv_mul_ir_logs_adapter_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="sobek.nn.tpconv.tpconv"):
        module = TPConv(
            "1x0e",
            "1x0e",
            "1x0e",
            phi_dim=1,
            feature_layout="mul_ir",
        )

    assert module.feature_layout == "mul_ir"
    assert "internally operates in ir_mul" in caplog.text
    assert "to_ir_mul()" in caplog.text


def test_tpconv_public_import_does_not_load_e3nn() -> None:
    script = """
import sys
from sobek.nn import TPConv, TPConvCUDAGraph, TPConvGraph, to_ir_mul, to_mul_ir
TPConv('1x0e', '1x0e', '1x0e', phi_dim=2)
assert TPConvCUDAGraph.__name__ == 'TPConvCUDAGraph'
assert TPConvGraph.__name__ == 'TPConvGraph'
assert to_ir_mul.__name__ == 'to_ir_mul'
assert to_mul_ir.__name__ == 'to_mul_ir'
assert not any(name == 'e3nn' or name.startswith('e3nn.') for name in sys.modules)
"""
    subprocess.run((sys.executable, "-c", script), check=True)


def test_tpconv_rejects_invalid_contracts_and_cpu_execution() -> None:
    with pytest.raises(ValueError, match="phi_dim"):
        TPConv("1x0e", "1x0e", "1x0e", phi_dim=0)
    with pytest.raises(ValueError, match="multiplicity 1"):
        TPConv("1x0e", "2x0e", "1x0e", phi_dim=1)
    module = TPConv("1x0e", "1x0e", "1x0e", phi_dim=1)
    with pytest.raises(NotImplementedError, match="CUDA"):
        module(
            torch.ones(2, 1),
            torch.tensor([[0, 1], [1, 0]]),
            torch.ones(2, 1),
            torch.ones(2, 1),
        )
    external_weight_module = TPConv(
        "1x0e", "1x0e", "1x0e", phi_dim=2, internal_weights=False
    )
    with pytest.raises(ValueError, match="radial_linear"):
        external_weight_module(
            torch.randn(2, 1),
            torch.tensor([[0], [1]]),
            torch.randn(1, 1),
            torch.randn(1, 2),
        )
