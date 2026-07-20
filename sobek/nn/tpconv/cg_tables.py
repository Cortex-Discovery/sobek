from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math

import torch
from torch import Tensor


PREGENERATED_MAX_L = 3


@dataclass(frozen=True)
class CGTerm:
    m_in: int
    m_sh: int
    m_out: int
    coefficient: float


@dataclass(frozen=True)
class SparseCGTable:
    l_in: int
    l_sh: int
    l_out: int
    in_component_idx: tuple[int, ...]
    sh_component_idx: tuple[int, ...]
    out_component_idx: tuple[int, ...]
    coef: tuple[float, ...]

    @property
    def dim_in(self) -> int:
        return 2 * self.l_in + 1

    @property
    def dim_sh(self) -> int:
        return 2 * self.l_sh + 1

    @property
    def dim_out(self) -> int:
        return 2 * self.l_out + 1

    def as_terms(self) -> tuple[CGTerm, ...]:
        return tuple(
            CGTerm(m_in, m_sh, m_out, coefficient)
            for m_in, m_sh, m_out, coefficient in zip(
                self.in_component_idx,
                self.sh_component_idx,
                self.out_component_idx,
                self.coef,
                strict=True,
            )
        )


def dense_cg_tensor(
    table: SparseCGTable,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> Tensor:
    values = torch.zeros(
        (table.dim_in, table.dim_sh, table.dim_out),
        device=device,
        dtype=dtype,
    )
    if table.coef:
        values[
            torch.tensor(table.in_component_idx, device=device),
            torch.tensor(table.sh_component_idx, device=device),
            torch.tensor(table.out_component_idx, device=device),
        ] = torch.tensor(table.coef, device=device, dtype=dtype)
    return values


def sparse_cg_table(l_in: int, l_sh: int, l_out: int) -> SparseCGTable:
    if min(l_in, l_sh, l_out) < 0 or not _valid_l_triple(
        l_in, l_sh, l_out
    ):
        raise ValueError("Angular momenta do not form a valid coupling.")
    key = (l_in, l_sh, l_out)
    table = PREGENERATED_SPARSE_CG_TABLES.get(key)
    if table is not None:
        return table
    return _cached_sparse_cg_table(l_in, l_sh, l_out)


def _build_sparse_cg_table(
    l_in: int,
    l_sh: int,
    l_out: int,
) -> SparseCGTable:
    values = _wigner_3j(l_in, l_sh, l_out)
    in_component_idx = []
    sh_component_idx = []
    out_component_idx = []
    coefficients = []
    dim_in, dim_sh, dim_out = values.shape
    for m_in in range(dim_in):
        for m_sh in range(dim_sh):
            for m_out in range(dim_out):
                value = values[m_in, m_sh, m_out]
                if value != 0:
                    in_component_idx.append(m_in)
                    sh_component_idx.append(m_sh)
                    out_component_idx.append(m_out)
                    coefficients.append(value.item())
    return SparseCGTable(
        l_in=l_in,
        l_sh=l_sh,
        l_out=l_out,
        in_component_idx=tuple(in_component_idx),
        sh_component_idx=tuple(sh_component_idx),
        out_component_idx=tuple(out_component_idx),
        coef=tuple(coefficients),
    )


def _wigner_3j(l_in: int, l_sh: int, l_out: int) -> Tensor:
    complex_cg = _complex_clebsch_gordan(l_in, l_sh, l_out).to(
        torch.complex128
    )
    in_basis = _real_to_complex_basis(l_in)
    sh_basis = _real_to_complex_basis(l_sh)
    out_basis = _real_to_complex_basis(l_out)
    transformed = torch.einsum(
        "ij,kl,mn,ikn->jlm",
        in_basis,
        sh_basis,
        torch.conj(out_basis.T),
        complex_cg,
    )
    if torch.imag(transformed).abs().max().item() >= 1e-12:
        raise RuntimeError("Real-basis Clebsch-Gordan transform is not real.")
    values = torch.real(transformed)
    return values / torch.linalg.vector_norm(values)


def _real_to_complex_basis(l: int) -> Tensor:
    basis = torch.zeros((2 * l + 1, 2 * l + 1), dtype=torch.complex128)
    root_two = math.sqrt(2.0)
    for m in range(-l, 0):
        basis[l + m, l + abs(m)] = 1.0 / root_two
        basis[l + m, l - abs(m)] = -1j / root_two
    basis[l, l] = 1.0
    for m in range(1, l + 1):
        phase = (-1) ** m
        basis[l + m, l + m] = phase / root_two
        basis[l + m, l - m] = 1j * phase / root_two
    return ((-1j) ** l) * basis


def _complex_clebsch_gordan(l_in: int, l_sh: int, l_out: int) -> Tensor:
    values = torch.zeros(
        (2 * l_in + 1, 2 * l_sh + 1, 2 * l_out + 1),
        dtype=torch.float64,
    )
    if not _valid_l_triple(l_in, l_sh, l_out):
        return values
    for m_in in range(-l_in, l_in + 1):
        for m_sh in range(-l_sh, l_sh + 1):
            m_out = m_in + m_sh
            if abs(m_out) <= l_out:
                values[
                    l_in + m_in,
                    l_sh + m_sh,
                    l_out + m_out,
                ] = _clebsch_gordan_coefficient(
                    l_in,
                    m_in,
                    l_sh,
                    m_sh,
                    l_out,
                    m_out,
                )
    return values


def _clebsch_gordan_coefficient(
    l_in: int,
    m_in: int,
    l_sh: int,
    m_sh: int,
    l_out: int,
    m_out: int,
) -> float:
    if m_out != m_in + m_sh:
        return 0.0
    v_min = max(-l_in + l_sh + m_out, -l_in + m_in, 0)
    v_max = min(
        l_sh + l_out + m_in,
        l_out - l_in + l_sh,
        l_out + m_out,
    )
    numerator = (
        math.factorial(l_out + l_in - l_sh)
        * math.factorial(l_out - l_in + l_sh)
        * math.factorial(l_in + l_sh - l_out)
        * math.factorial(l_out + m_out)
        * math.factorial(l_out - m_out)
    )
    denominator = (
        math.factorial(l_in + l_sh + l_out + 1)
        * math.factorial(l_in - m_in)
        * math.factorial(l_in + m_in)
        * math.factorial(l_sh - m_sh)
        * math.factorial(l_sh + m_sh)
    )
    coefficient = math.sqrt(
        (2 * l_out + 1) * float(Fraction(numerator, denominator))
    )
    series = Fraction(0, 1)
    for v in range(v_min, v_max + 1):
        series += (-1) ** (v + l_sh + m_sh) * Fraction(
            math.factorial(l_sh + l_out + m_in - v)
            * math.factorial(l_in - m_in + v),
            math.factorial(v)
            * math.factorial(l_out - l_in + l_sh - v)
            * math.factorial(l_out + m_out - v)
            * math.factorial(v + l_in - l_sh - m_out),
        )
    return coefficient * float(series)


@lru_cache(maxsize=None)
def _cached_sparse_cg_table(
    l_in: int,
    l_sh: int,
    l_out: int,
) -> SparseCGTable:
    return _build_sparse_cg_table(l_in, l_sh, l_out)


def _valid_l_triple(l_in: int, l_sh: int, l_out: int) -> bool:
    return abs(l_in - l_sh) <= l_out <= l_in + l_sh


PREGENERATED_SPARSE_CG_TABLES = {
    (l_in, l_sh, l_out): _build_sparse_cg_table(l_in, l_sh, l_out)
    for l_in in range(PREGENERATED_MAX_L + 1)
    for l_sh in range(PREGENERATED_MAX_L + 1)
    for l_out in range(PREGENERATED_MAX_L + 1)
    if _valid_l_triple(l_in, l_sh, l_out)
}
