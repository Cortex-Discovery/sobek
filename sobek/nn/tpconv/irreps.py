from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TypeAlias

import torch
from torch import Tensor


_IRREP_PATTERN = re.compile(r"(?:(\d+)x)?(\d+)([eo])")
IrrepsSpec: TypeAlias = str | tuple[tuple[int, tuple[int, int]], ...] | list[tuple[int, tuple[int, int]]]


@dataclass(frozen=True)
class Irrep:
    l: int
    p: int

    @property
    def dim(self) -> int:
        return 2 * self.l + 1

    def __str__(self) -> str:
        return f"{self.l}{'e' if self.p == 1 else 'o'}"


@dataclass(frozen=True)
class MulIrrep:
    mul: int
    ir: Irrep

    def __iter__(self):
        yield self.mul
        yield self.ir


@dataclass(frozen=True)
class Irreps:
    entries: tuple[MulIrrep, ...]

    def __iter__(self):
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> MulIrrep:
        return self.entries[index]

    @property
    def dim(self) -> int:
        return sum(entry.mul * entry.ir.dim for entry in self.entries)

    @property
    def lmax(self) -> int:
        return max(entry.ir.l for entry in self.entries)

    def slices(self) -> tuple[slice, ...]:
        result = []
        start = 0
        for entry in self.entries:
            stop = start + entry.mul * entry.ir.dim
            result.append(slice(start, stop))
            start = stop
        return tuple(result)

    def __str__(self) -> str:
        return " + ".join(f"{entry.mul}x{entry.ir}" for entry in self.entries)


def parse_irreps(spec: IrrepsSpec, name: str) -> Irreps:
    if isinstance(spec, str):
        blocks = spec.split("+")
        entries = tuple(_parse_string_block(block.strip(), name) for block in blocks)
    elif isinstance(spec, (tuple, list)):
        entries = tuple(_parse_tuple_block(block, name) for block in spec)
    else:
        raise TypeError(
            f"{name} must be an irrep string or e3nn-style tuple sequence."
        )
    if not entries:
        raise ValueError(f"{name} must contain at least one irrep.")
    previous_l = -1
    seen: set[tuple[int, int]] = set()
    for entry in entries:
        key = (entry.ir.l, entry.ir.p)
        if entry.ir.l < previous_l:
            raise ValueError(f"{name} must be sorted by ascending l.")
        if key in seen:
            raise ValueError(f"{name} must group each (l, parity) only once.")
        previous_l = entry.ir.l
        seen.add(key)
    return Irreps(entries)


def to_ir_mul(features: Tensor, irreps: Irreps | IrrepsSpec) -> Tensor:
    """Transpose canonical multiplicity-major features to native layout."""

    parsed = _layout_irreps(irreps)
    blocks = []
    for entry, block in zip(parsed, parsed.slices()):
        values = features[..., block]
        values = values.reshape(
            *features.shape[:-1], entry.mul, entry.ir.dim
        )
        blocks.append(values.transpose(-1, -2).reshape(*features.shape[:-1], -1))
    return torch.cat(blocks, dim=-1)


def to_mul_ir(features: Tensor, irreps: Irreps | IrrepsSpec) -> Tensor:
    """Transpose native magnetic-major features to canonical layout."""

    parsed = _layout_irreps(irreps)
    blocks = []
    for entry, block in zip(parsed, parsed.slices()):
        values = features[..., block]
        values = values.reshape(
            *features.shape[:-1], entry.ir.dim, entry.mul
        )
        blocks.append(
            values.transpose(-1, -2).reshape(*features.shape[:-1], -1)
        )
    return torch.cat(blocks, dim=-1)


def _layout_irreps(irreps: Irreps | IrrepsSpec) -> Irreps:
    if isinstance(irreps, Irreps):
        return irreps
    return parse_irreps(irreps, "irreps")


def _parse_string_block(block: str, name: str) -> MulIrrep:
    match = _IRREP_PATTERN.fullmatch(block)
    if match is None:
        raise ValueError(f"{name} contains an invalid irrep block '{block}'.")
    multiplicity_text, l_text, parity_text = match.groups()
    multiplicity = 1 if multiplicity_text is None else int(multiplicity_text)
    if multiplicity <= 0:
        raise ValueError(f"{name} multiplicities must be positive.")
    return MulIrrep(
        multiplicity,
        Irrep(int(l_text), 1 if parity_text == "e" else -1),
    )


def _parse_tuple_block(block, name: str) -> MulIrrep:
    if not isinstance(block, tuple) or len(block) != 2:
        raise ValueError(
            f"{name} tuple entries must have the form (multiplicity, (l, parity))."
        )
    multiplicity, irrep = block
    if type(multiplicity) is not int or multiplicity <= 0:
        raise ValueError(f"{name} multiplicities must be positive integers.")
    if not isinstance(irrep, tuple) or len(irrep) != 2:
        raise ValueError(
            f"{name} tuple entries must have the form (multiplicity, (l, parity))."
        )
    l, parity = irrep
    if type(l) is not int or l < 0:
        raise ValueError(f"{name} angular momenta must be nonnegative integers.")
    if type(parity) is not int or parity not in (-1, 1):
        raise ValueError(f"{name} tuple parity must be 1 or -1.")
    return MulIrrep(multiplicity, Irrep(l, parity))
