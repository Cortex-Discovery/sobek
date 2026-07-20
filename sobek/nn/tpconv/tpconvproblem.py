from __future__ import annotations

from dataclasses import dataclass
import math

from .irreps import Irreps, IrrepsSpec, parse_irreps


@dataclass(frozen=True)
class TPConvPath:
    i_out: int
    l_in: int
    l_sh: int
    l_out: int
    mul_in: int
    mul_sh: int
    mul_out: int
    in_start: int
    sh_start: int
    out_start: int
    weight_offset: int
    weight_numel: int
    path_weight: float
    connection_mode: str


@dataclass(frozen=True)
class _Instruction:
    i_in: int
    i_sh: int
    i_out: int
    path_weight: float
    connection_mode: str


@dataclass(frozen=True)
class TPConvProblem:
    node_irreps: Irreps
    sh_irreps: Irreps
    out_irreps: Irreps
    phi_dim: int
    weight_numel: int
    paths: tuple[TPConvPath, ...]
    connection_mode: str

    @classmethod
    def from_specs(
        cls,
        node_irreps: IrrepsSpec,
        sh_irreps: IrrepsSpec,
        out_irreps: IrrepsSpec,
        *,
        phi_dim: int,
        weight_numel: int | None = None,
        instructions: list[tuple] | None = None,
    ) -> "TPConvProblem":
        parsed_node = parse_irreps(node_irreps, "node_irreps")
        parsed_sh = parse_irreps(sh_irreps, "sh_irreps")
        parsed_out = parse_irreps(out_irreps, "out_irreps")
        if phi_dim <= 0:
            raise ValueError("phi_dim must be positive.")
        normalized = _normalize_instructions(
            parsed_node,
            parsed_sh,
            parsed_out,
            instructions,
        )
        if not normalized:
            raise ValueError("at least one tensor-product path is required.")
        connection_modes = {
            instruction.connection_mode for instruction in normalized
        }
        if len(connection_modes) != 1:
            raise NotImplementedError(
                "Sobek does not support mixed UVU and UVW instructions."
            )
        connection_mode = next(iter(connection_modes))
        if connection_mode == "uvu" and len(
            {
                irrep.mul
                for irreps in (parsed_node, parsed_out)
                for irrep in irreps
            }
        ) != 1:
            raise ValueError(
                "UVU requires one matching multiplicity across every "
                "input/output angular sector."
            )
        inferred_weight_numel = sum(
            parsed_node[instruction.i_in].mul
            * parsed_sh[instruction.i_sh].mul
            * (
                parsed_out[instruction.i_out].mul
                if instruction.connection_mode == "uvw"
                else 1
            )
            for instruction in normalized
        )
        if weight_numel is None:
            weight_numel = inferred_weight_numel
        if weight_numel != inferred_weight_numel:
            raise ValueError(
                "weight_numel must match the tensor-product instructions."
            )
        return cls(
            node_irreps=parsed_node,
            sh_irreps=parsed_sh,
            out_irreps=parsed_out,
            phi_dim=phi_dim,
            weight_numel=weight_numel,
            paths=_compile_paths(parsed_node, parsed_sh, parsed_out, normalized),
            connection_mode=connection_mode,
        )


def _normalize_instructions(
    node_irreps: Irreps,
    sh_irreps: Irreps,
    out_irreps: Irreps,
    instructions: list[tuple] | None,
) -> tuple[_Instruction, ...]:
    raw = (
        [
            (i_in, i_sh, i_out, "uvw", True, 1.0)
            for i_in, node in enumerate(node_irreps)
            for i_sh, sh in enumerate(sh_irreps)
            for i_out, out in enumerate(out_irreps)
            if _can_couple(
                node.ir.l,
                node.ir.p,
                sh.ir.l,
                sh.ir.p,
                out.ir.l,
                out.ir.p,
            )
        ]
        if instructions is None
        else instructions
    )
    parsed = []
    for instruction in raw:
        if len(instruction) not in (5, 6):
            raise ValueError("instructions must use the e3nn tuple format.")
        i_in, i_sh, i_out, mode, weighted = instruction[:5]
        raw_path_weight = 1.0 if len(instruction) == 5 else instruction[5]
        if mode not in ("uvu", "uvw"):
            raise NotImplementedError("Sobek TPConv supports UVU and UVW paths.")
        if weighted is not True:
            raise NotImplementedError("Sobek metadata expects weighted paths.")
        if not all(type(index) is int for index in (i_in, i_sh, i_out)):
            raise ValueError("instruction indices must be integers.")
        if not (
            0 <= i_in < len(node_irreps)
            and 0 <= i_sh < len(sh_irreps)
            and 0 <= i_out < len(out_irreps)
        ):
            raise ValueError("instruction index is out of range.")
        node = node_irreps[i_in]
        sh = sh_irreps[i_sh]
        out = out_irreps[i_out]
        if not _can_couple(
            node.ir.l, node.ir.p, sh.ir.l, sh.ir.p, out.ir.l, out.ir.p
        ):
            raise ValueError("instruction irreps do not form a valid coupling.")
        if mode == "uvu" and node.mul != out.mul:
            raise ValueError(
                "UVU instructions require equal input/output multiplicities."
            )
        if mode == "uvu" and sh.mul != 1:
            raise ValueError("UVU instructions require SH multiplicity one.")
        parsed.append((i_in, i_sh, i_out, raw_path_weight, mode))

    output_elements = [[0] * out_irrep.mul for out_irrep in out_irreps]
    for i_in, i_sh, i_out, _, mode in parsed:
        contribution = sh_irreps[i_sh].mul
        if mode == "uvw":
            contribution *= node_irreps[i_in].mul
        for channel in range(out_irreps[i_out].mul):
            output_elements[i_out][channel] += contribution

    return tuple(
        _Instruction(
            i_in,
            i_sh,
            i_out,
            math.sqrt(
                out_irreps[i_out].ir.dim
                * raw_path_weight
                / output_elements[i_out][0]
            ),
            mode,
        )
        for i_in, i_sh, i_out, raw_path_weight, mode in parsed
    )


def _can_couple(
    l_in: int,
    p_in: int,
    l_sh: int,
    p_sh: int,
    l_out: int,
    p_out: int,
) -> bool:
    return (
        p_in * p_sh == p_out
        and abs(l_in - l_sh) <= l_out <= l_in + l_sh
    )


def _compile_paths(
    node_irreps: Irreps,
    sh_irreps: Irreps,
    out_irreps: Irreps,
    instructions: tuple[_Instruction, ...],
) -> tuple[TPConvPath, ...]:
    node_slices = node_irreps.slices()
    sh_slices = sh_irreps.slices()
    out_slices = out_irreps.slices()
    paths = []
    weight_offset = 0
    for instruction in instructions:
        node = node_irreps[instruction.i_in]
        sh = sh_irreps[instruction.i_sh]
        out = out_irreps[instruction.i_out]
        weight_numel = node.mul * sh.mul * (
            out.mul if instruction.connection_mode == "uvw" else 1
        )
        paths.append(
            TPConvPath(
                i_out=instruction.i_out,
                l_in=node.ir.l,
                l_sh=sh.ir.l,
                l_out=out.ir.l,
                mul_in=node.mul,
                mul_sh=sh.mul,
                mul_out=out.mul,
                in_start=node_slices[instruction.i_in].start,
                sh_start=sh_slices[instruction.i_sh].start,
                out_start=out_slices[instruction.i_out].start,
                weight_offset=weight_offset,
                weight_numel=weight_numel,
                path_weight=instruction.path_weight,
                connection_mode=instruction.connection_mode,
            )
        )
        weight_offset += weight_numel
    return tuple(paths)
