"""Assembly primitives for generated CUDA extensions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import re
from textwrap import indent

import cgen


_TEMPLATE_FIELD = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")


def cuda_float(value: float) -> str:
    return f"{value:.9e}f"


def feature_index(
    node: str,
    row_dim: int,
    block_start: int,
    multiplicity: int,
    magnetic: str | int,
    channel: str | int,
) -> str:
    """Index the internal magnetic-major, multiplicity-minor layout."""

    return (
        f"({node}) * {row_dim} + {block_start} + "
        f"({magnetic}) * {multiplicity} + ({channel})"
    )


class CudaFragment:
    """Accumulate a generated CUDA fragment without managing newlines."""

    def __init__(self) -> None:
        self._lines: list[str] = []

    def line(self, source: str = "", /, **values: object) -> None:
        self._lines.append(source.format_map(values) if values else source)

    def extend(self, sources: list[str] | tuple[str, ...]) -> None:
        self._lines.extend(sources)

    def render(self) -> str:
        return "\n".join(self._lines)


def indent_cuda(source: str, spaces: int) -> str:
    """Indent a generated fragment for insertion into a CUDA template."""

    return indent(source, " " * spaces) if source else ""


@lru_cache(maxsize=32)
def _cuda_template(package: str, relative_path: str) -> str:
    return files(package).joinpath(relative_path).read_text(encoding="utf-8")


def render_cuda_template(
    package: str,
    relative_path: str,
    /,
    **values: object,
) -> str:
    """Render a logic-free ``.cu.in`` template with strict named fields."""

    template = _cuda_template(package, relative_path)
    fields = set(_TEMPLATE_FIELD.findall(template))
    supplied = set(values)
    if fields != supplied:
        missing = sorted(fields - supplied)
        unused = sorted(supplied - fields)
        raise ValueError(
            f"CUDA template {relative_path!r} fields do not match: "
            f"missing={missing}, unused={unused}."
        )
    return _TEMPLATE_FIELD.sub(
        lambda match: str(values[match.group(1)]),
        template,
    )


@dataclass(frozen=True)
class CudaExtension:
    """Complete input required to compile one generated extension."""

    source: str
    declaration: str
    function_name: str
    module_prefix: str


@dataclass(frozen=True)
class CudaBinding:
    """Static C++ binding metadata for one generated CUDA entry point."""

    declaration: str
    function_name: str
    module_prefix: str

    def bind(self, source: str) -> CudaExtension:
        return CudaExtension(
            source=source,
            declaration=self.declaration,
            function_name=self.function_name,
            module_prefix=self.module_prefix,
        )


def cuda_translation_unit(
    kernels: tuple[str, ...],
    launcher: str,
) -> str:
    """Render kernels and their PyTorch launcher through the cgen AST."""

    fragments = [cgen.Line(kernel) for kernel in kernels]
    return str(
        cgen.Module(
            [
                cgen.Include("torch/extension.h"),
                cgen.Include("ATen/cuda/CUDAContext.h"),
                cgen.Include("c10/cuda/CUDAException.h"),
                cgen.Include("c10/cuda/CUDAGuard.h"),
                cgen.Include("cuda_runtime.h"),
                cgen.Include("cstdint"),
                cgen.Include("vector"),
                cgen.Line(),
                cgen.PrivateNamespace(tuple(fragments)),
                cgen.Line(),
                cgen.Line(launcher),
            ]
        )
    ) + "\n"


__all__ = [
    "CudaBinding",
    "CudaExtension",
    "CudaFragment",
    "cuda_float",
    "cuda_translation_unit",
    "feature_index",
    "indent_cuda",
    "render_cuda_template",
]
