from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile

import torch

from sobek.kernels.codegen.source import CudaExtension


logger = logging.getLogger(__name__)


def torch_global_gemm_precision() -> str:
    try:
        legacy_precision = torch.get_float32_matmul_precision()
    except RuntimeError:
        backend_precision = torch.backends.cuda.matmul.fp32_precision
        if backend_precision not in ("ieee", "tf32"):
            raise RuntimeError("PyTorch has no active float32 GEMM precision.")
        return backend_precision
    return "ieee" if legacy_precision == "highest" else "tf32"


def compile_cuda_extension(extension: CudaExtension):
    from torch.utils.cpp_extension import _get_cuda_arch_flags

    raw_smem_spilling = os.environ.get(
        "SOBEK_CODEGEN_EXPERIMENT_SMEM_SPILLING"
    )
    if raw_smem_spilling not in (None, "0", "1"):
        raise ValueError(
            "SOBEK_CODEGEN_EXPERIMENT_SMEM_SPILLING must be 0 or 1."
        )
    if raw_smem_spilling == "1":
        extension = replace(
            extension,
            source=_enable_shared_memory_spilling(extension.source),
        )
    _dump_generated_cuda(extension)
    ptxas_verbose = os.environ.get("SOBEK_CODEGEN_PTXAS_VERBOSE") == "1"
    extra_cuda_cflags = ["-O3"]
    if ptxas_verbose:
        extra_cuda_cflags.extend(("-Xptxas=-v", "-lineinfo"))
    raw_nvcc_threads = os.environ.get("SOBEK_CODEGEN_NVCC_THREADS")
    if raw_nvcc_threads is not None:
        nvcc_threads = int(raw_nvcc_threads)
        if nvcc_threads < 1:
            raise ValueError("SOBEK_CODEGEN_NVCC_THREADS must be positive.")
        extra_cuda_cflags.extend(
            (
                f"--threads={nvcc_threads}",
                f"--split-compile={nvcc_threads}",
            )
        )
    raw_experiment_flags = os.environ.get(
        "SOBEK_CODEGEN_EXPERIMENT_CUDA_FLAGS"
    )
    if raw_experiment_flags is not None:
        experiment_flags = json.loads(raw_experiment_flags)
        if not isinstance(experiment_flags, list) or not all(
            isinstance(flag, str) and flag for flag in experiment_flags
        ):
            raise ValueError(
                "SOBEK_CODEGEN_EXPERIMENT_CUDA_FLAGS must be a JSON array "
                "of non-empty strings."
            )
        extra_cuda_cflags.extend(experiment_flags)
    cuda_arch_flags = tuple(_get_cuda_arch_flags(extra_cuda_cflags))
    return _compile_cuda_extension(
        extension.source,
        extension.declaration,
        extension.function_name,
        extension.module_prefix,
        tuple(extra_cuda_cflags),
        cuda_arch_flags,
    )


_CUDA_KERNEL_DEFINITION = re.compile(
    r"(__global__\s+void\s+\w+\s*\([^{}]*?\)\s*\{)",
    re.DOTALL,
)


def _enable_shared_memory_spilling(source: str) -> str:
    pragma = '\n  asm volatile (".pragma \\"enable_smem_spilling\\";");'
    transformed, count = _CUDA_KERNEL_DEFINITION.subn(r"\1" + pragma, source)
    if count == 0:
        raise ValueError("Generated CUDA source contains no kernel definitions.")
    return transformed


def _dump_generated_cuda(extension: CudaExtension) -> Path | None:
    """Atomically dump the exact generated translation unit when requested."""

    raw_path = os.environ.get("SOBEK_CODEGEN_DEBUG_PATH")
    if not raw_path:
        return None
    directory = Path(raw_path).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(extension.source.encode()).hexdigest()[:16]
    destination = directory / f"{extension.module_prefix}_{digest}.cu"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=f".{destination.name}.",
            delete=False,
        ) as temporary:
            temporary.write(extension.source)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


@lru_cache(maxsize=192)
def _compile_cuda_extension(
    source: str,
    declaration: str,
    function_name: str,
    module_prefix: str,
    extra_cuda_cflags: tuple[str, ...],
    cuda_arch_flags: tuple[str, ...],
):
    from torch.utils.cpp_extension import (
        LIB_EXT,
        _get_build_directory,
        load_inline,
    )

    digest_input = (
        declaration
        + source
        + "\0".join(extra_cuda_cflags)
        + "\0ARCH\0"
        + "\0".join(cuda_arch_flags)
    )
    digest = hashlib.sha256(digest_input.encode()).hexdigest()[:16]
    module_name = f"sobek_{module_prefix}_{digest}"
    build_directory = _get_build_directory(module_name, verbose=False)
    library_path = Path(build_directory) / f"{module_name}{LIB_EXT}"
    if not library_path.exists():
        kernel_label = module_prefix.replace("_", " ")
        if kernel_label.startswith(("uvw ", "uvu ")):
            kernel_label = kernel_label[:3].upper() + kernel_label[3:]
        logger.info(
            "Compiling %s kernel for static specification %s into %s",
            kernel_label,
            digest[:8],
            library_path,
        )
    return load_inline(
        name=module_name,
        cpp_sources=declaration,
        cuda_sources=source,
        functions=[function_name],
        extra_cflags=["-O3"],
        extra_cuda_cflags=list(extra_cuda_cflags),
        with_cuda=True,
        verbose="-Xptxas=-v" in extra_cuda_cflags,
        build_directory=build_directory,
    )
