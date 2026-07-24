# Sobek

[Preprint: *Sobek: Streaming Equivariant Tensor Product Convolutions*](https://arxiv.org/abs/2607.18074)

Sobek is an optimized CUDA backend for edge-conditioned equivariant
tensor-product convolutions.

It is *fast* (see the [preprint](https://arxiv.org/abs/2607.18074)).
It is *exact*, with no algorithmic approximations or tricks.
And it does all of this in *bounded memory*.

## Usage

Pass Sobek the compact radial embedding and the last linear projection instead
of expanding a complete tensor-product weight vector for every edge:

```python
from sobek.nn import TPConv

conv = TPConv(
    irreps_in,
    irreps_sh,
    irreps_out,
    phi_dim=radial_width,
    internal_weights=False,
).cuda()

edge_embedding = radial_network(edge_features)
out = conv(
    x,
    edge_index,
    spherical_harmonics,
    edge_embedding,
    radial_linear=final_projection.weight.T.contiguous(),
)
```

Sobek handles the radial projection, equivariant tensor product, and graph
reduction as one streamed operation. It never materializes either edge-sized
intermediate:

```python
edge_weight = edge_embedding @ radial_linear
edge_message = tensor_product(x_sender, spherical_harmonics, edge_weight)
```

Generated CUDA kernels and cuBLAS operations work on bounded receiver- and
source-owned chunks and reduce directly into nodes. Graph indices, spherical
harmonics, and compact edge embeddings still grow with the edge count, but
Sobek does not create a tensor-product weight workspace.

Sobek currently provides:

- generated CUDA forward, backward, and double backward;
- deterministic receiver- and source-owned graph traversal without atomics;
- fully connected `uvw` and homogeneous channel-wise `uvu` contractions;
- bounded tensor-product scratch controlled by `receiver_scratch_bytes`;
- reusable prepared graphs and fixed-shape CUDA Graph capture;
- float32 precision for weights, inputs, and gradients, with `ieee` and `tf32`
  precision for GEMMs;
- native integration with PyTorch autograd.

## Installation

Sobek requires Python 3.11 or newer, PyTorch 2.12 or newer with CUDA support,
and a CUDA toolkit usable by PyTorch's JIT extension builder.

From a source checkout:

```bash
uv sync
```

Install the reference backends, plotting dependencies, and tests when running
the benchmark or development suites:

```bash
uv sync --extra benchmarks --extra dev
```

### CUDA compiler selection

CUDA Toolkit 13.3 is recommended. In controlled Sobek measurements, otherwise
identical kernels compiled with CUDA 12.9 were approximately 25% slower than
the CUDA 13.3 builds.

Sobek compiles generated kernels through PyTorch's JIT extension builder,
which selects the CUDA toolkit from `CUDA_HOME`. Set it before starting Python
and prepend the same toolkit's `bin` directory to `PATH` so direct `nvcc`
invocations also use the intended compiler. For the standard CUDA 13.3
installation location:

```bash
export CUDA_HOME=/usr/local/cuda-13.3
export PATH="${CUDA_HOME}/bin:${PATH}"
```

Substitute the actual installation prefix if CUDA 13.3 is installed elsewhere.

The first call for a new tensor-product problem compiles specialized CUDA.
PyTorch caches the resulting extension; subsequent processes reuse it when
their PyTorch, CUDA, GPU architecture, problem, and code-generation settings
match.

Set `SOBEK_CODEGEN_DEBUG_PATH` to inspect the exact generated CUDA translation
units compiled by Sobek:

```bash
SOBEK_CODEGEN_DEBUG_PATH="$PWD/generated_cuda" python my_model.py
```

Sobek creates the directory as needed and writes files named
`<contract>_<pass>_<source-digest>.cu`, for example
`uvw_backward_0123456789abcdef.cu`. Content-addressed names keep distinct
specializations separate; repeated and concurrent writes replace the same
file atomically. No source files are written when the variable is unset.

## What Sobek optimizes

Tensor-product libraries such as [e3nn](https://github.com/e3nn/e3nn),
[OpenEquivariance](https://github.com/PassionLab/OpenEquivariance),
[FlashTP](https://github.com/SNU-ARC/flashTP), and
[cuEquivariance](https://github.com/NVIDIA/cuEquivariance) optimize different
parts of tensor-product execution. Some also fuse graph gather, convolution,
and reduction, with different APIs and supported boundaries.

At the common externally weighted boundary, the caller first expands the
compact radial embedding into a complete tensor-product weight vector for
every edge:

```python
# Conventional externally weighted TP/TPConv boundary (pseudocode)
edge_weight = edge_embedding @ radial_linear  # [E, weight_numel]
out = tp_conv(x, edge_index, sh, edge_weight)
```

Sobek moves the boundary earlier by fusing that final radial projection into
the tensor-product convolution. This avoids the `[num_edges, weight_numel]`
allocation while preserving fully connected multiplicity mixing.

## Public API

The public neural-network API consists of `TPConv`, `TPConvGraph`,
`TPConvCUDAGraph`, `to_ir_mul`, and `to_mul_ir`:

```python
from sobek.nn import TPConv, to_ir_mul, to_mul_ir

irreps_in = "64x0e + 32x1o"
irreps_sh = "1x0e + 1x1o"
irreps_out = "64x0e + 32x1o"

conv = TPConv(
    irreps_in,
    irreps_sh,
    irreps_out,
    phi_dim=16,
).cuda()

x_native = to_ir_mul(x, irreps_in)
out_native = conv(x_native, edge_index, sh, edge_embedding)
out = to_mul_ir(out_native, irreps_out)
```

`TPConv.forward` accepts:

- `x`: `[N, irreps_in.dim]` float32 CUDA node features;
- `edge_index`: `[2, E]` CUDA `torch.long`, with senders in row 0 and
  receivers in row 1, or a reusable `TPConvGraph`;
- `sh`: `[E, irreps_sh.dim]` float32 CUDA spherical harmonics;
- `phi`: `[E, phi_dim]` float32 CUDA radial edge embeddings;
- `radial_linear`: optional `[phi_dim, weight_numel]` float32 CUDA projection
  matrix when the layer was constructed with `internal_weights=False`;
- `sender_perm`: optional source-order permutation for an already
  receiver-ordered raw graph.

All tensors must share a CUDA device. Irreps may be canonical strings or
e3nn-style sequences such as `((64, (0, 1)), (32, (1, -1)))`. Entries must be
ordered by increasing angular momentum, and each `(l, parity)` pair must appear
once.

With `instructions=None`, Sobek creates every valid weighted `uvw` coupling.
Custom instructions use the e3nn tuple form
`(i_in, i_sh, i_out, mode, weighted[, path_weight])`; one problem may contain
only `uvw` or only `uvu` paths. UVU requires one common input/output
multiplicity and spherical-harmonic multiplicity one.

### Radial projection

By default, `TPConv` owns and trains the radial projection matrix:

```python
conv = TPConv(irreps_in, irreps_sh, irreps_out, phi_dim=16)
out = conv(x, edge_index, sh, edge_embedding)
```

Use external weights when another module owns that final projection:

```python
conv = TPConv(
    irreps_in,
    irreps_sh,
    irreps_out,
    phi_dim=16,
    internal_weights=False,
)
out = conv(
    x,
    edge_index,
    sh,
    edge_embedding,
    radial_linear=radial_linear,
)
```

The projection output width is available as `conv.weight_numel`. For best CUDA
load efficiency, prefer a `phi_dim` divisible by four. Other positive
dimensions are supported, but multiples of four permit aligned `float4`
radial-embedding loads in receiver-side kernels.

### Feature layout

Sobek's native layout is `ir_mul`: magnetic components are major and
multiplicity channels are contiguous within each irrep block. Keeping this
layout between layers avoids boundary transposes.

`to_ir_mul(x, irreps)` converts canonical multiplicity-major `mul_ir` features
to the native layout, and `to_mul_ir(x, irreps)` converts them back.
Constructing `TPConv(..., feature_layout="mul_ir")` performs these
differentiable adapters automatically through double backward and emits an
efficiency warning.

### Reusing graph preparation

`TPConvGraph` prepares receiver CSR and source CSR once and may be shared by
multiple layers:

```python
from sobek.nn import TPConvGraph

graph = TPConvGraph(edge_index, num_nodes=x.shape[0])
out = conv(x_native, graph, sh, edge_embedding)
```

Edge features remain in their original order; Sobek applies the stored
receiver permutation internally. Do not modify a prepared graph's tensors in
place.

If the caller already supplies receiver-ordered edges and a source-order
permutation, construction can bypass sorting:

```python
graph = TPConvGraph(
    receiver_ordered_edge_index,
    num_nodes=x.shape[0],
    sender_perm=sender_perm,
)
```

`sender_perm` must be a contiguous CUDA `torch.long` tensor of shape `[E]`.
Sobek validates its structural properties but does not scan it for permutation
validity or verify the caller's graph ordering.

### CUDA Graph replay

Fixed topology and tensor shapes can use a captured session:

```python
session = conv.cuda_graph(
    x_native,
    graph,
    sh,
    edge_embedding,
    derivative_order=2,
)

out = session(x_native, sh, edge_embedding)
out = session.replay(
    x=next_x_native,
    sh=next_sh,
    phi=next_edge_embedding,
)
```

The public `TPConvCUDAGraph` session captures layout adapters, generated
kernels, GEMMs, and retained receiver state. Set `derivative_order` to `0`,
`1`, or `2` to capture forward only, first backward, or double backward. Its
callable interface returns an owned output and preserves autograd. `update_()`
and `replay()` support partial inference-input updates; by default, replay
returns session-owned storage that is overwritten by the next replay. Pass
`clone=True` when the result must remain independently owned. Ordinary
`TPConv.forward` remains the dynamic-shape path.

### GEMM precision

`TPConv(..., gemm=None)` follows PyTorch's current global float32 matmul
precision when selecting generated cuBLAS code. `gemm="ieee"` or `gemm="tf32"`
overrides that generated mode for the module without changing process-global
state:

```python
ieee_conv = TPConv(..., phi_dim=16, gemm="ieee")
tf32_conv = TPConv(..., phi_dim=16, gemm="tf32")
```

## Citation

If you use Sobek in your work, please cite:

```bibtex
@misc{chorosajev2026sobek,
  title         = {Sobek: Streaming Equivariant Tensor Product Convolutions},
  author        = {Vladimir Choro\v{s}ajev and C\'{e}dric B\'{e}ny},
  year          = {2026},
  eprint        = {2607.18074},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2607.18074},
}
```

## Benchmarks

Install the `benchmarks` extra before running comparisons. The included stable
suites are:

- `minimal`: radius-graph correctness and timing smoke coverage;
- `scaling`: three profiles over fixed-node density and repeated-graph scaling
  curves;
- `throughput`: the 16-profile UVW OpenEquivariance-capacity-matched grid;
- `uvu-throughput`: the nine-profile native-UVU capacity-matched grid.

List cases and run a conventional validation/timing suite with:

```bash
uv run python -m sobek.benchmarks.cli list --suite minimal
uv run python -m sobek.benchmarks.cli run \
  --suite minimal --device cuda \
  --output benchmark_results/minimal.jsonl
```

Measure exact OpenEquivariance-capacity-matched throughput with:

```bash
uv run python -m sobek.benchmarks.cli matched \
  --suite throughput --device cuda \
  --output benchmark_results/throughput.jsonl
```

Generate scaling curves, including double backward, with:

```bash
uv run python -m sobek.benchmarks.cli curves \
  --suite scaling --curve-kinds both --double-backward \
  --output benchmark_results/scaling.jsonl
```

Profile one listed case with:

```bash
uv run python -m sobek.benchmarks.cli profile \
  --suite scaling --case <case-id> --level torch \
  --output benchmark_results/trace.json
```

Every Sobek record includes the active `CodegenConfig`. Repeat
`--codegen-option NAME=VALUE` to override a field for a run:

```bash
uv run python -m sobek.benchmarks.cli run \
  --suite minimal --output benchmark_results/candidate.jsonl \
  --codegen-option receiver_scratch_bytes=100663296 \
  --codegen-option gemm=tf32
```

Resolve the generated routes selected by recorded workloads and policy values
with:

```bash
uv run python -m sobek.benchmarks.cli policy-census \
  benchmark_results/candidate.jsonl \
  --output benchmark_results/candidate_policy.jsonl
```

Pass `--sm-count` when resolving UVU receiver-occupancy chunking; other routes
are reconstructed from the artifact alone.

Capacity-matched timing records can be enriched with fresh-process peak memory
without repeating discovery or timing:

```bash
uv run python -m sobek.benchmarks.cli matched \
  --suite throughput \
  --capacity-results benchmark_results/throughput.jsonl \
  --memory-only \
  --output benchmark_results/throughput_with_memory.jsonl
```

Matched-capacity discovery uses the full warmup and sampling loop by default,
so the selected OpenEquivariance graph count is guaranteed to sustain the
measurement that follows. For quick exploratory capacity screens only, pass
`--capacity-probe-protocol execution` to use three synchronized calls per
candidate instead.

Reference comparisons use `sobek.reference.ReferenceTPConv`; they are not part
of runtime dispatch.

## License

Copyright 2026 Cortex Discovery GmbH.

Sobek is licensed under the [Apache License 2.0](LICENSE).
