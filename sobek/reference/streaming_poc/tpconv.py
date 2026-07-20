from __future__ import annotations

import math

import torch
from torch import Tensor

from sobek.nn.tpconv.cg_tables import dense_cg_tensor, sparse_cg_table
from sobek.nn.tpconv.tpconvproblem import TPConvPath, TPConvProblem
from sobek.reference._validation import validate_phi_inputs


def torch_tpconv(
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    edge_index: Tensor,
    *,
    metadata: TPConvProblem,
) -> Tensor:
    """Restricted TPConv without materializing the full ``[E, W]`` tensor."""
    return _TorchTPConv.apply(
        x,
        sh,
        phi,
        radial_linear,
        edge_index,
        metadata,
    )


class _TorchTPConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        sh: Tensor,
        phi: Tensor,
        radial_linear: Tensor,
        edge_index: Tensor,
        metadata: TPConvProblem,
    ) -> Tensor:
        ctx.tpconv_metadata = metadata
        ctx.save_for_backward(x, sh, phi, radial_linear, edge_index)
        return torch_tpconv_impl(
            x,
            sh,
            phi,
            radial_linear,
            edge_index,
            metadata=metadata,
        )

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        metadata = ctx.tpconv_metadata
        x, sh, phi, radial_linear, edge_index = ctx.saved_tensors
        grad_x, grad_sh, grad_phi, grad_a = (
            torch_tpconv_backward_impl(
                grad_out,
                x,
                sh,
                phi,
                radial_linear,
                edge_index,
                metadata=metadata,
                needs_grad_x=ctx.needs_input_grad[0],
                needs_grad_sh=ctx.needs_input_grad[1],
                needs_grad_phi=ctx.needs_input_grad[2],
                needs_grad_a=ctx.needs_input_grad[3],
            )
        )
        return (
            grad_x,
            grad_sh,
            grad_phi,
            grad_a,
            None,
            None,
        )


def torch_tpconv_impl(
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    edge_index: Tensor,
    *,
    metadata: TPConvProblem,
) -> Tensor:
    _validate_inputs(x, sh, phi, radial_linear, edge_index, metadata)
    x = x.contiguous()
    sh = sh.contiguous()
    phi = phi.contiguous()
    radial_linear = radial_linear.contiguous()
    edge_index = edge_index.contiguous()
    src = edge_index[0]
    dst = edge_index[1]
    x_src = x.index_select(0, src)
    out = x.new_zeros((x.shape[0], metadata.out_irreps.dim))
    for path in metadata.paths:
        messages = _path_messages(
            x_src,
            sh,
            phi,
            radial_linear,
            path,
        )
        out_slice = slice(
            path.out_start,
            path.out_start + path.mul_out * (2 * path.l_out + 1),
        )
        out[:, out_slice] = out[:, out_slice].index_add(0, dst, messages)
    return out


def torch_tpconv_backward_impl(
    grad_out: Tensor,
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    edge_index: Tensor,
    *,
    metadata: TPConvProblem,
    needs_grad_x: bool,
    needs_grad_sh: bool,
    needs_grad_phi: bool,
    needs_grad_a: bool,
    w3j_by_path: tuple[Tensor, ...] | None = None,
    skip_grad_phi_paths: frozenset[int] | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return torch_tpconv_backward_core(
        grad_out,
        x,
        sh,
        phi,
        radial_linear,
        edge_index,
        metadata=metadata,
        needs_grad_x=needs_grad_x,
        needs_grad_sh=needs_grad_sh,
        needs_grad_phi=needs_grad_phi,
        needs_grad_a=needs_grad_a,
        w3j_by_path=w3j_by_path,
        skip_grad_phi_paths=skip_grad_phi_paths,
    )




def torch_tpconv_backward_core(
    grad_out: Tensor,
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    edge_index: Tensor,
    *,
    metadata: TPConvProblem,
    needs_grad_x: bool,
    needs_grad_sh: bool,
    needs_grad_phi: bool,
    needs_grad_a: bool,
    w3j_by_path: tuple[Tensor, ...] | None = None,
    skip_grad_phi_paths: frozenset[int] | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    x = x.contiguous()
    sh = sh.contiguous()
    phi = phi.contiguous()
    radial_linear = radial_linear.contiguous()
    edge_index = edge_index.contiguous()
    grad_out = grad_out.contiguous()
    src = edge_index[0]
    dst = edge_index[1]
    x_src = x.index_select(0, src)
    grad_out_dst = grad_out.index_select(0, dst)
    edge_count = edge_index.shape[1]

    grad_x = x.new_zeros(x.shape) if needs_grad_x else None
    grad_sh = sh.new_zeros(sh.shape) if needs_grad_sh else None
    grad_phi = (
        phi.new_zeros(phi.shape)
        if needs_grad_phi
        else None
    )
    grad_a = (
        radial_linear.new_zeros(radial_linear.shape)
        if needs_grad_a
        else None
    )

    for path_index, path in enumerate(metadata.paths):
        dim_out = 2 * path.l_out + 1
        out_slice = slice(path.out_start, path.out_start + path.mul_out * dim_out)
        grad_path_out = grad_out_dst[:, out_slice].reshape(
            edge_count,
            path.mul_out,
            dim_out,
        )
        grad_x_path, grad_sh_path, grad_phi_path, grad_a_path = _path_backward(
            grad_path_out,
            x_src,
            sh,
            phi,
            radial_linear,
            path,
            needs_grad_x=needs_grad_x,
            needs_grad_sh=needs_grad_sh,
            needs_grad_phi=(
                needs_grad_phi
                and (
                    skip_grad_phi_paths is None
                    or path_index not in skip_grad_phi_paths
                )
            ),
            needs_grad_a=needs_grad_a,
            w3j=(w3j_by_path[path_index] if w3j_by_path is not None else None),
        )
        if grad_x is not None and grad_x_path is not None:
            dim_in = 2 * path.l_in + 1
            in_slice = slice(path.in_start, path.in_start + path.mul_in * dim_in)
            grad_x[:, in_slice] = grad_x[:, in_slice].index_add(
                0,
                src,
                grad_x_path.reshape(edge_count, path.mul_in * dim_in),
            )
        if grad_sh is not None and grad_sh_path is not None:
            dim_sh = 2 * path.l_sh + 1
            sh_slice = slice(path.sh_start, path.sh_start + path.mul_sh * dim_sh)
            grad_sh[:, sh_slice] += grad_sh_path.reshape(
                edge_count,
                path.mul_sh * dim_sh,
            )
        if grad_phi is not None and grad_phi_path is not None:
            grad_phi += grad_phi_path
        if grad_a is not None and grad_a_path is not None:
            grad_a[
                :,
                path.weight_offset : path.weight_offset + path.weight_numel,
            ] = grad_a_path.reshape(phi.shape[1], path.weight_numel)

    return grad_x, grad_sh, grad_phi, grad_a


def _validate_inputs(
    x: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    edge_index: Tensor,
    metadata: TPConvProblem,
) -> None:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E].")
    edge_count = edge_index.shape[1]
    validate_phi_inputs(
        phi,
        radial_linear,
        edge_count=edge_count,
        phi_dim=metadata.phi_dim,
        weight_numel=metadata.weight_numel,
    )
    if x.ndim != 2 or x.shape[1] != metadata.node_irreps.dim:
        raise ValueError("x must have shape [N, node_irreps.dim].")
    if sh.shape != (edge_count, metadata.sh_irreps.dim):
        raise ValueError("sh must have shape [E, sh_irreps.dim].")
    if not torch.is_floating_point(x):
        raise TypeError("x must be a floating point tensor.")
    if (
        sh.dtype != x.dtype
        or phi.dtype != x.dtype
        or radial_linear.dtype != x.dtype
    ):
        raise TypeError("x, sh, phi, and radial_linear must share a dtype.")
    if (
        sh.device != x.device
        or phi.device != x.device
        or radial_linear.device != x.device
    ):
        raise ValueError("x, sh, phi, and radial_linear must share a device.")
    if edge_index.device != x.device:
        raise ValueError("edge_index must be on the same device as x.")


def _path_messages(
    x_src: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    path: TPConvPath,
) -> Tensor:
    dim_in = 2 * path.l_in + 1
    dim_sh = 2 * path.l_sh + 1
    dim_out = 2 * path.l_out + 1
    x_path = x_src[
        :,
        path.in_start : path.in_start + path.mul_in * dim_in,
    ].reshape(x_src.shape[0], path.mul_in, dim_in)
    sh_path = sh[
        :,
        path.sh_start : path.sh_start + path.mul_sh * dim_sh,
    ].reshape(sh.shape[0], path.mul_sh, dim_sh)
    if path.connection_mode == "uvu":
        radial_path = radial_linear[
            :,
            path.weight_offset : path.weight_offset + path.weight_numel,
        ].reshape(phi.shape[1], path.mul_in)
        weights = torch.einsum("ek,ku->eu", phi, radial_path)
        w3j = dense_cg_tensor(
            sparse_cg_table(path.l_in, path.l_sh, path.l_out),
            device=x_src.device,
            dtype=x_src.dtype,
        )
        angular = torch.einsum(
            "eui,ej,ijo->euo",
            x_path,
            sh_path[:, 0],
            w3j,
        )
        result = weights[:, :, None] * angular
        return (result * path.path_weight).reshape(
            x_src.shape[0], path.mul_out * dim_out
        )
    radial_path = radial_linear[
        :,
        path.weight_offset : path.weight_offset + path.weight_numel,
    ].reshape(phi.shape[1], path.mul_in, path.mul_sh, path.mul_out)
    weights = torch.einsum("ek,kuvw->euvw", phi, radial_path)

    l_tuple = (path.l_in, path.l_sh, path.l_out)
    if l_tuple == (0, 0, 0):
        result = torch.einsum(
            "euvw,eu,ev->ew",
            weights,
            x_path.reshape(x_src.shape[0], path.mul_in),
            sh_path.reshape(sh.shape[0], path.mul_sh),
        )
    elif path.l_in == 0:
        result = torch.einsum(
            "euvw,eu,evj->ewj",
            weights,
            x_path.reshape(x_src.shape[0], path.mul_in),
            sh_path,
        ) / math.sqrt(float(dim_out))
    elif path.l_sh == 0:
        result = torch.einsum(
            "euvw,eui,ev->ewi",
            weights,
            x_path,
            sh_path.reshape(sh.shape[0], path.mul_sh),
        ) / math.sqrt(float(dim_out))
    elif path.l_out == 0:
        result = torch.einsum(
            "euvw,eui,evi->ew",
            weights,
            x_path,
            sh_path,
        ) / math.sqrt(float(dim_in))
    else:
        w3j = dense_cg_tensor(
            sparse_cg_table(path.l_in, path.l_sh, path.l_out),
            device=x_src.device,
            dtype=x_src.dtype,
        )
        xx = torch.einsum("eui,evj->euvij", x_path, sh_path)
        result = torch.einsum("euvw,ijk,euvij->ewk", weights, w3j, xx)

    result = result * path.path_weight
    return result.reshape(x_src.shape[0], path.mul_out * dim_out)


def _path_backward(
    grad_path_out: Tensor,
    x_src: Tensor,
    sh: Tensor,
    phi: Tensor,
    radial_linear: Tensor,
    path: TPConvPath,
    *,
    needs_grad_x: bool,
    needs_grad_sh: bool,
    needs_grad_phi: bool,
    needs_grad_a: bool,
    w3j: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    dim_in = 2 * path.l_in + 1
    dim_sh = 2 * path.l_sh + 1
    dim_out = 2 * path.l_out + 1
    x_path = x_src[
        :,
        path.in_start : path.in_start + path.mul_in * dim_in,
    ].reshape(x_src.shape[0], path.mul_in, dim_in)
    sh_path = sh[
        :,
        path.sh_start : path.sh_start + path.mul_sh * dim_sh,
    ].reshape(sh.shape[0], path.mul_sh, dim_sh)
    if path.connection_mode == "uvu":
        radial_path = radial_linear[
            :,
            path.weight_offset : path.weight_offset + path.weight_numel,
        ].reshape(phi.shape[1], path.mul_in)
        weights = torch.einsum("ek,ku->eu", phi, radial_path)
        if w3j is None:
            w3j = dense_cg_tensor(
                sparse_cg_table(path.l_in, path.l_sh, path.l_out),
                device=x_src.device,
                dtype=x_src.dtype,
            )
        grad_result = grad_path_out * path.path_weight
        angular = torch.einsum(
            "eui,ej,ijo->euo",
            x_path,
            sh_path[:, 0],
            w3j,
        )
        grad_weights = (
            torch.einsum("euo,euo->eu", grad_result, angular)
            if needs_grad_phi or needs_grad_a
            else None
        )
        grad_x_path = (
            torch.einsum(
                "euo,eu,ijo,ej->eui",
                grad_result,
                weights,
                w3j,
                sh_path[:, 0],
            )
            if needs_grad_x
            else None
        )
        grad_sh_path = (
            torch.einsum(
                "euo,eu,ijo,eui->ej",
                grad_result,
                weights,
                w3j,
                x_path,
            )[:, None, :]
            if needs_grad_sh
            else None
        )
        grad_phi = (
            torch.einsum("eu,ku->ek", grad_weights, radial_path)
            if needs_grad_phi and grad_weights is not None
            else None
        )
        grad_a_path = (
            torch.einsum("ek,eu->ku", phi, grad_weights)
            if needs_grad_a and grad_weights is not None
            else None
        )
        return grad_x_path, grad_sh_path, grad_phi, grad_a_path
    radial_path = radial_linear[
        :,
        path.weight_offset : path.weight_offset + path.weight_numel,
    ].reshape(phi.shape[1], path.mul_in, path.mul_sh, path.mul_out)
    weights = torch.einsum("ek,kuvw->euvw", phi, radial_path)
    grad_result = grad_path_out * path.path_weight

    grad_weights = None
    grad_x_path = None
    grad_sh_path = None
    needs_grad_weights = needs_grad_phi or needs_grad_a

    l_tuple = (path.l_in, path.l_sh, path.l_out)
    if l_tuple == (0, 0, 0):
        grad_flat = grad_result.reshape(x_src.shape[0], path.mul_out)
        x_flat = x_path.reshape(x_src.shape[0], path.mul_in)
        sh_flat = sh_path.reshape(sh.shape[0], path.mul_sh)
        if needs_grad_weights:
            grad_weights = torch.einsum("ew,eu,ev->euvw", grad_flat, x_flat, sh_flat)
        if needs_grad_x:
            grad_x_path = torch.einsum("ew,euvw,ev->eu", grad_flat, weights, sh_flat)
            grad_x_path = grad_x_path.reshape(x_src.shape[0], path.mul_in, dim_in)
        if needs_grad_sh:
            grad_sh_path = torch.einsum("ew,euvw,eu->ev", grad_flat, weights, x_flat)
            grad_sh_path = grad_sh_path.reshape(sh.shape[0], path.mul_sh, dim_sh)
    elif path.l_in == 0:
        grad_scaled = grad_result / math.sqrt(float(dim_out))
        x_flat = x_path.reshape(x_src.shape[0], path.mul_in)
        if needs_grad_weights:
            grad_weights = torch.einsum("ewj,eu,evj->euvw", grad_scaled, x_flat, sh_path)
        if needs_grad_x:
            grad_x_path = torch.einsum("ewj,euvw,evj->eu", grad_scaled, weights, sh_path)
            grad_x_path = grad_x_path.reshape(x_src.shape[0], path.mul_in, dim_in)
        if needs_grad_sh:
            grad_sh_path = torch.einsum(
                "ewj,euvw,eu->evj", grad_scaled, weights, x_flat
            )
    elif path.l_sh == 0:
        grad_scaled = grad_result / math.sqrt(float(dim_out))
        sh_flat = sh_path.reshape(sh.shape[0], path.mul_sh)
        if needs_grad_weights:
            grad_weights = torch.einsum("ewi,eui,ev->euvw", grad_scaled, x_path, sh_flat)
        if needs_grad_x:
            grad_x_path = torch.einsum("ewi,euvw,ev->eui", grad_scaled, weights, sh_flat)
        if needs_grad_sh:
            grad_sh_path = torch.einsum(
                "ewi,euvw,eui->ev", grad_scaled, weights, x_path
            ).reshape(sh.shape[0], path.mul_sh, dim_sh)
    elif path.l_out == 0:
        grad_flat = grad_result.reshape(x_src.shape[0], path.mul_out)
        grad_scaled = grad_flat / math.sqrt(float(dim_in))
        if needs_grad_weights:
            grad_weights = torch.einsum("ew,eui,evi->euvw", grad_scaled, x_path, sh_path)
        if needs_grad_x:
            grad_x_path = torch.einsum("ew,euvw,evi->eui", grad_scaled, weights, sh_path)
        if needs_grad_sh:
            grad_sh_path = torch.einsum("ew,euvw,eui->evi", grad_scaled, weights, x_path)
    else:
        if w3j is None:
            w3j = dense_cg_tensor(
                sparse_cg_table(path.l_in, path.l_sh, path.l_out),
                device=x_src.device,
                dtype=x_src.dtype,
            )
        xx = torch.einsum("eui,evj->euvij", x_path, sh_path)
        if needs_grad_weights:
            grad_weights = torch.einsum("ewk,ijk,euvij->euvw", grad_result, w3j, xx)
        if needs_grad_x:
            grad_x_path = torch.einsum(
                "ewk,euvw,ijk,evj->eui",
                grad_result,
                weights,
                w3j,
                sh_path,
            )
        if needs_grad_sh:
            grad_sh_path = torch.einsum(
                "ewk,euvw,ijk,eui->evj",
                grad_result,
                weights,
                w3j,
                x_path,
            )

    grad_phi = None
    grad_a_path = None
    if grad_weights is not None:
        if needs_grad_phi:
            grad_phi = torch.einsum("euvw,kuvw->ek", grad_weights, radial_path)
        if needs_grad_a:
            grad_a_path = torch.einsum("ek,euvw->kuvw", phi, grad_weights)

    return grad_x_path, grad_sh_path, grad_phi, grad_a_path
