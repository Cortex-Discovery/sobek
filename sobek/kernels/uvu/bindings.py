"""C++ extension declarations for generated UVU CUDA entry points."""

from sobek.kernels.codegen.source import CudaBinding


FORWARD_BINDING = CudaBinding(
    declaration="""
#include <torch/extension.h>
#include <vector>

torch::Tensor sobek_uvu_forward_cuda(
    torch::Tensor x,
    torch::Tensor sh,
    torch::Tensor phi,
    torch::Tensor radial_linear,
    torch::Tensor cols,
    torch::Tensor row_ptr,
    std::vector<torch::Tensor> receiver_aggregates);
""",
    function_name="sobek_uvu_forward_cuda",
    module_prefix="uvu_forward",
)

BACKWARD_BINDING = CudaBinding(
    declaration="""
#include <torch/extension.h>
#include <vector>

void sobek_uvu_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor sh,
    torch::Tensor phi,
    torch::Tensor radial_linear,
    torch::Tensor cols,
    torch::Tensor row_ptr,
    torch::Tensor rows,
    torch::Tensor source_perm,
    torch::Tensor source_row_ptr,
    torch::Tensor grad_x,
    torch::Tensor grad_sh,
    torch::Tensor grad_phi,
    torch::Tensor grad_radial_linear,
    std::vector<torch::Tensor> receiver_aggregates);
""",
    function_name="sobek_uvu_backward_cuda",
    module_prefix="uvu_backward",
)

DIRECTIONAL_FORWARD_BINDING = CudaBinding(
    declaration="""
#include <torch/extension.h>

torch::Tensor sobek_uvu_directional_forward_cuda(
    torch::Tensor x,
    torch::Tensor sh,
    torch::Tensor phi,
    torch::Tensor radial_linear,
    torch::Tensor d_x,
    torch::Tensor d_sh,
    torch::Tensor d_phi,
    torch::Tensor d_radial_linear,
    bool active_dx,
    bool active_dsh,
    bool active_dphi,
    bool active_da,
    torch::Tensor cols,
    torch::Tensor row_ptr);
""",
    function_name="sobek_uvu_directional_forward_cuda",
    module_prefix="uvu_directional_forward",
)

DIRECTIONAL_BACKWARD_BINDING = CudaBinding(
    declaration="""
#include <torch/extension.h>

void sobek_uvu_directional_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor sh,
    torch::Tensor phi,
    torch::Tensor radial_linear,
    torch::Tensor d_x,
    torch::Tensor d_sh,
    torch::Tensor d_phi,
    torch::Tensor d_radial_linear,
    bool active_dx,
    bool active_dsh,
    bool active_dphi,
    bool active_da,
    torch::Tensor cols,
    torch::Tensor row_ptr,
    torch::Tensor rows,
    torch::Tensor source_perm,
    torch::Tensor source_row_ptr,
    torch::Tensor grad_x,
    torch::Tensor grad_sh,
    torch::Tensor grad_phi,
    torch::Tensor grad_radial_linear);
""",
    function_name="sobek_uvu_directional_backward_cuda",
    module_prefix="uvu_directional_backward",
)


__all__ = [
    "BACKWARD_BINDING",
    "DIRECTIONAL_BACKWARD_BINDING",
    "DIRECTIONAL_FORWARD_BINDING",
    "FORWARD_BINDING",
]
