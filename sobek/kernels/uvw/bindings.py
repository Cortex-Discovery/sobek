"""C++ extension declarations for generated UVW CUDA entry points."""

from sobek.kernels.codegen.source import CudaBinding


FORWARD_BINDING = CudaBinding(
    declaration="""
#include <torch/extension.h>
#include <vector>

torch::Tensor sobek_codegen_forward_cuda(
    torch::Tensor x,
    torch::Tensor sh,
    torch::Tensor phi,
    torch::Tensor radial_linear,
    torch::Tensor cols,
    torch::Tensor row_ptr,
    std::vector<torch::Tensor> receiver_aggregates);
""",
    function_name="sobek_codegen_forward_cuda",
    module_prefix="uvw_forward",
)

BACKWARD_BINDING = CudaBinding(
    declaration="""
#include <torch/extension.h>
#include <vector>

void sobek_receiver_backward_cuda(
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
    std::vector<torch::Tensor> chunk_source_perms,
    std::vector<torch::Tensor> chunk_source_nodes,
    std::vector<torch::Tensor> chunk_source_edge_ptrs,
    std::vector<torch::Tensor> chunk_source_pair_ptrs,
    std::vector<int64_t> source_chunk_nodes,
    torch::Tensor grad_x,
    torch::Tensor grad_sh,
    torch::Tensor grad_phi,
    torch::Tensor grad_radial_linear,
    std::vector<torch::Tensor> receiver_aggregates);
""",
    function_name="sobek_receiver_backward_cuda",
    module_prefix="uvw_backward",
)

DOUBLE_BACKWARD_BINDING = CudaBinding(
    declaration="""
#include <torch/extension.h>
#include <vector>

void sobek_receiver_double_backward_cuda(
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
    torch::Tensor d_x,
    torch::Tensor d_sh,
    torch::Tensor d_phi,
    torch::Tensor d_radial_linear,
    std::vector<torch::Tensor> chunk_source_perms,
    std::vector<torch::Tensor> chunk_source_nodes,
    std::vector<torch::Tensor> chunk_source_edge_ptrs,
    std::vector<torch::Tensor> chunk_source_pair_ptrs,
    std::vector<int64_t> source_chunk_nodes,
    std::vector<torch::Tensor> receiver_aggregates,
    std::vector<int64_t> plan_group_starts,
    std::vector<int64_t> plan_group_ends,
    std::vector<int64_t> plan_chunk_nodes,
    int64_t scratch_numel,
    torch::Tensor grad_grad_out,
    torch::Tensor grad_x,
    torch::Tensor grad_sh,
    torch::Tensor grad_phi,
    torch::Tensor grad_radial_linear);
""",
    function_name="sobek_receiver_double_backward_cuda",
    module_prefix="uvw_double_backward",
)


__all__ = ["BACKWARD_BINDING", "DOUBLE_BACKWARD_BINDING", "FORWARD_BINDING"]
