// Pairwise squared Euclidean distance for float32 / float64 point sets.
// Both kernels write the same dense matrix consumed by log-domain Sinkhorn.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

constexpr int TILE = 16;

template <typename scalar_t>
__global__ void distance_naive(const scalar_t* x, const scalar_t* y,
                               scalar_t* out, int64_t n, int64_t m, int64_t d) {
    int64_t i = int64_t(blockIdx.y) * TILE + threadIdx.y;
    int64_t j = int64_t(blockIdx.x) * TILE + threadIdx.x;
    if (i >= n || j >= m) return;
    scalar_t value = 0;
    for (int64_t k = 0; k < d; ++k) {
        scalar_t delta = x[i * d + k] - y[j * d + k];
        value += delta * delta;
    }
    out[i * m + j] = value;
}

template <typename scalar_t>
__global__ void distance_tiled(const scalar_t* x, const scalar_t* y,
                               scalar_t* out, int64_t n, int64_t m, int64_t d) {
    __shared__ scalar_t sx[TILE][TILE];
    // Padding reduces bank conflicts when the compute phase reads sy[tx][t].
    __shared__ scalar_t sy[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int64_t i = int64_t(blockIdx.y) * TILE + ty;
    int64_t j = int64_t(blockIdx.x) * TILE + tx;
    int64_t y_load = int64_t(blockIdx.x) * TILE + ty;
    scalar_t value = 0;
    for (int64_t base = 0; base < d; base += TILE) {
        int64_t k = base + tx;
        sx[ty][tx] = (i < n && k < d) ? x[i * d + k] : scalar_t(0);
        sy[ty][tx] = (y_load < m && k < d) ? y[y_load * d + k] : scalar_t(0);
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            scalar_t delta = sx[ty][t] - sy[tx][t];
            value += delta * delta;
        }
        // Every thread participates, including those outside the output matrix.
        __syncthreads();
    }
    if (i < n && j < m) out[i * m + j] = value;
}

torch::Tensor distance(torch::Tensor x, torch::Tensor y, bool tiled) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == y.device(), "device mismatch");
    TORCH_CHECK(x.scalar_type() == y.scalar_type(), "dtype mismatch");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 2 && y.dim() == 2, "inputs must be matrices");
    TORCH_CHECK(x.size(1) == y.size(1) && x.size(1) > 0, "invalid feature dimension");
    TORCH_CHECK(x.size(0) > 0 && y.size(0) > 0, "empty point sets");
    TORCH_CHECK(!x.requires_grad() && !y.requires_grad(), "autograd not supported");
    c10::cuda::CUDAGuard guard(x.device());
    auto n = x.size(0), m = y.size(0), d = x.size(1);
    TORCH_CHECK((n + TILE - 1) / TILE <= 65535, "too many source points for 2D grid");
    auto out = torch::empty({n, m}, x.options());
    dim3 threads(TILE, TILE), blocks((m + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "ot_distance", [&] {
        if (tiled) {
            distance_tiled<scalar_t><<<blocks, threads, 0, stream>>>(
                x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n, m, d);
        } else {
            distance_naive<scalar_t><<<blocks, threads, 0, stream>>>(
                x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n, m, d);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("distance", &distance, "Pairwise squared distances (CUDA)");
}
