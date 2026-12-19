#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

__global__ void add_kernel(const float* a, const float* b, float* out, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

int main(int argc, char** argv) {

    if (argc != 5) return 1;
    size_t n = atol(argv[1]);
    size_t bytes = n * sizeof(float);

    float *h_a = (float*)verify_malloc(bytes);
    float *h_b = (float*)verify_malloc(bytes);
    float *h_out = (float*)verify_malloc(bytes);

    verify_read_file(argv[2], h_a, bytes);
    verify_read_file(argv[3], h_b, bytes);

    float *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    add_kernel<<<(n + 255)/256, 256>>>(d_a, d_b, d_out, n);
    CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    verify_write_file(argv[4], h_out, bytes);

    free(h_a); free(h_b); free(h_out);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
