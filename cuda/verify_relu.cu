#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>

__global__ void relu_kernel(const float* in, float* out, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = fmaxf(0.0f, in[idx]);
}

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    size_t n = atol(argv[1]);
    size_t bytes = n * sizeof(float);

    float *h_in = (float*)malloc(bytes);
    float *h_out = (float*)malloc(bytes);

    FILE *fin = fopen(argv[2], "rb"); verify_fread_exact(h_in, 1, bytes, fin); verify_close_file(fin);

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    relu_kernel<<<(n + 255)/256, 256>>>(d_in, d_out, n);
    CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    FILE *fout = fopen(argv[3], "wb"); verify_fwrite_exact(h_out, 1, bytes, fout); verify_close_file(fout);

    free(h_in); free(h_out);
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
