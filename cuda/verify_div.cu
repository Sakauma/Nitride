#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

__global__ void div_kernel(const float* a, const float* b, float* out, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {

        out[idx] = a[idx] / b[idx];
    }
}

int main(int argc, char** argv) {

    if (argc != 5) return 1;
    size_t n = atol(argv[1]);
    size_t bytes = n * sizeof(float);

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_out = (float*)malloc(bytes);

    FILE *fa = fopen(argv[2], "rb"); verify_fread_exact(h_a, 1, bytes, fa); verify_close_file(fa);
    FILE *fb = fopen(argv[3], "rb"); verify_fread_exact(h_b, 1, bytes, fb); verify_close_file(fb);

    float *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    div_kernel<<<(n + 255)/256, 256>>>(d_a, d_b, d_out, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    FILE *fout = fopen(argv[4], "wb"); verify_fwrite_exact(h_out, 1, bytes, fout); verify_close_file(fout);

    free(h_a); free(h_b); free(h_out);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
