#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>

__global__ void sqrt_kernel(const float* a, float* out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {

        out[idx] = sqrtf(a[idx]);
    }
}

int main(int argc, char** argv) {

    if (argc != 4) {
        printf("Usage: %s <out_len> <in0.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t n = (size_t)atoll(argv[1]);
    const char* in_path  = argv[2];
    const char* out_path = argv[3];

    size_t bytes = n * sizeof(float);

    float* h_a   = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    if (!h_a || !h_out) { printf("malloc failed\n"); return 1; }

    FILE* fi = fopen(in_path, "rb");
    if (!fi) { printf("open input failed\n"); return 1; }
    size_t r = fread(h_a, sizeof(float), n, fi);
    verify_close_file(fi);
    if (r != n) { printf("fread mismatch\n"); return 1; }

    float *d_a = NULL, *d_out = NULL;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    sqrt_kernel<<<blocks, threads>>>(d_a, d_out, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) { printf("open output failed\n"); return 1; }
    size_t w = fwrite(h_out, sizeof(float), n, fo);
    verify_close_file(fo);
    if (w != n) { printf("fwrite mismatch\n"); return 1; }

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_out));
    free(h_a);
    free(h_out);
    return 0;
}
