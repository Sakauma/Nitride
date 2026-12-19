#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>

__global__ void pow_kernel(const float* a, const float* b, float* out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {

        out[idx] = powf(a[idx], b[idx]);
    }
}

int main(int argc, char** argv) {

    if (argc != 5) {
        printf("Usage: %s <out_len> <in0.bin> <in1.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t n = (size_t)atoll(argv[1]);
    const char* in0_path = argv[2];
    const char* in1_path = argv[3];
    const char* out_path = argv[4];

    size_t bytes = n * sizeof(float);

    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    if (!h_a || !h_b || !h_out) {
        printf("malloc failed\n");
        return 1;
    }

    FILE* f0 = fopen(in0_path, "rb");
    FILE* f1 = fopen(in1_path, "rb");
    if (!f0 || !f1) {
        printf("failed to open input files\n");
        return 1;
    }

    size_t r0 = fread(h_a, sizeof(float), n, f0);
    size_t r1 = fread(h_b, sizeof(float), n, f1);
    verify_close_file(f0);
    verify_close_file(f1);
    if (r0 != n || r1 != n) {
        printf("fread size mismatch\n");
        return 1;
    }

    float *d_a = NULL, *d_b = NULL, *d_out = NULL;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    pow_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) {
        printf("failed to open output file\n");
        return 1;
    }
    size_t w = fwrite(h_out, sizeof(float), n, fo);
    verify_close_file(fo);
    if (w != n) {
        printf("fwrite size mismatch\n");
        return 1;
    }

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
    free(h_a);
    free(h_b);
    free(h_out);
    return 0;
}
