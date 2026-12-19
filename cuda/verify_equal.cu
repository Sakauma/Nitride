#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

__global__ void equal_kernel(const float* a, const float* b, unsigned char* out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = (a[idx] == b[idx]) ? (unsigned char)1 : (unsigned char)0;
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

    size_t in_bytes = n * sizeof(float);
    size_t out_bytes = n * sizeof(unsigned char);

    float* h_a = (float*)malloc(in_bytes);
    float* h_b = (float*)malloc(in_bytes);
    unsigned char* h_out = (unsigned char*)malloc(out_bytes);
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
    if (r0 != n || r1 != n) {
        printf("fread size mismatch: r0=%zu r1=%zu expected=%zu\n", r0, r1, n);
        return 1;
    }
    verify_close_file(f0);
    verify_close_file(f1);

    float *d_a = NULL, *d_b = NULL;
    unsigned char* d_out = NULL;
    CUDA_CHECK(cudaMalloc(&d_a, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a, in_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, in_bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    equal_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) {
        printf("failed to open output file\n");
        return 1;
    }
    size_t w = fwrite(h_out, sizeof(unsigned char), n, fo);
    if (w != n) {
        printf("fwrite size mismatch: w=%zu expected=%zu\n", w, n);
        return 1;
    }
    verify_close_file(fo);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
    free(h_a);
    free(h_b);
    free(h_out);
    return 0;
}
