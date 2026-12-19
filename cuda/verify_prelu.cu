#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <stdio.h>
#include <stdlib.h>

__global__ void prelu_kernel(const float* input, const float* slope, float* output, size_t n) {
    size_t t = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (t < n) {
        float x = input[t];
        output[t] = (x >= 0.0f) ? x : x * slope[t];
    }
}

static int read_float_input(const char* path, float* dst, size_t n) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "open input failed: %s\n", path);
        return 0;
    }
    size_t r = fread(dst, sizeof(float), n, fp);
    verify_close_file(fp);
    if (r != n) {
        fprintf(stderr, "fread mismatch: %s\n", path);
        return 0;
    }
    return 1;
}

int main(int argc, char** argv) {

    if (argc != 5) {
        fprintf(stderr, "Usage: %s <out_len> <input.bin> <slope.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t n = (size_t)atoll(argv[1]);
    size_t bytes = n * sizeof(float);
    float* h_input = (float*)malloc(bytes);
    float* h_slope = (float*)malloc(bytes);
    float* h_output = (float*)malloc(bytes);
    if (!h_input || !h_slope || !h_output) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    if (!read_float_input(argv[2], h_input, n) || !read_float_input(argv[3], h_slope, n)) {
        free(h_input);
        free(h_slope);
        free(h_output);
        return 1;
    }

    float* d_input = NULL;
    float* d_slope = NULL;
    float* d_output = NULL;
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_slope, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slope, h_slope, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((n + (size_t)threads - 1) / (size_t)threads);
    prelu_kernel<<<blocks, threads>>>(d_input, d_slope, d_output, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(argv[4], "wb");
    if (!fo) {
        fprintf(stderr, "open output failed\n");
        return 1;
    }
    size_t w = fwrite(h_output, sizeof(float), n, fo);
    verify_close_file(fo);
    if (w != n) {
        fprintf(stderr, "fwrite mismatch\n");
        return 1;
    }

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_slope));
    CUDA_CHECK(cudaFree(d_output));
    free(h_input);
    free(h_slope);
    free(h_output);
    return 0;
}
