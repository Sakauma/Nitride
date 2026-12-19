#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <stdio.h>
#include <stdlib.h>

__global__ void binarizer_kernel(const float* input, float* output, size_t n, float threshold) {
    size_t t = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (t < n) {
        output[t] = (input[t] > threshold) ? 1.0f : 0.0f;
    }
}

static int read_threshold(const char* params_path, float* threshold) {
    FILE* fp = fopen(params_path, "rb");
    if (!fp) {
        fprintf(stderr, "open params failed\n");
        return 0;
    }
    size_t r = fread(threshold, sizeof(float), 1, fp);
    verify_close_file(fp);
    if (r != 1) {
        fprintf(stderr, "read params failed\n");
        return 0;
    }
    return 1;
}

int main(int argc, char** argv) {

    if (argc != 5) {
        fprintf(stderr, "Usage: %s <out_len> <input.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t n = (size_t)atoll(argv[1]);
    float threshold = 0.0f;
    if (!read_threshold(argv[3], &threshold)) {
        return 1;
    }

    size_t bytes = n * sizeof(float);
    float* h_input = (float*)malloc(bytes);
    float* h_output = (float*)malloc(bytes);
    if (!h_input || !h_output) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    FILE* fi = fopen(argv[2], "rb");
    if (!fi) {
        fprintf(stderr, "open input failed\n");
        free(h_input);
        free(h_output);
        return 1;
    }
    size_t r = fread(h_input, sizeof(float), n, fi);
    verify_close_file(fi);
    if (r != n) {
        fprintf(stderr, "fread mismatch\n");
        free(h_input);
        free(h_output);
        return 1;
    }

    float* d_input = NULL;
    float* d_output = NULL;
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((n + (size_t)threads - 1) / (size_t)threads);
    binarizer_kernel<<<blocks, threads>>>(d_input, d_output, n, threshold);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(argv[4], "wb");
    if (!fo) {
        fprintf(stderr, "open output failed\n");
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
        free(h_input);
        free(h_output);
        return 1;
    }
    size_t w = fwrite(h_output, sizeof(float), n, fo);
    verify_close_file(fo);
    if (w != n) {
        fprintf(stderr, "fwrite mismatch\n");
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
        free(h_input);
        free(h_output);
        return 1;
    }

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    free(h_input);
    free(h_output);
    return 0;
}
