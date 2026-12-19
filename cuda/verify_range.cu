#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <stdio.h>
#include <stdlib.h>

__global__ void range_kernel(float start, float delta, float* output, size_t out_len) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < out_len) {
        output[tid] = start + (float)tid * delta;
    }
}

static int read_scalar(const char* path, float* value) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "open scalar failed\n");
        return 0;
    }
    int ok = fread(value, sizeof(float), 1, fp) == 1;
    verify_close_file(fp);
    if (!ok) {
        fprintf(stderr, "read scalar failed\n");
    }
    return ok;
}

int main(int argc, char** argv) {

    if (argc != 6) {
        fprintf(stderr, "Usage: %s <out_len> <start.bin> <limit.bin> <delta.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* start_path = argv[2];
    const char* delta_path = argv[4];
    const char* out_path = argv[5];

    float start = 0.0f;
    float delta = 0.0f;
    if (!read_scalar(start_path, &start) || !read_scalar(delta_path, &delta)) {
        return 1;
    }

    float* h_output = (float*)malloc(out_len * sizeof(float));
    if (!h_output) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    float* d_output = NULL;
    CUDA_CHECK(cudaMalloc(&d_output, out_len * sizeof(float)));
    int threads = 256;
    int blocks = (int)((out_len + (size_t)threads - 1) / (size_t)threads);
    range_kernel<<<blocks, threads>>>(start, delta, d_output, out_len);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output, d_output, out_len * sizeof(float), cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) {
        fprintf(stderr, "open output failed\n");
        return 1;
    }
    size_t write_count = fwrite(h_output, sizeof(float), out_len, fo);
    verify_close_file(fo);
    if (write_count != out_len) {
        fprintf(stderr, "write output failed\n");
        return 1;
    }

    CUDA_CHECK(cudaFree(d_output));
    free(h_output);
    return 0;
}
