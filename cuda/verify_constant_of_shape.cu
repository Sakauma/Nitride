#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <stdio.h>
#include <stdlib.h>

#define MAX_RANK 16

__global__ void constant_of_shape_kernel(float* output, float fill_value, size_t out_len) {
    size_t t = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (t < out_len) {
        output[t] = fill_value;
    }
}

static size_t shape_size(const int* shape, int rank) {
    size_t size = 1;
    for (int d = 0; d < rank; ++d) {
        size *= (size_t)shape[d];
    }
    return size;
}

int main(int argc, char** argv) {

    if (argc != 5) {
        printf("Usage: %s <out_len> <shape.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* params_path = argv[3];
    const char* out_path = argv[4];

    FILE* fp = fopen(params_path, "rb");
    if (!fp) {
        printf("open params failed\n");
        return 1;
    }

    int rank = 0;
    if (fread(&rank, sizeof(int), 1, fp) != 1 || rank < 0 || rank > MAX_RANK) {
        verify_close_file(fp);
        printf("invalid rank\n");
        return 1;
    }

    int shape[MAX_RANK] = {0};
    if (rank > 0 && fread(shape, sizeof(int), (size_t)rank, fp) != (size_t)rank) {
        verify_close_file(fp);
        printf("read shape failed\n");
        return 1;
    }

    float fill_value = 0.0f;
    if (fread(&fill_value, sizeof(float), 1, fp) != 1) {
        verify_close_file(fp);
        printf("read fill value failed\n");
        return 1;
    }
    verify_close_file(fp);

    for (int d = 0; d < rank; ++d) {
        if (shape[d] < 0) {
            printf("invalid shape\n");
            return 1;
        }
    }

    size_t expected_out_len = shape_size(shape, rank);
    if (out_len != expected_out_len) {
        printf("out_len mismatch: got %zu expected %zu\n", out_len, expected_out_len);
        return 1;
    }

    size_t out_bytes = out_len * sizeof(float);
    float* h_output = (float*)malloc(out_bytes);
    if (!h_output) {
        printf("malloc failed\n");
        return 1;
    }

    float* d_output = NULL;
    CUDA_CHECK(cudaMalloc(&d_output, out_bytes));

    int threads = 256;
    int blocks = (int)((out_len + (size_t)threads - 1) / (size_t)threads);
    constant_of_shape_kernel<<<blocks, threads>>>(d_output, fill_value, out_len);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_output, d_output, out_bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) {
        printf("open output failed\n");
        return 1;
    }
    size_t wo = fwrite(h_output, sizeof(float), out_len, fo);
    verify_close_file(fo);
    if (wo != out_len) {
        printf("fwrite mismatch\n");
        return 1;
    }

    CUDA_CHECK(cudaFree(d_output));
    free(h_output);
    return 0;
}
