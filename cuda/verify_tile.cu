#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <stdio.h>
#include <stdlib.h>

#define MAX_RANK 16

__global__ void tile_kernel(
    const float* input,
    float* output,
    const int* input_shape,
    const int* output_shape,
    int rank,
    size_t out_len
) {
    size_t t = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (t >= out_len || rank > MAX_RANK) return;

    int out_coords[MAX_RANK] = {0};
    int in_coords[MAX_RANK] = {0};
    size_t tmp = t;
    for (int d = rank - 1; d >= 0; --d) {
        out_coords[d] = (int)(tmp % (size_t)output_shape[d]);
        tmp /= (size_t)output_shape[d];
    }

    for (int d = 0; d < rank; ++d) {
        in_coords[d] = out_coords[d] % input_shape[d];
    }

    size_t in_idx = 0;
    for (int d = 0; d < rank; ++d) {
        in_idx = in_idx * (size_t)input_shape[d] + (size_t)in_coords[d];
    }

    output[t] = input[in_idx];
}

int main(int argc, char** argv) {

    if (argc != 6) {
        printf("Usage: %s <out_len> <input.bin> <repeats.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* input_path = argv[2];
    const char* params_path = argv[4];
    const char* out_path = argv[5];

    FILE* fp = fopen(params_path, "rb");
    if (!fp) {
        printf("open params failed\n");
        return 1;
    }

    int rank = 0;
    if (fread(&rank, sizeof(int), 1, fp) != 1 || rank <= 0 || rank > MAX_RANK) {
        verify_close_file(fp);
        printf("invalid rank\n");
        return 1;
    }

    int input_shape[MAX_RANK] = {0};
    int repeats[MAX_RANK] = {0};
    int output_shape[MAX_RANK] = {0};
    if (fread(input_shape, sizeof(int), (size_t)rank, fp) != (size_t)rank ||
        fread(repeats, sizeof(int), (size_t)rank, fp) != (size_t)rank) {
        verify_close_file(fp);
        printf("read params failed\n");
        return 1;
    }
    verify_close_file(fp);

    size_t in_len = 1;
    size_t expected_out_len = 1;
    for (int d = 0; d < rank; ++d) {
        if (input_shape[d] <= 0 || repeats[d] < 0) {
            printf("invalid shape or repeats\n");
            return 1;
        }
        output_shape[d] = input_shape[d] * repeats[d];
        in_len *= (size_t)input_shape[d];
        expected_out_len *= (size_t)output_shape[d];
    }
    if (out_len != expected_out_len) {
        printf("out_len mismatch: got %zu expected %zu\n", out_len, expected_out_len);
        return 1;
    }

    size_t in_bytes = in_len * sizeof(float);
    size_t out_bytes = out_len * sizeof(float);
    float* h_input = (float*)malloc(in_bytes);
    float* h_output = (float*)malloc(out_bytes);
    if (!h_input || !h_output) {
        printf("malloc failed\n");
        return 1;
    }

    FILE* fi = fopen(input_path, "rb");
    if (!fi) {
        printf("open input failed\n");
        return 1;
    }
    size_t ri = fread(h_input, sizeof(float), in_len, fi);
    verify_close_file(fi);
    if (ri != in_len) {
        printf("fread mismatch\n");
        return 1;
    }

    float* d_input = NULL;
    float* d_output = NULL;
    int* d_input_shape = NULL;
    int* d_output_shape = NULL;
    CUDA_CHECK(cudaMalloc(&d_input, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_output, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_input_shape, (size_t)rank * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_output_shape, (size_t)rank * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_input, h_input, in_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input_shape, input_shape, (size_t)rank * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_output_shape, output_shape, (size_t)rank * sizeof(int), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((out_len + (size_t)threads - 1) / (size_t)threads);
    tile_kernel<<<blocks, threads>>>(d_input, d_output, d_input_shape, d_output_shape, rank, out_len);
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

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_input_shape));
    CUDA_CHECK(cudaFree(d_output_shape));
    free(h_input);
    free(h_output);
    return 0;
}
