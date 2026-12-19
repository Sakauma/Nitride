#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

struct RMSNormParams {
    int32_t row_count;
    int32_t normalized_size;
    float epsilon;
};

__global__ void rms_normalization_kernel(const float* x, const float* scale, float* out, RMSNormParams p, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int row = idx / p.normalized_size;
    int offset = row * p.normalized_size;
    float square_sum = 0.0f;
    for (int j = 0; j < p.normalized_size; ++j) {
        float v = x[offset + j];
        square_sum += v * v;
    }
    float inv_rms = rsqrtf(square_sum / (float)p.normalized_size + p.epsilon);
    out[idx] = x[idx] * inv_rms * scale[idx];
}

int main(int argc, char** argv) {

    if (argc != 6) {
        fprintf(stderr, "Usage: %s <out_len> <x.bin> <scale.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    int total = atoi(argv[1]);
    const char* x_path = argv[2];
    const char* scale_path = argv[3];
    const char* params_path = argv[4];
    const char* out_path = argv[5];

    RMSNormParams params;
    FILE* fp = fopen(params_path, "rb");
    if (!fp) {
        fprintf(stderr, "open params failed\n");
        return 1;
    }
    size_t pr = fread(&params, sizeof(RMSNormParams), 1, fp);
    verify_close_file(fp);
    if (pr != 1 || params.row_count <= 0 || params.normalized_size <= 0) {
        fprintf(stderr, "read params failed\n");
        return 1;
    }

    float* h_x = (float*)malloc((size_t)total * sizeof(float));
    float* h_scale = (float*)malloc((size_t)total * sizeof(float));
    float* h_out = (float*)malloc((size_t)total * sizeof(float));
    if (!h_x || !h_scale || !h_out) {
        fprintf(stderr, "host alloc failed\n");
        free(h_x);
        free(h_scale);
        free(h_out);
        return 1;
    }

    fp = fopen(x_path, "rb");
    if (!fp || fread(h_x, sizeof(float), total, fp) != (size_t)total) {
        fprintf(stderr, "read input failed\n");
        if (fp) verify_close_file(fp);
        free(h_x);
        free(h_scale);
        free(h_out);
        return 1;
    }
    verify_close_file(fp);

    fp = fopen(scale_path, "rb");
    if (!fp || fread(h_scale, sizeof(float), total, fp) != (size_t)total) {
        fprintf(stderr, "read scale failed\n");
        if (fp) verify_close_file(fp);
        free(h_x);
        free(h_scale);
        free(h_out);
        return 1;
    }
    verify_close_file(fp);

    float *d_x = NULL, *d_scale = NULL, *d_out = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_x, (size_t)total * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_scale, (size_t)total * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, (size_t)total * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, (size_t)total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scale, h_scale, (size_t)total * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    rms_normalization_kernel<<<blocks, threads>>>(d_x, d_scale, d_out, params, total);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost));

    fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "open output failed\n");
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_scale));
        CUDA_CHECK(cudaFree(d_out));
        free(h_x);
        free(h_scale);
        free(h_out);
        return 1;
    }
    verify_fwrite_exact(h_out, sizeof(float), total, fp);
    verify_close_file(fp);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_scale));
    CUDA_CHECK(cudaFree(d_out));
    free(h_x);
    free(h_scale);
    free(h_out);
    return 0;
}
