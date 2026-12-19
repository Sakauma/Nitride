#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "verify_random_common.cuh"

struct RandomUniformParams {
    int32_t numel;
    float low;
    float high;
    uint32_t seed;
};

__global__ void random_uniform_kernel(float* out, RandomUniformParams params) {
    int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (tid >= params.numel) return;
    double u = verify_random_uniform01(params.seed, tid);
    out[tid] = (float)((double)params.low + ((double)params.high - (double)params.low) * u);
}

static int read_params(const char* path, RandomUniformParams* params) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return 0;
    int ok = fread(params, sizeof(RandomUniformParams), 1, fp) == 1;
    verify_close_file(fp);
    return ok;
}

static int write_f32_file(const char* path, const float* data, size_t n) {
    FILE* fp = fopen(path, "wb");
    if (!fp) return 0;
    size_t wrote = fwrite(data, sizeof(float), n, fp);
    verify_close_file(fp);
    return wrote == n;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s <out_len> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    RandomUniformParams params;
    if (!read_params(argv[2], &params)) return 1;
    if (params.numel < 0 || (size_t)params.numel != out_len) return 1;

    float* h_out = (float*)malloc(out_len * sizeof(float));
    float* d_out = NULL;
    if (!h_out) return 1;
    CUDA_CHECK(cudaMalloc(&d_out, out_len * sizeof(float)));

    int threads = 256;
    int blocks = (int)((out_len + threads - 1) / threads);
    random_uniform_kernel<<<blocks, threads>>>(d_out, params);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, out_len * sizeof(float), cudaMemcpyDeviceToHost));

    int ok = write_f32_file(argv[3], h_out, out_len);
    CUDA_CHECK(cudaFree(d_out));
    free(h_out);
    return ok ? 0 : 1;
}
