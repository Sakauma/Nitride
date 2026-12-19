#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

#include "verify_random_common.cuh"

struct RandomUniformLikeParams {
    int32_t numel;
    float low;
    float high;
    uint32_t seed;
};

__global__ void random_uniform_like_kernel(float* out, int numel, float low, float high, uint32_t seed) {
    int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (tid >= numel) return;

    double u = verify_random_uniform01(seed, tid);
    out[tid] = low + (high - low) * u;
}

int main(int argc, char** argv) {

    if (argc != 5) {
        fprintf(stderr, "Usage: %s <out_len> <dummy_input.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* p_path = argv[3];
    const char* out_path = argv[4];

    RandomUniformLikeParams p;
    FILE* fp = fopen(p_path, "rb");
    if (!fp) {
        fprintf(stderr, "open params failed\n");
        return 1;
    }
    if (fread(&p, sizeof(RandomUniformLikeParams), 1, fp) != 1) {
        fprintf(stderr, "read params failed\n");
        verify_close_file(fp);
        return 1;
    }
    verify_close_file(fp);

    if ((size_t)p.numel != out_len) {
        fprintf(stderr, "out_len mismatch: got %zu expected %d\n", out_len, p.numel);
        return 1;
    }

    float* d_out = NULL;
    float* h_out = (float*)malloc(out_len * sizeof(float));
    if (!h_out) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    CUDA_CHECK(cudaMalloc(&d_out, out_len * sizeof(float)));

    int threads = 256;
    int blocks = (int)((out_len + threads - 1) / threads);
    random_uniform_like_kernel<<<blocks, threads>>>(d_out, p.numel, p.low, p.high, p.seed);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, out_len * sizeof(float), cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) {
        fprintf(stderr, "open output failed\n");
        return 1;
    }
    if (fwrite(h_out, sizeof(float), out_len, fo) != out_len) {
        fprintf(stderr, "fwrite mismatch\n");
        verify_close_file(fo);
        return 1;
    }
    verify_close_file(fo);

    CUDA_CHECK(cudaFree(d_out));
    free(h_out);
    return 0;
}
