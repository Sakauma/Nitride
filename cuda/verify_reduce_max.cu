#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

typedef struct { int64_t in_len; } ReduceAllParams;

__global__ void reduce_max_kernel(const float* in, float* out, int64_t n) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    double acc = -INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        double x = (double)in[i];
        acc = fmax(acc, x);
    }
    out[0] = (float)acc;
}

int main(int argc, char** argv) {

    if (argc != 5) {
        fprintf(stderr, "Usage: %s <out_len> <in.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    if (out_len != 1) {
        fprintf(stderr, "This verifier expects out_len==1 (reduce-all). Got %zu\n", out_len);
        return 1;
    }

    ReduceAllParams p;
    FILE* fp = fopen(argv[3], "rb");
    if (!fp) { fprintf(stderr, "open params failed\n"); return 1; }
    size_t pr = fread(&p, sizeof(ReduceAllParams), 1, fp);
    verify_close_file(fp);
    if (pr != 1 || p.in_len <= 0) {
        fprintf(stderr, "read params failed\n");
        return 1;
    }

    size_t in_len = (size_t)p.in_len;
    size_t in_bytes = in_len * sizeof(float);
    size_t out_bytes = sizeof(float);

    float* h_in = (float*)malloc(in_bytes);
    float h_out = 0.0f;
    if (!h_in) { fprintf(stderr, "malloc failed\n"); return 1; }

    FILE* fi = fopen(argv[2], "rb");
    if (!fi) { fprintf(stderr, "open input failed\n"); return 1; }
    size_t r = fread(h_in, sizeof(float), in_len, fi);
    verify_close_file(fi);
    if (r != in_len) {
        fprintf(stderr, "fread mismatch\n");
        return 1;
    }

    float *d_in = NULL, *d_out = NULL;
    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

    CUDA_CHECK(cudaMemcpy(d_in, h_in, in_bytes, cudaMemcpyHostToDevice));

    reduce_max_kernel<<<1, 1>>>(d_in, d_out, p.in_len);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(&h_out, d_out, out_bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(argv[4], "wb");
    if (!fo) { fprintf(stderr, "open output failed\n"); return 1; }
    size_t w = fwrite(&h_out, sizeof(float), 1, fo);
    verify_close_file(fo);
    if (w != 1) {
        fprintf(stderr, "fwrite mismatch\n");
        return 1;
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    free(h_in);
    return 0;
}
