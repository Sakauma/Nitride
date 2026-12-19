#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void swiglu_kernel(const float* a, const float* b, float* y, size_t n, float alpha) {
    size_t t = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (t < n) {
        float av = a[t];
        float bv = b[t];
        float z = alpha * av;
        float sig = z >= 0.0f ? 1.0f / (1.0f + expf(-z)) : expf(z) / (1.0f + expf(z));
        y[t] = (av * sig) * bv;
    }
}

int main(int argc, char** argv) {

    if (argc != 6) {
        fprintf(stderr, "Usage: %s <out_len> <a.bin> <b.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }
    size_t n = (size_t)atoll(argv[1]);
    float alpha = 1.0f;
    FILE* fp = fopen(argv[4], "rb");
    if (!fp) return 2;
    if (fread(&alpha, sizeof(float), 1, fp) != 1) {
        verify_close_file(fp);
        return 3;
    }
    verify_close_file(fp);

    size_t bytes = n * sizeof(float);
    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    if (!h_a || !h_b || !h_y) {
        free(h_a);
        free(h_b);
        free(h_y);
        return 4;
    }

    FILE* fa = fopen(argv[2], "rb");
    FILE* fb = fopen(argv[3], "rb");
    if (!fa || !fb) {
        if (fa) verify_close_file(fa);
        if (fb) verify_close_file(fb);
        free(h_a);
        free(h_b);
        free(h_y);
        return 5;
    }
    size_t ra = fread(h_a, sizeof(float), n, fa);
    size_t rb = fread(h_b, sizeof(float), n, fb);
    verify_close_file(fa);
    verify_close_file(fb);
    if (ra != n || rb != n) {
        free(h_a);
        free(h_b);
        free(h_y);
        return 6;
    }

    float *d_a = NULL, *d_b = NULL, *d_y = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_a, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_b, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_y, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((n + (size_t)threads - 1) / (size_t)threads);
    swiglu_kernel<<<blocks, threads>>>(d_a, d_b, d_y, n, alpha);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(argv[5], "wb");
    if (!fo) return 7;
    verify_fwrite_exact(h_y, sizeof(float), n, fo);
    verify_close_file(fo);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_y));
    free(h_a);
    free(h_b);
    free(h_y);
    return 0;
}
