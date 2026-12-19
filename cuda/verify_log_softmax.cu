#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <float.h>
#include <math.h>

__global__ void log_softmax_kernel(const double* X, double* Y, int outer, int inner, int remaining) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * remaining) return;

    int o = idx / remaining;
    int r = idx % remaining;

    double max_val = -DBL_MAX;
    for (int i = 0; i < inner; i++) {
        int x_idx = o * inner * remaining + i * remaining + r;
        if (X[x_idx] > max_val) max_val = X[x_idx];
    }

    double sum_exp = 0.0;
    for (int i = 0; i < inner; i++) {
        int x_idx = o * inner * remaining + i * remaining + r;
        sum_exp += exp(X[x_idx] - max_val);
    }
    double log_sum = log(sum_exp);

    for (int i = 0; i < inner; i++) {
        int x_idx = o * inner * remaining + i * remaining + r;
        Y[x_idx] = (X[x_idx] - max_val) - log_sum;
    }
}

int main(int argc, char** argv) {

    if (argc < 5) return 1;
    long long len = atoll(argv[1]);

    int p[3];
    FILE *fp = fopen(argv[3], "rb");
    if (!fp) return 2;
    verify_fread_exact(p, sizeof(int), 3, fp);
    verify_close_file(fp);

    size_t bytes = len * sizeof(double);
    double *h_x = (double*)malloc(bytes);
    double *h_y = (double*)malloc(bytes);

    FILE *fx = fopen(argv[2], "rb");
    verify_fread_exact(h_x, 1, bytes, fx);
    verify_close_file(fx);

    double *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));

    int work_items = p[0] * p[2];
    log_softmax_kernel<<<(work_items + 255) / 256, 256>>>(d_x, d_y, p[0], p[1], p[2]);
    CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));
    FILE *fout = fopen(argv[4], "wb");
    verify_fwrite_exact(h_y, 1, bytes, fout);
    verify_close_file(fout);

    free(h_x);
    free(h_y);
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));

    return 0;
}
