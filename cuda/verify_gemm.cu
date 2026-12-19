#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

__global__ void gemm_kernel(const double* A, const double* B, const double* C, double* Y,
                            int M, int N, int K,
                            float alpha, float beta, int transA, int transB,
                            int c_type) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    double sum = 0.0;
    for (int k = 0; k < K; k++) {
        int idx_a = transA ? (k * M + m) : (m * K + k);
        int idx_b = transB ? (n * K + k) : (k * N + n);
        sum += A[idx_a] * B[idx_b];
    }

    double res = alpha * sum;

    if (C != NULL) {
        double val_c = 0.0;
        if (c_type == 1) val_c = C[0];
        else if (c_type == 2) val_c = C[n];
        else if (c_type == 3) val_c = C[m];
        else if (c_type == 4) val_c = C[m * N + n];
        res += beta * val_c;
    }

    Y[idx] = res;
}

int main(int argc, char** argv) {

    if (argc < 6) return 1;

    long long out_len = atoll(argv[1]);

    struct {
        int M, N, K, transA, transB, c_type, has_c;
        float alpha, beta;
    } p;

    FILE *fp = fopen(argv[5], "rb"); verify_fread_exact(&p, sizeof(p), 1, fp); verify_close_file(fp);

    size_t size_a = p.M * p.K * sizeof(double);
    size_t size_b = p.K * p.N * sizeof(double);
    size_t size_y = out_len * sizeof(double);

    double *h_a = (double*)malloc(size_a);
    double *h_b = (double*)malloc(size_b);
    double *h_c = NULL;
    double *h_y = (double*)malloc(size_y);

    FILE *fa = fopen(argv[2], "rb"); verify_fread_exact(h_a, 1, size_a, fa); verify_close_file(fa);
    FILE *fb = fopen(argv[3], "rb"); verify_fread_exact(h_b, 1, size_b, fb); verify_close_file(fb);

    if (p.has_c) {

        FILE *fc = fopen(argv[4], "rb");
        fseek(fc, 0, SEEK_END); long sz = ftell(fc); fseek(fc, 0, SEEK_SET);
        h_c = (double*)malloc(sz);
        verify_fread_exact(h_c, 1, sz, fc); verify_close_file(fc);

    }

    double *d_a, *d_b, *d_c = NULL, *d_y;
    CUDA_CHECK(cudaMalloc(&d_a, size_a));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, size_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_b, size_b));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, size_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_y, size_y));
    if (h_c) {

        CUDA_CHECK(cudaMalloc(&d_c, p.M * p.N * sizeof(double)));

        size_t sz_c = 0;
        if(p.c_type==1) sz_c=1;
        else if(p.c_type==2) sz_c=p.N;
        else if(p.c_type==3) sz_c=p.M;
        else sz_c=p.M*p.N;
        CUDA_CHECK(cudaMemcpy(d_c, h_c, sz_c*sizeof(double), cudaMemcpyHostToDevice));
    }

    gemm_kernel<<<(out_len+255)/256, 256>>>(d_a, d_b, d_c, d_y,
        p.M, p.N, p.K, p.alpha, p.beta, p.transA, p.transB, p.c_type);
        CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaMemcpy(h_y, d_y, size_y, cudaMemcpyDeviceToHost));
    FILE *fout = fopen(argv[6], "wb"); verify_fwrite_exact(h_y, 1, size_y, fout); verify_close_file(fout);

    free(h_a);
    free(h_b);
    if (h_c) free(h_c);
    free(h_y);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    if (d_c) CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_y));

    return 0;
}
