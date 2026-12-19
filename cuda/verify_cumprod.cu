#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

struct CumProdParams {
    int32_t N;
    int32_t exclusive;
    int32_t reverse;
};

__global__ void cumprod_kernel(const float* in, float* out, int N, int exclusive, int reverse) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    double acc = 1.0;

    if (!reverse) {
        for (int i = 0; i < N; ++i) {
            double x = (double)in[i];
            if (exclusive) {
                out[i] = (float)acc;
                acc *= x;
            } else {
                acc *= x;
                out[i] = (float)acc;
            }
        }
    } else {
        for (int ii = 0; ii < N; ++ii) {
            int i = N - 1 - ii;
            double x = (double)in[i];
            if (exclusive) {
                out[i] = (float)acc;
                acc *= x;
            } else {
                acc *= x;
                out[i] = (float)acc;
            }
        }
    }
}

int main(int argc, char** argv) {

    if (argc != 5) {
        fprintf(stderr, "Usage: %s <out_len> <in.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* in_path = argv[2];
    const char* params_path = argv[3];
    const char* out_path = argv[4];

    CumProdParams p;
    FILE* fp = fopen(params_path, "rb");
    if (!fp) {
        fprintf(stderr, "open params failed\n");
        return 1;
    }
    size_t pr = fread(&p, sizeof(CumProdParams), 1, fp);
    verify_close_file(fp);
    if (pr != 1) {
        fprintf(stderr, "read params failed\n");
        return 1;
    }

    if (p.N <= 0 || out_len != (size_t)p.N) {
        fprintf(stderr, "out_len mismatch\n");
        return 1;
    }

    size_t bytes = out_len * sizeof(float);

    float* h_in = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    if (!h_in || !h_out) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    FILE* fi = fopen(in_path, "rb");
    if (!fi) {
        fprintf(stderr, "open input failed\n");
        return 1;
    }
    size_t r = fread(h_in, sizeof(float), out_len, fi);
    verify_close_file(fi);
    if (r != out_len) {
        fprintf(stderr, "fread mismatch\n");
        return 1;
    }

    float* d_in = NULL;
    float* d_out = NULL;

    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    cumprod_kernel<<<1, 1>>>(d_in, d_out, p.N, p.exclusive, p.reverse);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) {
        fprintf(stderr, "open output failed\n");
        return 1;
    }
    size_t w = fwrite(h_out, sizeof(float), out_len, fo);
    verify_close_file(fo);
    if (w != out_len) {
        fprintf(stderr, "fwrite mismatch\n");
        return 1;
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    free(h_in);
    free(h_out);
    return 0;
}
