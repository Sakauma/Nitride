#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void size_kernel(int64_t* output, int64_t input_size) {
    output[0] = input_size;
}

static int read_size_param(const char* params_path, int64_t* input_size) {
    FILE* fp = fopen(params_path, "rb");
    if (!fp) {
        fprintf(stderr, "open params failed\n");
        return 0;
    }
    if (fread(input_size, sizeof(int64_t), 1, fp) != 1) {
        verify_close_file(fp);
        fprintf(stderr, "read params failed\n");
        return 0;
    }
    verify_close_file(fp);
    return *input_size >= 0;
}

int main(int argc, char** argv) {

    if (argc != 5) {
        fprintf(stderr, "Usage: %s <out_len> <input.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* params_path = argv[3];
    const char* out_path = argv[4];
    if (out_len != 1) {
        fprintf(stderr, "Size verifier expects scalar output\n");
        return 1;
    }

    int64_t input_size = 0;
    if (!read_size_param(params_path, &input_size)) {
        return 1;
    }

    int64_t h_output = 0;
    int64_t* d_output = NULL;
    CUDA_CHECK(cudaMalloc(&d_output, sizeof(int64_t)));
    size_kernel<<<1, 1>>>(d_output, input_size);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_output, d_output, sizeof(int64_t), cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) {
        fprintf(stderr, "open output failed\n");
        return 1;
    }
    size_t wo = fwrite(&h_output, sizeof(int64_t), 1, fo);
    verify_close_file(fo);
    if (wo != 1) {
        fprintf(stderr, "write output failed\n");
        return 1;
    }

    CUDA_CHECK(cudaFree(d_output));
    return 0;
}
