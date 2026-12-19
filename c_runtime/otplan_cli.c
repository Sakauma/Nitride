#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "otplan_runtime.h"

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int read_exact_file(const char* path, void* dst, size_t expected_bytes) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return 0;
    size_t n = fread(dst, 1, expected_bytes, fp);
    fclose(fp);
    return n == expected_bytes;
}

static int write_exact_file(const char* path, const void* src, size_t nbytes) {
    FILE* fp = fopen(path, "wb");
    if (!fp) return 0;
    size_t n = (nbytes > 0) ? fwrite(src, 1, nbytes, fp) : 0;
    fclose(fp);
    return n == nbytes;
}

static void print_inspect_json(const OTPlanBackend* api, const void* handle) {
    int n_in = api->num_inputs(handle);
    int n_out = api->num_outputs(handle);
    printf("{\n");
    printf("  \"backend\": \"%s\",\n", api->is_cuda ? "cuda" : "cpu");
    printf("  \"num_steps\": %d,\n", api->num_steps(handle));
    printf("  \"arena_bytes\": %zu,\n", api->arena_bytes(handle));
    printf("  \"unpooled_bytes\": %zu,\n", api->unpooled_bytes(handle));
    printf("  \"inputs\": [");
    for (int i = 0; i < n_in; ++i) {
        int dt = 0, nd = 0, shp[8] = {0};
        size_t nb = 0;
        api->input_meta(handle, i, &dt, &nd, shp, &nb);
        const char* nm = api->input_name(handle, i);
        printf("%s{\"name\": \"%s\", \"dtype\": %d, \"nbytes\": %zu, \"shape\": [", i ? ", " : "", nm ? nm : "", dt, nb);
        for (int d = 0; d < nd; ++d) printf("%s%d", d ? ", " : "", shp[d]);
        printf("]}");
    }
    printf("],\n  \"outputs\": [");
    for (int o = 0; o < n_out; ++o) {
        int dt = 0, nd = 0, shp[8] = {0};
        size_t nb = 0;
        api->output_meta(handle, o, &dt, &nd, shp, &nb);
        const char* nm = api->output_name(handle, o);
        printf("%s{\"name\": \"%s\", \"dtype\": %d, \"nbytes\": %zu, \"shape\": [", o ? ", " : "", nm ? nm : "", dt, nb);
        for (int d = 0; d < nd; ++d) printf("%s%d", d ? ", " : "", shp[d]);
        printf("]}");
    }
    printf("]\n}\n");
}

int main(int argc, char** argv) {
    const char* model_path = NULL;
    const char* backend_path = "./tensor_ops.so";
    const char* tokenizer_path = NULL;
    const char* encode_text = NULL;
    const char* input_files[64];
    const char* output_files[64];
    int num_in_files = 0;
    int num_out_files = 0;
    int inspect_only = 0;
    int bench_repeat = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            backend_path = argv[++i];
        } else if (strcmp(argv[i], "--input") == 0 && i + 1 < argc && num_in_files < 64) {
            input_files[num_in_files++] = argv[++i];
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc && num_out_files < 64) {
            output_files[num_out_files++] = argv[++i];
        } else if (strcmp(argv[i], "--inspect") == 0) {
            inspect_only = 1;
        } else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) {
            bench_repeat = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (strcmp(argv[i], "--encode-text") == 0 && i + 1 < argc) {
            encode_text = argv[++i];
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (tokenizer_path && encode_text && !model_path) {
        OTPlanBackend bapi;
        if (!otplan_backend_open(&bapi, backend_path)) return 1;
        void* (*bpe_load)(const char*) = NULL;
        void (*bpe_free)(void*) = NULL;
        int (*bpe_enc)(const void*, const char*, size_t, int, int, int32_t*, int) = NULL;
        size_t (*bpe_dec)(const void*, const int32_t*, int, int, char*, size_t) = NULL;
        *(void**)(&bpe_load) = dlsym(bapi.dl_handle, "otbpe_load_file");
        *(void**)(&bpe_free) = dlsym(bapi.dl_handle, "otbpe_destroy");
        *(void**)(&bpe_enc) = dlsym(bapi.dl_handle, "otbpe_encode");
        *(void**)(&bpe_dec) = dlsym(bapi.dl_handle, "otbpe_decode");
        if (!bpe_load || !bpe_free || !bpe_enc || !bpe_dec) { otplan_backend_close(&bapi); return 1; }
        void* th = bpe_load(tokenizer_path);
        if (!th) { otplan_backend_close(&bapi); return 1; }
        size_t tlen = strlen(encode_text);
        int n_ids = bpe_enc(th, encode_text, tlen, 0, 0, NULL, 0);
        int32_t* ids = (int32_t*)calloc(n_ids > 0 ? (size_t)n_ids : 1, sizeof(int32_t));
        if (n_ids > 0) bpe_enc(th, encode_text, tlen, 0, 0, ids, n_ids);
        size_t dlen = bpe_dec(th, ids, n_ids, 0, NULL, 0);
        char* dbuf = (char*)calloc(dlen + 2, 1);
        bpe_dec(th, ids, n_ids, 0, dbuf, dlen + 1);
        printf("{\"num_tokens\": %d, \"ids\": [", n_ids);
        for (int k = 0; k < n_ids; ++k) printf("%s%d", k ? ", " : "", (int)ids[k]);
        printf("], \"decoded_bytes\": %zu}\n", strlen(dbuf));
        free(dbuf); free(ids); bpe_free(th); otplan_backend_close(&bapi);
        return 0;
    }

    if (!model_path) {
        fprintf(stderr, "Usage: otplan_runner --model FILE.otplan [--backend LIB.so] [--inspect] [--input IN.bin ...] [--output OUT.bin ...] [--bench N]\n");
        return 2;
    }

    OTPlanBackend api;
    if (!otplan_backend_open(&api, backend_path)) {
        fprintf(stderr, "Failed to open backend library: %s\n", backend_path);
        return 1;
    }

    void* handle = api.load_file(model_path);
    if (!handle) {
        fprintf(stderr, "Failed to load .otplan model: %s\n", model_path);
        otplan_backend_close(&api);
        return 1;
    }

    if (inspect_only) {
        print_inspect_json(&api, handle);
        api.destroy(handle);
        otplan_backend_close(&api);
        return 0;
    }

    int n_in = api.num_inputs(handle);
    int n_out = api.num_outputs(handle);
    if (num_in_files > 0 && num_in_files != n_in) {
        fprintf(stderr, "Expected %d --input files, got %d\n", n_in, num_in_files);
        api.destroy(handle);
        otplan_backend_close(&api);
        return 1;
    }

    void** in_bufs = (void**)calloc(n_in ? (size_t)n_in : 1, sizeof(void*));
    void** out_bufs = (void**)calloc(n_out ? (size_t)n_out : 1, sizeof(void*));
    size_t* out_sizes = (size_t*)calloc(n_out ? (size_t)n_out : 1, sizeof(size_t));

    int ok = 1;
    for (int i = 0; i < n_in; ++i) {
        size_t nb = 0;
        api.input_meta(handle, i, NULL, NULL, NULL, &nb);
        in_bufs[i] = calloc(nb > 0 ? nb : 16, 1);
        if (!in_bufs[i]) { ok = 0; break; }
        if (num_in_files == n_in && nb > 0) {
            if (!read_exact_file(input_files[i], in_bufs[i], nb)) {
                fprintf(stderr, "Failed to read input %d (%zu bytes) from %s\n", i, nb, input_files[i]);
                ok = 0;
                break;
            }
        }
    }

    for (int o = 0; o < n_out && ok; ++o) {
        size_t nb = 0;
        api.output_meta(handle, o, NULL, NULL, NULL, &nb);
        out_sizes[o] = nb;
        out_bufs[o] = calloc(nb > 0 ? nb : 16, 1);
        if (!out_bufs[o]) { ok = 0; break; }
    }

    if (ok) {
        if (!api.execute(handle, (const void* const*)in_bufs, out_bufs)) {
            fprintf(stderr, "otplan_execute failed.\n");
            ok = 0;
        }
    }

    if (ok && bench_repeat > 0) {
        int warmup = bench_repeat >= 10 ? 5 : 1;
        for (int w = 0; w < warmup; ++w) {
            api.execute(handle, (const void* const*)in_bufs, out_bufs);
        }
        double t0 = now_us();
        for (int r = 0; r < bench_repeat; ++r) {
            api.execute(handle, (const void* const*)in_bufs, out_bufs);
        }
        double avg_us = (now_us() - t0) / (double)bench_repeat;
        printf("{\"avg_latency_us\": %.3f, \"repeat\": %d, \"num_steps\": %d}\n", avg_us, bench_repeat, api.num_steps(handle));
    }

    if (ok && num_out_files > 0) {
        int limit = num_out_files < n_out ? num_out_files : n_out;
        for (int o = 0; o < limit; ++o) {
            if (!write_exact_file(output_files[o], out_bufs[o], out_sizes[o])) {
                fprintf(stderr, "Failed to write output %d to %s\n", o, output_files[o]);
                ok = 0;
                break;
            }
        }
    }

    for (int i = 0; i < n_in; ++i) free(in_bufs[i]);
    for (int o = 0; o < n_out; ++o) free(out_bufs[o]);
    free(out_sizes);
    free(out_bufs);
    free(in_bufs);
    api.destroy(handle);
    otplan_backend_close(&api);
    return ok ? 0 : 1;
}
