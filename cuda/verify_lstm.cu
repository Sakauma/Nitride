#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_ACTIVATIONS 6

struct RecurrentRuntimeParams {
    int32_t activations[MAX_ACTIVATIONS];
    float alphas[MAX_ACTIVATIONS];
    float betas[MAX_ACTIVATIONS];
    float clip;
    int32_t num_activations;
    int32_t has_clip;
};

__device__ size_t lstm_x_index(int layout, int seq_len, int batch, int input_size, int t, int b, int i) {
    return layout == 1 ? ((size_t)b * seq_len + t) * input_size + i : ((size_t)t * batch + b) * input_size + i;
}

__device__ size_t lstm_y_index(int layout, int seq_len, int num_dirs, int batch, int hidden, int t, int d, int b, int h) {
    return layout == 1
        ? (((size_t)b * seq_len + t) * num_dirs + d) * hidden + h
        : (((size_t)t * num_dirs + d) * batch + b) * hidden + h;
}

__device__ size_t lstm_state_index(int layout, int num_dirs, int batch, int hidden, int d, int b, int h) {
    return layout == 1
        ? ((size_t)b * num_dirs + d) * hidden + h
        : ((size_t)d * batch + b) * hidden + h;
}

__device__ double lstm_sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

__device__ double recurrent_optional_float(const float* values, int index, double default_value) {
    float value = values[index];
    return isnan(value) ? default_value : (double)value;
}

__device__ double recurrent_clip_value(double value, RecurrentRuntimeParams params) {
    if (!params.has_clip) return value;
    if (value > (double)params.clip) return (double)params.clip;
    if (value < -(double)params.clip) return -(double)params.clip;
    return value;
}

__device__ double recurrent_activation_value(double x, int code, RecurrentRuntimeParams params, int index) {
    switch (code) {
        case 1:
            return 1.0 / (1.0 + exp(-x));
        case 2:
            return x > 0.0 ? x : 0.0;
        case 3: {
            double a = recurrent_optional_float(params.alphas, index, 1.0);
            double b = recurrent_optional_float(params.betas, index, 0.0);
            return a * x + b;
        }
        case 4: {
            double a = recurrent_optional_float(params.alphas, index, 0.01);
            return x >= 0.0 ? x : a * x;
        }
        case 5: {
            double a = recurrent_optional_float(params.alphas, index, 1.0);
            return x >= a ? x : 0.0;
        }
        case 6: {
            double a = recurrent_optional_float(params.alphas, index, 1.0);
            double b = recurrent_optional_float(params.betas, index, 1.0);
            return a * tanh(b * x);
        }
        case 7: {
            double a = recurrent_optional_float(params.alphas, index, 0.2);
            double b = recurrent_optional_float(params.betas, index, 0.5);
            double y = a * x + b;
            if (y < 0.0) return 0.0;
            if (y > 1.0) return 1.0;
            return y;
        }
        case 8: {
            double a = recurrent_optional_float(params.alphas, index, 1.0);
            return x >= 0.0 ? x : a * (exp(x) - 1.0);
        }
        case 9:
            return x / (1.0 + fabs(x));
        case 10:
            return log1p(exp(x));
        case 0:
        default:
            return tanh(x);
    }
}

__device__ int recurrent_activation_code(RecurrentRuntimeParams params, int index, int default_code) {
    if (index >= params.num_activations) return default_code;
    return params.activations[index];
}

__global__ void lstm_kernel(
    const double* X,
    const double* W,
    const double* R,
    const double* B,
    const int64_t* sequence_lens,
    const double* initial_h,
    const double* initial_c,
    const double* P,
    double* Y,
    double* Y_h,
    double* Y_c,
    double* workspace,
    int seq_len,
    int batch,
    int input_size,
    int num_dirs,
    int hidden,
    int direction,
    int layout,
    int input_forget,
    RecurrentRuntimeParams runtime
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    size_t state_len = (size_t)num_dirs * batch * hidden;
    size_t batch_hidden = (size_t)batch * hidden;
    double* h_state = workspace;
    double* c_state = h_state + state_len;
    double* h_next = c_state + state_len;
    double* c_next = h_next + batch_hidden;

    for (int d = 0; d < num_dirs; ++d) {
        for (int b = 0; b < batch; ++b) {
            for (int h = 0; h < hidden; ++h) {
                size_t idx = ((size_t)d * batch + b) * hidden + h;
                size_t input_idx = lstm_state_index(layout, num_dirs, batch, hidden, d, b, h);
                h_state[idx] = initial_h[input_idx];
                c_state[idx] = initial_c[input_idx];
            }
        }
    }

    for (int d = 0; d < num_dirs; ++d) {
        int reverse = direction == 1 || (direction == 2 && d == 1);
        int f_code = recurrent_activation_code(runtime, d * 3, 1);
        int g_code = recurrent_activation_code(runtime, d * 3 + 1, 0);
        int h_code = recurrent_activation_code(runtime, d * 3 + 2, 0);
        for (int step = 0; step < seq_len; ++step) {
            int t = reverse ? (seq_len - 1 - step) : step;

            for (int b = 0; b < batch; ++b) {
                for (int h = 0; h < hidden; ++h) {
                    double gates[4] = {0.0, 0.0, 0.0, 0.0};
                    for (int gate = 0; gate < 4; ++gate) {
                        for (int i = 0; i < input_size; ++i) {
                            gates[gate] += X[lstm_x_index(layout, seq_len, batch, input_size, t, b, i)]
                                * W[((size_t)d * 4 * hidden + gate * hidden + h) * input_size + i];
                        }
                        for (int hh = 0; hh < hidden; ++hh) {
                            gates[gate] += h_state[((size_t)d * batch + b) * hidden + hh]
                                * R[((size_t)d * 4 * hidden + gate * hidden + h) * hidden + hh];
                        }
                        gates[gate] += B[(size_t)d * 8 * hidden + gate * hidden + h];
                        gates[gate] += B[(size_t)d * 8 * hidden + 4 * hidden + gate * hidden + h];
                    }

                    double c_prev = c_state[((size_t)d * batch + b) * hidden + h];
                    double p_i = P[(size_t)d * 3 * hidden + h];
                    double p_o = P[(size_t)d * 3 * hidden + hidden + h];
                    double p_f = P[(size_t)d * 3 * hidden + 2 * hidden + h];
                    double i_gate = recurrent_activation_value(recurrent_clip_value(gates[0] + p_i * c_prev, runtime), f_code, runtime, d * 3);
                    double f_gate = input_forget ? (1.0 - i_gate) : recurrent_activation_value(recurrent_clip_value(gates[2] + p_f * c_prev, runtime), f_code, runtime, d * 3);
                    double c_bar = recurrent_activation_value(recurrent_clip_value(gates[3], runtime), g_code, runtime, d * 3 + 1);
                    double c_val = f_gate * c_prev + i_gate * c_bar;
                    double o_gate = recurrent_activation_value(recurrent_clip_value(gates[1] + p_o * c_val, runtime), f_code, runtime, d * 3);

                    h_next[(size_t)b * hidden + h] = o_gate * recurrent_activation_value(c_val, h_code, runtime, d * 3 + 2);
                    c_next[(size_t)b * hidden + h] = c_val;
                }
            }

            for (int b = 0; b < batch; ++b) {
                int active = t < (int)sequence_lens[b];
                for (int h = 0; h < hidden; ++h) {
                    size_t state_idx = ((size_t)d * batch + b) * hidden + h;
                    if (active) {
                        h_state[state_idx] = h_next[(size_t)b * hidden + h];
                        c_state[state_idx] = c_next[(size_t)b * hidden + h];
                    }
                    Y[lstm_y_index(layout, seq_len, num_dirs, batch, hidden, t, d, b, h)] = h_state[state_idx];
                }
            }
        }
    }

    for (int d = 0; d < num_dirs; ++d) {
        for (int b = 0; b < batch; ++b) {
            for (int h = 0; h < hidden; ++h) {
                size_t idx = ((size_t)d * batch + b) * hidden + h;
                size_t output_idx = lstm_state_index(layout, num_dirs, batch, hidden, d, b, h);
                Y_h[output_idx] = h_state[idx];
                Y_c[output_idx] = c_state[idx];
            }
        }
    }
}

int main(int argc, char** argv) {

    if (argc != 12) return 1;

    size_t out_len = (size_t)atoll(argv[1]);
    int32_t p[10 + MAX_ACTIVATIONS];
    float fp_values[2 * MAX_ACTIVATIONS + 1];
    FILE* fp = fopen(argv[10], "rb");
    if (!fp) return 2;
    if (fread(p, sizeof(int32_t), 10 + MAX_ACTIVATIONS, fp) != 10 + MAX_ACTIVATIONS) {
        verify_close_file(fp);
        return 3;
    }
    if (fread(fp_values, sizeof(float), 2 * MAX_ACTIVATIONS + 1, fp) != 2 * MAX_ACTIVATIONS + 1) {
        verify_close_file(fp);
        return 3;
    }
    verify_close_file(fp);

    int seq_len = p[0], batch = p[1], input_size = p[2], num_dirs = p[3], hidden = p[4], direction = p[5], layout = p[6], input_forget = p[7];
    RecurrentRuntimeParams runtime;
    runtime.num_activations = p[8];
    runtime.has_clip = p[9];
    for (int i = 0; i < MAX_ACTIVATIONS; ++i) {
        runtime.activations[i] = p[10 + i];
        runtime.alphas[i] = fp_values[i];
        runtime.betas[i] = fp_values[MAX_ACTIVATIONS + i];
    }
    runtime.clip = fp_values[2 * MAX_ACTIVATIONS];
    if (out_len != (size_t)seq_len * num_dirs * batch * hidden) return 4;

    size_t x_len = (size_t)seq_len * batch * input_size;
    size_t w_len = (size_t)num_dirs * 4 * hidden * input_size;
    size_t r_len = (size_t)num_dirs * 4 * hidden * hidden;
    size_t b_len = (size_t)num_dirs * 8 * hidden;
    size_t h_len = (size_t)num_dirs * batch * hidden;
    size_t p_len = (size_t)num_dirs * 3 * hidden;

    double* h_x = (double*)malloc(x_len * sizeof(double));
    double* h_w = (double*)malloc(w_len * sizeof(double));
    double* h_r = (double*)malloc(r_len * sizeof(double));
    double* h_b = (double*)malloc(b_len * sizeof(double));
    int64_t* h_seq = (int64_t*)malloc((size_t)batch * sizeof(int64_t));
    double* h_init_h = (double*)malloc(h_len * sizeof(double));
    double* h_init_c = (double*)malloc(h_len * sizeof(double));
    double* h_p = (double*)malloc(p_len * sizeof(double));
    double* h_y = (double*)malloc(out_len * sizeof(double));
    double* h_yh = (double*)malloc(h_len * sizeof(double));
    double* h_yc = (double*)malloc(h_len * sizeof(double));
    if (!h_x || !h_w || !h_r || !h_b || !h_seq || !h_init_h || !h_init_c || !h_p || !h_y || !h_yh || !h_yc) return 5;

    FILE* f = fopen(argv[2], "rb"); verify_fread_exact(h_x, sizeof(double), x_len, f); verify_close_file(f);
    f = fopen(argv[3], "rb"); verify_fread_exact(h_w, sizeof(double), w_len, f); verify_close_file(f);
    f = fopen(argv[4], "rb"); verify_fread_exact(h_r, sizeof(double), r_len, f); verify_close_file(f);
    f = fopen(argv[5], "rb"); verify_fread_exact(h_b, sizeof(double), b_len, f); verify_close_file(f);
    f = fopen(argv[6], "rb"); verify_fread_exact(h_seq, sizeof(int64_t), (size_t)batch, f); verify_close_file(f);
    f = fopen(argv[7], "rb"); verify_fread_exact(h_init_h, sizeof(double), h_len, f); verify_close_file(f);
    f = fopen(argv[8], "rb"); verify_fread_exact(h_init_c, sizeof(double), h_len, f); verify_close_file(f);
    f = fopen(argv[9], "rb"); verify_fread_exact(h_p, sizeof(double), p_len, f); verify_close_file(f);

    double *d_x, *d_w, *d_r, *d_b, *d_init_h, *d_init_c, *d_p, *d_y, *d_yh, *d_yc, *d_workspace;
    int64_t* d_seq;
    CUDA_CHECK(cudaMalloc(&d_x, x_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_w, w_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r, r_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b, b_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_seq, (size_t)batch * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_init_h, h_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_init_c, h_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_p, p_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y, out_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_yh, h_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_yc, h_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_workspace, (2 * h_len + 2 * (size_t)batch * hidden) * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, x_len * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w, w_len * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, h_r, r_len * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, b_len * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, h_seq, (size_t)batch * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_init_h, h_init_h, h_len * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_init_c, h_init_c, h_len * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p, h_p, p_len * sizeof(double), cudaMemcpyHostToDevice));

    lstm_kernel<<<1, 1>>>(d_x, d_w, d_r, d_b, d_seq, d_init_h, d_init_c, d_p, d_y, d_yh, d_yc, d_workspace, seq_len, batch, input_size, num_dirs, hidden, direction, layout, input_forget, runtime);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_y, d_y, out_len * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_yh, d_yh, h_len * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_yc, d_yc, h_len * sizeof(double), cudaMemcpyDeviceToHost));

    FILE* fo = fopen(argv[11], "wb");
    if (!fo) return 6;
    verify_fwrite_exact(h_y, sizeof(double), out_len, fo);
    verify_close_file(fo);
    fo = fopen("tmp_lstm_y_h.bin", "wb");
    if (!fo) return 7;
    verify_fwrite_exact(h_yh, sizeof(double), h_len, fo);
    verify_close_file(fo);
    fo = fopen("tmp_lstm_y_c.bin", "wb");
    if (!fo) return 8;
    verify_fwrite_exact(h_yc, sizeof(double), h_len, fo);
    verify_close_file(fo);

    free(h_x); free(h_w); free(h_r); free(h_b); free(h_seq); free(h_init_h); free(h_init_c); free(h_p); free(h_y); free(h_yh); free(h_yc);
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_r));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_init_h));
    CUDA_CHECK(cudaFree(d_init_c));
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_yh));
    CUDA_CHECK(cudaFree(d_yc));
    CUDA_CHECK(cudaFree(d_workspace));
    return 0;
}
