#include "internal/fast_math.h"

void swiglu_fast_dispatch(const float* pa, const float* pb, float* py, size_t n, float alpha);

static inline double quantize_value_to_dtype(double val, DataType dtype) {
    switch (dtype) {
        case DTYPE_FLOAT16:
            return (double)float16_to_float(float_to_float16((float)val));
        case DTYPE_BFLOAT16:
            return (double)bfloat16_to_float(float_to_bfloat16((float)val));
        case DTYPE_FLOAT32:
            return (double)((float)val);
        case DTYPE_FLOAT8_E4M3:
            return (double)fp8_e4m3_to_float(float_to_fp8_e4m3((float)val));
        case DTYPE_FLOAT8_E5M2:
            return (double)fp8_e5m2_to_float(float_to_fp8_e5m2((float)val));
        case DTYPE_FLOAT8_E4M3FNUZ:
            return (double)fp8_e4m3fnuz_to_float(float_to_fp8_e4m3fnuz((float)val));
        case DTYPE_FLOAT8_E5M2FNUZ:
            return (double)fp8_e5m2fnuz_to_float(float_to_fp8_e5m2fnuz((float)val));
        case DTYPE_FLOAT4_E2M1:
            return (double)fp4_e2m1_to_float(float_to_fp4_e2m1((float)val));
        case DTYPE_FLOAT8_E8M0:
            return (double)fp8_e8m0_to_float(float_to_fp8_e8m0((float)val));
        default:
            return val;
    }
}

void cast_with_options_forward(const Tensor* input, Tensor* output, int saturate, int round_mode) {
    if (!input || !output || !input->data || !output->data || input->size != output->size) return;
    if (input->size == 0) return;
    if (input->dtype == output->dtype) {
        memcpy(output->data, input->data, input->size * get_dtype_size(input->dtype));
        return;
    }

    #pragma omp parallel for if(input->size >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < input->size; i++) {
        set_tensor_value_for_cast_options(output, i, input, i, saturate, round_mode);
    }
}

void space_to_depth_mode_forward(const Tensor* input, Tensor* output, int blocksize, int mode) {
    if (!input || !output || !input->data || !output->data) return;
    if (input->ndim != 4 || output->ndim != 4 || blocksize <= 0) return;
    if (output->size == 0 || input->size != output->size) return;

    int N = output->shape[0];
    int C_out = output->shape[1];
    int H_out = output->shape[2];
    int W_out = output->shape[3];
    int C_in = input->shape[1];
    int H_in = input->shape[2];
    int W_in = input->shape[3];
    int bs2 = blocksize * blocksize;
    if (C_in <= 0 || C_out != C_in * bs2 || H_in != H_out * blocksize || W_in != W_out * blocksize) return;

    #pragma omp parallel for collapse(2) if(output->size >= TENSOR_OMP_THRESHOLD)
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C_out; c++) {
            int in_c, dy, dx;
            if (mode == 1) {
                in_c = c / bs2;
                int rem = c % bs2;
                dy = rem / blocksize;
                dx = rem % blocksize;
            } else {
                in_c = c % C_in;
                int rem = c / C_in;
                dy = rem / blocksize;
                dx = rem % blocksize;
            }

            for (int h = 0; h < H_out; h++) {
                int in_h = h * blocksize + dy;
                for (int w = 0; w < W_out; w++) {
                    int in_w = w * blocksize + dx;
                    size_t in_idx = (((size_t)n * (size_t)C_in + (size_t)in_c) * (size_t)H_in + (size_t)in_h) * (size_t)W_in + (size_t)in_w;
                    size_t out_idx = (((size_t)n * (size_t)C_out + (size_t)c) * (size_t)H_out + (size_t)h) * (size_t)W_out + (size_t)w;
                    copy_tensor_element(output, out_idx, input, in_idx);
                }
            }
        }
    }
}

void range_stash_forward(const Tensor* start, const Tensor* limit, const Tensor* delta, Tensor* output, int stash_type) {
    if (!start || !limit || !delta || !output || !start->data || !delta->data || !output->data) return;
    if (output->size == 0) return;

    if (stash_type == 1 && (output->dtype == DTYPE_FLOAT16 || output->dtype == DTYPE_BFLOAT16)) {
        float val_start = get_value_as_float(start, 0);
        float val_delta = get_value_as_float(delta, 0);
        size_t n = output->size;
        #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < n; i++) {
            float res = val_start + (float)i * val_delta;
            set_tensor_value_from_float(output, i, (double)res);
        }
        return;
    }
    range_forward(start, limit, delta, output);
}

void swiglu_forward(const Tensor* A, const Tensor* B, Tensor* Y, float alpha) {
    if (!A || !B || !Y || !A->data || !B->data || !Y->data) return;
    if (A->size != B->size || A->size != Y->size || A->size == 0) return;

    size_t n = Y->size;
    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32) {
        swiglu_fast_dispatch((const float*)A->data, (const float*)B->data, (float*)Y->data, n, alpha);
        return;
    }

    double a_scale = (double)alpha;
    DataType dt = Y->dtype;
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        double a = get_value_as_double(A, i);
        double b = get_value_as_double(B, i);
        double z = a_scale * a;
        double sig = (z >= 0.0) ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));
        double sig_t = quantize_value_to_dtype(sig, dt);
        double swish_a = quantize_value_to_dtype(a * sig_t, dt);
        double out_val = quantize_value_to_dtype(swish_a * b, dt);
        set_tensor_value_from_float(Y, i, out_val);
    }
}

void causal_conv_with_state_forward(const Tensor* input, const Tensor* weight,
                                    const Tensor* bias, const Tensor* past_state,
                                    Tensor* output, Tensor* present_state,
                                    int activation_mode) {
    if (!input || !weight || !output || !input->data || !weight->data || !output->data) return;
    if (input->ndim != 3 || weight->ndim != 3 || output->ndim != 3) return;

    int B = input->shape[0];
    int C = input->shape[1];
    int L = input->shape[2];
    int K = weight->shape[2];
    if (B < 0 || C < 0 || L < 0 || K <= 0) return;
    if (weight->shape[0] != C || weight->shape[1] != 1) return;
    if (output->shape[0] != B || output->shape[1] != C || output->shape[2] != L) return;
    if (bias && bias->data && (bias->ndim != 1 || bias->shape[0] != C)) return;

    int state_len = K - 1;
    int has_past = (past_state != NULL && past_state->data != NULL && state_len > 0);
    if (has_past) {
        if (past_state->ndim != 3 || past_state->shape[0] != B ||
            past_state->shape[1] != C || past_state->shape[2] != state_len) {
            return;
        }
    }

    int write_present = (present_state != NULL && present_state->data != NULL && state_len > 0);
    if (write_present) {
        if (present_state->ndim != 3 || present_state->shape[0] != B ||
            present_state->shape[1] != C || present_state->shape[2] != state_len) {
            return;
        }
    }

    if (B == 0 || C == 0) return;
    DataType dt = output->dtype;
    size_t total_bc = (size_t)B * (size_t)C;

    #pragma omp parallel for collapse(2) if(total_bc * (size_t)(L > 0 ? L : 1) * (size_t)K >= 16384)
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            double b_val = (bias && bias->data) ? get_value_as_double(bias, (size_t)c) : 0.0;
            size_t w_base = (size_t)c * (size_t)K;
            size_t in_base = ((size_t)b * (size_t)C + (size_t)c) * (size_t)L;
            size_t past_base = ((size_t)b * (size_t)C + (size_t)c) * (size_t)state_len;

            for (int t = 0; t < L; t++) {
                double acc = b_val;
                for (int j = 0; j < K; j++) {
                    int pad_pos = t + j;
                    double x_val = 0.0;
                    if (pad_pos < state_len) {
                        if (has_past) {
                            x_val = get_value_as_double(past_state, past_base + (size_t)pad_pos);
                        }
                    } else {
                        x_val = get_value_as_double(input, in_base + (size_t)(pad_pos - state_len));
                    }
                    double w_val = get_value_as_double(weight, w_base + (size_t)j);
                    acc += x_val * w_val;
                }

                double conv_t = quantize_value_to_dtype(acc, dt);
                if (activation_mode == 1) {
                    set_tensor_value_from_float(output, in_base + (size_t)t, (double)fast_swishf_ieee((float)conv_t, 1.0f));
                } else {
                    set_tensor_value_from_float(output, in_base + (size_t)t, conv_t);
                }
            }

            if (write_present) {
                for (int s = 0; s < state_len; s++) {
                    int pad_pos = L + s;
                    size_t dst_idx = past_base + (size_t)s;
                    if (pad_pos < state_len) {
                        if (has_past) {
                            copy_tensor_element(present_state, dst_idx, past_state, past_base + (size_t)pad_pos);
                        } else {
                            set_tensor_value_from_float(present_state, dst_idx, 0.0);
                        }
                    } else {
                        copy_tensor_element(present_state, dst_idx, input, in_base + (size_t)(pad_pos - state_len));
                    }
                }
            }
        }
    }
}
