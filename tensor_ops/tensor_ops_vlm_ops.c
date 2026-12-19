#include "tensor_ops_internal.h"
#include "internal/fast_math.h"
#include "internal/qwen_vl_common.h"
void vision_patch_embed_forward(const Tensor* image, const Tensor* patch_weight,
                                const Tensor* patch_bias, const Tensor* pos_embed,
                                Tensor* out, int patch_h, int patch_w, int normalize_norm) {
    if (!image || !patch_weight || !out || !image->data || !patch_weight->data || !out->data) return;
    if (image->ndim != 4 || out->ndim != 3 || patch_h <= 0 || patch_w <= 0) return;
    int B = image->shape[0];
    int C = image->shape[1];
    int H = image->shape[2];
    int W = image->shape[3];
    if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || (H % patch_h) != 0 || (W % patch_w) != 0) return;
    int gh = H / patch_h;
    int gw = W / patch_w;
    int npatches = gh * gw;
    int patch_dim = C * patch_h * patch_w;
    int D = out->shape[2];
    if (out->shape[0] != B || out->shape[1] != npatches || D <= 0) return;
    int w_is_conv = 0;
    if (patch_weight->ndim == 4 && patch_weight->shape[0] == D && patch_weight->shape[1] == C &&
        patch_weight->shape[2] == patch_h && patch_weight->shape[3] == patch_w) {
        w_is_conv = 1;
    } else if (patch_weight->ndim == 2 && patch_weight->shape[0] == patch_dim && patch_weight->shape[1] == D) {
        w_is_conv = 0;
    } else {
        return;
    }
    int has_bias = (patch_bias && patch_bias->data && patch_bias->size >= (size_t)D);
    int has_pos = (pos_embed && pos_embed->data && pos_embed->size >= (size_t)npatches * (size_t)D);
    int pos_batched = (has_pos && pos_embed->ndim == 3 && pos_embed->shape[0] == B);
    int fast_f32 = (image->dtype == DTYPE_FLOAT32 && patch_weight->dtype == DTYPE_FLOAT32 && out->dtype == DTYPE_FLOAT32 &&
                    (!has_bias || patch_bias->dtype == DTYPE_FLOAT32) &&
                    (!has_pos || pos_embed->dtype == DTYPE_FLOAT32));
    if (fast_f32) {
        int M = B * npatches;
        float* patches_mat = (float*)malloc((size_t)M * (size_t)patch_dim * sizeof(float));
        float* w_mat_alloc = w_is_conv ? (float*)malloc((size_t)patch_dim * (size_t)D * sizeof(float)) : NULL;
        if (patches_mat && (!w_is_conv || w_mat_alloc)) {
            const float* img_p = (const float*)image->data;
            #pragma omp parallel for collapse(2) if((size_t)M * (size_t)patch_dim >= 16384)
            for (int b = 0; b < B; ++b) {
                for (int p = 0; p < npatches; ++p) {
                    int py = (p / gw) * patch_h;
                    int px = (p % gw) * patch_w;
                    float* dst = patches_mat + ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)patch_dim;
                    for (int c = 0; c < C; ++c) {
                        const float* c_ptr = img_p + ((size_t)b * (size_t)C + (size_t)c) * (size_t)H * (size_t)W;
                        for (int kh = 0; kh < patch_h; ++kh) {
                            memcpy(dst, c_ptr + (size_t)(py + kh) * (size_t)W + (size_t)px, (size_t)patch_w * sizeof(float));
                            dst += patch_w;
                        }
                    }
                }
            }
            const float* w_use = (const float*)patch_weight->data;
            if (w_is_conv) {
                for (int d = 0; d < D; ++d) {
                    const float* src_row = w_use + (size_t)d * (size_t)patch_dim;
                    for (int k = 0; k < patch_dim; ++k) {
                        w_mat_alloc[(size_t)k * (size_t)D + (size_t)d] = src_row[k];
                    }
                }
                w_use = w_mat_alloc;
            }
            float* out_p = (float*)out->data;
            sgemm_nn_tiled_f32(patches_mat, w_use, out_p, M, patch_dim, D, 1);
            if (has_bias || has_pos || normalize_norm) {
                const float* bp = has_bias ? (const float*)patch_bias->data : NULL;
                const float* pp = has_pos ? (const float*)pos_embed->data : NULL;
                #pragma omp parallel for collapse(2) if((size_t)M * (size_t)D >= 16384)
                for (int b = 0; b < B; ++b) {
                    for (int p = 0; p < npatches; ++p) {
                        float* row = out_p + ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)D;
                        const float* pr = has_pos ? (pp + ((size_t)(pos_batched ? b : 0) * (size_t)npatches + (size_t)p) * (size_t)D) : NULL;
                        if (bp && pr) {
                            for (int d = 0; d < D; ++d) row[d] += bp[d] + pr[d];
                        } else if (bp) {
                            for (int d = 0; d < D; ++d) row[d] += bp[d];
                        } else if (pr) {
                            for (int d = 0; d < D; ++d) row[d] += pr[d];
                        }
                        if (normalize_norm) {
                            double mn = 0.0;
                            for (int d = 0; d < D; ++d) mn += (double)row[d];
                            mn /= (double)D;
                            double vr = 0.0;
                            for (int d = 0; d < D; ++d) {
                                double df = (double)row[d] - mn;
                                vr += df * df;
                            }
                            float inv_s = (float)(1.0 / sqrt(vr / (double)D + 1e-6));
                            float mn_f = (float)mn;
                            for (int d = 0; d < D; ++d) row[d] = (row[d] - mn_f) * inv_s;
                        }
                    }
                }
            }
            free(w_mat_alloc);
            free(patches_mat);
            return;
        }
        free(w_mat_alloc);
        free(patches_mat);
    }
    #pragma omp parallel for collapse(2) if((size_t)B * (size_t)npatches * (size_t)D >= 8192)
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < npatches; ++p) {
            int py = (p / gw) * patch_h;
            int px = (p % gw) * patch_w;
            size_t out_base = ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)D;
            size_t pos_base = ((size_t)(pos_batched ? b : 0) * (size_t)npatches + (size_t)p) * (size_t)D;
            double stack_row[1024];
            double* row_buf = (D <= 1024) ? stack_row : (double*)malloc((size_t)D * sizeof(double));
            if (!row_buf) continue;
            for (int d = 0; d < D; ++d) {
                double sum = has_bias ? get_value_as_double(patch_bias, (size_t)d) : 0.0;
                int k_idx = 0;
                for (int c = 0; c < C; ++c) {
                    size_t c_off = ((size_t)b * (size_t)C + (size_t)c) * (size_t)H * (size_t)W;
                    for (int kh = 0; kh < patch_h; ++kh) {
                        size_t r_off = c_off + (size_t)(py + kh) * (size_t)W + (size_t)px;
                        for (int kw = 0; kw < patch_w; ++kw) {
                            size_t wi = w_is_conv ? ((size_t)d * (size_t)patch_dim + (size_t)k_idx)
                                                  : ((size_t)k_idx * (size_t)D + (size_t)d);
                            sum += get_value_as_double(image, r_off + (size_t)kw) * get_value_as_double(patch_weight, wi);
                            k_idx++;
                        }
                    }
                }
                if (has_pos) sum += get_value_as_double(pos_embed, pos_base + (size_t)d);
                row_buf[d] = sum;
            }
            if (normalize_norm) {
                double mean = 0.0;
                for (int d = 0; d < D; ++d) mean += row_buf[d];
                mean /= (double)D;
                double var = 0.0;
                for (int d = 0; d < D; ++d) {
                    double df = row_buf[d] - mean;
                    var += df * df;
                }
                double inv_std = 1.0 / sqrt(var / (double)D + 1e-6);
                for (int d = 0; d < D; ++d) row_buf[d] = (row_buf[d] - mean) * inv_std;
            }
            for (int d = 0; d < D; ++d) set_tensor_value_from_float(out, out_base + (size_t)d, row_buf[d]);
            if (row_buf != stack_row) free(row_buf);
        }
    }
}

static inline size_t mrope_elem_off(int rank, int b, int h, int s, int H, int S, int D) {
    if (rank == 4) return (((size_t)b * (size_t)H + (size_t)h) * (size_t)S + (size_t)s) * (size_t)D;
    return (((size_t)b * (size_t)S + (size_t)s) * (size_t)H + (size_t)h) * (size_t)D;
}

static inline int64_t mrope_axis_pos(const Tensor* pos_ids, int axis, int b, int s, int S) {
    if (!pos_ids || !pos_ids->data || pos_ids->size == 0) return (int64_t)s;
    if (pos_ids->ndim == 3) {
        int n_ax = pos_ids->shape[0];
        int eff_ax = (n_ax == 2) ? (axis > 0 ? axis - 1 : 0) : (axis < n_ax ? axis : n_ax - 1);
        int pb = (pos_ids->shape[1] == 1) ? 0 : b;
        int ps = (pos_ids->shape[2] == 1) ? 0 : s;
        size_t idx = ((size_t)eff_ax * (size_t)pos_ids->shape[1] + (size_t)pb) * (size_t)pos_ids->shape[2] + (size_t)ps;
        return (idx < pos_ids->size) ? get_value_as_int64(pos_ids, idx) : 0;
    }
    if (pos_ids->ndim == 2) {
        int pb = (pos_ids->shape[0] == 1) ? 0 : b;
        int ps = (pos_ids->shape[1] == 1) ? 0 : s;
        size_t idx = (size_t)pb * (size_t)pos_ids->shape[1] + (size_t)ps;
        return (idx < pos_ids->size) ? get_value_as_int64(pos_ids, idx) : 0;
    }
    (void)S;
    return ((size_t)s < pos_ids->size) ? get_value_as_int64(pos_ids, (size_t)s) : (int64_t)s;
}

void multimodal_rope_forward(const Tensor* input, const Tensor* cos_cache,
                             const Tensor* sin_cache, const Tensor* position_ids,
                             Tensor* output, int num_heads,
                             int sec_t, int sec_h, int sec_w, int interleaved) {
    if (!input || !cos_cache || !sin_cache || !output) return;
    if (!input->data || !cos_cache->data || !sin_cache->data || !output->data) return;
    if ((input->ndim != 3 && input->ndim != 4) || cos_cache->ndim != 2 || sin_cache->ndim != 2) return;
    if (sec_t < 0 || sec_h < 0 || sec_w < 0) return;

    int rank = input->ndim;
    int B = input->shape[0];
    int H = (rank == 4) ? input->shape[1] : num_heads;
    int S = (rank == 4) ? input->shape[2] : input->shape[1];
    if (B <= 0 || H <= 0 || S <= 0) return;
    int D = (rank == 4) ? input->shape[3] : (input->shape[2] / H);
    int rhalf = sec_t + sec_h + sec_w;
    if (rhalf <= 0) rhalf = D / 2;
    int rdim = 2 * rhalf;
    if (rdim > D || cos_cache->shape[1] < rhalf || sin_cache->shape[1] < rhalf) return;
    int cache_len = cos_cache->shape[0];
    int c_stride = cos_cache->shape[1];
    int s_stride = sin_cache->shape[1];
    int fast_f32 = (input->dtype == DTYPE_FLOAT32 && cos_cache->dtype == DTYPE_FLOAT32 &&
                    sin_cache->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32);

    #pragma omp parallel for collapse(3) if((size_t)B * (size_t)H * (size_t)S * (size_t)D >= 8192)
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int s = 0; s < S; ++s) {
                int64_t pt = mrope_axis_pos(position_ids, 0, b, s, S);
                int64_t ph = mrope_axis_pos(position_ids, 1, b, s, S);
                int64_t pw = mrope_axis_pos(position_ids, 2, b, s, S);
                if (pt < 0 || pt >= cache_len || ph < 0 || ph >= cache_len || pw < 0 || pw >= cache_len) continue;

                size_t base = mrope_elem_off(rank, b, h, s, H, S, D);
                if (fast_f32) {
                    const float* xp = ((const float*)input->data) + base;
                    const float* cp = (const float*)cos_cache->data;
                    const float* sp = (const float*)sin_cache->data;
                    float* yp = ((float*)output->data) + base;
                    int pair_il = interleaved & 1, freq_il = (interleaved >> 1) & 1;
                    for (int i = 0; i < rhalf; ++i) {
                        int ax = qwen_mrope_axis_for_band(i, sec_t, sec_h, sec_w, freq_il);
                        int64_t p_use = (ax == 0) ? pt : ((ax == 1) ? ph : pw);
                        float cv = cp[(size_t)p_use * (size_t)c_stride + (size_t)i];
                        float sv = sp[(size_t)p_use * (size_t)s_stride + (size_t)i];
                        size_t i0 = pair_il ? (size_t)(2 * i) : (size_t)i;
                        size_t i1 = pair_il ? (size_t)(2 * i + 1) : (size_t)(i + rhalf);
                        float x0 = xp[i0], x1 = xp[i1];
                        yp[i0] = x0 * cv - x1 * sv;
                        yp[i1] = x0 * sv + x1 * cv;
                    }
                    for (int d = rdim; d < D; ++d) yp[d] = xp[d];
                } else {
                    int pair_il = interleaved & 1, freq_il = (interleaved >> 1) & 1;
                    for (int i = 0; i < rhalf; ++i) {
                        int ax = qwen_mrope_axis_for_band(i, sec_t, sec_h, sec_w, freq_il);
                        int64_t p_use = (ax == 0) ? pt : ((ax == 1) ? ph : pw);
                        double cv = get_value_as_double(cos_cache, (size_t)p_use * (size_t)c_stride + (size_t)i);
                        double sv = get_value_as_double(sin_cache, (size_t)p_use * (size_t)s_stride + (size_t)i);
                        size_t i0 = pair_il ? (size_t)(2 * i) : (size_t)i;
                        size_t i1 = pair_il ? (size_t)(2 * i + 1) : (size_t)(i + rhalf);
                        double x0 = get_value_as_double(input, base + i0);
                        double x1 = get_value_as_double(input, base + i1);
                        set_tensor_value_from_float(output, base + i0, x0 * cv - x1 * sv);
                        set_tensor_value_from_float(output, base + i1, x0 * sv + x1 * cv);
                    }
                    for (int d = rdim; d < D; ++d) {
                        set_tensor_value_from_float(output, base + (size_t)d, get_value_as_double(input, base + (size_t)d));
                    }
                }
            }
        }
    }
}

void vision_token_merge_forward(const Tensor* tokens, Tensor* output,
                                int grid_h, int grid_w, int merge_h, int merge_w, int mode) {
    if (!tokens || !output || !tokens->data || !output->data) return;
    if ((tokens->ndim != 3 && tokens->ndim != 4) || output->ndim != 3) return;
    if (merge_h <= 0 || merge_w <= 0) return;
    if (grid_h <= 0 || grid_w <= 0) {
        int r2_dyn = merge_h * merge_w;
        int nin = (tokens->ndim == 3) ? tokens->shape[1] : (tokens->shape[1] * tokens->shape[2]);
        if (nin <= 0 || (nin % r2_dyn) != 0) return;
        grid_h = (nin / r2_dyn) * merge_h;
        grid_w = merge_w;
    }
    if ((grid_h % merge_h) != 0 || (grid_w % merge_w) != 0) return;

    int B = tokens->shape[0];
    int D = tokens->shape[tokens->ndim - 1];
    if (B <= 0 || D <= 0 || tokens->size != (size_t)B * (size_t)grid_h * (size_t)grid_w * (size_t)D) return;

    int out_h = grid_h / merge_h;
    int out_w = grid_w / merge_w;
    int n_out = out_h * out_w;
    int r2 = merge_h * merge_w;
    int expected_d = (mode == 1) ? D : (D * r2);
    if (output->shape[0] != B || output->shape[1] != n_out || output->shape[2] != expected_d) return;

    double inv_r2 = 1.0 / (double)r2;
    int same_dt = (tokens->dtype == output->dtype);
    size_t elem_sz = get_dtype_size(tokens->dtype);

    #pragma omp parallel for collapse(3) if((size_t)B * (size_t)out_h * (size_t)out_w * (size_t)expected_d >= 8192)
    for (int b = 0; b < B; ++b) {
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {
                size_t out_base = (((size_t)b * (size_t)out_h + (size_t)oh) * (size_t)out_w + (size_t)ow) * (size_t)expected_d;
                if (mode == 1) {
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int mh = 0; mh < merge_h; ++mh) {
                            for (int mw = 0; mw < merge_w; ++mw) {
                                int ih = oh * merge_h + mh;
                                int iw = ow * merge_w + mw;
                                size_t in_idx = (((size_t)b * (size_t)grid_h + (size_t)ih) * (size_t)grid_w + (size_t)iw) * (size_t)D + (size_t)d;
                                acc += get_value_as_double(tokens, in_idx);
                            }
                        }
                        set_tensor_value_from_float(output, out_base + (size_t)d, acc * inv_r2);
                    }
                } else {
                    int sub = 0;
                    for (int mh = 0; mh < merge_h; ++mh) {
                        for (int mw = 0; mw < merge_w; ++mw) {
                            int ih = oh * merge_h + mh;
                            int iw = ow * merge_w + mw;
                            size_t in_base = (((size_t)b * (size_t)grid_h + (size_t)ih) * (size_t)grid_w + (size_t)iw) * (size_t)D;
                            size_t dst = out_base + (size_t)sub * (size_t)D;
                            if (same_dt && elem_sz > 0) {
                                memcpy((char*)output->data + dst * elem_sz, (const char*)tokens->data + in_base * elem_sz, (size_t)D * elem_sz);
                            } else {
                                for (int d = 0; d < D; ++d) {
                                    set_tensor_value_from_float(output, dst + (size_t)d, get_value_as_double(tokens, in_base + (size_t)d));
                                }
                            }
                            sub++;
                        }
                    }
                }
            }
        }
    }
}
