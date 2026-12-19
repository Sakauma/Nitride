#include "tensor_ops_internal.h"
#include "internal/fast_math.h"

static void qwen_interp_2d_pos_row(
    const Tensor* base_pos, int base_gh, int base_gw,
    int gh, int gw, int ih, int iw, int D, double* out_add
) {
    double fy = (gh > 1) ? ((double)ih * (double)(base_gh - 1) / (double)(gh - 1)) : 0.0;
    double fx = (gw > 1) ? ((double)iw * (double)(base_gw - 1) / (double)(gw - 1)) : 0.0;
    int y0 = (int)floor(fy), x0 = (int)floor(fx);
    if (y0 < 0) y0 = 0;
    if (x0 < 0) x0 = 0;
    if (y0 >= base_gh) y0 = base_gh - 1;
    if (x0 >= base_gw) x0 = base_gw - 1;
    int y1 = (y0 + 1 < base_gh) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < base_gw) ? (x0 + 1) : x0;
    double wy = fy - (double)y0, wx = fx - (double)x0;
    double w00 = (1.0 - wy) * (1.0 - wx), w01 = (1.0 - wy) * wx;
    double w10 = wy * (1.0 - wx), w11 = wy * wx;
    size_t i00 = ((size_t)y0 * (size_t)base_gw + (size_t)x0) * (size_t)D;
    size_t i01 = ((size_t)y0 * (size_t)base_gw + (size_t)x1) * (size_t)D;
    size_t i10 = ((size_t)y1 * (size_t)base_gw + (size_t)x0) * (size_t)D;
    size_t i11 = ((size_t)y1 * (size_t)base_gw + (size_t)x1) * (size_t)D;
    if (base_pos->dtype == DTYPE_FLOAT32) {
        const float* p = (const float*)base_pos->data;
        for (int d = 0; d < D; ++d) {
            out_add[d] = w00 * (double)p[i00 + (size_t)d] + w01 * (double)p[i01 + (size_t)d] +
                         w10 * (double)p[i10 + (size_t)d] + w11 * (double)p[i11 + (size_t)d];
        }
    } else {
        for (int d = 0; d < D; ++d) {
            out_add[d] = w00 * get_value_as_double(base_pos, i00 + (size_t)d) +
                         w01 * get_value_as_double(base_pos, i01 + (size_t)d) +
                         w10 * get_value_as_double(base_pos, i10 + (size_t)d) +
                         w11 * get_value_as_double(base_pos, i11 + (size_t)d);
        }
    }
}

void qwen_patch_embed_3d_forward(
    const Tensor* frames, const Tensor* patch_weight,
    const Tensor* patch_bias, const Tensor* base_pos_embed,
    Tensor* output, int temporal_patch_size,
    int patch_h, int patch_w, int spatial_merge_size, int base_grid_h
) {
    if (!frames || !patch_weight || !output || !frames->data || !patch_weight->data || !output->data) return;
    if ((frames->ndim != 4 && frames->ndim != 5) || output->ndim != 3) return;
    int pt = temporal_patch_size > 0 ? temporal_patch_size : 2;
    int ph = patch_h > 0 ? patch_h : 16;
    int pw = patch_w > 0 ? patch_w : 16;
    int ms = spatial_merge_size > 0 ? spatial_merge_size : 2;
    int B = (frames->ndim == 5) ? frames->shape[0] : 1;
    int T = (frames->ndim == 5) ? frames->shape[1] : frames->shape[0];
    int C = (frames->ndim == 5) ? frames->shape[2] : frames->shape[1];
    int H = (frames->ndim == 5) ? frames->shape[3] : frames->shape[2];
    int W = (frames->ndim == 5) ? frames->shape[4] : frames->shape[3];
    if (B <= 0 || T <= 0 || C <= 0 || H <= 0 || W <= 0 || (H % ph) != 0 || (W % pw) != 0) return;
    if (T != 1 && (T % pt) != 0) return;
    int gt = (T == 1) ? 1 : (T / pt), gh = H / ph, gw = W / pw;
    if ((gh % ms) != 0 || (gw % ms) != 0) return;
    int npatches = gt * gh * gw, D = output->shape[2];
    if (output->shape[0] != B || output->shape[1] != npatches || D <= 0) return;

    int tube_dim = C * pt * ph * pw, spatial_dim = C * ph * pw, w_mode = -1;
    if (patch_weight->ndim == 5 && patch_weight->shape[0] == D && patch_weight->shape[1] == C &&
        patch_weight->shape[2] == pt && patch_weight->shape[3] == ph && patch_weight->shape[4] == pw) w_mode = 0;
    else if (patch_weight->ndim == 4 && patch_weight->shape[0] == D && patch_weight->shape[1] == C &&
             patch_weight->shape[2] == ph && patch_weight->shape[3] == pw) w_mode = 1;
    else if (patch_weight->ndim == 2 && patch_weight->shape[0] == tube_dim && patch_weight->shape[1] == D) w_mode = 2;
    else return;

    int has_bias = (patch_bias && patch_bias->data && patch_bias->size >= (size_t)D);
    int has_pos = 0, bgh = 0, bgw = 0;
    if (base_pos_embed && base_pos_embed->data && base_pos_embed->ndim == 2 && base_pos_embed->shape[1] == D) {
        int npos = base_pos_embed->shape[0];
        if (base_grid_h > 0 && (npos % base_grid_h) == 0) {
            bgh = base_grid_h; bgw = npos / base_grid_h; has_pos = 1;
        } else {
            int sq = (int)(sqrt((double)npos) + 0.5);
            if (sq > 0 && sq * sq == npos) { bgh = sq; bgw = sq; has_pos = 1; }
        }
    }

    int k_dim = (w_mode == 1) ? spatial_dim : tube_dim, M = B * npatches;
    float* patches_f32 = (float*)malloc((size_t)M * (size_t)k_dim * sizeof(float));
    float* w_mat_f32 = (float*)malloc((size_t)k_dim * (size_t)D * sizeof(float));
    float* out_f32 = (float*)malloc((size_t)M * (size_t)D * sizeof(float));
    if (!patches_f32 || !w_mat_f32 || !out_f32) {
        free(patches_f32); free(w_mat_f32); free(out_f32);
        return;
    }

    if (w_mode == 2) {
        for (size_t i = 0; i < (size_t)k_dim * (size_t)D; ++i) w_mat_f32[i] = (float)get_value_as_double(patch_weight, i);
    } else {
        for (int d = 0; d < D; ++d) {
            for (int k = 0; k < k_dim; ++k) {
                w_mat_f32[(size_t)k * (size_t)D + (size_t)d] = (float)get_value_as_double(patch_weight, (size_t)d * (size_t)k_dim + (size_t)k);
            }
        }
    }

    int hb = gh / ms, wb = gw / ms, ms2 = ms * ms;
    #pragma omp parallel for collapse(2) if((size_t)M * (size_t)k_dim >= 8192)
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < npatches; ++p) {
            int t_idx = p / (gh * gw), rem_sp = p % (gh * gw);
            int blk_idx = rem_sp / ms2, sub_idx = rem_sp % ms2;
            int ih = (blk_idx / wb) * ms + (sub_idx / ms), iw = (blk_idx % wb) * ms + (sub_idx % ms);
            int py = ih * ph, px = iw * pw, k_off = 0;
            float* dst = patches_f32 + ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)k_dim;
            if (w_mode == 1) {
                int f0 = (T == 1) ? 0 : (t_idx * pt);
                for (int c = 0; c < C; ++c) {
                    for (int kh = 0; kh < ph; ++kh) {
                        for (int kw = 0; kw < pw; ++kw) {
                            double acc = 0.0;
                            for (int dt = 0; dt < pt; ++dt) {
                                int ft = (T == 1) ? 0 : (f0 + dt);
                                size_t fb = (((size_t)b * (size_t)T + (size_t)ft) * (size_t)C + (size_t)c) * (size_t)H * (size_t)W;
                                acc += get_value_as_double(frames, fb + (size_t)(py + kh) * (size_t)W + (size_t)(px + kw));
                            }
                            dst[k_off++] = (float)(acc / (double)pt);
                        }
                    }
                }
            } else {
                for (int c = 0; c < C; ++c) {
                    for (int dt = 0; dt < pt; ++dt) {
                        int ft = (T == 1) ? 0 : (t_idx * pt + dt);
                        size_t fb = (((size_t)b * (size_t)T + (size_t)ft) * (size_t)C + (size_t)c) * (size_t)H * (size_t)W;
                        for (int kh = 0; kh < ph; ++kh) {
                            for (int kw = 0; kw < pw; ++kw) {
                                dst[k_off++] = (float)get_value_as_double(frames, fb + (size_t)(py + kh) * (size_t)W + (size_t)(px + kw));
                            }
                        }
                    }
                }
            }
        }
    }

    sgemm_nn_tiled_f32(patches_f32, w_mat_f32, out_f32, M, k_dim, D, 1);

    double* pos_spatial = has_pos ? (double*)malloc((size_t)(gh * gw) * (size_t)D * sizeof(double)) : NULL;
    if (pos_spatial) {
        for (int blk = 0; blk < hb * wb; ++blk) {
            for (int sub = 0; sub < ms2; ++sub) {
                int sp_p = blk * ms2 + sub;
                int ih = (blk / wb) * ms + (sub / ms), iw = (blk % wb) * ms + (sub % ms);
                qwen_interp_2d_pos_row(base_pos_embed, bgh, bgw, gh, gw, ih, iw, D, pos_spatial + (size_t)sp_p * (size_t)D);
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < npatches; ++p) {
            size_t row_off = ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)D;
            const double* pr = pos_spatial ? (pos_spatial + (size_t)(p % (gh * gw)) * (size_t)D) : NULL;
            for (int d = 0; d < D; ++d) {
                double val = (double)out_f32[row_off + (size_t)d];
                if (has_bias) val += get_value_as_double(patch_bias, (size_t)d);
                if (pr) val += pr[d];
                set_tensor_value_from_float(output, row_off + (size_t)d, val);
            }
        }
    }

    free(pos_spatial); free(patches_f32); free(w_mat_f32); free(out_f32);
}

void dart_visual_prune_forward(
    const Tensor* vis_tokens, Tensor* pruned_tokens, Tensor* kept_indices,
    int keep_tokens, int num_pivots
) {
    if (!vis_tokens || !pruned_tokens || !vis_tokens->data || !pruned_tokens->data) return;
    if (vis_tokens->ndim != 3 || pruned_tokens->ndim != 3) return;
    int B = vis_tokens->shape[0], N = vis_tokens->shape[1], D = vis_tokens->shape[2], K = pruned_tokens->shape[1];
    if (B <= 0 || N <= 0 || D <= 0 || K <= 0 || K > N || (keep_tokens > 0 && keep_tokens != K)) return;
    if (pruned_tokens->shape[0] != B || pruned_tokens->shape[2] != D) return;
    int has_idx = (kept_indices && kept_indices->data && kept_indices->size >= (size_t)B * (size_t)K);

    float* normed = (float*)malloc((size_t)N * (size_t)D * sizeof(float));
    float* norms = (float*)malloc((size_t)N * sizeof(float));
    float* max_sim = (float*)malloc((size_t)N * sizeof(float));
    uint8_t* chosen = (uint8_t*)malloc((size_t)N * sizeof(uint8_t));
    int* kept = (int*)malloc((size_t)K * sizeof(int));
    if (!normed || !norms || !max_sim || !chosen || !kept) {
        free(normed); free(norms); free(max_sim); free(chosen); free(kept);
        return;
    }

    for (int b = 0; b < B; ++b) {
        if (K == N) {
            for (int i = 0; i < N; ++i) kept[i] = i;
        } else {
            memset(chosen, 0, (size_t)N);
            for (int i = 0; i < N; ++i) {
                max_sim[i] = -2.0f;
                size_t base = ((size_t)b * (size_t)N + (size_t)i) * (size_t)D;
                double sq = 0.0;
                for (int d = 0; d < D; ++d) {
                    double v = get_value_as_double(vis_tokens, base + (size_t)d);
                    normed[(size_t)i * (size_t)D + (size_t)d] = (float)v;
                    sq += v * v;
                }
                float l2 = (float)sqrt(sq), inv = 1.0f / (l2 + 1e-8f);
                norms[i] = l2;
                for (int d = 0; d < D; ++d) normed[(size_t)i * (size_t)D + (size_t)d] *= inv;
            }
            int P = num_pivots > 0 ? num_pivots : 4;
            if (P > K) P = K;
            int n_sel = 0;
            for (int m = 0; m < P; ++m) {
                int s0 = (m * N) / P, s1 = ((m + 1) * N) / P, best_i = -1;
                if (s1 <= s0) s1 = N;
                float best_n = -1.0f;
                for (int i = s0; i < s1; ++i) {
                    if (!chosen[i] && norms[i] > best_n) { best_n = norms[i]; best_i = i; }
                }
                if (best_i >= 0) {
                    chosen[best_i] = 1; kept[n_sel++] = best_i;
                    const float* pv = normed + (size_t)best_i * (size_t)D;
                    for (int j = 0; j < N; ++j) {
                        if (chosen[j]) continue;
                        const float* cv = normed + (size_t)j * (size_t)D;
                        float s = 0.0f;
                        for (int d = 0; d < D; ++d) s += pv[d] * cv[d];
                        if (s > max_sim[j]) max_sim[j] = s;
                    }
                }
            }
            if (n_sel == 0) {
                chosen[0] = 1; kept[n_sel++] = 0;
                const float* pv = normed;
                for (int j = 1; j < N; ++j) {
                    const float* cv = normed + (size_t)j * (size_t)D;
                    float s = 0.0f;
                    for (int d = 0; d < D; ++d) s += pv[d] * cv[d];
                    max_sim[j] = s;
                }
            }
            while (n_sel < K) {
                int best_j = -1;
                float min_s = 1e30f;
                for (int j = 0; j < N; ++j) {
                    if (chosen[j]) continue;
                    float s = max_sim[j];
                    if (best_j < 0 || s < min_s - 1e-6f || (fabsf(s - min_s) <= 1e-6f && norms[j] > norms[best_j])) {
                        min_s = s; best_j = j;
                    }
                }
                if (best_j < 0) break;
                chosen[best_j] = 1; kept[n_sel++] = best_j;
                const float* pv = normed + (size_t)best_j * (size_t)D;
                for (int j = 0; j < N; ++j) {
                    if (chosen[j]) continue;
                    const float* cv = normed + (size_t)j * (size_t)D;
                    float s = 0.0f;
                    for (int d = 0; d < D; ++d) s += pv[d] * cv[d];
                    if (s > max_sim[j]) max_sim[j] = s;
                }
            }
            for (int i = 0; i < K - 1; ++i) {
                for (int j = i + 1; j < K; ++j) {
                    if (kept[j] < kept[i]) { int tmp = kept[i]; kept[i] = kept[j]; kept[j] = tmp; }
                }
            }
        }
        for (int k = 0; k < K; ++k) {
            int src_i = kept[k];
            if (has_idx) set_tensor_value_from_int(kept_indices, (size_t)b * (size_t)K + (size_t)k, src_i);
            size_t src_b = ((size_t)b * (size_t)N + (size_t)src_i) * (size_t)D;
            size_t dst_b = ((size_t)b * (size_t)K + (size_t)k) * (size_t)D;
            for (int d = 0; d < D; ++d) {
                set_tensor_value_from_float(pruned_tokens, dst_b + (size_t)d, get_value_as_double(vis_tokens, src_b + (size_t)d));
            }
        }
    }
    free(normed); free(norms); free(max_sim); free(chosen); free(kept);
}
