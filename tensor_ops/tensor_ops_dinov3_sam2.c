#include "tensor_ops_internal.h"
#include "internal/fast_math.h"

static void dinov3_resolve_pos_grid(
    const Tensor* base_pos, int D, int base_grid_h,
    int* out_cls_off, int* out_sp_off, int* out_bgh, int* out_bgw
) {
    *out_cls_off = -1; *out_sp_off = -1; *out_bgh = 0; *out_bgw = 0;
    if (!base_pos || !base_pos->data || D <= 0 || base_pos->size < (size_t)D) return;
    int rows = (int)(base_pos->size / (size_t)D);
    if (base_grid_h > 0) {
        if (rows > 1 && ((rows - 1) % base_grid_h) == 0 && (rows % base_grid_h) != 0) {
            *out_cls_off = 0; *out_sp_off = 1;
            *out_bgh = base_grid_h; *out_bgw = (rows - 1) / base_grid_h;
            return;
        }
        if ((rows % base_grid_h) == 0) {
            *out_sp_off = 0; *out_bgh = base_grid_h; *out_bgw = rows / base_grid_h;
            return;
        }
    }
    int sq0 = (int)(sqrt((double)rows) + 0.5);
    if (sq0 > 0 && sq0 * sq0 == rows) {
        *out_sp_off = 0; *out_bgh = sq0; *out_bgw = sq0;
        return;
    }
    if (rows > 1) {
        int sq1 = (int)(sqrt((double)(rows - 1)) + 0.5);
        if (sq1 > 0 && sq1 * sq1 == (rows - 1)) {
            *out_cls_off = 0; *out_sp_off = 1; *out_bgh = sq1; *out_bgw = sq1;
        }
    }
}

void dinov3_patch_embed_forward(
    const Tensor* image, const Tensor* patch_weight, const Tensor* patch_bias,
    const Tensor* cls_token, const Tensor* register_tokens, const Tensor* base_pos_embed,
    Tensor* output, int patch_h, int patch_w, int num_registers, int base_grid_h
) {
    if (!image || !patch_weight || !output || !image->data || !patch_weight->data || !output->data) return;
    if (image->ndim != 4 || output->ndim != 3 || patch_h <= 0 || patch_w <= 0) return;
    int B = image->shape[0], C = image->shape[1], H = image->shape[2], W = image->shape[3];
    if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || (H % patch_h) != 0 || (W % patch_w) != 0) return;
    int gh = H / patch_h, gw = W / patch_w, npatches = gh * gw, pdim = C * patch_h * patch_w;
    int D = output->shape[2];
    int has_cls = (cls_token && cls_token->data && cls_token->size >= (size_t)D) ? 1 : 0;
    int R = (num_registers > 0 && register_tokens && register_tokens->data &&
             register_tokens->size >= (size_t)num_registers * (size_t)D) ? num_registers : 0;
    int pfx = has_cls + R;
    if (D <= 0 || output->shape[0] != B || output->shape[1] != pfx + npatches) return;

    int w_conv = 0;
    if (patch_weight->ndim == 4 && patch_weight->shape[0] == D && patch_weight->shape[1] == C &&
        patch_weight->shape[2] == patch_h && patch_weight->shape[3] == patch_w) w_conv = 1;
    else if (!(patch_weight->ndim == 2 && patch_weight->shape[0] == pdim && patch_weight->shape[1] == D)) return;

    int has_bias = (patch_bias && patch_bias->data && patch_bias->size >= (size_t)D) ? 1 : 0;
    int cls_po = -1, sp_po = -1, bgh = 0, bgw = 0;
    dinov3_resolve_pos_grid(base_pos_embed, D, base_grid_h, &cls_po, &sp_po, &bgh, &bgw);

    float* pos_sp = NULL;
    if (sp_po >= 0 && bgh > 0 && bgw > 0) {
        pos_sp = (float*)malloc((size_t)npatches * (size_t)D * sizeof(float));
        if (!pos_sp) return;
        for (int ih = 0; ih < gh; ++ih) {
            float fy = (gh > 1) ? ((float)ih * (float)(bgh - 1) / (float)(gh - 1)) : 0.0f;
            int y0 = (int)floorf(fy), y1 = (y0 + 1 < bgh) ? (y0 + 1) : (bgh - 1);
            float wy = fy - (float)y0;
            for (int iw = 0; iw < gw; ++iw) {
                float fx = (gw > 1) ? ((float)iw * (float)(bgw - 1) / (float)(gw - 1)) : 0.0f;
                int x0 = (int)floorf(fx), x1 = (x0 + 1 < bgw) ? (x0 + 1) : (bgw - 1);
                float wx = fx - (float)x0;
                float* dst = pos_sp + ((size_t)ih * (size_t)gw + (size_t)iw) * (size_t)D;
                size_t o00 = ((size_t)sp_po + (size_t)y0 * (size_t)bgw + (size_t)x0) * (size_t)D;
                size_t o01 = ((size_t)sp_po + (size_t)y0 * (size_t)bgw + (size_t)x1) * (size_t)D;
                size_t o10 = ((size_t)sp_po + (size_t)y1 * (size_t)bgw + (size_t)x0) * (size_t)D;
                size_t o11 = ((size_t)sp_po + (size_t)y1 * (size_t)bgw + (size_t)x1) * (size_t)D;
                for (int d = 0; d < D; ++d) {
                    double v00 = get_value_as_double(base_pos_embed, o00 + (size_t)d);
                    double v01 = get_value_as_double(base_pos_embed, o01 + (size_t)d);
                    double v10 = get_value_as_double(base_pos_embed, o10 + (size_t)d);
                    double v11 = get_value_as_double(base_pos_embed, o11 + (size_t)d);
                    dst[d] = (float)((1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11));
                }
            }
        }
    }

    int M = B * npatches;
    float* pmat = (float*)malloc((size_t)M * (size_t)pdim * sizeof(float));
    float* wmat = (float*)malloc((size_t)pdim * (size_t)D * sizeof(float));
    float* omat = (float*)malloc((size_t)M * (size_t)D * sizeof(float));
    if (!pmat || !wmat || !omat) { free(pos_sp); free(pmat); free(wmat); free(omat); return; }

    for (int k = 0; k < pdim; ++k) {
        for (int d = 0; d < D; ++d) {
            size_t wi = w_conv ? ((size_t)d * (size_t)pdim + (size_t)k) : ((size_t)k * (size_t)D + (size_t)d);
            wmat[(size_t)k * (size_t)D + (size_t)d] = (float)get_value_as_double(patch_weight, wi);
        }
    }
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < npatches; ++p) {
            int py = (p / gw) * patch_h, px = (p % gw) * patch_w;
            float* dst = pmat + ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)pdim;
            int ki = 0;
            for (int c = 0; c < C; ++c) {
                size_t co = ((size_t)b * (size_t)C + (size_t)c) * (size_t)H * (size_t)W;
                for (int kh = 0; kh < patch_h; ++kh) {
                    size_t ro = co + (size_t)(py + kh) * (size_t)W + (size_t)px;
                    for (int kw = 0; kw < patch_w; ++kw) dst[ki++] = (float)get_value_as_double(image, ro + (size_t)kw);
                }
            }
        }
    }
    sgemm_nn_tiled_f32(pmat, wmat, omat, M, pdim, D, 1);

    int S_out = pfx + npatches;
    for (int b = 0; b < B; ++b) {
        size_t b_off = (size_t)b * (size_t)S_out * (size_t)D;
        if (has_cls) {
            for (int d = 0; d < D; ++d) {
                double v = get_value_as_double(cls_token, (size_t)d);
                if (cls_po >= 0) v += get_value_as_double(base_pos_embed, (size_t)d);
                set_tensor_value_from_float(output, b_off + (size_t)d, v);
            }
        }
        for (int r = 0; r < R; ++r) {
            size_t ro = b_off + (size_t)(has_cls + r) * (size_t)D;
            for (int d = 0; d < D; ++d) {
                set_tensor_value_from_float(output, ro + (size_t)d, get_value_as_double(register_tokens, (size_t)r * (size_t)D + (size_t)d));
            }
        }
        for (int p = 0; p < npatches; ++p) {
            size_t po = b_off + (size_t)(pfx + p) * (size_t)D;
            const float* src = omat + ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)D;
            const float* ps = pos_sp ? (pos_sp + (size_t)p * (size_t)D) : NULL;
            for (int d = 0; d < D; ++d) {
                double v = (double)src[d];
                if (has_bias) v += get_value_as_double(patch_bias, (size_t)d);
                if (ps) v += (double)ps[d];
                set_tensor_value_from_float(output, po + (size_t)d, v);
            }
        }
    }
    free(pos_sp); free(pmat); free(wmat); free(omat);
}

void dinov3_axial_rope_forward(
    const Tensor* input, const Tensor* inv_freq, const Tensor* ref_image,
    Tensor* output, int num_heads, int prefix_len,
    int patch_h, int patch_w, int coord_mode, int interleaved
) {
    if (!input || !inv_freq || !output || !input->data || !inv_freq->data || !output->data) return;
    if (input->ndim != 3 && input->ndim != 4) return;
    int rank = input->ndim, B = input->shape[0];
    int Hh = (rank == 4) ? input->shape[1] : num_heads;
    int S = (rank == 4) ? input->shape[2] : input->shape[1];
    if (B <= 0 || Hh <= 0 || S <= 0) return;
    int D = (rank == 4) ? input->shape[3] : (input->shape[2] / Hh);
    if (D <= 0 || (D % 4) != 0) return;
    int nbands = D / 4, half_d = D / 2;
    if ((int)inv_freq->size < nbands) return;
    int pfx = prefix_len > 0 ? prefix_len : 0;
    int n_sp = S - pfx;
    int gh = 0, gw = 0;
    if (ref_image && ref_image->ndim == 4 && patch_h > 0 && patch_w > 0) {
        gh = ref_image->shape[2] / patch_h;
        gw = ref_image->shape[3] / patch_w;
    }
    if (gh * gw != n_sp) {
        if (patch_h > 0 && patch_w > 0 && patch_h * patch_w == n_sp) { gh = patch_h; gw = patch_w; }
        else { int sq = (int)(sqrt((double)(n_sp > 0 ? n_sp : 1)) + 0.5); gh = sq > 0 ? sq : 1; gw = n_sp / gh; }
    }

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < Hh; ++h) {
            for (int s = 0; s < S; ++s) {
                size_t base = (rank == 4)
                    ? ((((size_t)b * (size_t)Hh + (size_t)h) * (size_t)S + (size_t)s) * (size_t)D)
                    : ((((size_t)b * (size_t)S + (size_t)s) * (size_t)Hh + (size_t)h) * (size_t)D);
                if (s < pfx || n_sp <= 0 || gh <= 0 || gw <= 0) {
                    for (int d = 0; d < D; ++d) set_tensor_value_from_float(output, base + (size_t)d, get_value_as_double(input, base + (size_t)d));
                    continue;
                }
                int p = s - pfx, ih = p / gw, iw = p % gw;
                double cy = (coord_mode == 0) ? (2.0 * ((double)ih + 0.5) / (double)gh - 1.0) : (double)ih;
                double cx = (coord_mode == 0) ? (2.0 * ((double)iw + 0.5) / (double)gw - 1.0) : (double)iw;
                for (int k = 0; k < nbands; ++k) {
                    double fq = get_value_as_double(inv_freq, (size_t)k);
                    double ay = cy * fq, ax = cx * fq;
                    double cyc = cos(ay), cys = sin(ay), cxc = cos(ax), cxs = sin(ax);
                    size_t y0 = interleaved ? (size_t)(2 * k) : (size_t)k;
                    size_t y1 = interleaved ? (size_t)(2 * k + 1) : (size_t)(k + half_d);
                    size_t x0 = interleaved ? (size_t)(half_d + 2 * k) : (size_t)(nbands + k);
                    size_t x1 = interleaved ? (size_t)(half_d + 2 * k + 1) : (size_t)(nbands + k + half_d);
                    double vy0 = get_value_as_double(input, base + y0), vy1 = get_value_as_double(input, base + y1);
                    double vx0 = get_value_as_double(input, base + x0), vx1 = get_value_as_double(input, base + x1);
                    set_tensor_value_from_float(output, base + y0, vy0 * cyc - vy1 * cys);
                    set_tensor_value_from_float(output, base + y1, vy0 * cys + vy1 * cyc);
                    set_tensor_value_from_float(output, base + x0, vx0 * cxc - vx1 * cxs);
                    set_tensor_value_from_float(output, base + x1, vx0 * cxs + vx1 * cxc);
                }
            }
        }
    }
}

void sam2_decode_masks_forward(
    const Tensor* img_tokens, const Tensor* hyper_in,
    const Tensor* up_weight, const Tensor* up_bias,
    Tensor* masks_out, int grid_h, int grid_w, int scale_factor, int act_gelu
) {
    if (!img_tokens || !hyper_in || !up_weight || !masks_out) return;
    if (!img_tokens->data || !hyper_in->data || !up_weight->data || !masks_out->data) return;
    if (img_tokens->ndim != 3 || hyper_in->ndim != 3 || up_weight->ndim != 2 || masks_out->ndim != 4) return;
    int B = img_tokens->shape[0], S = img_tokens->shape[1], C = img_tokens->shape[2];
    int M = hyper_in->shape[1], C_up = hyper_in->shape[2];
    int r = scale_factor > 0 ? scale_factor : 4;
    int up_cols = r * r * C_up;
    if (B <= 0 || S <= 0 || C <= 0 || M <= 0 || C_up <= 0) return;
    if (up_weight->shape[0] != C || up_weight->shape[1] != up_cols) return;
    int gh = grid_h, gw = grid_w;
    if (gh <= 0 || gw <= 0 || gh * gw != S) {
        int sq = (int)(sqrt((double)S) + 0.5);
        gh = sq > 0 ? sq : 1; gw = S / gh;
    }
    if (gh * gw != S || masks_out->shape[0] != B || masks_out->shape[1] != M ||
        masks_out->shape[2] != gh * r || masks_out->shape[3] != gw * r) return;

    int BS = B * S;
    float* x_f = (float*)malloc((size_t)BS * (size_t)C * sizeof(float));
    float* w_f = (float*)malloc((size_t)C * (size_t)up_cols * sizeof(float));
    float* u_f = (float*)malloc((size_t)BS * (size_t)up_cols * sizeof(float));
    if (!x_f || !w_f || !u_f) { free(x_f); free(w_f); free(u_f); return; }

    for (size_t i = 0; i < (size_t)BS * (size_t)C; ++i) x_f[i] = (float)get_value_as_double(img_tokens, i);
    for (size_t i = 0; i < (size_t)C * (size_t)up_cols; ++i) w_f[i] = (float)get_value_as_double(up_weight, i);
    sgemm_nn_tiled_f32(x_f, w_f, u_f, BS, C, up_cols, 1);

    int has_b = (up_bias && up_bias->data && up_bias->size >= (size_t)up_cols) ? 1 : 0;
    for (int row = 0; row < BS; ++row) {
        float* ur = u_f + (size_t)row * (size_t)up_cols;
        for (int c = 0; c < up_cols; ++c) {
            double v = (double)ur[c] + (has_b ? get_value_as_double(up_bias, (size_t)c) : 0.0);
            if (act_gelu) {
                double k = 0.7978845608028654 * (v + 0.044715 * v * v * v);
                v = 0.5 * v * (1.0 + tanh(k));
            }
            ur[c] = (float)v;
        }
    }

    int OH = gh * r, OW = gw * r;
    for (int b = 0; b < B; ++b) {
        for (int m = 0; m < M; ++m) {
            size_t h_off = ((size_t)b * (size_t)M + (size_t)m) * (size_t)C_up;
            size_t m_off = ((size_t)b * (size_t)M + (size_t)m) * (size_t)OH * (size_t)OW;
            for (int ih = 0; ih < gh; ++ih) {
                for (int iw = 0; iw < gw; ++iw) {
                    const float* ur = u_f + ((size_t)b * (size_t)S + (size_t)ih * (size_t)gw + (size_t)iw) * (size_t)up_cols;
                    for (int sh = 0; sh < r; ++sh) {
                        for (int sw = 0; sw < r; ++sw) {
                            const float* sub = ur + (size_t)(sh * r + sw) * (size_t)C_up;
                            double acc = 0.0;
                            for (int d = 0; d < C_up; ++d) acc += get_value_as_double(hyper_in, h_off + (size_t)d) * (double)sub[d];
                            size_t dst = m_off + (size_t)(ih * r + sh) * (size_t)OW + (size_t)(iw * r + sw);
                            set_tensor_value_from_float(masks_out, dst, acc);
                        }
                    }
                }
            }
        }
    }
    free(x_f); free(w_f); free(u_f);
}
