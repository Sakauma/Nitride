#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
static cudaStream_t crt_qwen_vl_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

struct CrtQwenPatch3DCfg {
    int B, T, C, H, W;
    int pt, ph, pw, ms;
    int gt, gh, gw, npatches, D;
    int w_mode, k_dim;
    int has_bias, has_pos, bgh, bgw;
    int dt_f, dt_w, dt_b, dt_p, dt_y;
};

CRT_HOST_DEVICE static inline double crt_qwen_pos_elem(
    const void* dp, int dt_p, int bgh, int bgw, int gh, int gw, int ih, int iw, int D, int d
) {
    double fy = (gh > 1) ? ((double)ih * (double)(bgh - 1) / (double)(gh - 1)) : 0.0;
    double fx = (gw > 1) ? ((double)iw * (double)(bgw - 1) / (double)(gw - 1)) : 0.0;
    int y0 = (int)floor(fy);
    int x0 = (int)floor(fx);
    if (y0 < 0) y0 = 0;
    if (x0 < 0) x0 = 0;
    if (y0 >= bgh) y0 = bgh - 1;
    if (x0 >= bgw) x0 = bgw - 1;
    int y1 = (y0 + 1 < bgh) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < bgw) ? (x0 + 1) : x0;
    double wy = fy - (double)y0;
    double wx = fx - (double)x0;
    double v00 = crt_read_as_double(dp, dt_p, ((size_t)y0 * (size_t)bgw + (size_t)x0) * (size_t)D + (size_t)d);
    double v01 = crt_read_as_double(dp, dt_p, ((size_t)y0 * (size_t)bgw + (size_t)x1) * (size_t)D + (size_t)d);
    double v10 = crt_read_as_double(dp, dt_p, ((size_t)y1 * (size_t)bgw + (size_t)x0) * (size_t)D + (size_t)d);
    double v11 = crt_read_as_double(dp, dt_p, ((size_t)y1 * (size_t)bgw + (size_t)x1) * (size_t)D + (size_t)d);
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
}

CRT_HOST_DEVICE static void crt_eval_qwen_patch_3d(
    size_t tid, const CrtQwenPatch3DCfg& cfg,
    const void* df, const void* dw, const void* db, const void* dp, void* dy
) {
    int d = (int)(tid % (size_t)cfg.D);
    size_t rem = tid / (size_t)cfg.D;
    int p = (int)(rem % (size_t)cfg.npatches);
    int b = (int)(rem / (size_t)cfg.npatches);

    int sp_area = cfg.gh * cfg.gw;
    int t_idx = p / sp_area;
    int rem_sp = p % sp_area;
    int wb = cfg.gw / cfg.ms;
    int ms2 = cfg.ms * cfg.ms;
    int blk_idx = rem_sp / ms2;
    int sub_idx = rem_sp % ms2;
    int ih = (blk_idx / wb) * cfg.ms + (sub_idx / cfg.ms);
    int iw = (blk_idx % wb) * cfg.ms + (sub_idx % cfg.ms);
    int py = ih * cfg.ph;
    int px = iw * cfg.pw;

    double sum = cfg.has_bias ? crt_read_as_double(db, cfg.dt_b, (size_t)d) : 0.0;
    int k_idx = 0;
    if (cfg.w_mode == 1) {
        int f0 = (cfg.T == 1) ? 0 : (t_idx * cfg.pt);
        for (int c = 0; c < cfg.C; ++c) {
            for (int kh = 0; kh < cfg.ph; ++kh) {
                for (int kw = 0; kw < cfg.pw; ++kw) {
                    double acc = 0.0;
                    for (int dt = 0; dt < cfg.pt; ++dt) {
                        int ft = (cfg.T == 1) ? 0 : (f0 + dt);
                        size_t fb = (((size_t)b * (size_t)cfg.T + (size_t)ft) * (size_t)cfg.C + (size_t)c) * (size_t)cfg.H * (size_t)cfg.W;
                        acc += crt_read_as_double(df, cfg.dt_f, fb + (size_t)(py + kh) * (size_t)cfg.W + (size_t)(px + kw));
                    }
                    double wv = crt_read_as_double(dw, cfg.dt_w, (size_t)d * (size_t)cfg.k_dim + (size_t)k_idx);
                    sum += (acc / (double)cfg.pt) * wv;
                    k_idx++;
                }
            }
        }
    } else {
        for (int c = 0; c < cfg.C; ++c) {
            for (int dt = 0; dt < cfg.pt; ++dt) {
                int ft = (cfg.T == 1) ? 0 : (t_idx * cfg.pt + dt);
                size_t fb = (((size_t)b * (size_t)cfg.T + (size_t)ft) * (size_t)cfg.C + (size_t)c) * (size_t)cfg.H * (size_t)cfg.W;
                for (int kh = 0; kh < cfg.ph; ++kh) {
                    for (int kw = 0; kw < cfg.pw; ++kw) {
                        size_t wi = (cfg.w_mode == 2)
                            ? ((size_t)k_idx * (size_t)cfg.D + (size_t)d)
                            : ((size_t)d * (size_t)cfg.k_dim + (size_t)k_idx);
                        double fv = crt_read_as_double(df, cfg.dt_f, fb + (size_t)(py + kh) * (size_t)cfg.W + (size_t)(px + kw));
                        double wv = crt_read_as_double(dw, cfg.dt_w, wi);
                        sum += fv * wv;
                        k_idx++;
                    }
                }
            }
        }
    }
    if (cfg.has_pos) {
        sum += crt_qwen_pos_elem(dp, cfg.dt_p, cfg.bgh, cfg.bgw, cfg.gh, cfg.gw, ih, iw, cfg.D, d);
    }
    crt_write_from_double(dy, cfg.dt_y, tid, sum);
}

#if defined(__CUDACC__)
__global__ static void crt_qwen_patch_3d_kernel(
    size_t total, CrtQwenPatch3DCfg cfg,
    const void* df, const void* dw, const void* db, const void* dp, void* dy
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_qwen_patch_3d(tid, cfg, df, dw, db, dp, dy);
}
#endif

extern "C" void qwen_patch_embed_3d_forward(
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
    if (B <= 0 || T <= 0 || C <= 0 || H <= 0 || W <= 0) return;
    if ((H % ph) != 0 || (W % pw) != 0 || (T != 1 && (T % pt) != 0)) return;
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

    CrtQwenPatch3DCfg cfg{};
    cfg.B = B; cfg.T = T; cfg.C = C; cfg.H = H; cfg.W = W;
    cfg.pt = pt; cfg.ph = ph; cfg.pw = pw; cfg.ms = ms;
    cfg.gt = gt; cfg.gh = gh; cfg.gw = gw; cfg.npatches = npatches; cfg.D = D;
    cfg.w_mode = w_mode;
    cfg.k_dim = (w_mode == 1) ? spatial_dim : tube_dim;
    cfg.has_bias = (patch_bias && patch_bias->data && patch_bias->size >= (size_t)D) ? 1 : 0;
    cfg.has_pos = 0;
    if (base_pos_embed && base_pos_embed->data && base_pos_embed->ndim == 2 && base_pos_embed->shape[1] == D) {
        int npos = base_pos_embed->shape[0];
        if (base_grid_h > 0 && (npos % base_grid_h) == 0) {
            cfg.bgh = base_grid_h;
            cfg.bgw = npos / base_grid_h;
            cfg.has_pos = 1;
        } else {
            int sq = (int)(sqrt((double)npos) + 0.5);
            if (sq > 0 && sq * sq == npos) {
                cfg.bgh = sq;
                cfg.bgw = sq;
                cfg.has_pos = 1;
            }
        }
    }
    cfg.dt_f = frames->dtype; cfg.dt_w = patch_weight->dtype;
    cfg.dt_b = cfg.has_bias ? patch_bias->dtype : DTYPE_FLOAT32;
    cfg.dt_p = cfg.has_pos ? base_pos_embed->dtype : DTYPE_FLOAT32;
    cfg.dt_y = output->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* df = crt_upload_input(0, frames);
    const void* dw = crt_upload_input(1, patch_weight);
    const void* db = cfg.has_bias ? crt_upload_input(2, patch_bias) : nullptr;
    const void* dp = cfg.has_pos ? crt_upload_input(3, base_pos_embed) : nullptr;
    void* dy = crt_prepare_output(4, output);
    if (!df || !dw || !dy) return;

    size_t total = (size_t)B * (size_t)npatches * (size_t)D;
    int record_patch_tel = 0;
    int patch_eff_tc = VISION_TC_MODE_FP16_TC;
    uint64_t patch_tiles = 0, patch_act_wb = 0, patch_fp32_wb = 0;
    if (crt_p23_patch_tc_enabled(cfg.dt_w)) {
        int eff_tc = crt_p23_resolve_tc_mode(VISION_TC_MODE_AUTO, cfg.dt_w);
        if (eff_tc == VISION_TC_MODE_FP32) eff_tc = VISION_TC_MODE_FP16_TC;
        int M_p = B * npatches;
        int M_pad = ((M_p + 15) / 16) * 16, K_pad = ((cfg.k_dim + 15) / 16) * 16, D_pad = ((D + 15) / 16) * 16;
        patch_eff_tc = eff_tc;
        patch_tiles = (uint64_t)(M_pad / 16) * (uint64_t)(D_pad / 16) * (uint64_t)(K_pad / 16);
        patch_act_wb = (uint64_t)D * (uint64_t)cfg.k_dim * (uint64_t)crt_dtype_bytes((DataType)cfg.dt_w);
        patch_fp32_wb = (uint64_t)D * (uint64_t)cfg.k_dim * 4ULL;
        record_patch_tel = 1;
#if defined(__CUDACC__)
        cudaStream_t st = crt_qwen_vl_stream(ws);
        (void)cudaGetLastError();
        crt_qwen_patch_3d_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, st>>>(total, cfg, df, dw, db, dp, dy);
        if (cudaGetLastError() != cudaSuccess) return;
#else
        std::vector<float> pmat((size_t)M_p * (size_t)cfg.k_dim);
        std::vector<float> omat((size_t)M_p * (size_t)D);
        int sp_area = gh * gw, wb = gw / ms, ms2 = ms * ms;
        for (int b = 0; b < B; ++b) {
            for (int p = 0; p < npatches; ++p) {
                int t_idx = p / sp_area, rem_sp = p % sp_area;
                int blk_idx = rem_sp / ms2, sub_idx = rem_sp % ms2;
                int ih = (blk_idx / wb) * ms + (sub_idx / ms), iw = (blk_idx % wb) * ms + (sub_idx % ms);
                int py = ih * ph, px = iw * pw, k_idx = 0;
                float* dst = pmat.data() + ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)cfg.k_dim;
                if (w_mode == 1) {
                    int f0 = (T == 1) ? 0 : (t_idx * pt);
                    for (int c = 0; c < C; ++c) {
                        for (int kh = 0; kh < ph; ++kh) {
                            for (int kw = 0; kw < pw; ++kw) {
                                double acc = 0.0;
                                for (int dt = 0; dt < pt; ++dt) {
                                    int ft = (T == 1) ? 0 : (f0 + dt);
                                    size_t fb = (((size_t)b * (size_t)T + (size_t)ft) * (size_t)C + (size_t)c) * (size_t)H * (size_t)W;
                                    acc += crt_read_as_double(df, cfg.dt_f, fb + (size_t)(py + kh) * (size_t)W + (size_t)(px + kw));
                                }
                                dst[k_idx++] = (float)(acc / (double)pt);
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
                                    dst[k_idx++] = (float)crt_read_as_double(df, cfg.dt_f, fb + (size_t)(py + kh) * (size_t)W + (size_t)(px + kw));
                                }
                            }
                        }
                    }
                }
            }
        }
        crt_p23_patch_gemm_host_tc(pmat.data(), dw, cfg.dt_w, (w_mode != 2) ? 1 : 0, M_p, cfg.k_dim, D, eff_tc, omat.data());
        for (int b = 0; b < B; ++b) {
            for (int p = 0; p < npatches; ++p) {
                int rem_sp = p % sp_area;
                int blk_idx = rem_sp / ms2, sub_idx = rem_sp % ms2;
                int ih = (blk_idx / wb) * ms + (sub_idx / ms), iw = (blk_idx % wb) * ms + (sub_idx % ms);
                size_t ro = ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)D;
                for (int d = 0; d < D; ++d) {
                    double val = (double)omat[ro + (size_t)d];
                    if (cfg.has_bias) val += crt_read_as_double(db, cfg.dt_b, (size_t)d);
                    if (cfg.has_pos) val += crt_qwen_pos_elem(dp, cfg.dt_p, cfg.bgh, cfg.bgw, gh, gw, ih, iw, D, d);
                    crt_write_from_double(dy, cfg.dt_y, ro + (size_t)d, val);
                }
            }
        }
#endif
    } else {
#if defined(__CUDACC__)
        cudaStream_t st = crt_qwen_vl_stream(ws);
        crt_qwen_patch_3d_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, st>>>(total, cfg, df, dw, db, dp, dy);
#else
        for (size_t i = 0; i < total; ++i) crt_eval_qwen_patch_3d(i, cfg, df, dw, db, dp, dy);
#endif
    }
    crt_download_output(output, dy);
    if (record_patch_tel) {
        crt_p23_record_patch_tc_telemetry(patch_eff_tc, patch_tiles, patch_act_wb, patch_fp32_wb);
    }
}

extern "C" void dart_visual_prune_forward(
    const Tensor* vis_tokens, Tensor* pruned_tokens, Tensor* kept_indices,
    int keep_tokens, int num_pivots
) {
    if (!vis_tokens || !pruned_tokens || !vis_tokens->data || !pruned_tokens->data) return;
    if (vis_tokens->ndim != 3 || pruned_tokens->ndim != 3) return;
    int B = vis_tokens->shape[0], N = vis_tokens->shape[1], D = vis_tokens->shape[2];
    int K = pruned_tokens->shape[1];
    if (B <= 0 || N <= 0 || D <= 0 || K <= 0 || K > N) return;
    if (keep_tokens > 0 && keep_tokens != K) return;
    if (pruned_tokens->shape[0] != B || pruned_tokens->shape[2] != D) return;
    int has_idx = (kept_indices && kept_indices->data && kept_indices->size >= (size_t)B * (size_t)K);

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    size_t in_bytes = vis_tokens->size * crt_dtype_bytes(vis_tokens->dtype);
    std::vector<uint8_t> h_in(in_bytes);
#if defined(__CUDACC__)
    if (ws.resident_dev_ptrs.count(vis_tokens->data)) {
        cudaMemcpy(h_in.data(), vis_tokens->data, in_bytes, cudaMemcpyDeviceToHost);
    } else
#endif
    {
        std::memcpy(h_in.data(), vis_tokens->data, in_bytes);
    }

    size_t out_bytes = pruned_tokens->size * crt_dtype_bytes(pruned_tokens->dtype);
    std::vector<uint8_t> h_out(out_bytes, 0);
    size_t idx_bytes = has_idx ? (kept_indices->size * crt_dtype_bytes(kept_indices->dtype)) : 0;
    std::vector<uint8_t> h_idx(idx_bytes, 0);

    std::vector<float> normed((size_t)N * (size_t)D);
    std::vector<float> norms((size_t)N);
    std::vector<float> max_sim((size_t)N);
    std::vector<uint8_t> chosen((size_t)N);
    std::vector<int> kept((size_t)K);

    auto update_sim = [&](int sel_idx) {
        const float* pv = normed.data() + (size_t)sel_idx * (size_t)D;
        for (int j = 0; j < N; ++j) {
            if (chosen[(size_t)j]) continue;
            const float* cv = normed.data() + (size_t)j * (size_t)D;
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += pv[d] * cv[d];
            if (s > max_sim[(size_t)j]) max_sim[(size_t)j] = s;
        }
    };

    for (int b = 0; b < B; ++b) {
        if (K == N) {
            for (int i = 0; i < N; ++i) kept[(size_t)i] = i;
        } else {
            std::fill(chosen.begin(), chosen.end(), 0);
            std::fill(max_sim.begin(), max_sim.end(), -2.0f);
            for (int i = 0; i < N; ++i) {
                size_t base = ((size_t)b * (size_t)N + (size_t)i) * (size_t)D;
                double sq = 0.0;
                for (int d = 0; d < D; ++d) {
                    double v = crt_read_as_double(h_in.data(), vis_tokens->dtype, base + (size_t)d);
                    normed[(size_t)i * (size_t)D + (size_t)d] = (float)v;
                    sq += v * v;
                }
                float l2 = (float)std::sqrt(sq);
                norms[(size_t)i] = l2;
                float inv = 1.0f / (l2 + 1e-8f);
                for (int d = 0; d < D; ++d) normed[(size_t)i * (size_t)D + (size_t)d] *= inv;
            }
            int P = num_pivots > 0 ? num_pivots : 4;
            if (P > K) P = K;
            int n_sel = 0;
            for (int m = 0; m < P; ++m) {
                int s0 = (m * N) / P;
                int s1 = ((m + 1) * N) / P;
                if (s1 <= s0) s1 = N;
                int best_i = -1;
                float best_n = -1.0f;
                for (int i = s0; i < s1; ++i) {
                    if (!chosen[(size_t)i] && norms[(size_t)i] > best_n) {
                        best_n = norms[(size_t)i];
                        best_i = i;
                    }
                }
                if (best_i >= 0) {
                    chosen[(size_t)best_i] = 1;
                    kept[(size_t)(n_sel++)] = best_i;
                    update_sim(best_i);
                }
            }
            if (n_sel == 0) {
                chosen[0] = 1;
                kept[(size_t)(n_sel++)] = 0;
                update_sim(0);
            }
            while (n_sel < K) {
                int best_j = -1;
                float min_s = 1e30f;
                for (int j = 0; j < N; ++j) {
                    if (chosen[(size_t)j]) continue;
                    float s = max_sim[(size_t)j];
                    if (best_j < 0 || s < min_s - 1e-6f ||
                        (std::fabs(s - min_s) <= 1e-6f && norms[(size_t)j] > norms[(size_t)best_j])) {
                        min_s = s;
                        best_j = j;
                    }
                }
                if (best_j < 0) break;
                chosen[(size_t)best_j] = 1;
                kept[(size_t)(n_sel++)] = best_j;
                update_sim(best_j);
            }
            std::sort(kept.begin(), kept.end());
        }

        for (int k = 0; k < K; ++k) {
            int src_i = kept[(size_t)k];
            if (has_idx) {
                crt_write_from_double(h_idx.data(), kept_indices->dtype, (size_t)b * (size_t)K + (size_t)k, (double)src_i);
            }
            size_t sb = ((size_t)b * (size_t)N + (size_t)src_i) * (size_t)D;
            size_t db = ((size_t)b * (size_t)K + (size_t)k) * (size_t)D;
            for (int d = 0; d < D; ++d) {
                double val = crt_read_as_double(h_in.data(), vis_tokens->dtype, sb + (size_t)d);
                crt_write_from_double(h_out.data(), pruned_tokens->dtype, db + (size_t)d, val);
            }
        }
    }

#if defined(__CUDACC__)
    if (ws.resident_dev_ptrs.count(pruned_tokens->data)) {
        cudaMemcpy(pruned_tokens->data, h_out.data(), out_bytes, cudaMemcpyHostToDevice);
    } else
#endif
    {
        std::memcpy(pruned_tokens->data, h_out.data(), out_bytes);
    }
    if (has_idx) {
#if defined(__CUDACC__)
        if (ws.resident_dev_ptrs.count(kept_indices->data)) {
            cudaMemcpy(kept_indices->data, h_idx.data(), idx_bytes, cudaMemcpyHostToDevice);
        } else
#endif
        {
            std::memcpy(kept_indices->data, h_idx.data(), idx_bytes);
        }
    }
}
