#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
static cudaStream_t crt_p18_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

CRT_HOST_DEVICE static inline double crt_p18_silu(double x) {
    if (isnan(x)) return NAN;
    if (x < -100.0) return 0.0;
    if (x > 100.0) return x;
    return x / (1.0 + exp(-x));
}

CRT_HOST_DEVICE static inline double crt_p18_sigmoid(double x) {
    if (isnan(x)) return NAN;
    return (x >= 0.0) ? (1.0 / (1.0 + exp(-x))) : (exp(x) / (1.0 + exp(x)));
}

CRT_HOST_DEVICE static inline double crt_p18_softplus(double x) {
    if (isnan(x)) return NAN;
    if (x > 30.0) return x;
    if (x < -40.0) return exp(x);
    return (x > 0.0 ? x : 0.0) + log1p(exp(-fabs(x)));
}

struct CrtGdnCfg {
    int B;
    int T;
    int C_qkv;
    int hk_cnt;
    int hv_cnt;
    int dk;
    int dv;
    int q_dim;
    int v_dim;
    int K;
    int st_len;
    int has_cb;
    int has_dtb;
    int has_pconv;
    int has_nconv;
    int has_pssm;
    int has_nssm;
    double eps;
    int dt_qkv;
    int dt_z;
    int dt_b;
    int dt_a;
    int dt_cw;
    int dt_cb;
    int dt_alog;
    int dt_dtb;
    int dt_nw;
    int dt_pconv;
    int dt_pssm;
    int dt_out;
    int dt_nconv;
    int dt_nssm;
};

CRT_HOST_DEVICE static void crt_eval_gdn_conv_bc(
    size_t bc, const CrtGdnCfg& cfg,
    const void* dqkv, const void* dcw, const void* dcb, const void* dpconv,
    double* dconv_act, void* dnconv
) {
    int b = (int)(bc / (size_t)cfg.C_qkv);
    int c = (int)(bc % (size_t)cfg.C_qkv);
    double hist[16];
    int eff_st = cfg.st_len <= 16 ? cfg.st_len : 16;
    size_t pc_base = bc * (size_t)cfg.st_len;
    for (int s = 0; s < eff_st; ++s) {
        hist[s] = cfg.has_pconv ? crt_read_as_double(dpconv, cfg.dt_pconv, pc_base + (size_t)s) : 0.0;
    }
    double cb_v = cfg.has_cb ? crt_read_as_double(dcb, cfg.dt_cb, (size_t)c) : 0.0;
    size_t w_base = (size_t)c * (size_t)cfg.K;
    for (int t = 0; t < cfg.T; ++t) {
        double acc = cb_v;
        for (int j = 0; j < cfg.K; ++j) {
            int p = t + j;
            double xv = 0.0;
            if (p < cfg.st_len) {
                if (p < eff_st) xv = hist[p];
                else if (cfg.has_pconv) xv = crt_read_as_double(dpconv, cfg.dt_pconv, pc_base + (size_t)p);
            } else {
                xv = crt_read_as_double(dqkv, cfg.dt_qkv, ((size_t)b * (size_t)cfg.T + (size_t)(p - cfg.st_len)) * (size_t)cfg.C_qkv + (size_t)c);
            }
            acc += xv * crt_read_as_double(dcw, cfg.dt_cw, w_base + (size_t)j);
        }
        dconv_act[((size_t)b * (size_t)cfg.T + (size_t)t) * (size_t)cfg.C_qkv + (size_t)c] = crt_p18_silu(acc);
    }
    if (cfg.has_nconv && dnconv) {
        for (int s = 0; s < cfg.st_len; ++s) {
            int p = cfg.T + s;
            double sv = 0.0;
            if (p < cfg.st_len) {
                if (p < eff_st) sv = hist[p];
                else if (cfg.has_pconv) sv = crt_read_as_double(dpconv, cfg.dt_pconv, pc_base + (size_t)p);
            } else {
                sv = crt_read_as_double(dqkv, cfg.dt_qkv, ((size_t)b * (size_t)cfg.T + (size_t)(p - cfg.st_len)) * (size_t)cfg.C_qkv + (size_t)c);
            }
            crt_write_from_double(dnconv, cfg.dt_nconv, pc_base + (size_t)s, sv);
        }
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_gdn_conv_kernel(
    size_t total_bc, CrtGdnCfg cfg,
    const void* dqkv, const void* dcw, const void* dcb, const void* dpconv,
    double* dconv_act, void* dnconv
) {
    size_t bc = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (bc < total_bc) {
        crt_eval_gdn_conv_bc(bc, cfg, dqkv, dcw, dcb, dpconv, dconv_act, dnconv);
    }
}

CRT_GLOBAL static void crt_gdn_recurrence_kernel(
    CrtGdnCfg cfg,
    const double* dconv_act,
    const void* dz, const void* dbg, const void* dag,
    const void* dalog, const void* ddtb, const void* dnw,
    const void* dpssm, double* dwork_ssm,
    void* dout, void* dnssm
) {
    size_t bhv = (size_t)blockIdx.x;
    if (bhv >= (size_t)cfg.B * (size_t)cfg.hv_cnt) return;
    int b = (int)(bhv / (size_t)cfg.hv_cnt);
    int hv = (int)(bhv % (size_t)cfg.hv_cnt);
    int group = cfg.hv_cnt / cfg.hk_cnt;
    int hk = hv / group;
    int tid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;

    size_t ssm_elems = (size_t)cfg.dk * (size_t)cfg.dv;
    size_t ssm_base = bhv * ssm_elems;
    double* S = dwork_ssm + ssm_base;
    for (size_t i = (size_t)tid; i < ssm_elems; i += (size_t)nthreads) {
        S[i] = cfg.has_pssm ? crt_read_as_double(dpssm, cfg.dt_pssm, ssm_base + i) : 0.0;
    }

    __shared__ double sm_q[256];
    __shared__ double sm_k[256];
    __shared__ double sm_red[256];
    __shared__ double sm_o[256];
    __shared__ double sm_scalars[4];

    if (tid == 0) {
        sm_scalars[0] = exp(crt_read_as_double(dalog, cfg.dt_alog, (size_t)hv));
        sm_scalars[1] = cfg.has_dtb ? crt_read_as_double(ddtb, cfg.dt_dtb, (size_t)hv) : 0.0;
    }
    __syncthreads();
    double exp_A = sm_scalars[0];
    double dtb_v = sm_scalars[1];
    double inv_sqrt_dk = 1.0 / sqrt((double)cfg.dk);

    for (int t = 0; t < cfg.T; ++t) {
        size_t bt_i = (size_t)b * (size_t)cfg.T + (size_t)t;
        const double* q_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(hk * cfg.dk);
        const double* k_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(cfg.q_dim + hk * cfg.dk);
        const double* v_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(2 * cfg.q_dim + hv * cfg.dv);

        double lq = 0.0, lk = 0.0;
        for (int d = tid; d < cfg.dk; d += nthreads) {
            lq += q_src[d] * q_src[d];
            lk += k_src[d] * k_src[d];
        }
        sm_red[tid] = lq;
        __syncthreads();
        for (int st = nthreads >> 1; st > 0; st >>= 1) {
            if (tid < st) sm_red[tid] += sm_red[tid + st];
            __syncthreads();
        }
        double sc_q = inv_sqrt_dk / sqrt(sm_red[0] + cfg.eps);

        sm_red[tid] = lk;
        __syncthreads();
        for (int st = nthreads >> 1; st > 0; st >>= 1) {
            if (tid < st) sm_red[tid] += sm_red[tid + st];
            __syncthreads();
        }
        double sc_k = 1.0 / sqrt(sm_red[0] + cfg.eps);

        if (cfg.dk <= 256) {
            for (int d = tid; d < cfg.dk; d += nthreads) {
                sm_q[d] = q_src[d] * sc_q;
                sm_k[d] = k_src[d] * sc_k;
            }
        }
        if (tid == 0) {
            size_t g_idx = bt_i * (size_t)cfg.hv_cnt + (size_t)hv;
            sm_scalars[2] = crt_p18_sigmoid(crt_read_as_double(dbg, cfg.dt_b, g_idx));
            double av = crt_read_as_double(dag, cfg.dt_a, g_idx) + dtb_v;
            sm_scalars[3] = exp(-exp_A * crt_p18_softplus(av));
        }
        __syncthreads();
        double beta = sm_scalars[2];
        double alpha = sm_scalars[3];

        double loc_osq = 0.0;
        for (int m = tid; m < cfg.dv; m += nthreads) {
            double kv_mem = 0.0;
            for (int d = 0; d < cfg.dk; ++d) {
                double kh_d = (cfg.dk <= 256) ? sm_k[d] : (k_src[d] * sc_k);
                size_t si = (size_t)d * (size_t)cfg.dv + (size_t)m;
                double sv = S[si] * alpha;
                S[si] = sv;
                kv_mem += sv * kh_d;
            }
            double delta_m = beta * (v_src[m] - kv_mem);
            double o_m = 0.0;
            for (int d = 0; d < cfg.dk; ++d) {
                double kh_d = (cfg.dk <= 256) ? sm_k[d] : (k_src[d] * sc_k);
                double qh_d = (cfg.dk <= 256) ? sm_q[d] : (q_src[d] * sc_q);
                size_t si = (size_t)d * (size_t)cfg.dv + (size_t)m;
                double sv = S[si] + kh_d * delta_m;
                S[si] = sv;
                o_m += sv * qh_d;
            }
            if (m < 256) sm_o[m] = o_m;
            loc_osq += o_m * o_m;
        }
        sm_red[tid] = loc_osq;
        __syncthreads();
        for (int st = nthreads >> 1; st > 0; st >>= 1) {
            if (tid < st) sm_red[tid] += sm_red[tid + st];
            __syncthreads();
        }
        double inv_rms = 1.0 / sqrt(sm_red[0] / (double)cfg.dv + cfg.eps);
        size_t out_base = bt_i * (size_t)cfg.v_dim + (size_t)(hv * cfg.dv);
        for (int m = tid; m < cfg.dv; m += nthreads) {
            double o_m = 0.0;
            if (m < 256) {
                o_m = sm_o[m];
            } else {
                for (int d = 0; d < cfg.dk; ++d) {
                    double qh_d = (cfg.dk <= 256) ? sm_q[d] : (q_src[d] * sc_q);
                    o_m += S[(size_t)d * (size_t)cfg.dv + (size_t)m] * qh_d;
                }
            }
            double nw = crt_read_as_double(dnw, cfg.dt_nw, (size_t)m);
            double zv = crt_read_as_double(dz, cfg.dt_z, out_base + (size_t)m);
            crt_write_from_double(dout, cfg.dt_out, out_base + (size_t)m, (o_m * inv_rms * nw) * crt_p18_silu(zv));
        }
        __syncthreads();
    }

    if (cfg.has_nssm && dnssm) {
        for (size_t i = (size_t)tid; i < ssm_elems; i += (size_t)nthreads) {
            crt_write_from_double(dnssm, cfg.dt_nssm, ssm_base + i, S[i]);
        }
    }
}
#endif

extern "C" {

int crt_gated_deltanet_scalar_seq_forward(
    const Tensor* qkv, const Tensor* z,
    const Tensor* b_gate, const Tensor* a_gate,
    const Tensor* conv_weight, const Tensor* conv_bias,
    const Tensor* A_log, const Tensor* dt_bias,
    const Tensor* norm_weight,
    const Tensor* past_conv_state, const Tensor* past_ssm_state,
    Tensor* output, Tensor* present_conv_state, Tensor* present_ssm_state,
    int num_k_heads, int num_v_heads,
    int head_k_dim, int head_v_dim,
    int conv_kernel, float rms_eps
) {
    if (!qkv || !z || !b_gate || !a_gate || !conv_weight || !A_log || !norm_weight || !output) return 0;
    if (!qkv->data || !z->data || !b_gate->data || !a_gate->data || !conv_weight->data || !A_log->data || !norm_weight->data || !output->data) return 0;
    if (qkv->ndim != 3 || z->ndim != 3 || b_gate->ndim != 3 || a_gate->ndim != 3) return 0;
    if (num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0 || head_k_dim <= 0 || head_v_dim <= 0) return 0;

    CrtGdnCfg cfg{};
    cfg.B = qkv->shape[0];
    cfg.T = qkv->shape[1];
    cfg.C_qkv = qkv->shape[2];
    cfg.hk_cnt = num_k_heads;
    cfg.hv_cnt = num_v_heads;
    cfg.dk = head_k_dim;
    cfg.dv = head_v_dim;
    cfg.q_dim = num_k_heads * head_k_dim;
    cfg.v_dim = num_v_heads * head_v_dim;
    if (cfg.B <= 0 || cfg.T <= 0 || cfg.C_qkv != (2 * cfg.q_dim + cfg.v_dim)) return 0;
    if (z->shape[0] != cfg.B || z->shape[1] != cfg.T || z->shape[2] != cfg.v_dim) return 0;
    if (b_gate->shape[0] != cfg.B || b_gate->shape[1] != cfg.T || b_gate->shape[2] != cfg.hv_cnt) return 0;
    if (a_gate->shape[0] != cfg.B || a_gate->shape[1] != cfg.T || a_gate->shape[2] != cfg.hv_cnt) return 0;
    if ((int)A_log->size < cfg.hv_cnt || (int)norm_weight->size < cfg.dv) return 0;

    cfg.K = conv_kernel > 0 ? conv_kernel : (conv_weight->ndim >= 1 ? conv_weight->shape[conv_weight->ndim - 1] : 0);
    if (cfg.K <= 0 || (int)conv_weight->size < cfg.C_qkv * cfg.K) return 0;
    cfg.st_len = (cfg.K > 1) ? (cfg.K - 1) : 0;
    cfg.has_cb = (conv_bias && conv_bias->data && (int)conv_bias->size >= cfg.C_qkv) ? 1 : 0;
    cfg.has_dtb = (dt_bias && dt_bias->data && (int)dt_bias->size >= cfg.hv_cnt) ? 1 : 0;
    cfg.has_pconv = (cfg.st_len > 0 && past_conv_state && past_conv_state->data &&
                     (int)past_conv_state->size >= cfg.B * cfg.C_qkv * cfg.st_len) ? 1 : 0;
    cfg.has_nconv = (cfg.st_len > 0 && present_conv_state && present_conv_state->data &&
                     (int)present_conv_state->size >= cfg.B * cfg.C_qkv * cfg.st_len) ? 1 : 0;
    size_t ssm_head_elems = (size_t)cfg.dk * (size_t)cfg.dv;
    size_t ssm_tot_elems = (size_t)cfg.B * (size_t)cfg.hv_cnt * ssm_head_elems;
    cfg.has_pssm = (past_ssm_state && past_ssm_state->data && past_ssm_state->size >= ssm_tot_elems) ? 1 : 0;
    cfg.has_nssm = (present_ssm_state && present_ssm_state->data && present_ssm_state->size >= ssm_tot_elems) ? 1 : 0;
    cfg.eps = (double)rms_eps;

    cfg.dt_qkv = (int)qkv->dtype;
    cfg.dt_z = (int)z->dtype;
    cfg.dt_b = (int)b_gate->dtype;
    cfg.dt_a = (int)a_gate->dtype;
    cfg.dt_cw = (int)conv_weight->dtype;
    cfg.dt_cb = cfg.has_cb ? (int)conv_bias->dtype : 0;
    cfg.dt_alog = (int)A_log->dtype;
    cfg.dt_dtb = cfg.has_dtb ? (int)dt_bias->dtype : 0;
    cfg.dt_nw = (int)norm_weight->dtype;
    cfg.dt_pconv = cfg.has_pconv ? (int)past_conv_state->dtype : 0;
    cfg.dt_pssm = cfg.has_pssm ? (int)past_ssm_state->dtype : 0;
    cfg.dt_out = (int)output->dtype;
    cfg.dt_nconv = cfg.has_nconv ? (int)present_conv_state->dtype : 0;
    cfg.dt_nssm = cfg.has_nssm ? (int)present_ssm_state->dtype : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dqkv = crt_upload_input(0, qkv);
    const void* dz = crt_upload_input(1, z);
    const void* dbg = crt_upload_input(2, b_gate);
    const void* dag = crt_upload_input(3, a_gate);
    const void* dcw = crt_upload_input(4, conv_weight);
    const void* dcb = cfg.has_cb ? crt_upload_input(5, conv_bias) : nullptr;
    const void* dalog = crt_upload_input(6, A_log);
    const void* ddtb = cfg.has_dtb ? crt_upload_input(7, dt_bias) : nullptr;
    const void* dnw = crt_upload_input(8, norm_weight);
    const void* dpconv = cfg.has_pconv ? crt_upload_input(9, past_conv_state) : nullptr;
    const void* dpssm = cfg.has_pssm ? crt_upload_input(10, past_ssm_state) : nullptr;

    void* dout = crt_prepare_output(11, output);
    void* dnconv = nullptr;
    if (cfg.has_nconv) {
        dnconv = (cfg.has_pconv && present_conv_state->data == past_conv_state->data)
            ? const_cast<void*>(dpconv)
            : crt_prepare_output(12, present_conv_state);
    }
    void* dnssm = nullptr;
    if (cfg.has_nssm) {
        dnssm = (cfg.has_pssm && present_ssm_state->data == past_ssm_state->data)
            ? const_cast<void*>(dpssm)
            : crt_prepare_output(13, present_ssm_state);
    }

    size_t conv_act_bytes = (size_t)cfg.B * (size_t)cfg.T * (size_t)cfg.C_qkv * sizeof(double);
    double* dconv_act = (double*)crt_acquire_scratch(14, conv_act_bytes > 64U ? conv_act_bytes : 64U);
    size_t work_ssm_bytes = ssm_tot_elems * sizeof(double);
    double* dwork_ssm = (double*)crt_acquire_scratch(15, work_ssm_bytes > 64U ? work_ssm_bytes : 64U);
    if (!dqkv || !dz || !dbg || !dag || !dcw || !dalog || !dnw || !dout || !dconv_act || !dwork_ssm) return 0;

    size_t total_bc = (size_t)cfg.B * (size_t)cfg.C_qkv;
#if defined(__CUDACC__)
    cudaStream_t st = crt_p18_stream(ws);
    (void)cudaGetLastError();
    int c_threads = 256;
    int c_blocks = (int)((total_bc + (size_t)c_threads - 1) / (size_t)c_threads);
    crt_gdn_conv_kernel<<<c_blocks, c_threads, 0, st>>>(total_bc, cfg, dqkv, dcw, dcb, dpconv, dconv_act, dnconv);
    if (cudaGetLastError() != cudaSuccess) return 0;

    int r_threads = 128;
    if (cfg.dv <= 32) r_threads = 32;
    else if (cfg.dv <= 64) r_threads = 64;
    else if (cfg.dv > 128) r_threads = 256;
    int r_blocks = cfg.B * cfg.hv_cnt;
    crt_gdn_recurrence_kernel<<<r_blocks, r_threads, 0, st>>>(
        cfg, dconv_act, dz, dbg, dag, dalog, ddtb, dnw, dpssm, dwork_ssm, dout, dnssm
    );
    if (cudaGetLastError() != cudaSuccess) return 0;
#else
    for (size_t bc = 0; bc < total_bc; ++bc) {
        crt_eval_gdn_conv_bc(bc, cfg, dqkv, dcw, dcb, dpconv, dconv_act, dnconv);
    }
    int group = cfg.hv_cnt / cfg.hk_cnt;
    double inv_sqrt_dk = 1.0 / sqrt((double)cfg.dk);
    std::vector<double> q_norm((size_t)cfg.dk), k_norm((size_t)cfg.dk), o_vec((size_t)cfg.dv);
    for (int b = 0; b < cfg.B; ++b) {
        for (int hv = 0; hv < cfg.hv_cnt; ++hv) {
            size_t bhv = (size_t)b * (size_t)cfg.hv_cnt + (size_t)hv;
            int hk = hv / group;
            size_t ssm_base = bhv * ssm_head_elems;
            double* S = dwork_ssm + ssm_base;
            for (size_t i = 0; i < ssm_head_elems; ++i) {
                S[i] = cfg.has_pssm ? crt_read_as_double(dpssm, cfg.dt_pssm, ssm_base + i) : 0.0;
            }
            double exp_A = exp(crt_read_as_double(dalog, cfg.dt_alog, (size_t)hv));
            double dtb_v = cfg.has_dtb ? crt_read_as_double(ddtb, cfg.dt_dtb, (size_t)hv) : 0.0;
            for (int t = 0; t < cfg.T; ++t) {
                size_t bt_i = (size_t)b * (size_t)cfg.T + (size_t)t;
                const double* q_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(hk * cfg.dk);
                const double* k_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(cfg.q_dim + hk * cfg.dk);
                const double* v_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(2 * cfg.q_dim + hv * cfg.dv);
                double sq_q = 0.0, sq_k = 0.0;
                for (int d = 0; d < cfg.dk; ++d) {
                    sq_q += q_src[d] * q_src[d];
                    sq_k += k_src[d] * k_src[d];
                }
                double sc_q = inv_sqrt_dk / sqrt(sq_q + cfg.eps);
                double sc_k = 1.0 / sqrt(sq_k + cfg.eps);
                for (int d = 0; d < cfg.dk; ++d) {
                    q_norm[(size_t)d] = q_src[d] * sc_q;
                    k_norm[(size_t)d] = k_src[d] * sc_k;
                }
                size_t g_idx = bt_i * (size_t)cfg.hv_cnt + (size_t)hv;
                double beta = crt_p18_sigmoid(crt_read_as_double(dbg, cfg.dt_b, g_idx));
                double av = crt_read_as_double(dag, cfg.dt_a, g_idx) + dtb_v;
                double alpha = exp(-exp_A * crt_p18_softplus(av));
                for (int m = 0; m < cfg.dv; ++m) {
                    double kv_mem = 0.0;
                    for (int d = 0; d < cfg.dk; ++d) {
                        size_t si = (size_t)d * (size_t)cfg.dv + (size_t)m;
                        double sv = S[si] * alpha;
                        S[si] = sv;
                        kv_mem += sv * k_norm[(size_t)d];
                    }
                    double delta_m = beta * (v_src[m] - kv_mem);
                    double o_m = 0.0;
                    for (int d = 0; d < cfg.dk; ++d) {
                        size_t si = (size_t)d * (size_t)cfg.dv + (size_t)m;
                        double sv = S[si] + k_norm[(size_t)d] * delta_m;
                        S[si] = sv;
                        o_m += sv * q_norm[(size_t)d];
                    }
                    o_vec[(size_t)m] = o_m;
                }
                double rms_sq = 0.0;
                for (int m = 0; m < cfg.dv; ++m) rms_sq += o_vec[(size_t)m] * o_vec[(size_t)m];
                double inv_rms = 1.0 / sqrt(rms_sq / (double)cfg.dv + cfg.eps);
                size_t out_base = bt_i * (size_t)cfg.v_dim + (size_t)(hv * cfg.dv);
                for (int m = 0; m < cfg.dv; ++m) {
                    double nw = crt_read_as_double(dnw, cfg.dt_nw, (size_t)m);
                    double zv = crt_read_as_double(dz, cfg.dt_z, out_base + (size_t)m);
                    crt_write_from_double(dout, cfg.dt_out, out_base + (size_t)m, (o_vec[(size_t)m] * inv_rms * nw) * crt_p18_silu(zv));
                }
            }
            if (cfg.has_nssm && dnssm) {
                for (size_t i = 0; i < ssm_head_elems; ++i) {
                    crt_write_from_double(dnssm, cfg.dt_nssm, ssm_base + i, S[i]);
                }
            }
        }
    }
#endif
    crt_download_output(output, dout);
    if (cfg.has_nconv && dnconv && (!cfg.has_pconv || present_conv_state->data != past_conv_state->data)) {
        crt_download_output(present_conv_state, dnconv);
    } else if (cfg.has_nconv && dnconv && ws.resident_dev_ptrs.find(dnconv) == ws.resident_dev_ptrs.end()) {
        crt_download_output(present_conv_state, dnconv);
    }
    if (cfg.has_nssm && dnssm && (!cfg.has_pssm || present_ssm_state->data != past_ssm_state->data)) {
        crt_download_output(present_ssm_state, dnssm);
    } else if (cfg.has_nssm && dnssm && ws.resident_dev_ptrs.find(dnssm) == ws.resident_dev_ptrs.end()) {
        crt_download_output(present_ssm_state, dnssm);
    }
    return 1;
}


void gated_deltanet_forward(
    const Tensor* qkv, const Tensor* z,
    const Tensor* b_gate, const Tensor* a_gate,
    const Tensor* conv_weight, const Tensor* conv_bias,
    const Tensor* A_log, const Tensor* dt_bias,
    const Tensor* norm_weight,
    const Tensor* past_conv_state, const Tensor* past_ssm_state,
    Tensor* output, Tensor* present_conv_state, Tensor* present_ssm_state,
    int num_k_heads, int num_v_heads,
    int head_k_dim, int head_v_dim,
    int conv_kernel, float rms_eps
) {
    gated_deltanet_chunk_wy_forward(
        qkv, z, b_gate, a_gate, conv_weight, conv_bias, A_log, dt_bias, norm_weight,
        past_conv_state, past_ssm_state, output, present_conv_state, present_ssm_state,
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel, rms_eps,
        0, GDN_TC_MODE_AUTO
    );
}
}
