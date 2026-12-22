#include <thread>
#include "../tensor_ops/internal/otlora_format.h"
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "cuda_runtime_internal.cuh"
#include "../tensor_ops/internal/otplan_format.h"
#include "../tensor_ops/internal/otplan_dyn_shape.h"
#include <memory>
#include <utility>
#include "../tensor_ops/internal/otplan_exec_helpers.h"

const int32_t* g_crt_active_dev_seq_cursor = nullptr;

#if defined(__CUDACC__)
static cudaStream_t crt_arch_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

CRT_HOST_DEVICE static inline double crt_silu_d(double x) {
    if (isnan(x)) return NAN;
    if (x < -100.0) return 0.0;
    if (x > 100.0) return x;
    return x / (1.0 + exp(-x));
}

CRT_HOST_DEVICE static inline double crt_softplus_d(double x) {
    if (isnan(x)) return NAN;
    if (x > 30.0) return x;
    if (x < -40.0) return exp(x);
    return (x > 0.0 ? x : 0.0) + log1p(exp(-fabs(x)));
}

CRT_HOST_DEVICE static inline size_t crt_rope_idx(int rank, int b, int h, int s, int d, int heads, int seq, int hsz) {
    if (rank == 4) {
        return (((size_t)b * (size_t)heads + (size_t)h) * (size_t)seq + (size_t)s) * (size_t)hsz + (size_t)d;
    }
    return (((size_t)b * (size_t)seq + (size_t)s) * (size_t)heads + (size_t)h) * (size_t)hsz + (size_t)d;
}

struct CrtRopeCfg {
    int rank;
    int B;
    int H;
    int S;
    int D;
    int rot_dim;
    int rot_half;
    int interleaved;
    int dt_in;
    int dt_cos;
    int dt_sin;
    int dt_pos;
    int dt_out;
    int has_pos;
    CrtShapeArr cos_s;
    CrtShapeArr pos_s;
    size_t cos_total;
    size_t pos_total;
};

CRT_HOST_DEVICE static void crt_eval_rope_head(
    size_t tid, const CrtRopeCfg& cfg,
    const void* din, const void* dcos, const void* dsin, const void* dpos, void* dout
) {
    int s = (int)(tid % (size_t)cfg.S);
    size_t rem = tid / (size_t)cfg.S;
    int h = (int)(rem % (size_t)cfg.H);
    int b = (int)(rem / (size_t)cfg.H);

    size_t h_base = crt_rope_idx(cfg.rank, b, h, s, 0, cfg.H, cfg.S, cfg.D);
    for (int d = cfg.rot_dim; d < cfg.D; ++d) {
        crt_write_from_double(dout, cfg.dt_out, h_base + (size_t)d, crt_read_as_double(din, cfg.dt_in, h_base + (size_t)d));
    }

    int64_t pos = s;
    if (cfg.has_pos && dpos && cfg.pos_total > 0) {
        size_t p_idx = 0;
        if (cfg.pos_total == 1) p_idx = 0;
        else if (cfg.pos_s.ndim == 1) p_idx = (size_t)s;
        else if (cfg.pos_s.ndim == 2) {
            int pb = (cfg.pos_s.dims[0] == 1) ? 0 : b;
            int ps = (cfg.pos_s.dims[1] == 1) ? 0 : s;
            p_idx = (size_t)pb * (size_t)cfg.pos_s.dims[1] + (size_t)ps;
        } else {
            p_idx = (size_t)b * (size_t)cfg.S + (size_t)s;
        }
        if (p_idx >= cfg.pos_total) return;
        pos = crt_read_as_int64(dpos, cfg.dt_pos, p_idx);
        if (pos < 0) return;
    }

    int last_d = cfg.cos_s.dims[cfg.cos_s.ndim - 1];
    size_t c_base = 0;
    if (cfg.cos_s.ndim == 2) {
        if (pos >= cfg.cos_s.dims[0]) return;
        c_base = (size_t)pos * (size_t)last_d;
    } else {
        int cb = (cfg.cos_s.dims[0] == 1) ? 0 : b;
        if (pos >= cfg.cos_s.dims[1]) return;
        c_base = ((size_t)cb * (size_t)cfg.cos_s.dims[1] + (size_t)pos) * (size_t)last_d;
    }
    if (c_base + (size_t)cfg.rot_half > cfg.cos_total) return;

    for (int p = 0; p < cfg.rot_half; ++p) {
        int r_dim = cfg.interleaved ? (2 * p) : p;
        int i_dim = cfg.interleaved ? (2 * p + 1) : (p + cfg.rot_half);
        double x1 = crt_read_as_double(din, cfg.dt_in, h_base + (size_t)r_dim);
        double x2 = crt_read_as_double(din, cfg.dt_in, h_base + (size_t)i_dim);
        double cv = crt_read_as_double(dcos, cfg.dt_cos, c_base + (size_t)p);
        double sv = crt_read_as_double(dsin, cfg.dt_sin, c_base + (size_t)p);
        crt_write_from_double(dout, cfg.dt_out, h_base + (size_t)r_dim, cv * x1 - sv * x2);
        crt_write_from_double(dout, cfg.dt_out, h_base + (size_t)i_dim, sv * x1 + cv * x2);
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_rope_kernel(
    size_t total_heads, CrtRopeCfg cfg,
    const void* din, const void* dcos, const void* dsin, const void* dpos, void* dout
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= total_heads) return;
    crt_eval_rope_head(tid, cfg, din, dcos, dsin, dpos, dout);
}
#endif

struct CrtCausalConvCfg {
    int B;
    int C;
    int L;
    int K;
    int state_len;
    int act_mode;
    int has_bias;
    int has_past;
    int has_pres;
    int dt_in;
    int dt_w;
    int dt_b;
    int dt_past;
    int dt_out;
    int dt_pres;
};

CRT_HOST_DEVICE static void crt_eval_causal_conv_bc(
    size_t tid, const CrtCausalConvCfg& cfg,
    const void* din, const void* dw, const void* db, const void* dpast,
    void* dout, void* dpres
) {
    int c = (int)(tid % (size_t)cfg.C);
    int b = (int)(tid / (size_t)cfg.C);
    double b_val = cfg.has_bias ? crt_read_as_double(db, cfg.dt_b, (size_t)c) : 0.0;
    size_t w_base = (size_t)c * (size_t)cfg.K;
    size_t in_base = ((size_t)b * (size_t)cfg.C + (size_t)c) * (size_t)cfg.L;
    size_t past_base = ((size_t)b * (size_t)cfg.C + (size_t)c) * (size_t)cfg.state_len;

    for (int t = 0; t < cfg.L; ++t) {
        double acc = b_val;
        for (int j = 0; j < cfg.K; ++j) {
            int pad_pos = t + j;
            double xv = 0.0;
            if (pad_pos < cfg.state_len) {
                if (cfg.has_past) xv = crt_read_as_double(dpast, cfg.dt_past, past_base + (size_t)pad_pos);
            } else {
                xv = crt_read_as_double(din, cfg.dt_in, in_base + (size_t)(pad_pos - cfg.state_len));
            }
            acc += xv * crt_read_as_double(dw, cfg.dt_w, w_base + (size_t)j);
        }
        double yv = (cfg.act_mode == 1) ? crt_silu_d(acc) : acc;
        crt_write_from_double(dout, cfg.dt_out, in_base + (size_t)t, yv);
    }

    if (cfg.has_pres && dpres) {
        for (int s = 0; s < cfg.state_len; ++s) {
            int pad_pos = cfg.L + s;
            double sv = 0.0;
            if (pad_pos < cfg.state_len) {
                if (cfg.has_past) sv = crt_read_as_double(dpast, cfg.dt_past, past_base + (size_t)pad_pos);
            } else {
                sv = crt_read_as_double(din, cfg.dt_in, in_base + (size_t)(pad_pos - cfg.state_len));
            }
            crt_write_from_double(dpres, cfg.dt_pres, past_base + (size_t)s, sv);
        }
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_causal_conv_kernel(
    size_t total_bc, CrtCausalConvCfg cfg,
    const void* din, const void* dw, const void* db, const void* dpast,
    void* dout, void* dpres
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= total_bc) return;
    crt_eval_causal_conv_bc(tid, cfg, din, dw, db, dpast, dout, dpres);
}
#endif

struct CrtFlashCfg {
    int rank;
    int B;
    int q_heads;
    int kv_heads;
    int q_seq;
    int past_seq;
    int cur_seq;
    int total_seq;
    int seq_stride;
    int past_stride;
    int head_dim;
    int v_dim;
    int is_causal;
    int window_size;
    int has_bias;
    int has_eff_k;
    int has_eff_v;
    double scale;
    double softcap;
    int dt_q;
    int dt_k;
    int dt_v;
    int dt_pk;
    int dt_pv;
    int dt_ek;
    int dt_ev;
    int dt_bias;
    int dt_y;
    CrtShapeArr bias_s;
    size_t bias_total;
    const int32_t* dev_cursor;
};

CRT_HOST_DEVICE static double crt_flash_bias(
    const CrtFlashCfg& cfg, const void* dbias, int b, int qh, int qi, int ki
) {
    if (!cfg.has_bias || !dbias || cfg.bias_total == 0) return 0.0;
    size_t idx = 0;
    if (cfg.bias_s.ndim == 2) {
        int r0 = (cfg.bias_s.dims[0] == 1) ? 0 : qi;
        int r1 = (cfg.bias_s.dims[1] == 1) ? 0 : ki;
        idx = (size_t)r0 * (size_t)cfg.bias_s.dims[1] + (size_t)r1;
    } else if (cfg.bias_s.ndim == 3) {
        int d0 = cfg.bias_s.dims[0];
        int c0 = (d0 == 1) ? 0 : ((d0 == cfg.q_heads) ? qh : b);
        int c1 = (cfg.bias_s.dims[1] == 1) ? 0 : qi;
        int c2 = (cfg.bias_s.dims[2] == 1) ? 0 : ki;
        idx = ((size_t)c0 * (size_t)cfg.bias_s.dims[1] + (size_t)c1) * (size_t)cfg.bias_s.dims[2] + (size_t)c2;
    } else if (cfg.bias_s.ndim >= 4) {
        int cb = (cfg.bias_s.dims[0] == 1) ? 0 : b;
        int ch = (cfg.bias_s.dims[1] == 1) ? 0 : qh;
        int cq = (cfg.bias_s.dims[2] == 1) ? 0 : qi;
        int ck = (cfg.bias_s.dims[3] == 1) ? 0 : ki;
        idx = (((size_t)cb * (size_t)cfg.bias_s.dims[1] + (size_t)ch) * (size_t)cfg.bias_s.dims[2] + (size_t)cq) * (size_t)cfg.bias_s.dims[3] + (size_t)ck;
    }
    if (idx >= cfg.bias_total) return 0.0;
    if (cfg.dt_bias == DTYPE_BOOL) return crt_read_as_int64(dbias, cfg.dt_bias, idx) ? 0.0 : -INFINITY;
    return crt_read_as_double(dbias, cfg.dt_bias, idx);
}

CRT_HOST_DEVICE static void crt_eval_flash_row(
    size_t tid, const CrtFlashCfg& cfg,
    const void* dq, const void* dk, const void* dv, const void* dbias,
    const void* dpk, const void* dpv, const void* dek, const void* dev, void* dy
) {
    int qi = (int)(tid % (size_t)cfg.q_seq);
    size_t rem = tid / (size_t)cfg.q_seq;
    int qh = (int)(rem % (size_t)cfg.q_heads);
    int b = (int)(rem / (size_t)cfg.q_heads);
    int kh = qh / (cfg.q_heads / cfg.kv_heads);

    size_t q_off = crt_rope_idx(cfg.rank, b, qh, qi, 0, cfg.q_heads, cfg.q_seq, cfg.head_dim);
    size_t y_off = crt_rope_idx(cfg.rank, b, qh, qi, 0, cfg.q_heads, cfg.q_seq, cfg.v_dim);

    double o_acc[256];
    int vd = cfg.v_dim <= 256 ? cfg.v_dim : 256;
    for (int d = 0; d < vd; ++d) o_acc[d] = 0.0;

    int eff_past = cfg.dev_cursor ? cfg.dev_cursor[0] : cfg.past_seq;
    int eff_tot_seq = cfg.dev_cursor ? (eff_past + cfg.cur_seq) : cfg.total_seq;
    int pos = eff_past + qi;
    double m_cur = -INFINITY;
    double l_cur = 0.0;

    for (int k_blk = 0; k_blk < eff_tot_seq; k_blk += 32) {
        if (cfg.is_causal && k_blk > pos) break;
        int k_end = (k_blk + 32 <= eff_tot_seq) ? (k_blk + 32) : eff_tot_seq;
        if (cfg.window_size >= 0 && (k_end - 1) < (pos - cfg.window_size)) continue;

        int ks = (cfg.window_size >= 0 && (pos - cfg.window_size) > k_blk) ? (pos - cfg.window_size) : k_blk;
        int ke = (cfg.is_causal && (pos + 1) < k_end) ? (pos + 1) : k_end;
        if (ks >= ke) continue;

        double tile_s[32];
        double m_tile = -INFINITY;
        for (int ki = ks; ki < ke; ++ki) {
            double dot = 0.0;
            for (int d = 0; d < cfg.head_dim; ++d) {
                double qv = crt_read_as_double(dq, cfg.dt_q, q_off + (size_t)d);
                double kv = 0.0;
                if (cfg.has_eff_k) {
                    size_t koff = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)cfg.head_dim + (size_t)d;
                    kv = crt_read_as_double(dek, cfg.dt_ek, koff);
                } else if (ki < eff_past) {
                    size_t koff = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)cfg.head_dim + (size_t)d;
                    kv = crt_read_as_double(dpk, cfg.dt_pk, koff);
                } else {
                    size_t koff = crt_rope_idx(cfg.rank, b, kh, ki - eff_past, d, cfg.kv_heads, cfg.cur_seq, cfg.head_dim);
                    kv = crt_read_as_double(dk, cfg.dt_k, koff);
                }
                dot += qv * kv;
            }
            double sv = dot * cfg.scale;
            if (cfg.softcap > 0.0) sv = cfg.softcap * tanh(sv / cfg.softcap);
            if (cfg.has_bias) sv += crt_flash_bias(cfg, dbias, b, qh, qi, ki);
            tile_s[ki - ks] = sv;
            if (sv > m_tile) m_tile = sv;
        }
        if (!isfinite(m_tile) && m_tile < 0.0) continue;
        double m_new = (m_cur > m_tile) ? m_cur : m_tile;
        double alpha = (m_cur == -INFINITY) ? 0.0 : exp(m_cur - m_new);
        l_cur *= alpha;
        for (int d = 0; d < vd; ++d) o_acc[d] *= alpha;

        for (int ki = ks; ki < ke; ++ki) {
            double sv = tile_s[ki - ks];
            if (sv == -INFINITY) continue;
            double p = exp(sv - m_new);
            l_cur += p;
            for (int d = 0; d < vd; ++d) {
                double vv = 0.0;
                if (cfg.has_eff_v) {
                    size_t voff = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)cfg.v_dim + (size_t)d;
                    vv = crt_read_as_double(dev, cfg.dt_ev, voff);
                } else if (ki < eff_past) {
                    size_t voff = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)cfg.v_dim + (size_t)d;
                    vv = crt_read_as_double(dpv, cfg.dt_pv, voff);
                } else {
                    size_t voff = crt_rope_idx(cfg.rank, b, kh, ki - eff_past, d, cfg.kv_heads, cfg.cur_seq, cfg.v_dim);
                    vv = crt_read_as_double(dv, cfg.dt_v, voff);
                }
                o_acc[d] += p * vv;
            }
        }
        m_cur = m_new;
    }

    double inv_l = (l_cur > 0.0) ? (1.0 / l_cur) : 0.0;
    for (int d = 0; d < vd; ++d) {
        crt_write_from_double(dy, cfg.dt_y, y_off + (size_t)d, o_acc[d] * inv_l);
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_flash_attn_kernel(
    size_t total_rows, CrtFlashCfg cfg,
    const void* dq, const void* dk, const void* dv, const void* dbias,
    const void* dpk, const void* dpv, const void* dek, const void* dev, void* dy
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= total_rows) return;
    crt_eval_flash_row(tid, cfg, dq, dk, dv, dbias, dpk, dpv, dek, dev, dy);
}
#endif

struct CrtMambaCfg {
    int B;
    int D;
    int L;
    int N;
    int G;
    int bc_ndim;
    int softplus;
    int channel_last;
    int has_d;
    int has_z;
    int has_db;
    int has_past;
    int has_pres;
    int dt_u;
    int dt_dt;
    int dt_a;
    int dt_b;
    int dt_c;
    int dt_d;
    int dt_z;
    int dt_db;
    int dt_past;
    int dt_out;
    int dt_pres;
};

CRT_HOST_DEVICE static void crt_eval_mamba_bd(
    size_t tid, const CrtMambaCfg& cfg,
    const void* du, const void* ddt, const void* da, const void* db, const void* dc,
    const void* dd, const void* dz, const void* ddb, const void* dpast,
    void* dout, void* dpres
) {
    int d = (int)(tid % (size_t)cfg.D);
    int b = (int)(tid / (size_t)cfg.D);
    int gw = cfg.D / cfg.G;
    int g = d / gw;
    int N = cfg.N <= 256 ? cfg.N : 256;

    double h[256];
    size_t st_base = ((size_t)b * (size_t)cfg.D + (size_t)d) * (size_t)cfg.N;
    for (int n = 0; n < N; ++n) {
        h[n] = cfg.has_past ? crt_read_as_double(dpast, cfg.dt_past, st_base + (size_t)n) : 0.0;
    }

    double d_val = cfg.has_d ? crt_read_as_double(dd, cfg.dt_d, (size_t)d) : 0.0;
    double db_val = cfg.has_db ? crt_read_as_double(ddb, cfg.dt_db, (size_t)d) : 0.0;
    size_t a_base = (size_t)d * (size_t)cfg.N;

    for (int t = 0; t < cfg.L; ++t) {
        size_t io_idx = cfg.channel_last
            ? (((size_t)b * (size_t)cfg.L + (size_t)t) * (size_t)cfg.D + (size_t)d)
            : (((size_t)b * (size_t)cfg.D + (size_t)d) * (size_t)cfg.L + (size_t)t);
        double u_t = crt_read_as_double(du, cfg.dt_u, io_idx);
        double dt_raw = crt_read_as_double(ddt, cfg.dt_dt, io_idx) + db_val;
        double dt_t = cfg.softplus ? crt_softplus_d(dt_raw) : dt_raw;
        double dt_u = dt_t * u_t;
        double y_acc = d_val * u_t;

        for (int n = 0; n < N; ++n) {
            size_t bc_idx = 0;
            if (cfg.bc_ndim == 3) {
                bc_idx = cfg.channel_last
                    ? (((size_t)b * (size_t)cfg.L + (size_t)t) * (size_t)cfg.N + (size_t)n)
                    : (((size_t)b * (size_t)cfg.N + (size_t)n) * (size_t)cfg.L + (size_t)t);
            } else {
                bc_idx = cfg.channel_last
                    ? ((((size_t)b * (size_t)cfg.L + (size_t)t) * (size_t)cfg.G + (size_t)g) * (size_t)cfg.N + (size_t)n)
                    : ((((size_t)b * (size_t)cfg.G + (size_t)g) * (size_t)cfg.N + (size_t)n) * (size_t)cfg.L + (size_t)t);
            }
            double av = crt_read_as_double(da, cfg.dt_a, a_base + (size_t)n);
            double bv = crt_read_as_double(db, cfg.dt_b, bc_idx);
            double cv = crt_read_as_double(dc, cfg.dt_c, bc_idx);
            h[n] = exp(dt_t * av) * h[n] + dt_u * bv;
            y_acc += h[n] * cv;
        }

        if (cfg.has_z) {
            y_acc *= crt_silu_d(crt_read_as_double(dz, cfg.dt_z, io_idx));
        }
        crt_write_from_double(dout, cfg.dt_out, io_idx, y_acc);
    }

    if (cfg.has_pres && dpres) {
        for (int n = 0; n < N; ++n) {
            crt_write_from_double(dpres, cfg.dt_pres, st_base + (size_t)n, h[n]);
        }
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_mamba_ssm_kernel(
    size_t total_bd, CrtMambaCfg cfg,
    const void* du, const void* ddt, const void* da, const void* db, const void* dc,
    const void* dd, const void* dz, const void* ddb, const void* dpast,
    void* dout, void* dpres
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= total_bd) return;
    crt_eval_mamba_bd(tid, cfg, du, ddt, da, db, dc, dd, dz, ddb, dpast, dout, dpres);
}
#endif

struct CrtKvWriteStridedCfg {
    int rank, B, kv_heads, past_seq, cur_seq, seq_stride, past_stride, dim;
    int dt_past, dt_cur, dt_pres, in_place;
    const int32_t* dev_cursor;
};

CRT_HOST_DEVICE static void crt_eval_kv_write_strided(
    size_t tid, const CrtKvWriteStridedCfg& cfg,
    const void* dpast, const void* dcur, void* dpres
) {
    int d = (int)(tid % (size_t)cfg.dim);
    size_t rem = tid / (size_t)cfg.dim;
    int eff_past = (cfg.in_place && cfg.dev_cursor) ? cfg.dev_cursor[0] : cfg.past_seq;
    int span_seq = cfg.in_place ? cfg.cur_seq : (eff_past + cfg.cur_seq);
    int s_rel = (int)(rem % (size_t)span_seq);
    rem /= (size_t)span_seq;
    int kh = (int)(rem % (size_t)cfg.kv_heads);
    int b = (int)(rem / (size_t)cfg.kv_heads);

    int t_abs = cfg.in_place ? (eff_past + s_rel) : s_rel;
    size_t dst_idx = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)t_abs) * (size_t)cfg.dim + (size_t)d;
    if (t_abs < eff_past) {
        if (dpast) {
            size_t src_p = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)t_abs) * (size_t)cfg.dim + (size_t)d;
            crt_write_from_double(dpres, cfg.dt_pres, dst_idx, crt_read_as_double(dpast, cfg.dt_past, src_p));
        }
    } else {
        int sc = t_abs - eff_past;
        if (dcur && sc >= 0 && sc < cfg.cur_seq) {
            size_t src_c = crt_rope_idx(cfg.rank, b, kh, sc, d, cfg.kv_heads, cfg.cur_seq, cfg.dim);
            crt_write_from_double(dpres, cfg.dt_pres, dst_idx, crt_read_as_double(dcur, cfg.dt_cur, src_c));
        }
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_kv_write_strided_kernel(
    size_t total, CrtKvWriteStridedCfg cfg,
    const void* dpast, const void* dcur, void* dpres
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_kv_write_strided(tid, cfg, dpast, dcur, dpres);
}

CRT_GLOBAL static void crt_flash_splitk_part_kernel(
    int total_q, int num_splits, CrtFlashCfg cfg,
    const void* dq, const void* dk, const void* dv, const void* dbias,
    const void* dpk, const void* dpv, const void* dek, const void* dev,
    float* partial_ml, float* partial_o
) {
    int q_row = (int)blockIdx.x;
    int sp = (int)blockIdx.y;
    if (q_row >= total_q || sp >= num_splits) return;
    int qi = q_row % cfg.q_seq;
    int rem = q_row / cfg.q_seq;
    int qh = rem % cfg.q_heads;
    int b = rem / cfg.q_heads;
    int kh = qh / (cfg.q_heads / cfg.kv_heads);
    int vd = cfg.v_dim <= 256 ? cfg.v_dim : 256;
    int eff_past = cfg.dev_cursor ? cfg.dev_cursor[0] : cfg.past_seq;
    int eff_tot_seq = cfg.dev_cursor ? (eff_past + cfg.cur_seq) : cfg.total_seq;
    int pos = eff_past + qi;
    int eff_tot = cfg.is_causal ? (pos + 1 < eff_tot_seq ? pos + 1 : eff_tot_seq) : eff_tot_seq;
    int chunk = (eff_tot + num_splits - 1) / num_splits;
    int ks = sp * chunk;
    int ke = (ks + chunk < eff_tot) ? (ks + chunk) : eff_tot;
    if (cfg.window_size >= 0 && (pos - cfg.window_size) > ks) ks = pos - cfg.window_size;

    size_t p_idx = (size_t)q_row * (size_t)num_splits + (size_t)sp;
    if (ks >= ke) {
        if (threadIdx.x == 0) {
            partial_ml[p_idx * 2U] = -INFINITY;
            partial_ml[p_idx * 2U + 1U] = 0.0f;
        }
        for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) {
            partial_o[p_idx * (size_t)vd + (size_t)d] = 0.0f;
        }
        return;
    }

    size_t q_off = crt_rope_idx(cfg.rank, b, qh, qi, 0, cfg.q_heads, cfg.q_seq, cfg.head_dim);
    __shared__ float sm_q[256];
    __shared__ float sm_acc[256];
    __shared__ float sm_scalar[2];
    for (int d = (int)threadIdx.x; d < cfg.head_dim && d < 256; d += (int)blockDim.x) {
        sm_q[d] = (float)crt_read_as_double(dq, cfg.dt_q, q_off + (size_t)d);
    }
    for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) sm_acc[d] = 0.0f;
    if (threadIdx.x == 0) { sm_scalar[0] = -INFINITY; sm_scalar[1] = 0.0f; }
    __syncthreads();

    for (int ki = ks; ki < ke; ++ki) {
        float part_dot = 0.0f;
        for (int d = (int)threadIdx.x; d < cfg.head_dim && d < 256; d += (int)blockDim.x) {
            float kv = 0.0f;
            if (cfg.has_eff_k) {
                kv = (float)crt_read_as_double(dek, cfg.dt_ek, (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)cfg.head_dim + (size_t)d);
            } else if (ki < eff_past) {
                kv = (float)crt_read_as_double(dpk, cfg.dt_pk, (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)cfg.head_dim + (size_t)d);
            } else {
                kv = (float)crt_read_as_double(dk, cfg.dt_k, crt_rope_idx(cfg.rank, b, kh, ki - eff_past, d, cfg.kv_heads, cfg.cur_seq, cfg.head_dim));
            }
            part_dot += sm_q[d] * kv;
        }
        for (int off = 16; off > 0; off >>= 1) part_dot += __shfl_down_sync(0xffffffffU, part_dot, off);
        __shared__ float warp_dots[4];
        int wid = (int)threadIdx.x >> 5;
        int lane = (int)threadIdx.x & 31;
        if (lane == 0 && wid < 4) warp_dots[wid] = part_dot;
        __syncthreads();
        float alpha = 1.0f, p = 0.0f;
        if (threadIdx.x == 0) {
            int nw = ((int)blockDim.x + 31) >> 5;
            float dot = 0.0f;
            for (int w = 0; w < nw && w < 4; ++w) dot += warp_dots[w];
            double sv = (double)dot * cfg.scale;
            if (cfg.softcap > 0.0) sv = cfg.softcap * tanh(sv / cfg.softcap);
            if (cfg.has_bias) sv += crt_flash_bias(cfg, dbias, b, qh, qi, ki);
            float sf = (float)sv;
            if (sf == -INFINITY) {
                warp_dots[0] = 1.0f; warp_dots[1] = 0.0f;
            } else {
                float m_old = sm_scalar[0];
                float m_new = (m_old > sf) ? m_old : sf;
                float al = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                float pv = expf(sf - m_new);
                sm_scalar[0] = m_new;
                sm_scalar[1] = sm_scalar[1] * al + pv;
                warp_dots[0] = al; warp_dots[1] = pv;
            }
        }
        __syncthreads();
        alpha = warp_dots[0]; p = warp_dots[1];
        if (p > 0.0f || alpha != 1.0f) {
            for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) {
                float vv = 0.0f;
                if (p > 0.0f) {
                    if (cfg.has_eff_v) {
                        vv = (float)crt_read_as_double(dev, cfg.dt_ev, (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)cfg.v_dim + (size_t)d);
                    } else if (ki < eff_past) {
                        vv = (float)crt_read_as_double(dpv, cfg.dt_pv, (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)cfg.v_dim + (size_t)d);
                    } else {
                        vv = (float)crt_read_as_double(dv, cfg.dt_v, crt_rope_idx(cfg.rank, b, kh, ki - eff_past, d, cfg.kv_heads, cfg.cur_seq, cfg.v_dim));
                    }
                }
                sm_acc[d] = sm_acc[d] * alpha + p * vv;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial_ml[p_idx * 2U] = sm_scalar[0];
        partial_ml[p_idx * 2U + 1U] = sm_scalar[1];
    }
    for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) {
        partial_o[p_idx * (size_t)vd + (size_t)d] = sm_acc[d];
    }
}

CRT_GLOBAL static void crt_flash_splitk_reduce_kernel(
    int total_q, int num_splits, CrtFlashCfg cfg,
    const float* partial_ml, const float* partial_o, void* dy
) {
    int q_row = (int)blockIdx.x;
    if (q_row >= total_q) return;
    int qi = q_row % cfg.q_seq;
    int rem = q_row / cfg.q_seq;
    int qh = rem % cfg.q_heads;
    int b = rem / cfg.q_heads;
    int vd = cfg.v_dim <= 256 ? cfg.v_dim : 256;

    float m_max = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ms = partial_ml[((size_t)q_row * (size_t)num_splits + (size_t)sp) * 2U];
        if (ms > m_max) m_max = ms;
    }
    float l_sum = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        size_t pi = (size_t)q_row * (size_t)num_splits + (size_t)sp;
        float ms = partial_ml[pi * 2U];
        float ls = partial_ml[pi * 2U + 1U];
        if (ls > 0.0f && isfinite(m_max)) l_sum += ls * expf(ms - m_max);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    size_t y_off = crt_rope_idx(cfg.rank, b, qh, qi, 0, cfg.q_heads, cfg.q_seq, cfg.v_dim);
    for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) {
        float acc = 0.0f;
        if (l_sum > 0.0f && isfinite(m_max)) {
            for (int sp = 0; sp < num_splits; ++sp) {
                size_t pi = (size_t)q_row * (size_t)num_splits + (size_t)sp;
                float ms = partial_ml[pi * 2U];
                float ls = partial_ml[pi * 2U + 1U];
                if (ls > 0.0f) {
                    float w = expf(ms - m_max);
                    acc += w * partial_o[pi * (size_t)vd + (size_t)d];
                }
            }
        }
        crt_write_from_double(dy, cfg.dt_y, y_off + (size_t)d, (double)(acc * inv_l));
    }
}
#endif

static void crt_write_kv_cache_strided(
    CrtWorkspace& ws, const void* dpast, int dt_past, const void* dcur, int dt_cur,
    void* dpres, int dt_pres, int rank, int B, int kv_heads, int past_seq, int cur_seq, int dim,
    int seq_stride, int past_stride
) {
    if (!dpres) return;
    int in_place = (dpast == dpres && seq_stride == past_stride) ? 1 : 0;
    int span_seq = in_place ? cur_seq : (past_seq + cur_seq);
    if (span_seq <= 0 || dim <= 0) return;
    CrtKvWriteStridedCfg wcfg{rank, B, kv_heads, past_seq, cur_seq, seq_stride, past_stride, dim, dt_past, dt_cur, dt_pres, in_place, g_crt_active_dev_seq_cursor};
    size_t total = (size_t)B * (size_t)kv_heads * (size_t)span_seq * (size_t)dim;
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((total + (size_t)threads - 1) / (size_t)threads);
    crt_kv_write_strided_kernel<<<blocks, threads, 0, crt_arch_stream(ws)>>>(total, wcfg, dpast, dcur, dpres);
#else
    (void)ws;
    for (size_t i = 0; i < total; ++i) crt_eval_kv_write_strided(i, wcfg, dpast, dcur, dpres);
#endif
}

struct CudaOTPlanStateBinding {
    int past_slot;
    int present_slot;
    int kind;
    int max_seq_len;
    int in_place_alias = 0;
    size_t cap_bytes;
    uint8_t* uma_ptr = nullptr;
    void* dev_ptr = nullptr;
    std::vector<uint8_t> buf;
    uint8_t* data_ptr() { return uma_ptr ? uma_ptr : buf.data(); }
    const uint8_t* data_ptr() const { return uma_ptr ? uma_ptr : (buf.empty() ? nullptr : buf.data()); }
};

struct CudaOTPlanSharedWeights {
    std::vector<uint8_t> const_blob;
    void* uma_const_pool = nullptr;
    const uint8_t* const_ptr = nullptr;
    size_t const_blob_bytes = 0;
    void* mmap_base = nullptr;
    size_t mmap_size = 0;
    int is_mmapped = 0;
    int uma_ro_fallback = 0;
    std::vector<const void*> uma_reg_ptrs;
    std::vector<std::pair<const void*, size_t>> const_slots;
    // Guarded by crt_workspace().mtx:
    uint32_t active_sessions = 0;
    std::unordered_set<const void*> pinned_ptrs;

    ~CudaOTPlanSharedWeights() {
        {
            CrtWorkspace& ws = crt_workspace();
            std::lock_guard<std::mutex> lock(ws.mtx);
            for (const void* p : pinned_ptrs) {
                crt_unpin_static_tensor_locked(ws, p, true);
            }
            pinned_ptrs.clear();
            for (const void* up : uma_reg_ptrs) {
                crt_uma_unregister_locked(ws, up);
            }
            uma_reg_ptrs.clear();
            if (uma_const_pool) {
                crt_uma_free_locked(ws, uma_const_pool);
                uma_const_pool = nullptr;
            }
        }
        if (is_mmapped && mmap_base && mmap_size > 0) {
            munmap(mmap_base, mmap_size);
            mmap_base = nullptr;
            mmap_size = 0;
            is_mmapped = 0;
        }
    }
};

static int crt_shared_pin_slot_locked(
    CrtWorkspace& ws, CudaOTPlanSharedWeights& sw, const void* ptr, size_t nbytes
) {
    if (!ptr || nbytes == 0) return 1;
    if (sw.pinned_ptrs.find(ptr) != sw.pinned_ptrs.end()) return 1;
    if (!crt_pin_static_tensor_locked(ws, ptr, nbytes, true)) return 0;
    sw.pinned_ptrs.insert(ptr);
    return 1;
}

static int crt_shared_pin_all_locked(
    CrtWorkspace& ws, CudaOTPlanSharedWeights& sw, bool allow_wake_fault_inject
) {
    const char* fw = allow_wake_fault_inject ? getenv("ONNX_CUDA_SIMULATE_WAKE_ALLOC_FAIL") : nullptr;
    bool inject_pin_fail = (fw && strcmp(fw, "pin") == 0);
    std::vector<const void*> newly_added;
    newly_added.reserve(sw.const_slots.size());
    for (size_t i = 0; i < sw.const_slots.size(); ++i) {
        const void* ptr = sw.const_slots[i].first;
        size_t nb = sw.const_slots[i].second;
        if (!ptr || nb == 0) continue;
        if (sw.pinned_ptrs.find(ptr) != sw.pinned_ptrs.end()) continue;
        if (inject_pin_fail && (newly_added.size() >= 1U || sw.const_slots.size() == 1U)) {
            for (const void* p : newly_added) {
                crt_unpin_static_tensor_locked(ws, p, true);
                sw.pinned_ptrs.erase(p);
            }
            return 0;
        }
        if (!crt_pin_static_tensor_locked(ws, ptr, nb, true)) {
            for (const void* p : newly_added) {
                crt_unpin_static_tensor_locked(ws, p, true);
                sw.pinned_ptrs.erase(p);
            }
            return 0;
        }
        sw.pinned_ptrs.insert(ptr);
        newly_added.push_back(ptr);
    }
    return 1;
}

static void crt_shared_unpin_all_locked(CrtWorkspace& ws, CudaOTPlanSharedWeights& sw) {
    for (const void* p : sw.pinned_ptrs) {
        crt_unpin_static_tensor_locked(ws, p, true);
    }
    sw.pinned_ptrs.clear();
}

struct CudaOTPlanContext {
    uint32_t num_slots = 0;
    uint32_t num_steps = 0;
    uint32_t num_inputs = 0;
    uint32_t num_outputs = 0;
    uint32_t num_arena_buffers = 0;
    size_t total_arena_bytes = 0;
    size_t unpooled_bytes = 0;
    size_t const_blob_bytes = 0;
    std::shared_ptr<CudaOTPlanSharedWeights> shared;
    bool counted_active = false;
    std::vector<OTPlanIOTensorDesc> inputs;
    std::vector<OTPlanIOTensorDesc> outputs;
    std::vector<int> input_slots;
    std::vector<int> output_slots;
    std::vector<int> exec_output_slots;
    std::vector<int> shapes_pool;
    std::vector<int> init_shapes;
    std::vector<int> init_ndims;
    std::vector<size_t> init_sizes;
    std::vector<size_t> slot_caps;
    std::vector<uint8_t> slot_kinds;
    std::vector<int> slot_arena_ids;
    std::vector<Tensor> slots;
    std::vector<GraphExecStep> steps;
    std::vector<std::vector<uint8_t>> arena_bufs;
    std::vector<uint8_t*> arena_ptrs_raw;
    std::vector<size_t> arena_caps_saved;
    const OTLoraContext* active_lora = nullptr;
    float lora_scale_mult = 1.0f;
    void* uma_session_pool = nullptr;
    int uma_session_pool_active = 0;
    int kv_inplace_active = 0;
    std::vector<CudaOTPlanStateBinding> states;
    int cur_state_seq = 0;
    int shapes_dirty = 0;
    int is_mmapped = 0;
    int is_hibernated = 0;
    uint64_t dummy_word = 0;
    int decode_graph_ready = 0;
    int decode_graph_disabled = 0;
    int decode_graph_batch = 0;
    uint64_t decode_graph_pool_epoch = 0;
    int cuda_graph_captures = 0;
    int cuda_graph_launches = 0;
    int32_t* dev_seq_cursor = nullptr;
    int64_t* dev_decode_in_tok = nullptr;
    void* dev_decode_logits = nullptr;
    size_t dev_decode_logits_bytes = 0;
    int64_t* dev_pos_ids_ptr = nullptr;
    int64_t* dev_sampled_tok = nullptr;
    int64_t* dev_hist_buf = nullptr;
    size_t dev_hist_cap = 0;
    float* dev_rng_buf = nullptr;
    uint32_t* dev_vocab_mask = nullptr;
    size_t dev_vocab_mask_cap = 0;
    std::vector<int> decode_shapes_pool;
    std::vector<Tensor> decode_dev_slots;
    std::vector<void*> decode_owned_dev_bufs;
#if defined(__CUDACC__)
    cudaGraph_t decode_cuda_graph = nullptr;
    cudaGraphExec_t decode_cuda_graph_exec = nullptr;
#endif
};

static void crt_invalidate_decode_graph_locked(CrtWorkspace& ws, CudaOTPlanContext* ctx, bool free_sampling_bufs) {
    if (!ctx) return;
#if defined(__CUDACC__)
    if (ctx->decode_cuda_graph_exec && ws.stream_ready) {
        cudaStreamSynchronize(ws.stream);
    }
    if (ctx->decode_cuda_graph_exec) {
        cudaGraphExecDestroy(ctx->decode_cuda_graph_exec);
        ctx->decode_cuda_graph_exec = nullptr;
    }
    if (ctx->decode_cuda_graph) {
        cudaGraphDestroy(ctx->decode_cuda_graph);
        ctx->decode_cuda_graph = nullptr;
    }
#else
    (void)ws;
#endif
    for (void* dp : ctx->decode_owned_dev_bufs) {
        if (dp) crt_raw_device_free(dp);
    }
    ctx->decode_owned_dev_bufs.clear();
    std::vector<Tensor>().swap(ctx->decode_dev_slots);
    std::vector<int>().swap(ctx->decode_shapes_pool);
    if (ctx->dev_seq_cursor) { crt_raw_device_free(ctx->dev_seq_cursor); ctx->dev_seq_cursor = nullptr; }
    if (ctx->dev_decode_in_tok) { crt_raw_device_free(ctx->dev_decode_in_tok); ctx->dev_decode_in_tok = nullptr; }
    if (ctx->dev_decode_logits) { crt_raw_device_free(ctx->dev_decode_logits); ctx->dev_decode_logits = nullptr; }
    ctx->dev_decode_logits_bytes = 0;
    ctx->dev_pos_ids_ptr = nullptr;
    ctx->decode_graph_ready = 0;
    ctx->decode_graph_batch = 0;
    ctx->decode_graph_pool_epoch = 0;
    if (free_sampling_bufs) {
        if (ctx->dev_sampled_tok) { crt_raw_device_free(ctx->dev_sampled_tok); ctx->dev_sampled_tok = nullptr; }
        if (ctx->dev_hist_buf) { crt_raw_device_free(ctx->dev_hist_buf); ctx->dev_hist_buf = nullptr; }
        if (ctx->dev_rng_buf) { crt_raw_device_free(ctx->dev_rng_buf); ctx->dev_rng_buf = nullptr; }
        if (ctx->dev_vocab_mask) { crt_raw_device_free(ctx->dev_vocab_mask); ctx->dev_vocab_mask = nullptr; }
        ctx->dev_hist_cap = 0;
        ctx->dev_vocab_mask_cap = 0;
    }
}

extern "C" {

void rotary_embedding_forward(const Tensor* input, const Tensor* cos_cache, const Tensor* sin_cache,
                              const Tensor* position_ids, Tensor* output,
                              int num_heads, int rotary_embedding_dim, int interleaved) {
    if (!input || !cos_cache || !sin_cache || !output || !input->data || !cos_cache->data || !sin_cache->data || !output->data) return;
    if (input->ndim != 3 && input->ndim != 4) return;
    if (input->size == 0) return;

    CrtRopeCfg cfg{};
    cfg.rank = input->ndim;
    cfg.B = input->shape[0];
    cfg.H = (cfg.rank == 4) ? input->shape[1] : num_heads;
    cfg.S = (cfg.rank == 4) ? input->shape[2] : input->shape[1];
    cfg.D = (cfg.rank == 4) ? input->shape[3] : (cfg.H > 0 ? input->shape[2] / cfg.H : 0);
    cfg.rot_dim = rotary_embedding_dim > 0 ? rotary_embedding_dim : cfg.D;
    if (cfg.B <= 0 || cfg.H <= 0 || cfg.S <= 0 || cfg.D <= 0 || cfg.rot_dim <= 0 || cfg.rot_dim > cfg.D || (cfg.rot_dim % 2) != 0) return;
    cfg.rot_half = cfg.rot_dim / 2;
    cfg.interleaved = interleaved;
    cfg.dt_in = (int)input->dtype;
    cfg.dt_cos = (int)cos_cache->dtype;
    cfg.dt_sin = (int)sin_cache->dtype;
    cfg.dt_out = (int)output->dtype;
    cfg.cos_s = crt_make_shape(cos_cache);
    cfg.cos_total = cos_cache->size;
    cfg.has_pos = (position_ids && position_ids->data && position_ids->size > 0) ? 1 : 0;
    if (cfg.has_pos) {
        cfg.dt_pos = (int)position_ids->dtype;
        cfg.pos_s = crt_make_shape(position_ids);
        cfg.pos_total = position_ids->size;
    }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    const void* dcos = crt_upload_input(1, cos_cache);
    const void* dsin = crt_upload_input(2, sin_cache);
    const void* dpos = cfg.has_pos ? crt_upload_input(3, position_ids) : nullptr;
    void* dout = crt_prepare_output(4, output);
    if (!din || !dcos || !dsin || !dout) return;

    size_t total_heads = (size_t)cfg.B * (size_t)cfg.H * (size_t)cfg.S;
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((total_heads + (size_t)threads - 1) / (size_t)threads);
    crt_rope_kernel<<<blocks, threads, 0, crt_arch_stream(ws)>>>(total_heads, cfg, din, dcos, dsin, dpos, dout);
#else
    for (size_t tid = 0; tid < total_heads; ++tid) {
        crt_eval_rope_head(tid, cfg, din, dcos, dsin, dpos, dout);
    }
#endif
    crt_download_output(output, dout);
}

void causal_conv_with_state_forward(const Tensor* input, const Tensor* weight,
                                    const Tensor* bias, const Tensor* past_state,
                                    Tensor* output, Tensor* present_state,
                                    int activation_mode) {
    if (!input || !weight || !output || !input->data || !weight->data || !output->data) return;
    if (input->ndim != 3 || weight->ndim != 3 || output->ndim != 3) return;

    CrtCausalConvCfg cfg{};
    cfg.B = input->shape[0];
    cfg.C = input->shape[1];
    cfg.L = input->shape[2];
    cfg.K = weight->shape[2];
    if (cfg.B <= 0 || cfg.C <= 0 || cfg.L < 0 || cfg.K <= 0) return;
    cfg.state_len = cfg.K - 1;
    cfg.act_mode = activation_mode;
    cfg.has_bias = (bias && bias->data && bias->size >= (size_t)cfg.C) ? 1 : 0;
    cfg.has_past = (past_state && past_state->data && cfg.state_len > 0) ? 1 : 0;
    cfg.has_pres = (present_state && present_state->data && cfg.state_len > 0) ? 1 : 0;
    cfg.dt_in = (int)input->dtype;
    cfg.dt_w = (int)weight->dtype;
    cfg.dt_b = cfg.has_bias ? (int)bias->dtype : 0;
    cfg.dt_past = cfg.has_past ? (int)past_state->dtype : 0;
    cfg.dt_out = (int)output->dtype;
    cfg.dt_pres = cfg.has_pres ? (int)present_state->dtype : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    const void* dw = crt_upload_input(1, weight);
    const void* db = cfg.has_bias ? crt_upload_input(2, bias) : nullptr;
    const void* dpast = cfg.has_past ? crt_upload_input(3, past_state) : nullptr;
    void* dout = crt_prepare_output(4, output);
    void* dpres = cfg.has_pres ? crt_prepare_output(5, present_state) : nullptr;
    if (!din || !dw || !dout) return;

    size_t total_bc = (size_t)cfg.B * (size_t)cfg.C;
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((total_bc + (size_t)threads - 1) / (size_t)threads);
    crt_causal_conv_kernel<<<blocks, threads, 0, crt_arch_stream(ws)>>>(total_bc, cfg, din, dw, db, dpast, dout, dpres);
#else
    for (size_t tid = 0; tid < total_bc; ++tid) {
        crt_eval_causal_conv_bc(tid, cfg, din, dw, db, dpast, dout, dpres);
    }
#endif
    crt_download_output(output, dout);
    if (cfg.has_pres && dpres) crt_download_output(present_state, dpres);
}

void linear_attention_forward(const Tensor* query, const Tensor* key, const Tensor* value,
                              const Tensor* past_state, const Tensor* decay, const Tensor* beta,
                              Tensor* output, Tensor* present_state,
                              int q_num_heads, int kv_num_heads,
                              float scale, int update_rule) {
    if (!query || !key || !value || !output || !query->data || !key->data || !value->data || !output->data) return;
    if (query->ndim != 3 || key->ndim != 3 || value->ndim != 3 || output->ndim != 3) return;
    if (q_num_heads <= 0 || kv_num_heads <= 0 || (q_num_heads % kv_num_heads) != 0) return;

    int B = query->shape[0];
    int T = query->shape[1];
    int d_k = query->shape[2] / q_num_heads;
    int d_v = value->shape[2] / kv_num_heads;
    int g_sz = q_num_heads / kv_num_heads;
    if (B <= 0 || T < 0 || d_k <= 0 || d_v <= 0) return;

    int gating = (update_rule == 1 || update_rule == 3);
    int delta_corr = (update_rule == 2 || update_rule == 3);
    int has_past = (past_state && past_state->data) ? 1 : 0;
    int has_pres = (present_state && present_state->data) ? 1 : 0;
    int dec_per_dim = (gating && decay && decay->shape[2] == kv_num_heads * d_k) ? 1 : 0;
    int beta_bcast = (delta_corr && beta && beta->shape[2] == 1) ? 1 : 0;
    double sc = (scale == 0.0f) ? (1.0 / sqrt((double)d_k)) : (double)scale;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dq = crt_upload_input(0, query);
    const void* dk = crt_upload_input(1, key);
    const void* dv = crt_upload_input(2, value);
    const void* dpast = has_past ? crt_upload_input(3, past_state) : nullptr;
    const void* ddec = (gating && decay) ? crt_upload_input(4, decay) : nullptr;
    const void* dbet = (delta_corr && beta) ? crt_upload_input(5, beta) : nullptr;
    void* dout = crt_prepare_output(6, output);
    void* dpres = has_pres ? crt_prepare_output(7, present_state) : nullptr;
    if (!dq || !dk || !dv || !dout) return;

#if defined(__CUDACC__)
    std::vector<uint8_t> hq(query->size * crt_dtype_bytes(query->dtype));
    std::vector<uint8_t> hk(key->size * crt_dtype_bytes(key->dtype));
    std::vector<uint8_t> hv(value->size * crt_dtype_bytes(value->dtype));
    std::vector<uint8_t> hpast(has_past ? past_state->size * crt_dtype_bytes(past_state->dtype) : 1);
    std::vector<uint8_t> hdec(ddec ? decay->size * crt_dtype_bytes(decay->dtype) : 1);
    std::vector<uint8_t> hbet(dbet ? beta->size * crt_dtype_bytes(beta->dtype) : 1);
    std::vector<uint8_t> hout(output->size * crt_dtype_bytes(output->dtype));
    std::vector<uint8_t> hpres(has_pres ? present_state->size * crt_dtype_bytes(present_state->dtype) : 1);
    crt_raw_d2h(hq.data(), dq, hq.size());
    crt_raw_d2h(hk.data(), dk, hk.size());
    crt_raw_d2h(hv.data(), dv, hv.size());
    if (has_past) crt_raw_d2h(hpast.data(), dpast, hpast.size());
    if (ddec) crt_raw_d2h(hdec.data(), ddec, hdec.size());
    if (dbet) crt_raw_d2h(hbet.data(), dbet, hbet.size());
    const void* pq = hq.data(); const void* pk = hk.data(); const void* pv = hv.data();
    const void* ppast = hpast.data(); const void* pdec = hdec.data(); const void* pbet = hbet.data();
    void* pout = hout.data(); void* ppres = hpres.data();
#else
    const void* pq = dq; const void* pk = dk; const void* pv = dv;
    const void* ppast = dpast; const void* pdec = ddec; const void* pbet = dbet;
    void* pout = dout; void* ppres = dpres;
#endif

    size_t st_elems = (size_t)d_k * (size_t)d_v;
    std::vector<double> state(st_elems);
    std::vector<double> kt((size_t)d_k), vt((size_t)d_v);
    for (int b = 0; b < B; ++b) {
        for (int hkv = 0; hkv < kv_num_heads; ++hkv) {
            size_t st_base = ((size_t)b * (size_t)kv_num_heads + (size_t)hkv) * st_elems;
            for (size_t i = 0; i < st_elems; ++i) {
                state[i] = has_past ? crt_read_as_double(ppast, (int)past_state->dtype, st_base + i) : 0.0;
            }
            for (int t = 0; t < T; ++t) {
                size_t k_b = (((size_t)b * (size_t)T + (size_t)t) * (size_t)kv_num_heads + (size_t)hkv) * (size_t)d_k;
                size_t v_b = (((size_t)b * (size_t)T + (size_t)t) * (size_t)kv_num_heads + (size_t)hkv) * (size_t)d_v;
                for (int d = 0; d < d_k; ++d) kt[(size_t)d] = crt_read_as_double(pk, (int)key->dtype, k_b + (size_t)d);
                for (int m = 0; m < d_v; ++m) vt[(size_t)m] = crt_read_as_double(pv, (int)value->dtype, v_b + (size_t)m);
                if (gating && pdec) {
                    if (!dec_per_dim) {
                        double dec = exp(crt_read_as_double(pdec, (int)decay->dtype, ((size_t)b * (size_t)T + (size_t)t) * (size_t)kv_num_heads + (size_t)hkv));
                        for (size_t i = 0; i < st_elems; ++i) state[i] *= dec;
                    } else {
                        for (int d = 0; d < d_k; ++d) {
                            double dec = exp(crt_read_as_double(pdec, (int)decay->dtype, k_b + (size_t)d));
                            for (int m = 0; m < d_v; ++m) state[(size_t)d * (size_t)d_v + (size_t)m] *= dec;
                        }
                    }
                }
                if (delta_corr && pbet) {
                    size_t bi = beta_bcast ? ((size_t)b * (size_t)T + (size_t)t) : (((size_t)b * (size_t)T + (size_t)t) * (size_t)kv_num_heads + (size_t)hkv);
                    double bval = crt_read_as_double(pbet, (int)beta->dtype, bi);
                    for (int m = 0; m < d_v; ++m) {
                        double ret = 0.0;
                        for (int d = 0; d < d_k; ++d) ret += state[(size_t)d * (size_t)d_v + (size_t)m] * kt[(size_t)d];
                        vt[(size_t)m] = bval * (vt[(size_t)m] - ret);
                    }
                }
                for (int d = 0; d < d_k; ++d) {
                    for (int m = 0; m < d_v; ++m) state[(size_t)d * (size_t)d_v + (size_t)m] += kt[(size_t)d] * vt[(size_t)m];
                }
                for (int g = 0; g < g_sz; ++g) {
                    int hq = hkv * g_sz + g;
                    size_t q_b = (((size_t)b * (size_t)T + (size_t)t) * (size_t)q_num_heads + (size_t)hq) * (size_t)d_k;
                    size_t o_b = (((size_t)b * (size_t)T + (size_t)t) * (size_t)q_num_heads + (size_t)hq) * (size_t)d_v;
                    for (int m = 0; m < d_v; ++m) {
                        double acc = 0.0;
                        for (int d = 0; d < d_k; ++d) acc += crt_read_as_double(pq, (int)query->dtype, q_b + (size_t)d) * state[(size_t)d * (size_t)d_v + (size_t)m];
                        crt_write_from_double(pout, (int)output->dtype, o_b + (size_t)m, sc * acc);
                    }
                }
            }
            if (has_pres) {
                for (size_t i = 0; i < st_elems; ++i) crt_write_from_double(ppres, (int)present_state->dtype, st_base + i, state[i]);
            }
        }
    }
#if defined(__CUDACC__)
    crt_raw_h2d(dout, hout.data(), hout.size());
    if (has_pres) crt_raw_h2d(dpres, hpres.data(), hpres.size());
#endif
    crt_download_output(output, dout);
    if (has_pres) crt_download_output(present_state, dpres);
}


#if defined(__CUDACC__)
CRT_GLOBAL static void crt_flash_attn2_tiled_prefill_kernel(
    CrtFlashCfg cfg,
    const void* dq, const void* dk, const void* dv,
    const void* dpk, const void* dpv,
    const void* dnk, const void* dnv,
    void* dy
) {
    __shared__ float sm_k[32][132];
    __shared__ float sm_v[32][132];

    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int bh_idx = (int)blockIdx.y;
    int q_tile_base = (int)blockIdx.x * 16;
    int b = bh_idx / cfg.q_heads;
    int h = bh_idx % cfg.q_heads;
    if (b >= cfg.B) return;
    int kh = h / (cfg.q_heads / cfg.kv_heads);

    for (int qr_off = warp_id; qr_off < 16; qr_off += 4) {
        int q_idx = q_tile_base + qr_off;
        bool q_valid = (q_idx < cfg.q_seq);
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (q_valid) {
            size_t q_base = (cfg.rank == 4)
                ? ((((size_t)b * (size_t)cfg.q_heads + (size_t)h) * (size_t)cfg.q_seq + (size_t)q_idx) * (size_t)cfg.head_dim)
                : ((((size_t)b * (size_t)cfg.q_seq + (size_t)q_idx) * (size_t)cfg.q_heads + (size_t)h) * (size_t)cfg.head_dim);
            for (int u = 0, d = lane; d < cfg.head_dim && u < 4; d += 32, ++u) {
                q_reg[u] = (float)crt_read_as_double(dq, cfg.dt_q, q_base + (size_t)d);
            }
        }
        float m_i = -1e30f;
        float l_i = 0.0f;
        int max_k = cfg.is_causal ? (cfg.past_seq + q_idx + 1) : cfg.total_seq;
        if (max_k > cfg.total_seq) max_k = cfg.total_seq;
        int min_k = (cfg.window_size >= 0 && (cfg.past_seq + q_idx - cfg.window_size) > 0) ? (cfg.past_seq + q_idx - cfg.window_size) : 0;

        for (int kt0 = 0; kt0 < cfg.total_seq; kt0 += 32) {
            __syncthreads();
            int tile_len = (kt0 + 32 <= cfg.total_seq) ? 32 : (cfg.total_seq - kt0);
            for (int idx = (int)threadIdx.x; idx < tile_len * cfg.head_dim; idx += 128) {
                int r = idx / cfg.head_dim;
                int c = idx % cfg.head_dim;
                int ki = kt0 + r;
                float kv_val = 0.0f;
                if (cfg.has_eff_k && dnk) {
                    size_t off = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)cfg.head_dim + (size_t)c;
                    kv_val = (float)crt_read_as_double(dnk, cfg.dt_ek, off);
                } else if (ki < cfg.past_seq) {
                    size_t off = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)cfg.head_dim + (size_t)c;
                    kv_val = (float)crt_read_as_double(dpk, cfg.dt_pk, off);
                } else {
                    int ls = ki - cfg.past_seq;
                    size_t off = (cfg.rank == 4)
                        ? ((((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.cur_seq + (size_t)ls) * (size_t)cfg.head_dim + (size_t)c)
                        : ((((size_t)b * (size_t)cfg.cur_seq + (size_t)ls) * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.head_dim + (size_t)c);
                    kv_val = (float)crt_read_as_double(dk, cfg.dt_k, off);
                }
                sm_k[r][c] = kv_val;
            }
            for (int idx = (int)threadIdx.x; idx < tile_len * cfg.v_dim; idx += 128) {
                int r = idx / cfg.v_dim;
                int c = idx % cfg.v_dim;
                int ki = kt0 + r;
                float vv_val = 0.0f;
                if (cfg.has_eff_v && dnv) {
                    size_t off = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)cfg.v_dim + (size_t)c;
                    vv_val = (float)crt_read_as_double(dnv, cfg.dt_ev, off);
                } else if (ki < cfg.past_seq) {
                    size_t off = (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)cfg.v_dim + (size_t)c;
                    vv_val = (float)crt_read_as_double(dpv, cfg.dt_pv, off);
                } else {
                    int ls = ki - cfg.past_seq;
                    size_t off = (cfg.rank == 4)
                        ? ((((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.cur_seq + (size_t)ls) * (size_t)cfg.v_dim + (size_t)c)
                        : ((((size_t)b * (size_t)cfg.cur_seq + (size_t)ls) * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.v_dim + (size_t)c);
                    vv_val = (float)crt_read_as_double(dv, cfg.dt_v, off);
                }
                sm_v[r][c] = vv_val;
            }
            __syncthreads();

            if (q_valid) {
                for (int r = 0; r < tile_len; ++r) {
                    int ki = kt0 + r;
                    if (ki < min_k || ki >= max_k) continue;
                    float dot = 0.0f;
                    for (int u = 0, d = lane; d < cfg.head_dim && u < 4; d += 32, ++u) {
                        dot = fmaf(q_reg[u], sm_k[r][d], dot);
                    }
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffU, dot, off);
                    dot = __shfl_sync(0xffffffffU, dot, 0);
                    float s_val = dot * (float)cfg.scale;
                    if (cfg.softcap > 0.0) s_val = (float)cfg.softcap * tanhf(s_val / (float)cfg.softcap);
                    float m_new = fmaxf(m_i, s_val);
                    float alpha = (m_i <= -1e29f) ? 0.0f : expf(m_i - m_new);
                    float prob = expf(s_val - m_new);
                    l_i = l_i * alpha + prob;
                    for (int u = 0, d = lane; d < cfg.v_dim && u < 4; d += 32, ++u) {
                        o_reg[u] = o_reg[u] * alpha + prob * sm_v[r][d];
                    }
                    m_i = m_new;
                }
            }
        }
        if (q_valid) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            size_t y_base = (cfg.rank == 4)
                ? ((((size_t)b * (size_t)cfg.q_heads + (size_t)h) * (size_t)cfg.q_seq + (size_t)q_idx) * (size_t)cfg.v_dim)
                : ((((size_t)b * (size_t)cfg.q_seq + (size_t)q_idx) * (size_t)cfg.q_heads + (size_t)h) * (size_t)cfg.v_dim);
            for (int u = 0, d = lane; d < cfg.v_dim && u < 4; d += 32, ++u) {
                crt_write_from_double(dy, cfg.dt_y, y_base + (size_t)d, (double)(o_reg[u] * inv_l));
            }
        }
    }
}
#endif

void flash_attention_strided_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                                     const Tensor* attn_bias, const Tensor* past_key,
                                     const Tensor* past_value, Tensor* Y,
                                     Tensor* present_key, Tensor* present_value,
                                     int q_num_heads, int kv_num_heads,
                                     float scale, int is_causal, int window_size, float softcap, int kv_seq_stride) {
    if (!Q || !K || !V || !Y || !Q->data || !K->data || !V->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || K->ndim != Q->ndim || V->ndim != Q->ndim || Y->ndim != Q->ndim) return;

    CrtFlashCfg cfg{};
    cfg.dev_cursor = g_crt_active_dev_seq_cursor;
    cfg.rank = Q->ndim;
    cfg.B = Q->shape[0];
    cfg.q_heads = (cfg.rank == 4) ? Q->shape[1] : q_num_heads;
    cfg.kv_heads = (cfg.rank == 4) ? K->shape[1] : kv_num_heads;
    if (cfg.B <= 0 || cfg.q_heads <= 0 || cfg.kv_heads <= 0 || (cfg.q_heads % cfg.kv_heads) != 0) return;
    cfg.q_seq = (cfg.rank == 4) ? Q->shape[2] : Q->shape[1];
    cfg.cur_seq = (cfg.rank == 4) ? K->shape[2] : K->shape[1];
    cfg.head_dim = (cfg.rank == 4) ? Q->shape[3] : (Q->shape[2] / cfg.q_heads);
    cfg.v_dim = (cfg.rank == 4) ? V->shape[3] : (V->shape[2] / cfg.kv_heads);
    cfg.past_seq = (past_key && past_key->data && past_key->ndim == 4) ? past_key->shape[2] : 0;
    cfg.total_seq = cfg.past_seq + cfg.cur_seq;
    cfg.seq_stride = (kv_seq_stride >= cfg.total_seq) ? kv_seq_stride : cfg.total_seq;
    cfg.past_stride = (kv_seq_stride >= cfg.past_seq && kv_seq_stride > 0) ? kv_seq_stride : cfg.past_seq;
    cfg.is_causal = is_causal;
    cfg.window_size = window_size;
    cfg.scale = (scale == 0.0f) ? (1.0 / sqrt((double)cfg.head_dim)) : (double)scale;
    cfg.softcap = (double)softcap;
    cfg.dt_q = (int)Q->dtype;
    cfg.dt_k = (int)K->dtype;
    cfg.dt_v = (int)V->dtype;
    cfg.dt_y = (int)Y->dtype;
    cfg.has_bias = (attn_bias && attn_bias->data && attn_bias->size > 0) ? 1 : 0;
    if (cfg.has_bias) {
        cfg.dt_bias = (int)attn_bias->dtype;
        cfg.bias_s = crt_make_shape(attn_bias);
        cfg.bias_total = attn_bias->size;
    }

    int has_pk = (past_key && past_key->data && (cfg.past_seq > 0 || cfg.dev_cursor != nullptr)) ? 1 : 0;
    int has_pv = (past_value && past_value->data && (cfg.past_seq > 0 || cfg.dev_cursor != nullptr)) ? 1 : 0;
    int write_nk = (present_key && present_key->data && present_key->size > 0) ? 1 : 0;
    int write_nv = (present_value && present_value->data && present_value->size > 0) ? 1 : 0;
    cfg.dt_pk = has_pk ? (int)past_key->dtype : 0;
    cfg.dt_pv = has_pv ? (int)past_value->dtype : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dq = crt_upload_input(0, Q);
    const void* dk = crt_upload_input(1, K);
    const void* dv = crt_upload_input(2, V);
    const void* dbias = cfg.has_bias ? crt_upload_input(3, attn_bias) : nullptr;
    const void* dpk = has_pk ? crt_upload_input(4, past_key) : nullptr;
    const void* dpv = has_pv ? crt_upload_input(5, past_value) : nullptr;
    void* dy = crt_prepare_output(6, Y);
    void* dnk = write_nk ? crt_prepare_output(7, present_key) : nullptr;
    void* dnv = write_nv ? crt_prepare_output(8, present_value) : nullptr;
    if (!dq || !dk || !dv || !dy) return;

    if (write_nk) {
        crt_write_kv_cache_strided(ws, dpk, cfg.dt_pk, dk, cfg.dt_k, dnk, (int)present_key->dtype, cfg.rank, cfg.B, cfg.kv_heads, cfg.past_seq, cfg.cur_seq, cfg.head_dim, cfg.seq_stride, cfg.past_stride);
        cfg.has_eff_k = 1;
        cfg.dt_ek = (int)present_key->dtype;
    }
    if (write_nv) {
        crt_write_kv_cache_strided(ws, dpv, cfg.dt_pv, dv, cfg.dt_v, dnv, (int)present_value->dtype, cfg.rank, cfg.B, cfg.kv_heads, cfg.past_seq, cfg.cur_seq, cfg.v_dim, cfg.seq_stride, cfg.past_stride);
        cfg.has_eff_v = 1;
        cfg.dt_ev = (int)present_value->dtype;
    }

    size_t total_rows = (size_t)cfg.B * (size_t)cfg.q_heads * (size_t)cfg.q_seq;
#if defined(__CUDACC__)
    if (cfg.q_seq <= 4 && (cfg.total_seq >= 64 || cfg.dev_cursor != nullptr) && cfg.head_dim <= 256 && cfg.v_dim <= 256) {
        int split_span = cfg.dev_cursor ? cfg.seq_stride : cfg.total_seq;
        int num_splits = (split_span + 63) / 64;
        if (num_splits < 1) num_splits = 1;
        if (num_splits > 32) num_splits = 32;
        size_t ml_bytes = total_rows * (size_t)num_splits * 2U * sizeof(float);
        size_t o_bytes = total_rows * (size_t)num_splits * (size_t)cfg.v_dim * sizeof(float);
        float* d_ml = (float*)crt_acquire_scratch(10, ml_bytes);
        float* d_po = (float*)crt_acquire_scratch(11, o_bytes);
        if (d_ml && d_po) {
            dim3 grid((unsigned int)total_rows, (unsigned int)num_splits, 1U);
            crt_flash_splitk_part_kernel<<<grid, 128, 0, crt_arch_stream(ws)>>>((int)total_rows, num_splits, cfg, dq, dk, dv, dbias, dpk, dpv, dnk, dnv, d_ml, d_po);
            crt_flash_splitk_reduce_kernel<<<(unsigned int)total_rows, 128, 0, crt_arch_stream(ws)>>>((int)total_rows, num_splits, cfg, d_ml, d_po, dy);
        } else {
            int threads = 128;
            int blocks = (int)((total_rows + (size_t)threads - 1) / (size_t)threads);
            crt_flash_attn_kernel<<<blocks, threads, 0, crt_arch_stream(ws)>>>(total_rows, cfg, dq, dk, dv, dbias, dpk, dpv, dnk, dnv, dy);
        }
    } else if (cfg.q_seq >= 8 && cfg.head_dim <= 128 && cfg.v_dim <= 128 && !cfg.has_bias && cfg.dev_cursor == nullptr) {
        dim3 grid((unsigned int)((cfg.q_seq + 15) / 16), (unsigned int)(cfg.B * cfg.q_heads), 1U);
        crt_flash_attn2_tiled_prefill_kernel<<<grid, 128, 0, crt_arch_stream(ws)>>>(cfg, dq, dk, dv, dpk, dpv, dnk, dnv, dy);
    } else {
        int threads = 128;
        int blocks = (int)((total_rows + (size_t)threads - 1) / (size_t)threads);
        crt_flash_attn_kernel<<<blocks, threads, 0, crt_arch_stream(ws)>>>(total_rows, cfg, dq, dk, dv, dbias, dpk, dpv, dnk, dnv, dy);
    }
#else
    bool fast_f32 = (
        !cfg.has_bias && !cfg.dev_cursor &&
        cfg.dt_q == DTYPE_FLOAT32 && cfg.dt_y == DTYPE_FLOAT32 &&
        (cfg.has_eff_k ? (cfg.dt_ek == DTYPE_FLOAT32) : (cfg.dt_k == DTYPE_FLOAT32 && (!has_pk || cfg.dt_pk == DTYPE_FLOAT32))) &&
        (cfg.has_eff_v ? (cfg.dt_ev == DTYPE_FLOAT32) : (cfg.dt_v == DTYPE_FLOAT32 && (!has_pv || cfg.dt_pv == DTYPE_FLOAT32))) &&
        cfg.v_dim <= 256 && cfg.head_dim <= 256
    );
    auto run_flash_range = [&](size_t s_row, size_t e_row) {
        if (fast_f32) {
            const float* fq = (const float*)dq;
            const float* fk = (const float*)dk;
            const float* fv = (const float*)dv;
            const float* fpk = (const float*)dpk;
            const float* fpv = (const float*)dpv;
            const float* fek = (const float*)dnk;
            const float* fev = (const float*)dnv;
            float* fy = (float*)dy;
            float f_sc = (float)cfg.scale;
            float f_cap = (float)cfg.softcap;
            int grp = cfg.q_heads / cfg.kv_heads;
            for (size_t tid = s_row; tid < e_row; ++tid) {
                int qi = (int)(tid % (size_t)cfg.q_seq);
                size_t rem = tid / (size_t)cfg.q_seq;
                int qh = (int)(rem % (size_t)cfg.q_heads);
                int b = (int)(rem / (size_t)cfg.q_heads);
                int kh = qh / grp;
                const float* q_ptr = fq + crt_rope_idx(cfg.rank, b, qh, qi, 0, cfg.q_heads, cfg.q_seq, cfg.head_dim);
                float* y_ptr = fy + crt_rope_idx(cfg.rank, b, qh, qi, 0, cfg.q_heads, cfg.q_seq, cfg.v_dim);
                float o_acc[256];
                for (int d = 0; d < cfg.v_dim; ++d) o_acc[d] = 0.0f;
                int pos = cfg.past_seq + qi;
                int lim_tot = cfg.is_causal ? std::min(cfg.total_seq, pos + 1) : cfg.total_seq;
                int k_min = (cfg.window_size >= 0 && (pos - cfg.window_size) > 0) ? (pos - cfg.window_size) : 0;
                float m_cur = -INFINITY, l_cur = 0.0f;
                float tile_s[64];
                for (int kb = (k_min / 64) * 64; kb < lim_tot; kb += 64) {
                    int ks = std::max(k_min, kb);
                    int ke = std::min(lim_tot, kb + 64);
                    if (ks >= ke) continue;
                    float m_tile = -INFINITY;
                    for (int ki = ks; ki < ke; ++ki) {
                        const float* k_ptr = cfg.has_eff_k
                            ? (fek + (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)cfg.head_dim)
                            : ((ki < cfg.past_seq)
                                ? (fpk + (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)cfg.head_dim)
                                : (fk + crt_rope_idx(cfg.rank, b, kh, ki - cfg.past_seq, 0, cfg.kv_heads, cfg.cur_seq, cfg.head_dim)));
                        float dot = 0.0f;
                        for (int d = 0; d < cfg.head_dim; ++d) dot += q_ptr[d] * k_ptr[d];
                        float sv = dot * f_sc;
                        if (f_cap > 0.0f) sv = f_cap * tanhf(sv / f_cap);
                        tile_s[ki - ks] = sv;
                        if (sv > m_tile) m_tile = sv;
                    }
                    if (!isfinite(m_tile)) continue;
                    float m_new = (m_cur > m_tile) ? m_cur : m_tile;
                    float alpha = isfinite(m_cur) ? expf(m_cur - m_new) : 0.0f;
                    l_cur *= alpha;
                    for (int d = 0; d < cfg.v_dim; ++d) o_acc[d] *= alpha;
                    for (int ki = ks; ki < ke; ++ki) {
                        float p = expf(tile_s[ki - ks] - m_new);
                        l_cur += p;
                        const float* v_ptr = cfg.has_eff_v
                            ? (fev + (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)cfg.v_dim)
                            : ((ki < cfg.past_seq)
                                ? (fpv + (((size_t)b * (size_t)cfg.kv_heads + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)cfg.v_dim)
                                : (fv + crt_rope_idx(cfg.rank, b, kh, ki - cfg.past_seq, 0, cfg.kv_heads, cfg.cur_seq, cfg.v_dim)));
                        for (int d = 0; d < cfg.v_dim; ++d) o_acc[d] += p * v_ptr[d];
                    }
                    m_cur = m_new;
                }
                float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
                for (int d = 0; d < cfg.v_dim; ++d) y_ptr[d] = o_acc[d] * inv_l;
            }
        } else {
            for (size_t tid = s_row; tid < e_row; ++tid) {
                crt_eval_flash_row(tid, cfg, dq, dk, dv, dbias, dpk, dpv, dnk, dnv, dy);
            }
        }
    };
    if (total_rows >= 8U && total_rows * (size_t)std::max(1, cfg.total_seq) >= 16384U) {
        unsigned int hw = std::thread::hardware_concurrency();
        size_t nw = std::min<size_t>(total_rows, std::min<size_t>(8U, hw > 0 ? (size_t)hw : 4U));
        if (nw > 1U) {
            std::vector<std::jthread> workers;
            workers.reserve(nw - 1U);
            size_t chunk = (total_rows + nw - 1U) / nw;
            for (size_t w = 0; w < nw - 1U; ++w) {
                size_t s = w * chunk, e = std::min(total_rows, s + chunk);
                if (s >= e) break;
                workers.emplace_back([s, e, &run_flash_range]() { run_flash_range(s, e); });
            }
            size_t sl = (nw - 1U) * chunk;
            if (sl < total_rows) run_flash_range(sl, total_rows);
        } else {
            run_flash_range(0, total_rows);
        }
    } else {
        run_flash_range(0, total_rows);
    }
#endif
    crt_download_output(Y, dy);
    if (write_nk) crt_download_output(present_key, dnk);
    if (write_nv) crt_download_output(present_value, dnv);
}

void flash_attention_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                             const Tensor* attn_bias, const Tensor* past_key,
                             const Tensor* past_value, Tensor* Y,
                             Tensor* present_key, Tensor* present_value,
                             int q_num_heads, int kv_num_heads,
                             float scale, int is_causal, int window_size, float softcap) {
    flash_attention_strided_forward(
        Q, K, V, attn_bias, past_key, past_value, Y, present_key, present_value,
        q_num_heads, kv_num_heads, scale, is_causal, window_size, softcap, 0
    );
}

void mamba_selective_scan_forward(const Tensor* u, const Tensor* delta,
                                  const Tensor* A, const Tensor* B_ssm, const Tensor* C_ssm,
                                  const Tensor* D_skip, const Tensor* z,
                                  const Tensor* delta_bias, const Tensor* past_state,
                                  Tensor* out, Tensor* present_state,
                                  int delta_softplus, int channel_last) {
    if (!u || !delta || !A || !B_ssm || !C_ssm || !out) return;
    if (!u->data || !delta->data || !A->data || !B_ssm->data || !C_ssm->data || !out->data) return;
    if (u->ndim != 3 || delta->ndim != 3 || A->ndim != 2 || out->ndim != 3) return;
    if ((B_ssm->ndim != 3 && B_ssm->ndim != 4) || C_ssm->ndim != B_ssm->ndim) return;

    CrtMambaCfg cfg{};
    cfg.B = u->shape[0];
    cfg.D = channel_last ? u->shape[2] : u->shape[1];
    cfg.L = channel_last ? u->shape[1] : u->shape[2];
    cfg.N = A->shape[1];
    if (cfg.B <= 0 || cfg.D <= 0 || cfg.L < 0 || cfg.N <= 0 || A->shape[0] != cfg.D) return;
    cfg.bc_ndim = B_ssm->ndim;
    cfg.G = (B_ssm->ndim == 4) ? (channel_last ? B_ssm->shape[2] : B_ssm->shape[1]) : 1;
    if (cfg.G <= 0 || (cfg.D % cfg.G) != 0) return;
    cfg.softplus = delta_softplus;
    cfg.channel_last = channel_last;
    cfg.has_d = (D_skip && D_skip->data && D_skip->size >= (size_t)cfg.D) ? 1 : 0;
    cfg.has_z = (z && z->data && z->size == u->size) ? 1 : 0;
    cfg.has_db = (delta_bias && delta_bias->data && delta_bias->size >= (size_t)cfg.D) ? 1 : 0;
    cfg.has_past = (past_state && past_state->data && past_state->size == (size_t)cfg.B * (size_t)cfg.D * (size_t)cfg.N) ? 1 : 0;
    cfg.has_pres = (present_state && present_state->data && present_state->size == (size_t)cfg.B * (size_t)cfg.D * (size_t)cfg.N) ? 1 : 0;
    cfg.dt_u = (int)u->dtype;
    cfg.dt_dt = (int)delta->dtype;
    cfg.dt_a = (int)A->dtype;
    cfg.dt_b = (int)B_ssm->dtype;
    cfg.dt_c = (int)C_ssm->dtype;
    cfg.dt_d = cfg.has_d ? (int)D_skip->dtype : 0;
    cfg.dt_z = cfg.has_z ? (int)z->dtype : 0;
    cfg.dt_db = cfg.has_db ? (int)delta_bias->dtype : 0;
    cfg.dt_past = cfg.has_past ? (int)past_state->dtype : 0;
    cfg.dt_out = (int)out->dtype;
    cfg.dt_pres = cfg.has_pres ? (int)present_state->dtype : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* du = crt_upload_input(0, u);
    const void* ddt = crt_upload_input(1, delta);
    const void* da = crt_upload_input(2, A);
    const void* db = crt_upload_input(3, B_ssm);
    const void* dc = crt_upload_input(4, C_ssm);
    const void* dd = cfg.has_d ? crt_upload_input(5, D_skip) : nullptr;
    const void* dz = cfg.has_z ? crt_upload_input(6, z) : nullptr;
    const void* ddb = cfg.has_db ? crt_upload_input(7, delta_bias) : nullptr;
    const void* dpast = cfg.has_past ? crt_upload_input(8, past_state) : nullptr;
    void* dout = crt_prepare_output(9, out);
    void* dpres = cfg.has_pres ? crt_prepare_output(10, present_state) : nullptr;
    if (!du || !ddt || !da || !db || !dc || !dout) return;

    size_t total_bd = (size_t)cfg.B * (size_t)cfg.D;
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((total_bd + (size_t)threads - 1) / (size_t)threads);
    crt_mamba_ssm_kernel<<<blocks, threads, 0, crt_arch_stream(ws)>>>(total_bd, cfg, du, ddt, da, db, dc, dd, dz, ddb, dpast, dout, dpres);
#else
    for (size_t tid = 0; tid < total_bd; ++tid) {
        crt_eval_mamba_bd(tid, cfg, du, ddt, da, db, dc, dd, dz, ddb, dpast, dout, dpres);
    }
#endif
    crt_download_output(out, dout);
    if (cfg.has_pres && dpres) crt_download_output(present_state, dpres);
}

static int crt_otplan_prepare_states(CudaOTPlanContext* ctx, int is_static_exec) {
    if (!ctx) return 0;
    if (ctx->is_hibernated && !otplan_wake(ctx, 1)) return 0;
    if (is_static_exec && ctx->shapes_dirty) {
        for (uint32_t i = 0; i < ctx->num_inputs; ++i) {
            int s = ctx->input_slots[i];
            int nd = ctx->init_ndims[(size_t)s];
            ctx->slots[(size_t)s].ndim = nd;
            ctx->slots[(size_t)s].size = ctx->init_sizes[(size_t)s];
            for (int d = 0; d < nd; ++d) {
                ctx->slots[(size_t)s].shape[d] = ctx->init_shapes[(size_t)s * 8U + (size_t)d];
            }
        }
    }
    if (ctx->states.empty()) {
        if (is_static_exec && ctx->shapes_dirty) {
            if (!otplan_propagate_dynamic_shapes(
                    ctx->slots.data(), ctx->slot_kinds.data(), ctx->slot_caps.data(),
                    (int)ctx->num_slots, ctx->steps.data(), (int)ctx->num_steps)) {
                return 0;
            }
            ctx->shapes_dirty = 0;
        }
        return 1;
    }
    int b_sz = 1, cur_seq = 1;
    if (ctx->num_inputs > 0) {
        int s0 = ctx->input_slots[0];
        if (ctx->slots[(size_t)s0].ndim >= 2) {
            b_sz = ctx->slots[(size_t)s0].shape[0];
            cur_seq = ctx->slots[(size_t)s0].shape[1];
        } else if (ctx->slots[(size_t)s0].ndim == 1) {
            cur_seq = ctx->slots[(size_t)s0].shape[0];
        }
    }
    for (auto& sb : ctx->states) {
        int s = sb.past_slot;
        if (sb.kind == OTPLAN_STORAGE_AUTO_POS_IDS) {
            size_t total = (size_t)b_sz * (size_t)cur_seq;
            if (total * sizeof(int64_t) <= sb.cap_bytes && ctx->slots[(size_t)s].shape) {
                ctx->slots[(size_t)s].ndim = 2;
                ctx->slots[(size_t)s].shape[0] = b_sz;
                ctx->slots[(size_t)s].shape[1] = cur_seq;
                ctx->slots[(size_t)s].size = total;
                int64_t* dst = (int64_t*)sb.data_ptr();
                for (int b = 0; b < b_sz; ++b) {
                    for (int t = 0; t < cur_seq; ++t) {
                        dst[(size_t)b * (size_t)cur_seq + (size_t)t] = (int64_t)(ctx->cur_state_seq + t);
                    }
                }
            }
        } else if (ctx->cur_state_seq == 0 && sb.kind == OTPLAN_STORAGE_PERSISTENT_STATE) {
            if (ctx->slots[(size_t)s].ndim >= 2 && ctx->slots[(size_t)s].shape && ctx->slots[(size_t)s].shape[0] != b_sz) {
                size_t rest = 1;
                for (int d = 1; d < ctx->slots[(size_t)s].ndim; ++d) rest *= (size_t)ctx->slots[(size_t)s].shape[d];
                size_t need = (size_t)b_sz * rest * otplan_dt_itemsize(ctx->slots[(size_t)s].dtype);
                if (need <= sb.cap_bytes) {
                    ctx->slots[(size_t)s].shape[0] = b_sz;
                    ctx->slots[(size_t)s].size = (size_t)b_sz * rest;
                }
            }
        } else if (ctx->cur_state_seq == 0 && sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) {
            if (ctx->slots[(size_t)s].ndim == 4 && ctx->slots[(size_t)s].shape) {
                ctx->slots[(size_t)s].shape[0] = b_sz;
                ctx->slots[(size_t)s].shape[2] = 0;
                ctx->slots[(size_t)s].size = 0;
            }
        }
    }
    if (is_static_exec) {
        if (!otplan_propagate_dynamic_shapes(
                ctx->slots.data(), ctx->slot_kinds.data(), ctx->slot_caps.data(),
                (int)ctx->num_slots, ctx->steps.data(), (int)ctx->num_steps)) {
            return 0;
        }
    }
    return 1;
}

static inline bool crt_otplan_slot_is_direct_output(const CudaOTPlanContext* ctx, int s) {
    if (!ctx || s < 0 || (uint32_t)s >= ctx->num_slots) return false;
    for (uint32_t i = 0; i < ctx->num_inputs; ++i) {
        if (ctx->input_slots[i] == s) return false;
    }
    uint8_t sk = ctx->slot_kinds[(size_t)s];
    if (sk == OTPLAN_STORAGE_CONSTANT_BLOB || otplan_is_state_storage_kind(sk)) return false;
    return true;
}

static void crt_otplan_commit_states(CudaOTPlanContext* ctx) {
    if (!ctx || ctx->states.empty()) return;
    int updated_seq = -1;
    bool has_kv_seq = false;
    for (auto& sb : ctx->states) {
        int ps = sb.past_slot;
        int ns = sb.present_slot;
        if (sb.kind == OTPLAN_STORAGE_PERSISTENT_STATE || sb.kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
            if (ns >= 0 && (uint32_t)ns < ctx->num_slots) {
                size_t nb = ctx->slots[(size_t)ns].size * otplan_dt_itemsize(ctx->slots[(size_t)ns].dtype);
                if (nb <= sb.cap_bytes && ctx->slots[(size_t)ns].data) {
                    if (!sb.in_place_alias && nb > 0 && ctx->slots[(size_t)ns].data != sb.data_ptr()) {
                        if (sb.dev_ptr) {
                            CrtWorkspace& ws = crt_workspace();
                            std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
                            if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
                            cudaMemcpy(sb.dev_ptr, ctx->slots[(size_t)ns].data, nb, cudaMemcpyHostToDevice);
#else
                            memcpy(sb.dev_ptr, ctx->slots[(size_t)ns].data, nb);
#endif
                        }
                        if (sb.data_ptr()) {
                            memcpy(sb.data_ptr(), ctx->slots[(size_t)ns].data, nb);
                        }
                    }
                    ctx->slots[(size_t)ps].ndim = ctx->slots[(size_t)ns].ndim;
                    ctx->slots[(size_t)ps].size = ctx->slots[(size_t)ns].size;
                    for (int d = 0; d < ctx->slots[(size_t)ns].ndim; ++d) {
                        ctx->slots[(size_t)ps].shape[d] = ctx->slots[(size_t)ns].shape[d];
                    }
                }
            }
        } else if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) {
            has_kv_seq = true;
            if (ns >= 0 && (uint32_t)ns < ctx->num_slots && ctx->slots[(size_t)ns].ndim == 4) {
                int new_seq = ctx->slots[(size_t)ns].shape[2];
                size_t nb = ctx->slots[(size_t)ns].size * otplan_dt_itemsize(ctx->slots[(size_t)ns].dtype);
                if (nb <= sb.cap_bytes && ctx->slots[(size_t)ns].data &&
                    (sb.max_seq_len <= 0 || new_seq <= sb.max_seq_len)) {
                    if (!sb.in_place_alias && nb > 0 && ctx->slots[(size_t)ns].data != sb.data_ptr()) {
                        if (sb.dev_ptr) {
                            CrtWorkspace& ws = crt_workspace();
                            std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
                            if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
                            cudaMemcpy(sb.dev_ptr, ctx->slots[(size_t)ns].data, nb, cudaMemcpyHostToDevice);
#else
                            memcpy(sb.dev_ptr, ctx->slots[(size_t)ns].data, nb);
#endif
                        }
                        if (sb.data_ptr()) {
                            memcpy(sb.data_ptr(), ctx->slots[(size_t)ns].data, nb);
                        }
                    }
                    ctx->slots[(size_t)ps].ndim = 4;
                    for (int d = 0; d < 4; ++d) ctx->slots[(size_t)ps].shape[d] = ctx->slots[(size_t)ns].shape[d];
                    ctx->slots[(size_t)ps].size = ctx->slots[(size_t)ns].size;
                    updated_seq = new_seq;
                }
            }
        }
    }
    if (updated_seq >= 0) {
        ctx->cur_state_seq = updated_seq;
    } else if (!has_kv_seq && ctx->num_inputs > 0) {
        int s0 = ctx->input_slots[0];
        if (ctx->slots[(size_t)s0].ndim >= 2) ctx->cur_state_seq += ctx->slots[(size_t)s0].shape[1];
    }
}

void otplan_destroy(void* handle) {
    if (!handle) return;
    CudaOTPlanContext* ctx = (CudaOTPlanContext*)handle;
    crt_prof_untrack_cuda_session(ctx);
    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        crt_invalidate_decode_graph_locked(ws, ctx, true);
        for (auto& sb : ctx->states) {
            ws.persistent_state_dev.erase(sb.data_ptr());
            if (sb.dev_ptr) {
                crt_raw_device_free(sb.dev_ptr);
                sb.dev_ptr = nullptr;
            }
        }
        if (ctx->uma_session_pool) {
            crt_uma_free_locked(ws, ctx->uma_session_pool);
            ctx->uma_session_pool = nullptr;
            ctx->uma_session_pool_active = 0;
        }
        if (ctx->counted_active && ctx->shared) {
            ctx->counted_active = false;
            if (ctx->shared->active_sessions > 0) ctx->shared->active_sessions -= 1;
            if (ctx->shared->active_sessions == 0) {
                crt_shared_unpin_all_locked(ws, *ctx->shared);
            }
        }
    }
    // Release ws.mtx BEFORE delete ctx so ~CudaOTPlanSharedWeights() takes ws.mtx cleanly (no reentrancy).
    delete ctx;
}

static CudaOTPlanContext* crt_otplan_parse_internal(const void* data, size_t size, int zero_copy_mmap) {
    if (!data || size < sizeof(OTPlanFileHeader)) return nullptr;
    const uint8_t* base = (const uint8_t*)data;
    OTPlanFileHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, OTPLAN_MAGIC, 8) != 0 || hdr.version != OTPLAN_VERSION) return nullptr;
    if (hdr.num_slots == 0 || hdr.num_slots > 1048576U || hdr.num_steps > 1048576U) return nullptr;
    if (hdr.num_inputs > 4096U || hdr.num_outputs > 4096U || hdr.num_arena_buffers > 65536U) return nullptr;

    size_t off = sizeof(OTPlanFileHeader);
    size_t in_bytes = (size_t)hdr.num_inputs * sizeof(OTPlanIOTensorDesc);
    size_t out_bytes = (size_t)hdr.num_outputs * sizeof(OTPlanIOTensorDesc);
    size_t arena_tbl_bytes = (size_t)hdr.num_arena_buffers * sizeof(uint64_t);
    size_t slot_tbl_bytes = (size_t)hdr.num_slots * sizeof(OTPlanSlotDesc);
    size_t steps_bytes = (size_t)hdr.num_steps * sizeof(GraphExecStep);
    if (size < off + in_bytes + out_bytes + arena_tbl_bytes + slot_tbl_bytes + steps_bytes) return nullptr;

    auto* ctx = new CudaOTPlanContext();
    ctx->shared = std::make_shared<CudaOTPlanSharedWeights>();
    ctx->shared->const_blob_bytes = (size_t)hdr.const_blob_bytes;
    ctx->num_slots = hdr.num_slots;
    ctx->num_steps = hdr.num_steps;
    ctx->num_inputs = hdr.num_inputs;
    ctx->num_outputs = hdr.num_outputs;
    ctx->num_arena_buffers = hdr.num_arena_buffers;
    ctx->total_arena_bytes = (size_t)hdr.total_arena_bytes;
    ctx->unpooled_bytes = (size_t)hdr.unpooled_intermediate_bytes;
    ctx->const_blob_bytes = (size_t)hdr.const_blob_bytes;

    ctx->inputs.resize(hdr.num_inputs);
    ctx->outputs.resize(hdr.num_outputs);
    ctx->input_slots.resize(hdr.num_inputs);
    ctx->output_slots.resize(hdr.num_outputs);
    ctx->shapes_pool.assign((size_t)hdr.num_slots * 8U, 0);
    ctx->init_shapes.assign((size_t)hdr.num_slots * 8U, 0);
    ctx->init_ndims.assign(hdr.num_slots, 0);
    ctx->init_sizes.assign(hdr.num_slots, 0);
    ctx->slot_caps.assign(hdr.num_slots, 0);
    ctx->slot_kinds.assign(hdr.num_slots, 0);
    ctx->slot_arena_ids.assign(hdr.num_slots, -1);
    ctx->slots.resize(hdr.num_slots);
    ctx->steps.resize(hdr.num_steps);
    ctx->arena_bufs.resize(hdr.num_arena_buffers);

    if (in_bytes > 0) memcpy(ctx->inputs.data(), base + off, in_bytes);
    off += in_bytes;
    if (out_bytes > 0) memcpy(ctx->outputs.data(), base + off, out_bytes);
    off += out_bytes;

    for (uint32_t i = 0; i < hdr.num_inputs; ++i) {
        ctx->inputs[i].name[63] = '\0';
        if (ctx->inputs[i].slot_index < 0 || (uint32_t)ctx->inputs[i].slot_index >= hdr.num_slots) { otplan_destroy(ctx); return nullptr; }
        ctx->input_slots[i] = ctx->inputs[i].slot_index;
    }
    for (uint32_t i = 0; i < hdr.num_outputs; ++i) {
        ctx->outputs[i].name[63] = '\0';
        if (ctx->outputs[i].slot_index < 0 || (uint32_t)ctx->outputs[i].slot_index >= hdr.num_slots) { otplan_destroy(ctx); return nullptr; }
        ctx->output_slots[i] = ctx->outputs[i].slot_index;
    }

    bool use_uma = (cuda_backend_get_uma_zero_copy() != 0);
    std::vector<size_t> arena_req_caps(hdr.num_arena_buffers, 0);
    size_t total_dyn_uma = 0;
    for (uint32_t a = 0; a < hdr.num_arena_buffers; ++a) {
        uint64_t cap = 0;
        memcpy(&cap, base + off + (size_t)a * sizeof(uint64_t), sizeof(uint64_t));
        size_t csz = (size_t)(cap > 64U ? cap : 64U);
        csz = (csz + 63U) & ~(size_t)63U;
        arena_req_caps[a] = csz;
        total_dyn_uma += csz;
    }
    ctx->arena_caps_saved = arena_req_caps;
    off += arena_tbl_bytes;

    const uint8_t* slot_tbl_ptr = base + off;
    off += slot_tbl_bytes;

    for (uint32_t s = 0; s < hdr.num_slots; ++s) {
        OTPlanSlotDesc sd;
        memcpy(&sd, slot_tbl_ptr + (size_t)s * sizeof(OTPlanSlotDesc), sizeof(OTPlanSlotDesc));
        if (sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_STATE ||
            sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ ||
            sd.storage_kind == OTPLAN_STORAGE_AUTO_POS_IDS || sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
            size_t cap_b = (size_t)(sd.nbytes > 64U ? sd.nbytes : 64U);
            total_dyn_uma += (cap_b + 63U) & ~(size_t)63U;
        }
    }

    ctx->arena_ptrs_raw.assign(hdr.num_arena_buffers, nullptr);
    uint8_t* dyn_uma_cursor = nullptr;
    if (use_uma && total_dyn_uma > 0) {
        ctx->uma_session_pool = cuda_uma_alloc(total_dyn_uma);
        if (ctx->uma_session_pool) {
            dyn_uma_cursor = (uint8_t*)ctx->uma_session_pool;
            ctx->uma_session_pool_active = 1;
        }
    }
    for (uint32_t a = 0; a < hdr.num_arena_buffers; ++a) {
        if (dyn_uma_cursor) {
            ctx->arena_ptrs_raw[a] = dyn_uma_cursor;
            dyn_uma_cursor += arena_req_caps[a];
        } else {
            ctx->arena_bufs[a].assign(arena_req_caps[a], 0);
            ctx->arena_ptrs_raw[a] = ctx->arena_bufs[a].data();
        }
    }

    if (steps_bytes > 0) memcpy(ctx->steps.data(), base + off, steps_bytes);
    off += steps_bytes;

    size_t aligned_off = (off + 63U) & ~(size_t)63U;
    if (hdr.const_blob_bytes > 0) {
        if (aligned_off > size || size - aligned_off < (size_t)hdr.const_blob_bytes) { otplan_destroy(ctx); return nullptr; }
        size_t cb_sz = (size_t)hdr.const_blob_bytes;
        if (use_uma) {
            if (zero_copy_mmap && (((uintptr_t)(base + aligned_off)) % 16U == 0U) &&
                cuda_uma_register_readonly_host(base + aligned_off, cb_sz)) {
                ctx->shared->const_ptr = base + aligned_off;
                ctx->shared->uma_reg_ptrs.push_back(base + aligned_off);
            } else {
                ctx->shared->uma_const_pool = cuda_uma_alloc(cb_sz);
                if (ctx->shared->uma_const_pool) {
                    memcpy(ctx->shared->uma_const_pool, base + aligned_off, cb_sz);
                    ctx->shared->const_ptr = (const uint8_t*)ctx->shared->uma_const_pool;
                    if (zero_copy_mmap) ctx->shared->uma_ro_fallback = 1;
                } else {
                    ctx->shared->const_blob.assign(base + aligned_off, base + aligned_off + cb_sz);
                    ctx->shared->const_ptr = ctx->shared->const_blob.data();
                }
            }
        } else if (zero_copy_mmap && (((uintptr_t)(base + aligned_off)) % 16U == 0U)) {
            ctx->shared->const_ptr = base + aligned_off;
        } else {
            ctx->shared->const_blob.assign(base + aligned_off, base + aligned_off + cb_sz);
            ctx->shared->const_ptr = ctx->shared->const_blob.data();
        }
    }

    for (uint32_t s = 0; s < hdr.num_slots; ++s) {
        OTPlanSlotDesc sd;
        memcpy(&sd, slot_tbl_ptr + (size_t)s * sizeof(OTPlanSlotDesc), sizeof(OTPlanSlotDesc));
        if (sd.ndim < 0 || sd.ndim > 8) { otplan_destroy(ctx); return nullptr; }
        int* shp_dst = ctx->shapes_pool.data() + (size_t)s * 8U;
        int* init_dst = ctx->init_shapes.data() + (size_t)s * 8U;
        for (int d = 0; d < sd.ndim; ++d) {
            shp_dst[d] = sd.shape[d];
            init_dst[d] = sd.shape[d];
        }
        ctx->init_ndims[s] = sd.ndim;
        ctx->init_sizes[s] = (size_t)sd.elem_count;
        ctx->slot_caps[s] = (size_t)sd.nbytes;
        ctx->slots[s].shape = (sd.ndim > 0) ? shp_dst : nullptr;
        ctx->slots[s].ndim = sd.ndim;
        ctx->slots[s].size = (size_t)sd.elem_count;
        ctx->slots[s].dtype = (DataType)sd.dtype;
        ctx->slot_kinds[s] = (uint8_t)sd.storage_kind;
        ctx->slot_arena_ids[s] = sd.arena_id;

        if (sd.storage_kind == OTPLAN_STORAGE_CONSTANT_BLOB) {
            if (sd.nbytes == 0) {
                ctx->slots[s].data = &ctx->dummy_word;
            } else {
                if (!ctx->shared->const_ptr || sd.const_offset + sd.nbytes > hdr.const_blob_bytes) { otplan_destroy(ctx); return nullptr; }
                void* cptr = const_cast<uint8_t*>(ctx->shared->const_ptr) + (size_t)sd.const_offset;
                ctx->slots[s].data = cptr;
                ctx->shared->const_slots.emplace_back(cptr, (size_t)sd.nbytes);
            }
        } else if (sd.storage_kind == OTPLAN_STORAGE_ARENA_POOL) {
            if (sd.nbytes == 0) {
                ctx->slots[s].data = &ctx->dummy_word;
            } else {
                if (sd.arena_id < 0 || (uint32_t)sd.arena_id >= hdr.num_arena_buffers) { otplan_destroy(ctx); return nullptr; }
                ctx->slots[s].data = ctx->arena_ptrs_raw[(size_t)sd.arena_id];
            }
        } else if (sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_STATE ||
                   sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ ||
                   sd.storage_kind == OTPLAN_STORAGE_AUTO_POS_IDS || sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
            size_t cap_b = (size_t)(sd.nbytes > 64U ? sd.nbytes : 64U);
            size_t cap_al = (cap_b + 63U) & ~(size_t)63U;
            CudaOTPlanStateBinding sb;
            sb.past_slot = (int)s;
            sb.present_slot = (int)(uint32_t)(sd.const_offset & 0xFFFFFFFFULL);
            sb.kind = sd.storage_kind;
            sb.max_seq_len = (int)(uint32_t)(sd.const_offset >> 32);
            sb.cap_bytes = cap_b;
            if (dyn_uma_cursor) {
                sb.uma_ptr = dyn_uma_cursor;
                dyn_uma_cursor += cap_al;
            } else {
                sb.buf.assign(cap_b, 0);
            }
            ctx->states.push_back(std::move(sb));
            ctx->slots[s].data = ctx->states.back().data_ptr();
            if (sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sd.ndim == 4) {
                shp_dst[2] = 0;
                ctx->slots[s].size = 0;
            }
        } else {
            ctx->slots[s].data = &ctx->dummy_word;
        }
    }
    ctx->exec_output_slots.clear();
    for (uint32_t o = 0; o < ctx->num_outputs; ++o) {
        int s = ctx->output_slots[o];
        if (!crt_otplan_slot_is_direct_output(ctx, s)) continue;
        bool seen = false;
        for (int eo : ctx->exec_output_slots) {
            if (eo == s) { seen = true; break; }
        }
        if (!seen) ctx->exec_output_slots.push_back(s);
    }
    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        for (auto& sb : ctx->states) {
            ctx->slots[(size_t)sb.past_slot].data = sb.data_ptr();
            if (!sb.uma_ptr && (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ || sb.kind == OTPLAN_STORAGE_PERSISTENT_STATE || sb.kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV)) {
                size_t cap_al = (sb.cap_bytes + 63U) & ~(size_t)63U;
                sb.dev_ptr = crt_raw_device_alloc(cap_al);
                if (sb.dev_ptr) {
#if defined(__CUDACC__)
                    cudaMemset(sb.dev_ptr, 0, cap_al);
#else
                    memset(sb.dev_ptr, 0, cap_al);
#endif
                    ws.persistent_state_dev[sb.data_ptr()] = sb.dev_ptr;
                }
            }
            if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sb.max_seq_len > 0 &&
                sb.present_slot >= 0 && (uint32_t)sb.present_slot < ctx->num_slots) {
                bool is_ext_out = false;
                for (int eo : ctx->output_slots) {
                    if (eo == sb.present_slot) { is_ext_out = true; break; }
                }
                if (!is_ext_out) {
                    sb.in_place_alias = 1;
                    ctx->slots[(size_t)sb.present_slot].data = sb.data_ptr();
                    ctx->kv_inplace_active = 1;
                    for (auto& st : ctx->steps) {
                        if (st.opcode == GOP_FLASH_ATTENTION || st.opcode == GOP_FLASH_ATTN_KV_QUANT || st.opcode == GOP_FLASH_ATTN_KV_INT4 || st.opcode == GOP_NSA_BLOCK_SPARSE_ATTN) {
                            for (int ok = 1; ok < st.num_outputs && ok < 8; ++ok) {
                                if (st.outputs[ok] == sb.present_slot) st.iparams[4] = sb.max_seq_len;
                            }
                        }
                    }
                }
            } else if ((sb.kind == OTPLAN_STORAGE_PERSISTENT_STATE || sb.kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) && sb.dev_ptr &&
                       sb.present_slot >= 0 && (uint32_t)sb.present_slot < ctx->num_slots) {
                bool is_ext_out = false;
                for (int eo : ctx->output_slots) {
                    if (eo == sb.present_slot) { is_ext_out = true; break; }
                }
                if (!is_ext_out) {
                    sb.in_place_alias = 1;
                    ctx->slots[(size_t)sb.present_slot].data = sb.data_ptr();
                }
            }
            if (!sb.in_place_alias && crt_otplan_slot_is_direct_output(ctx, sb.present_slot)) {
                bool found = false;
                for (int eo : ctx->exec_output_slots) {
                    if (eo == sb.present_slot) { found = true; break; }
                }
                if (!found) ctx->exec_output_slots.push_back(sb.present_slot);
            }
        }
        (void)crt_shared_pin_all_locked(ws, *ctx->shared, false);
        ctx->shared->active_sessions = 1;
        ctx->counted_active = true;
    }
    return ctx;
}

void* otplan_load_buffer(const void* data, size_t size) {
    CudaOTPlanContext* ctx = crt_otplan_parse_internal(data, size, 0);
    if (ctx) crt_prof_track_cuda_session(ctx);
    return ctx;
}

void* otplan_load_file(const char* path) {
    if (!path) return nullptr;
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size >= (off_t)sizeof(OTPlanFileHeader)) {
            size_t msz = (size_t)st.st_size;
            void* mptr = mmap(nullptr, msz, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (mptr != MAP_FAILED) {
                CudaOTPlanContext* ctx = crt_otplan_parse_internal(mptr, msz, 1);
                if (!ctx) {
                    munmap(mptr, msz);
                    return nullptr;
                }
                ctx->shared->mmap_base = mptr;
                ctx->shared->mmap_size = msz;
                ctx->shared->is_mmapped = 1;
                ctx->is_mmapped = 1;
                crt_prof_track_cuda_session(ctx);
                return ctx;
            }
        } else {
            close(fd);
        }
    }
    FILE* fp = fopen(path, "rb");
    if (!fp) return nullptr;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return nullptr; }
    long fsz = ftell(fp);
    if (fsz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return nullptr; }
    std::vector<uint8_t> buf((size_t)fsz);
    size_t nread = fread(buf.data(), 1, (size_t)fsz, fp);
    fclose(fp);
    if (nread != (size_t)fsz) return nullptr;
    return otplan_load_buffer(buf.data(), buf.size());
}

int otplan_is_mmapped(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->is_mmapped : 0;
}

int otplan_uma_session_pool_active(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->uma_session_pool_active : 0;
}

int otplan_uma_ro_fallback_used(const void* handle) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    return (ctx && ctx->shared) ? ctx->shared->uma_ro_fallback : 0;
}

int otplan_kv_inplace_active(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->kv_inplace_active : 0;
}

int otplan_state_seq_len(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->cur_state_seq : 0;
}

int otplan_reset_state(void* handle) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    ctx->cur_state_seq = 0;
    for (auto& sb : ctx->states) {
        if (sb.data_ptr() && sb.cap_bytes > 0) memset(sb.data_ptr(), 0, sb.cap_bytes);
        if (sb.dev_ptr && sb.cap_bytes > 0) {
#if defined(__CUDACC__)
            cudaMemset(sb.dev_ptr, 0, sb.cap_bytes);
#else
            memset(sb.dev_ptr, 0, sb.cap_bytes);
#endif
        }
        int ps = sb.past_slot;
        int nd = ctx->init_ndims[(size_t)ps];
        ctx->slots[(size_t)ps].ndim = nd;
        for (int d = 0; d < nd; ++d) {
            ctx->slots[(size_t)ps].shape[d] = ctx->init_shapes[(size_t)ps * 8U + (size_t)d];
        }
        if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && nd == 4) {
            ctx->slots[(size_t)ps].shape[2] = 0;
            ctx->slots[(size_t)ps].size = 0;
        } else {
            ctx->slots[(size_t)ps].size = ctx->init_sizes[(size_t)ps];
        }
    }
    return 1;
}

int otplan_num_inputs(const void* handle) {
    return handle ? (int)((const CudaOTPlanContext*)handle)->num_inputs : 0;
}

int otplan_num_outputs(const void* handle) {
    return handle ? (int)((const CudaOTPlanContext*)handle)->num_outputs : 0;
}

int otplan_num_steps(const void* handle) {
    return handle ? (int)((const CudaOTPlanContext*)handle)->num_steps : 0;
}

size_t otplan_arena_bytes(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->total_arena_bytes : 0;
}

size_t otplan_unpooled_bytes(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->unpooled_bytes : 0;
}

const char* otplan_input_name(const void* handle, int index) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx || index < 0 || (uint32_t)index >= ctx->num_inputs) return nullptr;
    return ctx->inputs[(size_t)index].name;
}

const char* otplan_output_name(const void* handle, int index) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx || index < 0 || (uint32_t)index >= ctx->num_outputs) return nullptr;
    return ctx->outputs[(size_t)index].name;
}

int otplan_input_meta(const void* handle, int index, int* out_dtype, int* out_ndim, int* out_shape, size_t* out_nbytes) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx || index < 0 || (uint32_t)index >= ctx->num_inputs) return 0;
    const auto& d = ctx->inputs[(size_t)index];
    if (out_dtype) *out_dtype = d.dtype;
    if (out_ndim) *out_ndim = d.ndim;
    if (out_shape) { for (int k = 0; k < d.ndim && k < 8; ++k) out_shape[k] = d.shape[k]; }
    if (out_nbytes) *out_nbytes = (size_t)d.nbytes;
    return 1;
}

int otplan_output_meta(const void* handle, int index, int* out_dtype, int* out_ndim, int* out_shape, size_t* out_nbytes) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx || index < 0 || (uint32_t)index >= ctx->num_outputs) return 0;
    const auto& d = ctx->outputs[(size_t)index];
    if (out_dtype) *out_dtype = d.dtype;
    if (out_ndim) *out_ndim = d.ndim;
    if (out_shape) { for (int k = 0; k < d.ndim && k < 8; ++k) out_shape[k] = d.shape[k]; }
    if (out_nbytes) *out_nbytes = (size_t)d.nbytes;
    return 1;
}


static void crt_apply_single_lora_host(const OTLoraContext* lc, const OTLoraEntryDesc* e, float mult, const Tensor* X, Tensor* Y) {
    if (!X || !Y || !X->data || !Y->data || X->ndim < 1) return;
    int K = X->shape[X->ndim - 1];
    int N = Y->shape[Y->ndim - 1];
    if (K != e->k_dim || N != e->n_dim || e->rank <= 0) return;
    size_t M = X->size / (size_t)K;
    if (Y->size != M * (size_t)N) return;
    double eff_s = (double)e->scale * (double)mult;
    if (eff_s == 0.0) return;
    int r = e->rank;
    int dt_ab = (e->dtype == DTYPE_FLOAT16) ? DTYPE_FLOAT16 : DTYPE_FLOAT32;
    const void* a_raw = lc->blob + (size_t)e->a_offset;
    const void* b_raw = lc->blob + (size_t)e->b_offset;
    std::vector<double> hr((size_t)r, 0.0);
    for (size_t m = 0; m < M; ++m) {
        size_t xb = m * (size_t)K;
        size_t yb = m * (size_t)N;
        for (int j = 0; j < r; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += crt_read_as_double(X->data, (int)X->dtype, xb + (size_t)k) * crt_read_as_double(a_raw, dt_ab, (size_t)k * (size_t)r + (size_t)j);
            }
            hr[(size_t)j] = acc;
        }
        for (int n = 0; n < N; ++n) {
            double delta = 0.0;
            for (int j = 0; j < r; ++j) {
                delta += hr[(size_t)j] * crt_read_as_double(b_raw, dt_ab, (size_t)j * (size_t)N + (size_t)n);
            }
            double cur = crt_read_as_double(Y->data, (int)Y->dtype, yb + (size_t)n);
            crt_write_from_double(Y->data, (int)Y->dtype, yb + (size_t)n, cur + eff_s * delta);
        }
    }
}

static int crt_otplan_run_with_hooks(CudaOTPlanContext* ctx) {
    if (!ctx->active_lora || ctx->active_lora->num_entries == 0) {
        return graph_plan_execute(
            ctx->slots.data(),
            (int)ctx->num_slots,
            ctx->steps.empty() ? nullptr : ctx->steps.data(),
            (int)ctx->num_steps,
            ctx->input_slots.empty() ? nullptr : ctx->input_slots.data(),
            (int)ctx->num_inputs,
            ctx->exec_output_slots.empty() ? nullptr : ctx->exec_output_slots.data(),
            (int)ctx->exec_output_slots.size()
        );
    }
    const OTLoraContext* lc = ctx->active_lora;
    int step_ins[16];
    int step_outs[16];
    for (uint32_t s = 0; s < ctx->num_steps; ++s) {
        const GraphExecStep& st = ctx->steps[s];
        int nin = 0, nout = 0;
        for (int k = 0; k < 12; ++k) {
            int idx = st.inputs[k];
            if (idx >= 0 && (uint32_t)idx < ctx->num_slots && ctx->slots[(size_t)idx].data != &ctx->dummy_word) {
                step_ins[nin++] = idx;
            }
        }
        for (int k = 0; k < 8; ++k) {
            int idx = st.outputs[k];
            if (idx >= 0 && (uint32_t)idx < ctx->num_slots && ctx->slots[(size_t)idx].data != &ctx->dummy_word) {
                step_outs[nout++] = idx;
            }
        }
        if (!graph_plan_execute(
                ctx->slots.data(), (int)ctx->num_slots, &ctx->steps[s], 1,
                nin > 0 ? step_ins : nullptr, nin, nout > 0 ? step_outs : nullptr, nout)) {
            return 0;
        }
        if (st.opcode != GOP_MATMUL_NBITS && st.opcode != GOP_MATMUL && st.opcode != GOP_MATMUL_TRANSB && st.opcode != GOP_VISION_LINEAR_TC) continue;
        if (st.inputs[0] < 0 || st.outputs[0] < 0) continue;
        const Tensor* X = &ctx->slots[(size_t)st.inputs[0]];
        Tensor* Y = &ctx->slots[(size_t)st.outputs[0]];
        int K = (X->ndim >= 1) ? X->shape[X->ndim - 1] : 0;
        int N = (Y->ndim >= 1) ? Y->shape[Y->ndim - 1] : 0;
        int occ = 0;
        for (uint32_t p = 0; p < s; ++p) {
            const GraphExecStep& pst = ctx->steps[p];
            if (pst.opcode != GOP_MATMUL_NBITS && pst.opcode != GOP_MATMUL && pst.opcode != GOP_MATMUL_TRANSB && pst.opcode != GOP_VISION_LINEAR_TC) continue;
            if (pst.inputs[0] >= 0 && pst.outputs[0] >= 0) {
                const Tensor* px = &ctx->slots[(size_t)pst.inputs[0]];
                const Tensor* py = &ctx->slots[(size_t)pst.outputs[0]];
                if (px->ndim >= 1 && py->ndim >= 1 && px->shape[px->ndim - 1] == K && py->shape[py->ndim - 1] == N) occ++;
            }
        }
        for (uint32_t e_i = 0; e_i < lc->num_entries; ++e_i) {
            const OTLoraEntryDesc* e = &lc->entries[e_i];
            int match = (e->step_index >= 0) ? (e->step_index == (int32_t)s)
                                             : (e->k_dim == K && e->n_dim == N && (e->occurrence_index < 0 || e->occurrence_index == occ));
            if (match) crt_apply_single_lora_host(lc, e, ctx->lora_scale_mult, X, Y);
        }
    }
    return 1;
}

static int crt_otplan_snapshot_state_slot(const CudaOTPlanContext* ctx, int slot, size_t nbytes, uint8_t* dst) {
    if (!ctx || slot < 0 || (uint32_t)slot >= ctx->num_slots || nbytes == 0 || !dst) return 1;
    const CudaOTPlanStateBinding* sb = nullptr;
    for (const auto& cand : ctx->states) {
        if (cand.past_slot == slot) {
            sb = &cand;
            break;
        }
    }
    const Tensor* t = &ctx->slots[(size_t)slot];
    bool strided_kv = (
        sb && sb->kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sb->in_place_alias &&
        t->ndim == 4 && t->shape && sb->max_seq_len >= t->shape[2]
    );
    if (sb && sb->dev_ptr) {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
        if (ws.stream_ready && cudaStreamSynchronize(ws.stream) != cudaSuccess) return 0;
#endif
        if (strided_kv) {
            int B = t->shape[0], kvh = t->shape[1], cur_s = t->shape[2], dim = t->shape[3];
            size_t tok_b = (size_t)dim * otplan_dt_itemsize(t->dtype);
            size_t copy_b = (size_t)cur_s * tok_b;
            size_t head_stride_b = (size_t)sb->max_seq_len * tok_b;
            int bh_total = B * kvh;
            for (int bh = 0; bh < bh_total; ++bh) {
#if defined(__CUDACC__)
                if (cudaMemcpy(dst + (size_t)bh * copy_b,
                               (const uint8_t*)sb->dev_ptr + (size_t)bh * head_stride_b,
                               copy_b, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return 0;
                }
#else
                memcpy(dst + (size_t)bh * copy_b,
                       (const uint8_t*)sb->dev_ptr + (size_t)bh * head_stride_b,
                       copy_b);
#endif
            }
        } else {
#if defined(__CUDACC__)
            if (cudaMemcpy(dst, sb->dev_ptr, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
#else
            memcpy(dst, sb->dev_ptr, nbytes);
#endif
        }
        return 1;
    }
    if (sb && sb->data_ptr()) {
        if (sb->uma_ptr) {
            CrtWorkspace& ws = crt_workspace();
            std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
            if (ws.stream_ready && cudaStreamSynchronize(ws.stream) != cudaSuccess) return 0;
#endif
        }
        if (strided_kv) {
            otplan_copy_strided_kv_host(dst, sb->data_ptr(), t, sb->max_seq_len);
        } else {
            memcpy(dst, sb->data_ptr(), nbytes);
        }
        return 1;
    }
    if (t->data) {
        memcpy(dst, t->data, nbytes);
    } else {
        memset(dst, 0, nbytes);
    }
    return 1;
}

static int crt_otplan_run_outputs_and_commit(
    CudaOTPlanContext* ctx,
    void* const* output_buffers,
    int check_static_cap,
    int* output_ndims,
    int* const* output_shapes,
    size_t* output_nbytes
) {
    if (!ctx) return 0;
    if (ctx->num_outputs > 0 && !output_buffers) return 0;

    OTPlanOutSlotPlan plan;
    if (!otplan_classify_output_slots(
            &plan, ctx->num_slots, ctx->num_inputs,
            ctx->input_slots.empty() ? nullptr : ctx->input_slots.data(),
            ctx->num_outputs,
            ctx->output_slots.empty() ? nullptr : ctx->output_slots.data(),
            ctx->slots.data(), ctx->slot_kinds.data())) {
        return 0;
    }

    for (uint32_t o = 0; o < ctx->num_outputs; ++o) {
        OTPlanOutSlotEntry* e = &plan.entries[o];
        if (check_static_cap && e->nbytes > (size_t)ctx->outputs[o].nbytes) {
            otplan_free_output_plan(&plan);
            return 0;
        }
        if (e->nbytes > 0 && !output_buffers[o]) {
            otplan_free_output_plan(&plan);
            return 0;
        }
        if (e->kind == OTPLAN_OUT_KIND_STATE && e->nbytes > 0) {
            e->snap_buf = (uint8_t*)malloc(e->nbytes);
            if (!e->snap_buf || !crt_otplan_snapshot_state_slot(ctx, e->slot, e->nbytes, e->snap_buf)) {
                otplan_free_output_plan(&plan);
                return 0;
            }
        }
    }

    for (uint32_t o = 0; o < ctx->num_outputs; ++o) {
        const OTPlanOutSlotEntry* e = &plan.entries[o];
        if (e->kind == OTPLAN_OUT_KIND_DIRECT) {
            ctx->slots[(size_t)e->slot].data = (e->nbytes > 0) ? output_buffers[o] : (void*)&ctx->dummy_word;
        }
    }

    int ok = crt_otplan_run_with_hooks(ctx);
    if (!ok) {
        otplan_free_output_plan(&plan);
        return 0;
    }

    for (uint32_t o = 0; o < ctx->num_outputs; ++o) {
        const OTPlanOutSlotEntry* e = &plan.entries[o];
        const Tensor* t = &ctx->slots[(size_t)e->slot];
        if (output_ndims) output_ndims[o] = t->ndim;
        if (output_shapes && output_shapes[o]) {
            for (int d = 0; d < t->ndim && d < 8; ++d) {
                output_shapes[o][d] = t->shape ? t->shape[d] : 0;
            }
        }
        if (output_nbytes) output_nbytes[o] = e->nbytes;
    }

    otplan_finish_output_copies(&plan, ctx->slots.data(), output_buffers);
    crt_otplan_commit_states(ctx);
    otplan_free_output_plan(&plan);
    return 1;
}

int otplan_execute(void* handle, const void* const* input_buffers, void* const* output_buffers) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    if (!otplan_validate_static_io_buffers(
            ctx->num_inputs, ctx->inputs.data(), input_buffers,
            ctx->num_outputs, ctx->outputs.data(), output_buffers)) {
        return 0;
    }
    if (!ctx->states.empty()) {
        std::vector<OTPlanProbeStateDesc> st_descs(ctx->states.size());
        for (size_t i = 0; i < ctx->states.size(); ++i) {
            st_descs[i].past_slot = ctx->states[i].past_slot;
            st_descs[i].present_slot = ctx->states[i].present_slot;
            st_descs[i].kind = ctx->states[i].kind;
            st_descs[i].max_seq_len = ctx->states[i].max_seq_len;
            st_descs[i].cap_bytes = ctx->states[i].cap_bytes;
        }
        int probe_ok = otplan_probe_dynamic_shapes_readonly(
            ctx->num_slots, ctx->num_steps, ctx->num_inputs, ctx->num_outputs,
            ctx->slots.data(), ctx->shapes_pool.data(),
            ctx->init_ndims.data(), ctx->init_sizes.data(), ctx->init_shapes.data(),
            ctx->slot_kinds.data(), ctx->slot_caps.data(),
            ctx->steps.data(), ctx->input_slots.data(), ctx->output_slots.data(),
            (uint32_t)st_descs.size(), st_descs.data(),
            ctx->is_hibernated, ctx->cur_state_seq,
            input_buffers, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr
        );
        if (!probe_ok) return 0;
    }
    if (ctx->is_hibernated && !otplan_wake(ctx, 1)) return 0;

    for (uint32_t i = 0; i < ctx->num_inputs; ++i) {
        int s = ctx->input_slots[i];
        ctx->slots[(size_t)s].data = (ctx->inputs[i].nbytes > 0) ? (void*)input_buffers[i] : (void*)&ctx->dummy_word;
    }
    if (!crt_otplan_prepare_states(ctx, 1)) return 0;
    return crt_otplan_run_outputs_and_commit(ctx, output_buffers, 1, nullptr, nullptr, nullptr);
}

static int crt_run_decode_graph_step(
    CudaOTPlanContext* ctx,
    const int64_t* host_in_tokens,
    int batch_size,
    void* host_out_logits,
    bool copy_logits_to_host,
    const OTPlanProbedOutSpec* expected_out
);

int otplan_dynamic_query_is_readonly(void) {
    return 1;
}

int otplan_workspace_clone_holds_weights(void) {
    return 1;
}

int otplan_execute_dynamic(
    void* handle,
    const void* const* input_buffers,
    const int* input_ndims,
    const int* const* input_shapes,
    void* const* output_buffers,
    int* output_ndims,
    int* const* output_shapes,
    size_t* output_nbytes
) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    if (ctx->num_inputs > 0 && (!input_buffers || !input_ndims || !input_shapes)) return 0;

    std::vector<OTPlanProbeStateDesc> st_descs(ctx->states.size());
    for (size_t i = 0; i < ctx->states.size(); ++i) {
        st_descs[i].past_slot = ctx->states[i].past_slot;
        st_descs[i].present_slot = ctx->states[i].present_slot;
        st_descs[i].kind = ctx->states[i].kind;
        st_descs[i].max_seq_len = ctx->states[i].max_seq_len;
        st_descs[i].cap_bytes = ctx->states[i].cap_bytes;
    }
    OTPlanProbedOutSpec first_out_spec{};
    int pv = otplan_probe_and_validate_dynamic(
        ctx->num_slots, ctx->num_steps, ctx->num_inputs, ctx->num_outputs,
        ctx->slots.data(), ctx->shapes_pool.data(),
        ctx->init_ndims.data(), ctx->init_sizes.data(), ctx->init_shapes.data(),
        ctx->slot_kinds.data(), ctx->slot_caps.data(),
        ctx->steps.data(), ctx->input_slots.data(), ctx->output_slots.data(),
        (uint32_t)st_descs.size(), st_descs.empty() ? nullptr : st_descs.data(),
        ctx->is_hibernated, ctx->cur_state_seq,
        input_buffers, input_ndims, input_shapes,
        output_buffers, output_ndims, output_shapes, output_nbytes,
        ctx->num_outputs > 0 ? &first_out_spec : nullptr
    );
    if (pv == 0) return 0;
    if (pv == 2) return 1;

    if (ctx->is_hibernated && !otplan_wake(ctx, 1)) return 0;

    if (ctx->num_inputs == 1 && ctx->num_outputs == 1 &&
        input_ndims[0] == 2 && input_shapes[0] && input_shapes[0][1] == 1 && input_shapes[0][0] > 0 &&
        input_buffers[0] && (first_out_spec.nbytes == 0 || output_buffers[0]) &&
        ctx->kv_inplace_active && !ctx->decode_graph_disabled &&
        crt_otplan_slot_is_direct_output(ctx, ctx->output_slots[0])) {
        int b_sz = input_shapes[0][0];
        int out_s = ctx->output_slots[0];
        if (crt_run_decode_graph_step(
                ctx, (const int64_t*)input_buffers[0], b_sz, output_buffers[0],
                true, &first_out_spec)) {
            if (output_ndims) output_ndims[0] = ctx->slots[(size_t)out_s].ndim;
            if (output_shapes && output_shapes[0]) {
                for (int d = 0; d < ctx->slots[(size_t)out_s].ndim; ++d) output_shapes[0][d] = ctx->slots[(size_t)out_s].shape[d];
            }
            if (output_nbytes) output_nbytes[0] = ctx->slots[(size_t)out_s].size * otplan_dt_itemsize(ctx->slots[(size_t)out_s].dtype);
            return 1;
        }
    }

    for (uint32_t i = 0; i < ctx->num_inputs; ++i) {
        int s = ctx->input_slots[i];
        int nd = input_ndims[i];
        size_t cnt = 1;
        for (int d = 0; d < nd; ++d) cnt *= (size_t)input_shapes[i][d];
        size_t nb = cnt * otplan_dt_itemsize(ctx->slots[(size_t)s].dtype);
        for (int d = 0; d < nd; ++d) ctx->slots[(size_t)s].shape[d] = input_shapes[i][d];
        ctx->slots[(size_t)s].ndim = nd;
        ctx->slots[(size_t)s].size = cnt;
        ctx->slots[(size_t)s].data = (nb > 0) ? (void*)input_buffers[i] : (void*)&ctx->dummy_word;
    }

    ctx->shapes_dirty = 1;
    if (!crt_otplan_prepare_states(ctx, 0)) return 0;
    if (!otplan_propagate_dynamic_shapes(
            ctx->slots.data(), ctx->slot_kinds.data(), ctx->slot_caps.data(),
            (int)ctx->num_slots, ctx->steps.data(), (int)ctx->num_steps)) {
        return 0;
    }

    return crt_otplan_run_outputs_and_commit(
        ctx, output_buffers, 0, output_ndims, output_shapes, output_nbytes
    );
}


CRT_HOST_DEVICE static inline void crt_eval_slice_tail(
    size_t idx, int S, int out_s, int start_s, size_t inner, size_t eb,
    const void* dx, int dtx, void* dy, int dty
) {
    size_t j = idx % inner;
    size_t rem = idx / inner;
    int t = (int)(rem % (size_t)out_s);
    int b = (int)(rem / (size_t)out_s);
    size_t si = (((size_t)b * (size_t)S + (size_t)(start_s + t)) * inner) + j;
    if (dtx == dty) {
        const uint8_t* sp = (const uint8_t*)dx + si * eb;
        uint8_t* dp = (uint8_t*)dy + idx * eb;
        for (size_t k = 0; k < eb; ++k) dp[k] = sp[k];
    } else {
        crt_write_from_double(dy, dty, idx, crt_read_as_double(dx, dtx, si));
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_slice_tail_kernel(
    size_t total, int S, int out_s, int start_s, size_t inner, size_t eb,
    const void* dx, int dtx, void* dy, int dty
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < total) crt_eval_slice_tail(idx, S, out_s, start_s, inner, eb, dx, dtx, dy, dty);
}

CRT_GLOBAL static void crt_update_decode_cursor_and_pos_kernel(
    int32_t* dev_cursor, int32_t past_seq, int64_t* dev_pos_ids, int batch_size
) {
    int tid = (int)threadIdx.x;
    if (tid == 0 && dev_cursor) {
        dev_cursor[0] = past_seq;
        dev_cursor[1] = past_seq + 1;
    }
    if (dev_pos_ids && tid < batch_size) {
        dev_pos_ids[tid] = (int64_t)past_seq;
    }
}

CRT_GLOBAL static void crt_kv_evict_copy_kernel(
    size_t total_bytes, int bh_total, size_t head_stride_b,
    size_t dst_off_b, size_t src_off_b, size_t copy_b,
    const uint8_t* src_buf, uint8_t* dst_buf
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total_bytes) return;
    int bh = (int)(idx / copy_b);
    size_t off = idx % copy_b;
    if (bh < bh_total) {
        dst_buf[(size_t)bh * head_stride_b + dst_off_b + off] = src_buf[(size_t)bh * head_stride_b + src_off_b + off];
    }
}

CRT_GLOBAL static void crt_gpu_warp_sample_kernel(
    const float* d_logits, int vocab_size, int batch_size,
    const int64_t* d_hist, int hist_len,
    const uint32_t* d_mask, int mask_words,
    int top_k, float temperature, float top_p, float min_p,
    float rep_pen, float pres_pen, float freq_pen,
    const float* d_rng, int64_t* d_out
) {
    int b = (int)blockIdx.x;
    if (b >= batch_size) return;
    const float* row = d_logits + (size_t)b * (size_t)vocab_size;
    int tid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;

    __shared__ int sm_mask_active;
    if (tid == 0) sm_mask_active = 0;
    __syncthreads();
    if (d_mask && mask_words > 0) {
        int loc_ok = 0;
        for (int v = tid; v < vocab_size; v += nthreads) {
            int w = v >> 5;
            if (w < mask_words && ((d_mask[w] >> (v & 31)) & 1U) != 0U) { loc_ok = 1; break; }
        }
        if (loc_ok) atomicExch(&sm_mask_active, 1);
    }
    __syncthreads();
    bool use_mask = (sm_mask_active != 0);

    auto tok_allowed = [&](int v) -> bool {
        if (!use_mask) return true;
        int w = v >> 5;
        return (w < mask_words) && (((d_mask[w] >> (v & 31)) & 1U) != 0U);
    };

    auto penalized_logit = [&](int v) -> float {
        if (!tok_allowed(v)) return -FLT_MAX;
        float val = row[v];
        if (d_hist && hist_len > 0 && (rep_pen != 1.0f || pres_pen != 0.0f || freq_pen != 0.0f)) {
            int cnt = 0;
            for (int i = 0; i < hist_len; ++i) {
                if (d_hist[i] == (int64_t)v) cnt++;
            }
            if (cnt > 0) {
                if (rep_pen != 1.0f && rep_pen > 0.0f) {
                    val = (val < 0.0f) ? (val * rep_pen) : (val / rep_pen);
                }
                val -= pres_pen + freq_pen * (float)cnt;
            }
        }
        return val;
    };

    __shared__ float sm_val[256];
    __shared__ int sm_idx[256];

    float local_max = -FLT_MAX;
    int local_arg = -1;
    for (int v = tid; v < vocab_size; v += nthreads) {
        if (!tok_allowed(v)) continue;
        float lv = penalized_logit(v);
        if (local_arg < 0 || lv > local_max || (lv == local_max && v < local_arg)) {
            local_max = lv;
            local_arg = v;
        }
    }
    sm_val[tid] = local_max;
    sm_idx[tid] = local_arg;
    __syncthreads();

    for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && sm_idx[tid + stride] >= 0) {
            float ov = sm_val[tid + stride];
            int oi = sm_idx[tid + stride];
            if (sm_idx[tid] < 0 || ov > sm_val[tid] || (ov == sm_val[tid] && oi < sm_idx[tid])) {
                sm_val[tid] = ov;
                sm_idx[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (temperature <= 1e-6f || top_k == 1) {
        if (tid == 0) d_out[b] = (int64_t)sm_idx[0];
        return;
    }

    int eff_k = (top_k > 0 && top_k <= 64) ? top_k : 64;
    if (eff_k > vocab_size) eff_k = vocab_size;
    __shared__ float top_vals[64];
    __shared__ int top_ids[64];
    __shared__ float excl_ceiling;
    __shared__ int excl_min_id;

    if (tid == 0) {
        top_vals[0] = sm_val[0];
        top_ids[0] = sm_idx[0];
        excl_ceiling = sm_val[0];
        excl_min_id = sm_idx[0];
    }
    __syncthreads();

    for (int k = 1; k < eff_k; ++k) {
        float ceil_v = excl_ceiling;
        int ceil_id = excl_min_id;
        float b_v = -FLT_MAX;
        int b_i = -1;
        for (int v = tid; v < vocab_size; v += nthreads) {
            if (!tok_allowed(v)) continue;
            float lv = penalized_logit(v);
            bool strictly_below = (lv < ceil_v) || (lv == ceil_v && v > ceil_id);
            if (strictly_below) {
                if (lv > b_v || (lv == b_v && (b_i < 0 || v < b_i))) {
                    b_v = lv;
                    b_i = v;
                }
            }
        }
        sm_val[tid] = b_v;
        sm_idx[tid] = b_i;
        __syncthreads();
        for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
            if (tid < stride && sm_idx[tid + stride] >= 0) {
                if (sm_idx[tid] < 0 || sm_val[tid + stride] > sm_val[tid] ||
                    (sm_val[tid + stride] == sm_val[tid] && sm_idx[tid + stride] < sm_idx[tid])) {
                    sm_val[tid] = sm_val[tid + stride];
                    sm_idx[tid] = sm_idx[tid + stride];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            top_vals[k] = sm_val[0];
            top_ids[k] = sm_idx[0];
            excl_ceiling = sm_val[0];
            excl_min_id = sm_idx[0];
        }
        __syncthreads();
        if (top_ids[k] < 0) { eff_k = k; break; }
    }

    float inv_t_all = 1.0f / temperature;
    float m0_all = top_vals[0] * inv_t_all;
    float local_esum = 0.0f;
    for (int v = tid; v < vocab_size; v += nthreads) {
        if (!tok_allowed(v)) continue;
        local_esum += expf(penalized_logit(v) * inv_t_all - m0_all);
    }
    sm_val[tid] = local_esum;
    __syncthreads();
    for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sm_val[tid] += sm_val[tid + stride];
        __syncthreads();
    }

    if (tid == 0) {
        float full_psum = sm_val[0];
        float probs[64];
        for (int k = 0; k < eff_k; ++k) {
            probs[k] = (full_psum > 0.0f) ? (expf(top_vals[k] * inv_t_all - m0_all) / full_psum) : 0.0f;
        }
        float p_floor = (min_p > 0.0f) ? (min_p * probs[0]) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (k > 0 && p_floor > 0.0f && probs[k] < p_floor) break;
            cum += probs[k];
            keep = k + 1;
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
        }
        float renorm = 0.0f;
        for (int k = 0; k < keep; ++k) renorm += probs[k];
        float u = d_rng ? d_rng[b] : 0.0f;
        if (u < 0.0f) u = 0.0f;
        if (u >= 1.0f) u = 0.9999999f;
        float target = u * renorm;
        float acc = 0.0f;
        int chosen = top_ids[0];
        for (int k = 0; k < keep; ++k) {
            acc += probs[k];
            if (target <= acc || k + 1 == keep) {
                chosen = top_ids[k];
                break;
            }
        }
        d_out[b] = (int64_t)chosen;
    }
}
#endif

void slice_tail_tokens_forward(const Tensor* X, Tensor* Y, int keep_k, int prefill_last_only) {
    if (!X || !Y || !X->data || !Y->data || X->ndim < 2 || Y->ndim != X->ndim) return;
    int B = X->shape[0];
    int S = X->shape[1];
    int out_s = Y->shape[1];
    if (B <= 0 || S <= 0 || out_s <= 0 || out_s > S) return;
    int expected_s = S;
    if (keep_k > 0) {
        if (prefill_last_only && S > keep_k) expected_s = 1;
        else expected_s = (S < keep_k) ? S : keep_k;
    }
    if (out_s > expected_s) out_s = expected_s;
    size_t inner = 1;
    for (int d = 2; d < X->ndim; ++d) inner *= (size_t)X->shape[d];
    size_t eb = crt_dtype_bytes(X->dtype);
    int start_s = S - out_s;
    size_t total = (size_t)B * (size_t)out_s * inner;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dx = crt_upload_input(0, X);
    void* dy = crt_prepare_output(1, Y);
    if (!dx || !dy) return;
#if defined(__CUDACC__)
    crt_slice_tail_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, crt_arch_stream(ws)>>>(
        total, S, out_s, start_s, inner, eb, dx, (int)X->dtype, dy, (int)Y->dtype
    );
#else
    for (size_t i = 0; i < total; ++i) {
        crt_eval_slice_tail(i, S, out_s, start_s, inner, eb, dx, (int)X->dtype, dy, (int)Y->dtype);
    }
#endif
    crt_download_output(Y, dy);
}

static bool crt_step_is_decode_graph_compatible(int op) {
    switch (op) {
        case GOP_TRT_ENGINE:
        case GOP_GATED_DELTANET:
        case GOP_NSA_BLOCK_SPARSE_ATTN:
        case GOP_PAGED_NSA_ATTN:
        case GOP_PAGED_NSA_KV_INT4:
        case GOP_PAGED_KV_INT4_APPEND:
        case GOP_LINEAR_ATTENTION:
        case GOP_MAMBA_SSM:
        case GOP_CAUSAL_CONV_STATE:
        case GOP_WHERE:
        case GOP_BATCH_NORM:
        case GOP_REDUCE_MEAN:
        case GOP_REDUCE_SUM:
        case GOP_REDUCE_MAX:
        case GOP_REDUCE_MIN:
        case GOP_LLM_SAMPLE:
            return false;
        default:
            return true;
    }
}

static bool crt_decode_output_spec_matches(
    const Tensor& graph_out,
    size_t cached_bytes,
    const OTPlanProbedOutSpec* expected_out
) {
    if (!expected_out) return true;
    if (graph_out.ndim != expected_out->ndim) return false;
    if ((int)graph_out.dtype != expected_out->dtype) return false;
    size_t graph_nb = graph_out.size * otplan_dt_itemsize(graph_out.dtype);
    if (graph_nb != expected_out->nbytes || cached_bytes != expected_out->nbytes) return false;
    for (int d = 0; d < graph_out.ndim && d < 8; ++d) {
        if (!graph_out.shape || graph_out.shape[d] != expected_out->shape[d]) return false;
    }
    return true;
}

static int crt_try_setup_decode_graph(
    CudaOTPlanContext* ctx,
    int batch_size,
    const OTPlanProbedOutSpec* expected_out
) {
    if (!ctx || ctx->decode_graph_disabled || batch_size <= 0) return 0;
    if (!ctx->kv_inplace_active || ctx->num_inputs != 1 || ctx->num_outputs != 1) {
        ctx->decode_graph_disabled = 1;
        return 0;
    }
    int in_s = ctx->input_slots[0];
    int out_s = ctx->output_slots[0];
    if (!crt_otplan_slot_is_direct_output(ctx, out_s)) {
        ctx->decode_graph_disabled = 1;
        return 0;
    }
    if (ctx->init_ndims[(size_t)in_s] != 2 || ctx->slots[(size_t)in_s].dtype != DTYPE_INT64) {
        ctx->decode_graph_disabled = 1;
        return 0;
    }
    for (const auto& st : ctx->steps) {
        if (!crt_step_is_decode_graph_compatible(st.opcode)) {
            ctx->decode_graph_disabled = 1;
            return 0;
        }
    }

    int saved_seq = ctx->cur_state_seq;
    int probe_seq = (saved_seq > 0) ? saved_seq : 1;
    ctx->decode_shapes_pool.assign((size_t)ctx->num_slots * 8U, 0);
    std::vector<Tensor> probe_slots = ctx->slots;
    for (uint32_t i = 0; i < ctx->num_slots; ++i) {
        int* sp = ctx->decode_shapes_pool.data() + (size_t)i * 8U;
        for (int d = 0; d < 8; ++d) sp[d] = ctx->shapes_pool[(size_t)i * 8U + (size_t)d];
        probe_slots[i].shape = (ctx->init_ndims[i] > 0) ? sp : nullptr;
    }
    probe_slots[(size_t)in_s].ndim = 2;
    probe_slots[(size_t)in_s].shape[0] = batch_size;
    probe_slots[(size_t)in_s].shape[1] = 1;
    probe_slots[(size_t)in_s].size = (size_t)batch_size;

    for (auto& sb : ctx->states) {
        int ps = sb.past_slot;
        if (sb.kind == OTPLAN_STORAGE_AUTO_POS_IDS && probe_slots[(size_t)ps].shape) {
            probe_slots[(size_t)ps].ndim = 2;
            probe_slots[(size_t)ps].shape[0] = batch_size;
            probe_slots[(size_t)ps].shape[1] = 1;
            probe_slots[(size_t)ps].size = (size_t)batch_size;
        } else if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && probe_slots[(size_t)ps].shape) {
            probe_slots[(size_t)ps].ndim = 4;
            probe_slots[(size_t)ps].shape[0] = batch_size;
            probe_slots[(size_t)ps].shape[2] = probe_seq;
            probe_slots[(size_t)ps].size = (size_t)batch_size * (size_t)probe_slots[(size_t)ps].shape[1] * (size_t)probe_seq * (size_t)probe_slots[(size_t)ps].shape[3];
        }
    }

    if (!otplan_propagate_dynamic_shapes(
            probe_slots.data(), ctx->slot_kinds.data(), ctx->slot_caps.data(),
            (int)ctx->num_slots, ctx->steps.data(), (int)ctx->num_steps)) {
        ctx->decode_graph_disabled = 1;
        return 0;
    }

    const Tensor& probed_graph_out = probe_slots[(size_t)out_s];
    size_t probed_graph_out_bytes = probed_graph_out.size * crt_dtype_bytes(probed_graph_out.dtype);
    if (probed_graph_out.ndim < 0 || probed_graph_out.ndim > 8 ||
        (probed_graph_out.ndim > 0 && !ctx->slots[(size_t)out_s].shape) ||
        !crt_decode_output_spec_matches(probed_graph_out, probed_graph_out_bytes, expected_out)) {
        return 0;
    }

    CrtWorkspace& ws = crt_workspace();
    ctx->decode_dev_slots = probe_slots;
    {
        std::lock_guard<std::mutex> lock(ws.mtx);
        ctx->dev_seq_cursor = (int32_t*)crt_raw_device_alloc(2 * sizeof(int32_t));
        ctx->dev_decode_in_tok = (int64_t*)crt_raw_device_alloc((size_t)batch_size * sizeof(int64_t));
        ctx->dev_decode_logits_bytes = probe_slots[(size_t)out_s].size * crt_dtype_bytes(probe_slots[(size_t)out_s].dtype);
        ctx->dev_decode_logits = crt_raw_device_alloc(ctx->dev_decode_logits_bytes > 0 ? ctx->dev_decode_logits_bytes : 64U);
        if (!ctx->dev_seq_cursor || !ctx->dev_decode_in_tok || !ctx->dev_decode_logits) {
            ctx->decode_graph_disabled = 1;
            return 0;
        }
        ctx->decode_dev_slots[(size_t)in_s].data = ctx->dev_decode_in_tok;
        ctx->decode_dev_slots[(size_t)out_s].data = ctx->dev_decode_logits;

        std::unordered_map<const void*, void*> host_to_dev;
        for (uint32_t i = 0; i < ctx->num_slots; ++i) {
            if ((int)i == in_s || (int)i == out_s) continue;
            const void* hp = probe_slots[i].data;
            if (!hp) continue;
            size_t cap_b = ctx->slot_caps[i] > 0 ? ctx->slot_caps[i] : (probe_slots[i].size * crt_dtype_bytes(probe_slots[i].dtype));
            if (void* uma_dp = crt_resolve_uma_dev_ptr(ws, hp, cap_b, false)) {
                ctx->decode_dev_slots[i].data = uma_dp;
                continue;
            }
            auto pit = ws.persistent_state_dev.find(hp);
            if (pit != ws.persistent_state_dev.end()) {
                ctx->decode_dev_slots[i].data = pit->second;
                continue;
            }
            auto sit = ws.static_cache.find(hp);
            if (sit != ws.static_cache.end()) {
                ctx->decode_dev_slots[i].data = sit->second.dev_ptr;
                continue;
            }
            if (ctx->slot_kinds[i] == OTPLAN_STORAGE_CONSTANT_BLOB) {
                if (!ctx->shared || !crt_shared_pin_slot_locked(ws, *ctx->shared, hp, cap_b)) {
                    crt_invalidate_decode_graph_locked(ws, ctx, false);
                    ctx->decode_graph_disabled = 1;
                    return 0;
                }
                auto sit2 = ws.static_cache.find(hp);
                if (sit2 == ws.static_cache.end() || !sit2->second.dev_ptr) {
                    crt_invalidate_decode_graph_locked(ws, ctx, false);
                    ctx->decode_graph_disabled = 1;
                    return 0;
                }
                ctx->decode_dev_slots[i].data = sit2->second.dev_ptr;
                continue;
            }
            auto hit = host_to_dev.find(hp);
            if (hit == host_to_dev.end()) {
                void* dp = crt_raw_device_alloc(cap_b > 64U ? cap_b : 64U);
                if (!dp) { ctx->decode_graph_disabled = 1; return 0; }
                ctx->decode_owned_dev_bufs.push_back(dp);
                host_to_dev[hp] = dp;
            }
            ctx->decode_dev_slots[i].data = host_to_dev[hp];
        }

        ctx->dev_pos_ids_ptr = nullptr;
        for (auto& sb : ctx->states) {
            if (sb.kind == OTPLAN_STORAGE_AUTO_POS_IDS) {
                ctx->dev_pos_ids_ptr = (int64_t*)ctx->decode_dev_slots[(size_t)sb.past_slot].data;
            }
        }
        crt_acquire_scratch(10, (size_t)batch_size * 128U * 32U * 2U * sizeof(float));
        crt_acquire_scratch(11, (size_t)batch_size * 128U * 32U * 256U * sizeof(float));
        ctx->decode_graph_pool_epoch = ws.pool_epoch;
    }

#if defined(__CUDACC__)
    {
        cudaStream_t st = nullptr;
        {
            std::lock_guard<std::mutex> lock(ws.mtx);
            st = crt_arch_stream(ws);
            ws.resident_dev_ptrs.clear();
            for (uint32_t i = 0; i < ctx->num_slots; ++i) {
                if (ctx->decode_dev_slots[i].data) ws.resident_dev_ptrs.insert(ctx->decode_dev_slots[i].data);
            }
        }
        g_crt_active_dev_seq_cursor = ctx->dev_seq_cursor;
        int cap_ok = 0;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            int run_ok = crt_dispatch_graph_steps(ctx->decode_dev_slots, ctx->steps.data(), (int)ctx->num_steps);
            if (cudaStreamEndCapture(st, &ctx->decode_cuda_graph) == cudaSuccess && run_ok && ctx->decode_cuda_graph) {
                if (cudaGraphInstantiate(&ctx->decode_cuda_graph_exec, ctx->decode_cuda_graph, 0) == cudaSuccess &&
                    ctx->decode_cuda_graph_exec != nullptr) {
                    cap_ok = 1;
                }
            }
        }
        g_crt_active_dev_seq_cursor = nullptr;
        {
            std::lock_guard<std::mutex> lock(ws.mtx);
            ws.resident_dev_ptrs.clear();
        }
        if (!cap_ok) {
            (void)cudaGetLastError();
            {
                std::lock_guard<std::mutex> lock(ws.mtx);
                crt_invalidate_decode_graph_locked(ws, ctx, false);
            }
            ctx->decode_graph_disabled = 1;
            return 0;
        }
        {
            std::lock_guard<std::mutex> lock(ws.mtx);
            ctx->decode_graph_pool_epoch = ws.pool_epoch;
        }
    }
#endif
    ctx->decode_graph_batch = batch_size;
    ctx->decode_graph_ready = 1;
    ctx->cuda_graph_captures += 1;
    return 1;
}

static int crt_run_decode_graph_step(
    CudaOTPlanContext* ctx,
    const int64_t* host_in_tokens,
    int batch_size,
    void* host_out_logits,
    bool copy_logits_to_host,
    const OTPlanProbedOutSpec* expected_out
) {
    if (!ctx || ctx->decode_graph_disabled || ctx->active_lora || batch_size <= 0) return 0;
    {
        CrtWorkspace& ws_chk = crt_workspace();
        std::lock_guard<std::mutex> lock(ws_chk.mtx);
        if (ctx->decode_graph_ready && ctx->decode_graph_pool_epoch != ws_chk.pool_epoch) {
            crt_invalidate_decode_graph_locked(ws_chk, ctx, false);
        }
    }
    if (!ctx->decode_graph_ready) {
        if (!crt_try_setup_decode_graph(ctx, batch_size, expected_out)) return 0;
    }
    if (ctx->decode_graph_batch != batch_size) return 0;
    int chk_out_s = ctx->output_slots[0];
    if (chk_out_s < 0 || (size_t)chk_out_s >= ctx->decode_dev_slots.size()) return 0;
    if (!crt_decode_output_spec_matches(
            ctx->decode_dev_slots[(size_t)chk_out_s], ctx->dev_decode_logits_bytes, expected_out)) {
        return 0;
    }
    for (auto& sb : ctx->states) {
        if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sb.max_seq_len > 0 && ctx->cur_state_seq + 1 > sb.max_seq_len) {
            return 0;
        }
    }

    int32_t cur_s = (int32_t)ctx->cur_state_seq;
    CrtWorkspace& ws = crt_workspace();
#if defined(__CUDACC__)
    cudaStream_t st = nullptr;
    {
        std::lock_guard<std::mutex> lock(ws.mtx);
        st = crt_arch_stream(ws);
        if (void* uma_in = crt_resolve_uma_dev_ptr(ws, host_in_tokens, (size_t)batch_size * sizeof(int64_t), true)) {
            cudaMemcpyAsync(ctx->dev_decode_in_tok, uma_in, (size_t)batch_size * sizeof(int64_t), cudaMemcpyDeviceToDevice, st);
        } else {
            cudaMemcpyAsync(ctx->dev_decode_in_tok, host_in_tokens, (size_t)batch_size * sizeof(int64_t), cudaMemcpyHostToDevice, st);
            ws.h2d_transfers += 1;
            ws.h2d_bytes += (size_t)batch_size * sizeof(int64_t);
        }
        crt_update_decode_cursor_and_pos_kernel<<<1, 32, 0, st>>>(ctx->dev_seq_cursor, cur_s, ctx->dev_pos_ids_ptr, batch_size);
    }
    if (cudaGraphLaunch(ctx->decode_cuda_graph_exec, st) != cudaSuccess) return 0;
    if (copy_logits_to_host && host_out_logits && ctx->dev_decode_logits_bytes > 0) {
        std::lock_guard<std::mutex> lock(ws.mtx);
        if (void* uma_out = crt_resolve_uma_dev_ptr(ws, host_out_logits, ctx->dev_decode_logits_bytes, true)) {
            cudaMemcpyAsync(uma_out, ctx->dev_decode_logits, ctx->dev_decode_logits_bytes, cudaMemcpyDeviceToDevice, st);
            cudaStreamSynchronize(st);
        } else {
            cudaMemcpyAsync(host_out_logits, ctx->dev_decode_logits, ctx->dev_decode_logits_bytes, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            ws.d2h_transfers += 1;
            ws.d2h_bytes += ctx->dev_decode_logits_bytes;
        }
    }
#else
    {
        std::lock_guard<std::mutex> lock(ws.mtx);
        if (crt_resolve_uma_dev_ptr(ws, host_in_tokens, (size_t)batch_size * sizeof(int64_t), true) == nullptr) {
            ws.h2d_transfers += 1;
            ws.h2d_bytes += (size_t)batch_size * sizeof(int64_t);
        }
        memcpy(ctx->dev_decode_in_tok, host_in_tokens, (size_t)batch_size * sizeof(int64_t));
        ctx->dev_seq_cursor[0] = cur_s;
        ctx->dev_seq_cursor[1] = cur_s + 1;
        if (ctx->dev_pos_ids_ptr) {
            for (int b = 0; b < batch_size; ++b) ctx->dev_pos_ids_ptr[b] = (int64_t)cur_s;
        }
        ws.resident_dev_ptrs.clear();
        for (uint32_t i = 0; i < ctx->num_slots; ++i) {
            if (ctx->decode_dev_slots[i].data) ws.resident_dev_ptrs.insert(ctx->decode_dev_slots[i].data);
        }
    }
    g_crt_active_dev_seq_cursor = ctx->dev_seq_cursor;
    int ok = crt_dispatch_graph_steps(ctx->decode_dev_slots, ctx->steps.data(), (int)ctx->num_steps);
    g_crt_active_dev_seq_cursor = nullptr;
    {
        std::lock_guard<std::mutex> lock(ws.mtx);
        ws.resident_dev_ptrs.clear();
        if (!ok) return 0;
        if (copy_logits_to_host && host_out_logits && ctx->dev_decode_logits_bytes > 0) {
            if (crt_resolve_uma_dev_ptr(ws, host_out_logits, ctx->dev_decode_logits_bytes, true) == nullptr) {
                ws.d2h_transfers += 1;
                ws.d2h_bytes += ctx->dev_decode_logits_bytes;
            }
            memcpy(host_out_logits, ctx->dev_decode_logits, ctx->dev_decode_logits_bytes);
        }
    }
#endif

    int next_s = ctx->cur_state_seq + 1;
    ctx->cur_state_seq = next_s;
    for (auto& sb : ctx->states) {
        if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) {
            int ps = sb.past_slot;
            if (ps >= 0 && (uint32_t)ps < ctx->num_slots && ctx->slots[(size_t)ps].ndim == 4) {
                ctx->slots[(size_t)ps].shape[0] = batch_size;
                ctx->slots[(size_t)ps].shape[2] = next_s;
                ctx->slots[(size_t)ps].size = (size_t)batch_size * (size_t)ctx->slots[(size_t)ps].shape[1] * (size_t)next_s * (size_t)ctx->slots[(size_t)ps].shape[3];
            }
        }
    }
    int out_s = ctx->output_slots[0];
    const Tensor& gout = ctx->decode_dev_slots[(size_t)out_s];
    ctx->slots[(size_t)out_s].ndim = gout.ndim;
    if (ctx->slots[(size_t)out_s].shape && gout.shape) {
        for (int d = 0; d < gout.ndim && d < 8; ++d) {
            ctx->slots[(size_t)out_s].shape[d] = gout.shape[d];
        }
    }
    ctx->slots[(size_t)out_s].size = gout.size;
    ctx->cuda_graph_launches += 1;
    return 1;
}

int otplan_cuda_graph_captured(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->decode_graph_ready : 0;
}

int otplan_cuda_graph_launches(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->cuda_graph_launches : 0;
}

int otplan_cuda_graph_captures(const void* handle) {
    return handle ? ((const CudaOTPlanContext*)handle)->cuda_graph_captures : 0;
}

int otplan_set_state_seq_len(void* handle, int new_seq_len) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx || new_seq_len < 0) return 0;
    if (new_seq_len == 0) return otplan_reset_state(handle);
    bool has_kv_seq = false;
    for (const auto& sb : ctx->states) {
        if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) { has_kv_seq = true; break; }
    }
    if (!has_kv_seq) {
        for (const auto& sb : ctx->states) {
            if (sb.kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
                if (new_seq_len > ctx->cur_state_seq) return 0;
                if (sb.max_seq_len > 0 && new_seq_len > sb.max_seq_len) return 0;
            }
        }
        ctx->cur_state_seq = new_seq_len;
        return 1;
    }
    if (new_seq_len > ctx->cur_state_seq) return 0;
    for (auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        if (sb.max_seq_len > 0 && new_seq_len > sb.max_seq_len) return 0;
        int ps = sb.past_slot;
        if (ps >= 0 && (uint32_t)ps < ctx->num_slots && ctx->slots[(size_t)ps].ndim == 4) {
            int B = ctx->slots[(size_t)ps].shape[0];
            int kvh = ctx->slots[(size_t)ps].shape[1];
            int dim = ctx->slots[(size_t)ps].shape[3];
            ctx->slots[(size_t)ps].shape[2] = new_seq_len;
            ctx->slots[(size_t)ps].size = (size_t)B * (size_t)kvh * (size_t)new_seq_len * (size_t)dim;
        }
    }
    ctx->cur_state_seq = new_seq_len;
    return 1;
}

int otplan_evict_kv_window(void* handle, int sink_tokens, int keep_recent) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx || sink_tokens < 0 || keep_recent <= 0) return 0;
    int cur_s = ctx->cur_state_seq;
    int target_s = sink_tokens + keep_recent;
    if (cur_s <= target_s) return 1;
    int src_recent_start = cur_s - keep_recent;
    if (src_recent_start <= sink_tokens) return 1;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    for (auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->slots[(size_t)ps].ndim != 4) continue;
        int B = ctx->slots[(size_t)ps].shape[0];
        int kvh = ctx->slots[(size_t)ps].shape[1];
        int dim = ctx->slots[(size_t)ps].shape[3];
        int stride_seq = (sb.in_place_alias && sb.max_seq_len >= cur_s) ? sb.max_seq_len : cur_s;
        size_t tok_b = (size_t)dim * otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        size_t head_stride_b = (size_t)stride_seq * tok_b;
        size_t dst_off_b = (size_t)sink_tokens * tok_b;
        size_t src_off_b = (size_t)src_recent_start * tok_b;
        size_t copy_b = (size_t)keep_recent * tok_b;
        int bh_total = B * kvh;

        if (sb.dev_ptr) {
#if defined(__CUDACC__)
            cudaStream_t st = crt_arch_stream(ws);
            size_t total_copy_b = (size_t)bh_total * copy_b;
            uint8_t* tmp_dev = (uint8_t*)crt_acquire_scratch(0, total_copy_b > 64U ? total_copy_b : 64U);
            if (!tmp_dev) return 0;
            crt_kv_evict_copy_kernel<<<(unsigned int)((total_copy_b + 255) / 256), 256, 0, st>>>(
                total_copy_b, bh_total, copy_b, 0, 0, copy_b, (const uint8_t*)sb.dev_ptr, tmp_dev
            );
            for (int bh = 0; bh < bh_total; ++bh) {
                cudaMemcpyAsync(
                    (uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b + dst_off_b,
                    (const uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b + src_off_b,
                    copy_b, cudaMemcpyDeviceToDevice, st
                );
            }
            cudaStreamSynchronize(st);
#else
            uint8_t* dbase = (uint8_t*)sb.dev_ptr;
            for (int bh = 0; bh < bh_total; ++bh) {
                uint8_t* hptr = dbase + (size_t)bh * head_stride_b;
                memmove(hptr + dst_off_b, hptr + src_off_b, copy_b);
            }
#endif
        } else if (sb.data_ptr()) {
#if defined(__CUDACC__)
            if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
            uint8_t* hbase = sb.data_ptr();
            for (int bh = 0; bh < bh_total; ++bh) {
                uint8_t* hptr = hbase + (size_t)bh * head_stride_b;
                memmove(hptr + dst_off_b, hptr + src_off_b, copy_b);
            }
        }
        ctx->slots[(size_t)ps].shape[2] = target_s;
        ctx->slots[(size_t)ps].size = (size_t)B * (size_t)kvh * (size_t)target_s * (size_t)dim;
    }
    ctx->cur_state_seq = target_s;
    return 1;
}

int otplan_step_decode_sample_masked(
    void* handle,
    const int64_t* input_tokens,
    int batch_size,
    const int64_t* history_ids,
    int history_len,
    const uint32_t* allowed_bitmask,
    int bitmask_words,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    float repetition_penalty,
    float presence_penalty,
    float frequency_penalty,
    const float* rng_uniform,
    int64_t* out_next_tokens
) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx || !input_tokens || !out_next_tokens || batch_size <= 0) return 0;
    if (ctx->num_inputs != 1 || ctx->num_outputs != 1) return 0;
    int out_s = ctx->output_slots[0];
    if (ctx->slots[(size_t)out_s].dtype != DTYPE_FLOAT32 || ctx->init_ndims[(size_t)out_s] != 3) return 0;
    int vocab = ctx->init_shapes[(size_t)out_s * 8U + 2U];
    if (vocab <= 0) return 0;

    OTPlanProbedOutSpec sample_expected{};
    sample_expected.ndim = 3;
    sample_expected.shape[0] = batch_size;
    sample_expected.shape[1] = 1;
    sample_expected.shape[2] = vocab;
    sample_expected.dtype = (int)DTYPE_FLOAT32;
    sample_expected.nbytes = (size_t)batch_size * (size_t)vocab * sizeof(float);
    if (crt_run_decode_graph_step(ctx, input_tokens, batch_size, nullptr, false, &sample_expected)) {
#if defined(__CUDACC__)
        CrtWorkspace& ws = crt_workspace();
        cudaStream_t st = nullptr;
        {
            std::lock_guard<std::mutex> lock(ws.mtx);
            st = crt_arch_stream(ws);
            if (!ctx->dev_sampled_tok) {
                ctx->dev_sampled_tok = (int64_t*)crt_raw_device_alloc((size_t)batch_size * sizeof(int64_t));
            }
            if (!ctx->dev_rng_buf) {
                ctx->dev_rng_buf = (float*)crt_raw_device_alloc((size_t)(batch_size > 8 ? batch_size : 8) * sizeof(float));
            }
            if (history_ids && history_len > 0 && (repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f)) {
                size_t need_h = (size_t)history_len * sizeof(int64_t);
                if (need_h > ctx->dev_hist_cap) {
                    if (ctx->dev_hist_buf) crt_raw_device_free(ctx->dev_hist_buf);
                    size_t alloc_h = need_h * 2U > 1024U ? need_h * 2U : 1024U;
                    ctx->dev_hist_buf = (int64_t*)crt_raw_device_alloc(alloc_h);
                    ctx->dev_hist_cap = alloc_h;
                }
                cudaMemcpyAsync(ctx->dev_hist_buf, history_ids, need_h, cudaMemcpyHostToDevice, st);
            }
            if (rng_uniform && ctx->dev_rng_buf) {
                cudaMemcpyAsync(ctx->dev_rng_buf, rng_uniform, (size_t)batch_size * sizeof(float), cudaMemcpyHostToDevice, st);
            }
            if (allowed_bitmask && bitmask_words > 0) {
                size_t need_m = (size_t)bitmask_words * sizeof(uint32_t);
                if (need_m > ctx->dev_vocab_mask_cap) {
                    if (ctx->dev_vocab_mask) crt_raw_device_free(ctx->dev_vocab_mask);
                    size_t alloc_m = need_m * 2U > 256U ? need_m * 2U : 256U;
                    ctx->dev_vocab_mask = (uint32_t*)crt_raw_device_alloc(alloc_m);
                    ctx->dev_vocab_mask_cap = alloc_m;
                }
                cudaMemcpyAsync(ctx->dev_vocab_mask, allowed_bitmask, need_m, cudaMemcpyHostToDevice, st);
            }
            crt_gpu_warp_sample_kernel<<<(unsigned int)batch_size, 256, 0, st>>>(
                (const float*)ctx->dev_decode_logits, vocab, batch_size,
                (history_ids && history_len > 0) ? ctx->dev_hist_buf : nullptr, history_len,
                (allowed_bitmask && bitmask_words > 0) ? ctx->dev_vocab_mask : nullptr, bitmask_words,
                top_k, temperature, top_p, min_p,
                repetition_penalty, presence_penalty, frequency_penalty,
                rng_uniform ? ctx->dev_rng_buf : nullptr,
                ctx->dev_sampled_tok
            );
            cudaMemcpyAsync(out_next_tokens, ctx->dev_sampled_tok, (size_t)batch_size * sizeof(int64_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            ws.d2h_transfers += 1;
            ws.d2h_bytes += (size_t)batch_size * sizeof(int64_t);
        }
        return 1;
#else
        if (!ctx->dev_sampled_tok) {
            CrtWorkspace& ws = crt_workspace();
            std::lock_guard<std::mutex> lock(ws.mtx);
            ctx->dev_sampled_tok = (int64_t*)crt_raw_device_alloc((size_t)batch_size * sizeof(int64_t));
        }
        const float* d_logits = (const float*)ctx->dev_decode_logits;
        std::vector<double> work((size_t)vocab);
        std::vector<int> counts((size_t)vocab, 0);
        std::vector<int> order((size_t)vocab);
        for (int b = 0; b < batch_size; ++b) {
            const float* row = d_logits + (size_t)b * (size_t)vocab;
            for (int v = 0; v < vocab; ++v) work[(size_t)v] = (double)row[v];
            if (history_ids && history_len > 0 &&
                (repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f)) {
                std::fill(counts.begin(), counts.end(), 0);
                int h_per_b = (batch_size == 1) ? history_len : (history_len / batch_size);
                const int64_t* hb = history_ids + (size_t)b * (size_t)h_per_b;
                for (int i = 0; i < h_per_b; ++i) {
                    int64_t tid = hb[i];
                    if (tid >= 0 && tid < (int64_t)vocab) counts[(size_t)tid] += 1;
                }
                double rep = (repetition_penalty > 0.0f) ? (double)repetition_penalty : 1.0;
                for (int v = 0; v < vocab; ++v) {
                    if (counts[(size_t)v] > 0) {
                        if (rep != 1.0) work[(size_t)v] = (work[(size_t)v] > 0.0) ? (work[(size_t)v] / rep) : (work[(size_t)v] * rep);
                        work[(size_t)v] -= (double)presence_penalty + (double)frequency_penalty * (double)counts[(size_t)v];
                    }
                }
            }
            int allowed_cnt = 0;
            if (allowed_bitmask && bitmask_words > 0) {
                for (int v = 0; v < vocab; ++v) {
                    int w = v >> 5;
                    if (w < bitmask_words && ((allowed_bitmask[w] >> (v & 31)) & 1U) != 0U) allowed_cnt++;
                }
                if (allowed_cnt > 0) {
                    for (int v = 0; v < vocab; ++v) {
                        int w = v >> 5;
                        if (w >= bitmask_words || ((allowed_bitmask[w] >> (v & 31)) & 1U) == 0U) work[(size_t)v] = -INFINITY;
                    }
                }
            }
            if (temperature <= 0.0f || top_k == 1) {
                int best_id = 0;
                double best_v = work[0];
                for (int v = 1; v < vocab; ++v) {
                    if (work[(size_t)v] > best_v) { best_v = work[(size_t)v]; best_id = v; }
                }
                ctx->dev_sampled_tok[b] = (int64_t)best_id;
                continue;
            }
            double inv_t = 1.0 / (double)temperature;
            double mx = -INFINITY;
            for (int v = 0; v < vocab; ++v) {
                if (isfinite(work[(size_t)v])) {
                    work[(size_t)v] *= inv_t;
                    if (work[(size_t)v] > mx) mx = work[(size_t)v];
                }
            }
            double sum_exp = 0.0;
            for (int v = 0; v < vocab; ++v) {
                work[(size_t)v] = (isfinite(work[(size_t)v]) && isfinite(mx)) ? exp(work[(size_t)v] - mx) : 0.0;
                sum_exp += work[(size_t)v];
                order[(size_t)v] = v;
            }
            if (sum_exp > 0.0) {
                for (int v = 0; v < vocab; ++v) work[(size_t)v] /= sum_exp;
            }
            int eff_k = (top_k > 0 && top_k < vocab) ? top_k : vocab;
            if (allowed_cnt > 0 && eff_k > allowed_cnt) eff_k = allowed_cnt;
            for (int i = 0; i < eff_k; ++i) {
                int best = i;
                for (int j = i + 1; j < vocab; ++j) {
                    double pj = work[(size_t)order[(size_t)j]];
                    double pb = work[(size_t)order[(size_t)best]];
                    if (pj > pb || (pj == pb && order[(size_t)j] < order[(size_t)best])) best = j;
                }
                int tmp = order[(size_t)i];
                order[(size_t)i] = order[(size_t)best];
                order[(size_t)best] = tmp;
            }
            int kept = eff_k;
            if (min_p > 0.0f && kept > 1) {
                double thresh = work[(size_t)order[0]] * (double)min_p;
                int mk = 1;
                while (mk < kept && work[(size_t)order[(size_t)mk]] >= thresh) mk++;
                kept = mk;
            }
            if (top_p > 0.0f && top_p < 1.0f && kept > 1) {
                double cum = 0.0;
                int pk = 0;
                while (pk < kept) {
                    cum += work[(size_t)order[(size_t)pk]];
                    pk++;
                    if (cum >= (double)top_p) break;
                }
                kept = (pk < 1) ? 1 : pk;
            }
            double kept_sum = 0.0;
            for (int i = 0; i < kept; ++i) kept_sum += work[(size_t)order[(size_t)i]];
            double u = rng_uniform ? (double)rng_uniform[b] : 0.0;
            if (u < 0.0) u = 0.0;
            if (u >= 1.0) u = 0.9999999403953552;
            int chosen = order[0];
            if (kept_sum > 0.0) {
                double target = u * kept_sum, acc_p = 0.0;
                chosen = order[(size_t)(kept - 1)];
                for (int i = 0; i < kept; ++i) {
                    acc_p += work[(size_t)order[(size_t)i]];
                    if (target < acc_p) { chosen = order[(size_t)i]; break; }
                }
            }
            ctx->dev_sampled_tok[b] = (int64_t)chosen;
        }
        {
            CrtWorkspace& ws = crt_workspace();
            std::lock_guard<std::mutex> lock(ws.mtx);
            memcpy(out_next_tokens, ctx->dev_sampled_tok, (size_t)batch_size * sizeof(int64_t));
            if (crt_resolve_uma_dev_ptr(ws, out_next_tokens, (size_t)batch_size * sizeof(int64_t), true) == nullptr) {
                ws.d2h_transfers += 1;
                ws.d2h_bytes += (size_t)batch_size * sizeof(int64_t);
            }
        }
        return 1;
#endif
    }

    std::vector<float> logits_buf((size_t)batch_size * (size_t)vocab, 0.0f);
    const void* in_bufs[1] = {input_tokens};
    int in_ndims[1] = {2};
    int shp0[2] = {batch_size, 1};
    const int* in_shapes[1] = {shp0};
    void* out_bufs[1] = {logits_buf.data()};
    int out_ndims[1] = {0};
    int oshp0[8] = {0};
    int* out_shapes[1] = {oshp0};
    size_t out_nb[1] = {0};
    if (!otplan_execute_dynamic(handle, in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb)) return 0;

    int l_shp[2] = {batch_size, vocab};
    Tensor t_logits = {logits_buf.data(), l_shp, 2, logits_buf.size(), DTYPE_FLOAT32};
    int h_shp[2] = {1, history_len > 0 ? history_len : 0};
    Tensor t_hist = {(void*)history_ids, h_shp, 2, history_len > 0 ? (size_t)history_len : 0U, DTYPE_INT64};
    int r_shp[1] = {batch_size};
    float zero_u[8] = {0.0f};
    const float* r_ptr = rng_uniform ? rng_uniform : zero_u;
    Tensor t_rng = {(void*)r_ptr, r_shp, 1, (size_t)batch_size, DTYPE_FLOAT32};
    int o_shp[1] = {batch_size};
    Tensor t_out = {out_next_tokens, o_shp, 1, (size_t)batch_size, DTYPE_INT64};
    llm_sample_logits_masked_forward(
        &t_logits,
        (history_ids && history_len > 0) ? &t_hist : nullptr,
        (rng_uniform != nullptr || batch_size <= 8) ? &t_rng : nullptr,
        allowed_bitmask, bitmask_words,
        &t_out,
        top_k, temperature, top_p, min_p,
        repetition_penalty, presence_penalty, frequency_penalty
    );
    return 1;
}

int otplan_step_decode_sample(
    void* handle,
    const int64_t* input_tokens,
    int batch_size,
    const int64_t* history_ids,
    int history_len,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    float repetition_penalty,
    float presence_penalty,
    float frequency_penalty,
    const float* rng_uniform,
    int64_t* out_next_tokens
) {
    return otplan_step_decode_sample_masked(
        handle, input_tokens, batch_size, history_ids, history_len,
        nullptr, 0, top_k, temperature, top_p, min_p,
        repetition_penalty, presence_penalty, frequency_penalty,
        rng_uniform, out_next_tokens
    );
}

}


size_t otplan_kv_bytes_per_token(const void* handle) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    size_t per_tok = 0;
    for (const auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->init_ndims[(size_t)ps] != 4) continue;
        int B = ctx->init_shapes[(size_t)ps * 8U + 0U];
        int kvh = ctx->init_shapes[(size_t)ps * 8U + 1U];
        int dim = ctx->init_shapes[(size_t)ps * 8U + 3U];
        size_t eb = otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        per_tok += (size_t)B * (size_t)kvh * (size_t)dim * eb;
    }
    return per_tok;
}

int otplan_export_kv_prefix(const void* handle, int num_tokens, void* out_buf, size_t buf_cap) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx || num_tokens <= 0 || num_tokens > ctx->cur_state_seq || !out_buf) return 0;
    size_t per_tok = otplan_kv_bytes_per_token(handle);
    size_t needed = per_tok * (size_t)num_tokens;
    if (per_tok == 0 || buf_cap < needed) return 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
    uint8_t* dst = (uint8_t*)out_buf;
    size_t off = 0;
    int cur_s = ctx->cur_state_seq;
    for (const auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->init_ndims[(size_t)ps] != 4) continue;
        int B = ctx->init_shapes[(size_t)ps * 8U + 0U];
        int kvh = ctx->init_shapes[(size_t)ps * 8U + 1U];
        int dim = ctx->init_shapes[(size_t)ps * 8U + 3U];
        size_t tok_b = (size_t)dim * otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        int stride_seq = (sb.in_place_alias && sb.max_seq_len >= cur_s) ? sb.max_seq_len : cur_s;
        size_t head_stride_b = (size_t)stride_seq * tok_b;
        size_t copy_b = (size_t)num_tokens * tok_b;
        int bh_total = B * kvh;
        if (sb.dev_ptr) {
#if defined(__CUDACC__)
            for (int bh = 0; bh < bh_total; ++bh) {
                cudaMemcpy(dst + off, (const uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b, copy_b, cudaMemcpyDeviceToHost);
                off += copy_b;
            }
#else
            for (int bh = 0; bh < bh_total; ++bh) {
                memcpy(dst + off, (const uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b, copy_b);
                off += copy_b;
            }
#endif
        } else if (sb.data_ptr()) {
            const uint8_t* hbase = sb.data_ptr();
            for (int bh = 0; bh < bh_total; ++bh) {
                memcpy(dst + off, hbase + (size_t)bh * head_stride_b, copy_b);
                off += copy_b;
            }
        }
    }
    return (off == needed) ? 1 : 0;
}

int otplan_import_kv_prefix(void* handle, int num_tokens, const void* in_buf, size_t buf_size) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx || num_tokens < 0) return 0;
    if (num_tokens == 0) return otplan_reset_state(handle);
    if (!in_buf) return 0;
    size_t per_tok = otplan_kv_bytes_per_token(handle);
    size_t needed = per_tok * (size_t)num_tokens;
    if (per_tok == 0 || buf_size < needed) return 0;

    for (const auto& sb : ctx->states) {
        if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sb.max_seq_len > 0 && num_tokens > sb.max_seq_len) {
            return 0;
        }
    }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
    const uint8_t* src = (const uint8_t*)in_buf;
    size_t off = 0;
    for (auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->init_ndims[(size_t)ps] != 4) continue;
        int B = ctx->init_shapes[(size_t)ps * 8U + 0U];
        int kvh = ctx->init_shapes[(size_t)ps * 8U + 1U];
        int dim = ctx->init_shapes[(size_t)ps * 8U + 3U];
        size_t tok_b = (size_t)dim * otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        int stride_seq = (sb.in_place_alias && sb.max_seq_len >= num_tokens) ? sb.max_seq_len : num_tokens;
        size_t head_stride_b = (size_t)stride_seq * tok_b;
        size_t copy_b = (size_t)num_tokens * tok_b;
        int bh_total = B * kvh;
        if (sb.dev_ptr) {
#if defined(__CUDACC__)
            for (int bh = 0; bh < bh_total; ++bh) {
                cudaMemcpy((uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b, src + off, copy_b, cudaMemcpyHostToDevice);
                off += copy_b;
            }
#else
            for (int bh = 0; bh < bh_total; ++bh) {
                memcpy((uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b, src + off, copy_b);
                off += copy_b;
            }
#endif
        }
        if (sb.data_ptr()) {
            uint8_t* hbase = sb.data_ptr();
            size_t loff = (sb.dev_ptr != nullptr) ? (off - (size_t)bh_total * copy_b) : off;
            for (int bh = 0; bh < bh_total; ++bh) {
                memcpy(hbase + (size_t)bh * head_stride_b, src + loff, copy_b);
                loff += copy_b;
            }
            if (!sb.dev_ptr) off = loff;
        }
        ctx->slots[(size_t)ps].shape[0] = B;
        ctx->slots[(size_t)ps].shape[1] = kvh;
        ctx->slots[(size_t)ps].shape[2] = num_tokens;
        ctx->slots[(size_t)ps].shape[3] = dim;
        ctx->slots[(size_t)ps].size = (size_t)B * (size_t)kvh * (size_t)num_tokens * (size_t)dim;
    }
    ctx->cur_state_seq = num_tokens;
    ctx->shapes_dirty = 1;
    return (off == needed) ? 1 : 0;
}

const char* orinflow_version_string(void) { return "1.0.0"; }
int orinflow_abi_version(void) { return 13; }

void* otplan_clone_workspace(const void* base_handle) {
    const auto* b = (const CudaOTPlanContext*)base_handle;
    if (!b || !b->shared) return nullptr;
    if (b->is_hibernated && !otplan_wake(const_cast<void*>(base_handle), 1)) return nullptr;
    auto* c = new (std::nothrow) CudaOTPlanContext();
    if (!c) return nullptr;
    c->shared = b->shared;
    c->counted_active = false;
    c->num_slots = b->num_slots;
    c->num_steps = b->num_steps;
    c->num_inputs = b->num_inputs;
    c->num_outputs = b->num_outputs;
    c->num_arena_buffers = b->num_arena_buffers;
    c->total_arena_bytes = b->total_arena_bytes;
    c->unpooled_bytes = b->unpooled_bytes;
    c->inputs = b->inputs;
    c->outputs = b->outputs;
    c->input_slots = b->input_slots;
    c->output_slots = b->output_slots;
    c->exec_output_slots = b->exec_output_slots;
    c->init_shapes = b->init_shapes;
    c->shapes_pool = b->init_shapes;
    c->init_ndims = b->init_ndims;
    c->init_sizes = b->init_sizes;
    c->slot_caps = b->slot_caps;
    c->slot_kinds = b->slot_kinds;
    c->slot_arena_ids = b->slot_arena_ids;
    c->const_blob_bytes = b->const_blob_bytes;
    c->steps = b->steps;
    c->is_mmapped = 0;
    c->active_lora = b->active_lora;
    c->lora_scale_mult = b->lora_scale_mult;
    c->decode_graph_disabled = b->decode_graph_disabled;
    c->arena_caps_saved = b->arena_caps_saved;
    c->arena_bufs.resize(b->num_arena_buffers);
    c->arena_ptrs_raw.assign(b->num_arena_buffers, nullptr);
    for (uint32_t a = 0; a < b->num_arena_buffers; ++a) {
        size_t csz = (a < b->arena_caps_saved.size() && b->arena_caps_saved[a] >= 64U) ? b->arena_caps_saved[a] : 64U;
        c->arena_bufs[a].assign(csz, 0);
        c->arena_ptrs_raw[a] = c->arena_bufs[a].data();
    }
    c->slots.resize(b->num_slots);
    for (uint32_t s = 0; s < b->num_slots; ++s) {
        c->slots[s].ndim = c->init_ndims[s];
        c->slots[s].shape = (c->init_ndims[s] > 0) ? (c->shapes_pool.data() + (size_t)s * 8U) : nullptr;
        c->slots[s].size = c->init_sizes[s];
        c->slots[s].dtype = b->slots[s].dtype;
        if (c->slot_kinds[s] == OTPLAN_STORAGE_CONSTANT_BLOB) {
            c->slots[s].data = (b->slots[s].data == &b->dummy_word) ? (void*)&c->dummy_word : b->slots[s].data;
        } else if (c->slot_kinds[s] == OTPLAN_STORAGE_ARENA_POOL) {
            int aid = (s < c->slot_arena_ids.size()) ? c->slot_arena_ids[s] : -1;
            if (aid >= 0 && (uint32_t)aid < c->num_arena_buffers && c->slot_caps[s] > 0) {
                c->slots[s].data = (void*)c->arena_ptrs_raw[(size_t)aid];
            } else {
                c->slots[s].data = (void*)&c->dummy_word;
            }
        } else {
            c->slots[s].data = &c->dummy_word;
        }
    }

    const char* sim_clone_fail = getenv("ONNX_CUDA_SIMULATE_CLONE_ALLOC_FAIL");
    bool inject_clone_fail = (sim_clone_fail && sim_clone_fail[0] == '1');
    bool alloc_ok = true;
    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        c->states.resize(b->states.size());
        for (size_t i = 0; i < b->states.size(); ++i) {
            const auto& src_sb = b->states[i];
            auto& sb = c->states[i];
            sb.past_slot = src_sb.past_slot;
            sb.present_slot = src_sb.present_slot;
            sb.kind = src_sb.kind;
            sb.max_seq_len = src_sb.max_seq_len;
            sb.cap_bytes = src_sb.cap_bytes;
            sb.in_place_alias = src_sb.in_place_alias;
            size_t cap_al = (sb.cap_bytes + 63U) & ~(size_t)63U;
            sb.buf.assign(cap_al, 0);
            if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ ||
                sb.kind == OTPLAN_STORAGE_PERSISTENT_STATE ||
                sb.kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
                if (inject_clone_fail && i + 1 == b->states.size()) {
                    alloc_ok = false;
                    break;
                }
                sb.dev_ptr = crt_raw_device_alloc(cap_al);
                if (!sb.dev_ptr) {
                    alloc_ok = false;
                    break;
                }
#if defined(__CUDACC__)
                cudaMemset(sb.dev_ptr, 0, cap_al);
#else
                memset(sb.dev_ptr, 0, cap_al);
#endif
                ws.persistent_state_dev[sb.data_ptr()] = sb.dev_ptr;
            } else if (inject_clone_fail && i + 1 == b->states.size()) {
                alloc_ok = false;
                break;
            }
            c->slots[(size_t)sb.past_slot].data = sb.data_ptr();
            if ((sb.kind == OTPLAN_STORAGE_PERSISTENT_STATE || sb.kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) && sb.dev_ptr &&
                sb.present_slot >= 0 && (uint32_t)sb.present_slot < c->num_slots) {
                bool is_ext_out = false;
                for (int eo : c->output_slots) {
                    if (eo == sb.present_slot) { is_ext_out = true; break; }
                }
                if (!is_ext_out) sb.in_place_alias = 1;
            }
            if (sb.in_place_alias && sb.present_slot >= 0 && (uint32_t)sb.present_slot < c->num_slots) {
                c->slots[(size_t)sb.present_slot].data = sb.data_ptr();
                if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) c->kv_inplace_active = 1;
            }
            if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && c->slots[(size_t)sb.past_slot].ndim == 4) {
                c->slots[(size_t)sb.past_slot].shape[2] = 0;
                c->slots[(size_t)sb.past_slot].size = 0;
            }
        }
        if (alloc_ok && inject_clone_fail && b->states.empty()) {
            alloc_ok = false;
        }
        if (alloc_ok) {
            if (c->shared->active_sessions == 0) {
                if (!crt_shared_pin_all_locked(ws, *c->shared, false)) {
                    alloc_ok = false;
                }
            }
        }
        if (alloc_ok) {
            c->shared->active_sessions += 1;
            c->counted_active = true;
        }
    }
    if (!alloc_ok) {
        otplan_destroy(c);
        return nullptr;
    }
    crt_prof_track_cuda_session(c);
    return c;
}

int otplan_export_kv_range(const void* handle, int start_token, int num_tokens, void* out_buf, size_t buf_cap) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx || start_token < 0 || num_tokens <= 0 || start_token + num_tokens > ctx->cur_state_seq || !out_buf) return 0;
    size_t per_tok = otplan_kv_bytes_per_token(handle);
    size_t needed = per_tok * (size_t)num_tokens;
    if (per_tok == 0 || buf_cap < needed) return 0;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
    uint8_t* dst = (uint8_t*)out_buf;
    size_t off = 0;
    int cur_s = ctx->cur_state_seq;
    for (const auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->init_ndims[(size_t)ps] != 4) continue;
        int B = ctx->init_shapes[(size_t)ps * 8U + 0U];
        int kvh = ctx->init_shapes[(size_t)ps * 8U + 1U];
        int dim = ctx->init_shapes[(size_t)ps * 8U + 3U];
        size_t tok_b = (size_t)dim * otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        int stride_seq = (sb.in_place_alias && sb.max_seq_len >= cur_s) ? sb.max_seq_len : cur_s;
        size_t head_stride_b = (size_t)stride_seq * tok_b;
        size_t start_b = (size_t)start_token * tok_b;
        size_t copy_b = (size_t)num_tokens * tok_b;
        int bh_total = B * kvh;
        if (sb.dev_ptr) {
            for (int bh = 0; bh < bh_total; ++bh) {
#if defined(__CUDACC__)
                cudaMemcpy(dst + off, (const uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b + start_b, copy_b, cudaMemcpyDeviceToHost);
#else
                memcpy(dst + off, (const uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b + start_b, copy_b);
#endif
                off += copy_b;
            }
        } else if (sb.data_ptr()) {
            const uint8_t* hbase = sb.data_ptr();
            for (int bh = 0; bh < bh_total; ++bh) {
                memcpy(dst + off, hbase + (size_t)bh * head_stride_b + start_b, copy_b);
                off += copy_b;
            }
        }
    }
    return (off == needed) ? 1 : 0;
}

int otplan_import_kv_range(void* handle, int dst_start_token, int num_tokens, int new_total_seq, const void* in_buf, size_t buf_size) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx || dst_start_token < 0 || num_tokens < 0 || new_total_seq < dst_start_token + num_tokens) return 0;
    if (num_tokens == 0) return otplan_set_state_seq_len(handle, new_total_seq);
    if (!in_buf) return 0;
    size_t per_tok = otplan_kv_bytes_per_token(handle);
    size_t needed = per_tok * (size_t)num_tokens;
    if (per_tok == 0 || buf_size < needed) return 0;
    for (const auto& sb : ctx->states) {
        if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sb.max_seq_len > 0 && new_total_seq > sb.max_seq_len) return 0;
    }
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
    const uint8_t* src = (const uint8_t*)in_buf;
    size_t off = 0;
    for (auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->init_ndims[(size_t)ps] != 4) continue;
        int B = ctx->init_shapes[(size_t)ps * 8U + 0U];
        int kvh = ctx->init_shapes[(size_t)ps * 8U + 1U];
        int dim = ctx->init_shapes[(size_t)ps * 8U + 3U];
        size_t tok_b = (size_t)dim * otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        int stride_seq = (sb.in_place_alias && sb.max_seq_len >= new_total_seq) ? sb.max_seq_len : new_total_seq;
        size_t head_stride_b = (size_t)stride_seq * tok_b;
        size_t start_b = (size_t)dst_start_token * tok_b;
        size_t copy_b = (size_t)num_tokens * tok_b;
        int bh_total = B * kvh;
        if (sb.dev_ptr) {
            for (int bh = 0; bh < bh_total; ++bh) {
#if defined(__CUDACC__)
                cudaMemcpy((uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b + start_b, src + off, copy_b, cudaMemcpyHostToDevice);
#else
                memcpy((uint8_t*)sb.dev_ptr + (size_t)bh * head_stride_b + start_b, src + off, copy_b);
#endif
                off += copy_b;
            }
        }
        if (sb.data_ptr()) {
            uint8_t* hbase = sb.data_ptr();
            size_t loff = (sb.dev_ptr != nullptr) ? (off - (size_t)bh_total * copy_b) : off;
            for (int bh = 0; bh < bh_total; ++bh) {
                memcpy(hbase + (size_t)bh * head_stride_b + start_b, src + loff, copy_b);
                loff += copy_b;
            }
            if (!sb.dev_ptr) off = loff;
        }
        ctx->slots[(size_t)ps].shape[0] = B;
        ctx->slots[(size_t)ps].shape[1] = kvh;
        ctx->slots[(size_t)ps].shape[2] = new_total_seq;
        ctx->slots[(size_t)ps].shape[3] = dim;
        ctx->slots[(size_t)ps].size = (size_t)B * (size_t)kvh * (size_t)new_total_seq * (size_t)dim;
    }
    ctx->cur_state_seq = new_total_seq;
    ctx->shapes_dirty = 1;
    return (off == needed) ? 1 : 0;
}

static OTLoraContext* crt_otlora_parse(const void* data, size_t size, int zero_copy) {
    if (!data || size < sizeof(OTLoraFileHeader)) return nullptr;
    const uint8_t* base = (const uint8_t*)data;
    OTLoraFileHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, OTLORA_MAGIC, 8) != 0 || hdr.version != OTLORA_VERSION || hdr.num_entries > 65536U) return nullptr;
    size_t tbl_b = (size_t)hdr.num_entries * sizeof(OTLoraEntryDesc);
    size_t blob_off = ((sizeof(OTLoraFileHeader) + tbl_b) + 63U) & ~(size_t)63U;
    if (blob_off > size || size - blob_off < (size_t)hdr.blob_bytes) return nullptr;
    auto* lc = (OTLoraContext*)calloc(1, sizeof(OTLoraContext));
    if (!lc) return nullptr;
    lc->num_entries = hdr.num_entries;
    lc->default_rank = hdr.default_rank;
    lc->default_alpha = hdr.default_alpha;
    lc->blob_bytes = (size_t)hdr.blob_bytes;
    lc->entries = (OTLoraEntryDesc*)calloc(hdr.num_entries ? hdr.num_entries : 1, sizeof(OTLoraEntryDesc));
    if (!lc->entries) { free(lc); return nullptr; }
    if (tbl_b > 0) memcpy(lc->entries, base + sizeof(OTLoraFileHeader), tbl_b);
    for (uint32_t i = 0; i < hdr.num_entries; ++i) {
        const OTLoraEntryDesc& e = lc->entries[i];
        size_t eb = (e.dtype == DTYPE_FLOAT16) ? 2U : 4U;
        if (e.k_dim <= 0 || e.n_dim <= 0 || e.rank <= 0) { free(lc->entries); free(lc); return nullptr; }
        if (e.a_offset + (size_t)e.k_dim * (size_t)e.rank * eb > lc->blob_bytes ||
            e.b_offset + (size_t)e.rank * (size_t)e.n_dim * eb > lc->blob_bytes) {
            free(lc->entries); free(lc); return nullptr;
        }
    }
    if (zero_copy) {
        lc->blob = base + blob_off;
        lc->owns_blob = 0;
    } else if (lc->blob_bytes > 0) {
        lc->owned_blob = (uint8_t*)malloc(lc->blob_bytes);
        if (!lc->owned_blob) { free(lc->entries); free(lc); return nullptr; }
        memcpy(lc->owned_blob, base + blob_off, lc->blob_bytes);
        lc->blob = lc->owned_blob;
        lc->owns_blob = 1;
    }
    return lc;
}

void* otlora_load_buffer(const void* data, size_t size) { return crt_otlora_parse(data, size, 0); }

void* otlora_load_file(const char* path) {
    if (!path) return nullptr;
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size >= (off_t)sizeof(OTLoraFileHeader)) {
            size_t msz = (size_t)st.st_size;
            void* mptr = mmap(nullptr, msz, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (mptr != MAP_FAILED) {
                OTLoraContext* lc = crt_otlora_parse(mptr, msz, 1);
                if (!lc) { munmap(mptr, msz); return nullptr; }
                lc->mmap_base = mptr;
                lc->mmap_size = msz;
                lc->is_mmapped = 1;
                return lc;
            }
        } else {
            close(fd);
        }
    }
    return nullptr;
}

void otlora_destroy(void* lora_handle) {
    auto* lc = (OTLoraContext*)lora_handle;
    if (!lc) return;
    if (lc->owns_blob && lc->owned_blob) free(lc->owned_blob);
    if (lc->is_mmapped && lc->mmap_base && lc->mmap_size > 0) munmap(lc->mmap_base, lc->mmap_size);
    free(lc->entries);
    free(lc);
}

int otlora_num_entries(const void* lora_handle) {
    return lora_handle ? (int)((const OTLoraContext*)lora_handle)->num_entries : 0;
}

int otplan_attach_lora(void* plan_handle, const void* lora_handle, float scale_mult) {
    auto* ctx = (CudaOTPlanContext*)plan_handle;
    if (!ctx || !lora_handle) return 0;
    ctx->active_lora = (const OTLoraContext*)lora_handle;
    ctx->lora_scale_mult = scale_mult;
    ctx->decode_graph_disabled = 1;
    return 1;
}

int otplan_detach_lora(void* plan_handle) {
    auto* ctx = (CudaOTPlanContext*)plan_handle;
    if (!ctx) return 0;
    ctx->active_lora = nullptr;
    ctx->lora_scale_mult = 1.0f;
    ctx->decode_graph_disabled = 0;
    return 1;
}

int otplan_active_lora_entries(const void* plan_handle) {
    const auto* ctx = (const CudaOTPlanContext*)plan_handle;
    return (ctx && ctx->active_lora) ? (int)ctx->active_lora->num_entries : 0;
}

static inline int crt_largest_pow2_div(int d) {
    int p = 1;
    while ((p << 1) <= d && (d % (p << 1)) == 0) p <<= 1;
    return p;
}

static inline void crt_fwht_norm_f32(float* x, int dim, int blk) {
    if (blk <= 1 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    float inv = 1.0f / sqrtf((float)blk);
    for (int off = 0; off < dim; off += blk) {
        float* v = x + off;
        for (int len = 1; len < blk; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < blk; i += step) {
                for (int j = 0; j < len; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) v[i] *= inv;
    }
}

void fwht_last_dim_forward(const Tensor* input, Tensor* output, int block_size) {
    if (!input || !output || !input->data || !output->data || input->ndim < 1) return;
    int dim = input->shape[input->ndim - 1];
    if (dim <= 0 || output->size != input->size) return;
    int blk = (block_size > 0) ? block_size : crt_largest_pow2_div(dim);
    if (blk <= 0 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;
    size_t rows = input->size / (size_t)dim;
    std::vector<float> row((size_t)dim);
    for (size_t r = 0; r < rows; ++r) {
        size_t base = r * (size_t)dim;
        for (int d = 0; d < dim; ++d) row[(size_t)d] = (float)crt_read_as_double(din, (int)input->dtype, base + (size_t)d);
        crt_fwht_norm_f32(row.data(), dim, blk);
        for (int d = 0; d < dim; ++d) crt_write_from_double(dout, (int)output->dtype, base + (size_t)d, (double)row[(size_t)d]);
    }
    crt_download_output(output, dout);
}

static inline int8_t crt_unpack_i4(const uint8_t* p, int d) {
    uint8_t b = p[d >> 1];
    uint8_t nib = (d & 1) ? ((b >> 4) & 0x0FU) : (b & 0x0FU);
    return (nib & 0x08U) ? (int8_t)(nib | 0xF0U) : (int8_t)nib;
}

void flash_attention_kv_int4_strided_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i4, const Tensor* past_v_i4,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i4, Tensor* pres_v_i4,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap,
    int kv_seq_stride, int use_hadamard
) {
    if (!Q || !K || !V || !Y || !pres_k_i4 || !pres_v_i4 || !pres_ks || !pres_vs) return;
    int rank = Q->ndim, B = Q->shape[0];
    int qh = (rank == 4) ? Q->shape[1] : q_num_heads;
    int kvh = (rank == 4) ? K->shape[1] : kv_num_heads;
    if (B <= 0 || qh <= 0 || kvh <= 0 || (qh % kvh) != 0) return;
    int q_seq = (rank == 4) ? Q->shape[2] : Q->shape[1];
    int cur_seq = (rank == 4) ? K->shape[2] : K->shape[1];
    int hd = (rank == 4) ? Q->shape[3] : (Q->shape[2] / qh);
    int vd = (rank == 4) ? V->shape[3] : (V->shape[2] / kvh);
    int past_seq = (past_k_i4 && past_k_i4->data && past_k_i4->ndim == 4) ? past_k_i4->shape[2] : 0;
    int tot_seq = past_seq + cur_seq;
    int seq_stride = (kv_seq_stride >= tot_seq) ? kv_seq_stride : tot_seq;
    int past_stride = (kv_seq_stride >= past_seq && kv_seq_stride > 0) ? kv_seq_stride : past_seq;
    int had_k = use_hadamard ? crt_largest_pow2_div(hd) : 1;
    int had_v = use_hadamard ? crt_largest_pow2_div(vd) : 1;
    int p_hd = (hd + 1) / 2, p_vd = (vd + 1) / 2;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dq = crt_upload_input(0, Q);
    const void* dk = crt_upload_input(1, K);
    const void* dv = crt_upload_input(2, V);
    const void* dbias = (attn_bias && attn_bias->data && attn_bias->size > 0) ? crt_upload_input(3, attn_bias) : nullptr;
    const void* dpk = (past_seq > 0 && past_k_i4 && past_k_i4->data) ? crt_upload_input(4, past_k_i4) : nullptr;
    const void* dpv = (past_seq > 0 && past_v_i4 && past_v_i4->data) ? crt_upload_input(5, past_v_i4) : nullptr;
    const void* dpks = (past_seq > 0 && past_ks && past_ks->data) ? crt_upload_input(6, past_ks) : nullptr;
    const void* dpvs = (past_seq > 0 && past_vs && past_vs->data) ? crt_upload_input(7, past_vs) : nullptr;
    void* dy = crt_prepare_output(8, Y);
    void* dnk = crt_prepare_output(9, pres_k_i4);
    void* dnv = crt_prepare_output(10, pres_v_i4);
    void* dnks = crt_prepare_output(11, pres_ks);
    void* dnvs = crt_prepare_output(12, pres_vs);
    if (!dq || !dk || !dv || !dy || !dnk || !dnv || !dnks || !dnvs) return;

    auto quant_append_host_sim = [&](const void* pq_p, const void* ps_p, const void* cf_p, int dt_cf, void* nq_p, void* ns_p, int dim, int pdim, int hblk) {
        auto* dst_q = (uint8_t*)nq_p;
        auto* dst_s = (float*)ns_p;
        const auto* pq = (const uint8_t*)pq_p;
        const auto* ps = (const float*)ps_p;
        bool inp = (pq == dst_q && ps == dst_s && seq_stride == past_stride);
        std::vector<float> row((size_t)dim);
        for (int b = 0; b < B; ++b) {
            for (int kh = 0; kh < kvh; ++kh) {
                size_t hb_dst = ((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)seq_stride;
                if (!inp && past_seq > 0 && pq && ps) {
                    size_t hb_src = ((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)past_stride;
                    memcpy(dst_q + hb_dst * (size_t)pdim, pq + hb_src * (size_t)pdim, (size_t)past_seq * (size_t)pdim);
                    memcpy(dst_s + hb_dst, ps + hb_src, (size_t)past_seq * sizeof(float));
                }
                for (int s = 0; s < cur_seq; ++s) {
                    size_t src_off = (rank == 4)
                        ? ((((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)cur_seq + (size_t)s) * (size_t)dim)
                        : ((((size_t)b * (size_t)cur_seq + (size_t)s) * (size_t)kvh + (size_t)kh) * (size_t)dim);
                    for (int d = 0; d < dim; ++d) row[(size_t)d] = (float)crt_read_as_double(cf_p, dt_cf, src_off + (size_t)d);
                    if (hblk > 1) crt_fwht_norm_f32(row.data(), dim, hblk);
                    float amax = 0.0f;
                    for (int d = 0; d < dim; ++d) {
                        float av = fabsf(row[(size_t)d]);
                        if (av > amax) amax = av;
                    }
                    float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
                    float inv = 1.0f / sc;
                    dst_s[hb_dst + (size_t)(past_seq + s)] = sc;
                    uint8_t* qrow = dst_q + (hb_dst + (size_t)(past_seq + s)) * (size_t)pdim;
                    memset(qrow, 0, (size_t)pdim);
                    for (int d = 0; d < dim; ++d) {
                        int q = (int)lrintf(row[(size_t)d] * inv);
                        if (q < -7) q = -7;
                        if (q > 7) q = 7;
                        uint8_t nib = (uint8_t)(q & 0x0F);
                        if (d & 1) qrow[d >> 1] |= (uint8_t)(nib << 4);
                        else qrow[d >> 1] |= nib;
                    }
                }
            }
        }
    };

    quant_append_host_sim(dpk, dpks, dk, (int)K->dtype, dnk, dnks, hd, p_hd, had_k);
    quant_append_host_sim(dpv, dpvs, dv, (int)V->dtype, dnv, dnvs, vd, p_vd, had_v);

    float eff_scale = (scale == 0.0f) ? (1.0f / sqrtf((float)hd)) : scale;
    int group = qh / kvh;
    const auto* kq_base = (const uint8_t*)dnk;
    const auto* vq_base = (const uint8_t*)dnv;
    const auto* ks_base = (const float*)dnks;
    const auto* vs_base = (const float*)dnvs;
    std::vector<float> qv((size_t)hd), ov((size_t)vd);

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < qh; ++h) {
            int kh = h / group;
            size_t kv_hb = ((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)seq_stride;
            for (int qi = 0; qi < q_seq; ++qi) {
                size_t q_off = (rank == 4)
                    ? ((((size_t)b * (size_t)qh + (size_t)h) * (size_t)q_seq + (size_t)qi) * (size_t)hd)
                    : ((((size_t)b * (size_t)q_seq + (size_t)qi) * (size_t)qh + (size_t)h) * (size_t)hd);
                for (int d = 0; d < hd; ++d) qv[(size_t)d] = (float)crt_read_as_double(dq, (int)Q->dtype, q_off + (size_t)d);
                if (had_k > 1) crt_fwht_norm_f32(qv.data(), hd, had_k);
                std::fill(ov.begin(), ov.end(), 0.0f);
                int q_abs = past_seq + qi;
                int k_max = is_causal ? (q_abs < tot_seq - 1 ? q_abs : tot_seq - 1) : (tot_seq - 1);
                int k_min = (is_causal && window_size > 0 && (q_abs - window_size + 1) > 0) ? (q_abs - window_size + 1) : 0;
                float m_i = -INFINITY, l_i = 0.0f;
                for (int ki = k_min; ki <= k_max; ++ki) {
                    const uint8_t* kr = kq_base + (kv_hb + (size_t)ki) * (size_t)p_hd;
                    float ksc = ks_base[kv_hb + (size_t)ki];
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qv[(size_t)d] * ((float)crt_unpack_i4(kr, d) * ksc);
                    float sc_v = dot * eff_scale;
                    if (softcap > 0.0f) sc_v = softcap * tanhf(sc_v / softcap);
                    if (dbias && attn_bias && attn_bias->size > 0) {
                        sc_v += (float)crt_read_as_double(dbias, (int)attn_bias->dtype, (size_t)ki % attn_bias->size);
                    }
                    float m_new = (sc_v > m_i) ? sc_v : m_i;
                    float alpha = expf(m_i - m_new);
                    float p = expf(sc_v - m_new);
                    l_i = l_i * alpha + p;
                    const uint8_t* vr = vq_base + (kv_hb + (size_t)ki) * (size_t)p_vd;
                    float vsc = vs_base[kv_hb + (size_t)ki];
                    for (int d = 0; d < vd; ++d) ov[(size_t)d] = ov[(size_t)d] * alpha + p * ((float)crt_unpack_i4(vr, d) * vsc);
                    m_i = m_new;
                }
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                for (int d = 0; d < vd; ++d) ov[(size_t)d] *= inv_l;
                if (had_v > 1) crt_fwht_norm_f32(ov.data(), vd, had_v);
                size_t y_off = (rank == 4)
                    ? ((((size_t)b * (size_t)qh + (size_t)h) * (size_t)q_seq + (size_t)qi) * (size_t)vd)
                    : ((((size_t)b * (size_t)q_seq + (size_t)qi) * (size_t)qh + (size_t)h) * (size_t)vd);
                for (int d = 0; d < vd; ++d) crt_write_from_double(dy, (int)Y->dtype, y_off + (size_t)d, (double)ov[(size_t)d]);
            }
        }
    }
    crt_download_output(Y, dy);
    if (pres_k_i4->data != dnk) crt_download_output(pres_k_i4, dnk);
    if (pres_v_i4->data != dnv) crt_download_output(pres_v_i4, dnv);
    if (pres_ks->data != dnks) crt_download_output(pres_ks, dnks);
    if (pres_vs->data != dnvs) crt_download_output(pres_vs, dnvs);
}

void flash_attention_kv_int4_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i4, const Tensor* past_v_i4,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i4, Tensor* pres_v_i4,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap,
    int use_hadamard
) {
    flash_attention_kv_int4_strided_forward(
        Q, K, V, attn_bias, past_k_i4, past_v_i4, past_ks, past_vs,
        Y, pres_k_i4, pres_v_i4, pres_ks, pres_vs,
        q_num_heads, kv_num_heads, scale, is_causal, window_size, softcap, 0, use_hadamard
    );
}


size_t otplan_recurrent_state_bytes(const void* handle) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    size_t total = 0;
    for (const auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_STATE) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots) continue;
        size_t elems = (!ctx->is_hibernated && ctx->slots[(size_t)ps].size > 0)
            ? ctx->slots[(size_t)ps].size
            : ctx->init_sizes[(size_t)ps];
        size_t nb = elems * otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        if (nb > sb.cap_bytes) nb = sb.cap_bytes;
        total += nb;
    }
    return total;
}

int otplan_export_recurrent_state(const void* handle, void* out_buf, size_t buf_cap) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx || ctx->is_hibernated) return 0;
    size_t needed = otplan_recurrent_state_bytes(handle);
    if (needed == 0) return 1;
    if (!out_buf || buf_cap < needed) return 0;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
    uint8_t* dst = (uint8_t*)out_buf;
    size_t off = 0;
    for (const auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_STATE) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots) continue;
        size_t elems = ctx->slots[(size_t)ps].size > 0 ? ctx->slots[(size_t)ps].size : ctx->init_sizes[(size_t)ps];
        size_t nb = elems * otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        if (nb > sb.cap_bytes) nb = sb.cap_bytes;
        if (nb == 0) continue;
        if (sb.dev_ptr) {
#if defined(__CUDACC__)
            cudaMemcpy(dst + off, sb.dev_ptr, nb, cudaMemcpyDeviceToHost);
#else
            memcpy(dst + off, sb.dev_ptr, nb);
#endif
            off += nb;
        } else if (sb.data_ptr()) {
            memcpy(dst + off, sb.data_ptr(), nb);
            off += nb;
        }
    }
    return (off == needed) ? 1 : 0;
}

int otplan_import_recurrent_state(void* handle, const void* in_buf, size_t buf_size) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    if (ctx->is_hibernated && !otplan_wake(ctx, 1)) return 0;
    size_t needed = otplan_recurrent_state_bytes(handle);
    if (needed == 0) return 1;
    if (!in_buf || buf_size < needed) return 0;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
    const uint8_t* src = (const uint8_t*)in_buf;
    size_t off = 0;
    for (auto& sb : ctx->states) {
        if (sb.kind != OTPLAN_STORAGE_PERSISTENT_STATE) continue;
        int ps = sb.past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots) continue;
        size_t elems = ctx->slots[(size_t)ps].size > 0 ? ctx->slots[(size_t)ps].size : ctx->init_sizes[(size_t)ps];
        size_t nb = elems * otplan_dt_itemsize(ctx->slots[(size_t)ps].dtype);
        if (nb > sb.cap_bytes) nb = sb.cap_bytes;
        if (nb == 0) continue;
        if (sb.dev_ptr) {
#if defined(__CUDACC__)
            cudaMemcpy(sb.dev_ptr, src + off, nb, cudaMemcpyHostToDevice);
#else
            memcpy(sb.dev_ptr, src + off, nb);
#endif
        }
        if (sb.data_ptr()) {
            memcpy(sb.data_ptr(), src + off, nb);
        }
        if (sb.dev_ptr || sb.data_ptr()) off += nb;
    }
    return (off == needed) ? 1 : 0;
}

size_t otplan_footprint_bytes(const void* handle) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    size_t total = (ctx->is_mmapped && ctx->shared) ? ctx->shared->mmap_size : ctx->const_blob_bytes;
    for (size_t cap : ctx->arena_caps_saved) total += cap;
    for (const auto& sb : ctx->states) total += sb.cap_bytes;
    return total;
}

size_t otplan_active_resident_bytes(const void* handle) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    if (!ctx || ctx->is_hibernated) return 0;
    return otplan_footprint_bytes(handle);
}

int otplan_is_hibernated(const void* handle) {
    const auto* ctx = (const CudaOTPlanContext*)handle;
    return ctx ? ctx->is_hibernated : 0;
}

int otplan_hibernate(void* handle) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    if (ctx->is_hibernated) return 1;
    bool should_madvise_dontneed = false;
    void* madv_base = nullptr;
    size_t madv_size = 0;
    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        crt_invalidate_decode_graph_locked(ws, ctx, true);
        ctx->decode_graph_disabled = 0;
        for (auto& sb : ctx->states) {
            ws.persistent_state_dev.erase(sb.data_ptr());
            if (sb.dev_ptr) {
                crt_raw_device_free(sb.dev_ptr);
                sb.dev_ptr = nullptr;
            }
            sb.uma_ptr = nullptr;
            std::vector<uint8_t>().swap(sb.buf);
            if (sb.past_slot >= 0 && (uint32_t)sb.past_slot < ctx->num_slots) {
                ctx->slots[(size_t)sb.past_slot].data = &ctx->dummy_word;
            }
            if (sb.present_slot >= 0 && (uint32_t)sb.present_slot < ctx->num_slots &&
                ctx->slot_kinds[(size_t)sb.present_slot] != OTPLAN_STORAGE_CONSTANT_BLOB) {
                ctx->slots[(size_t)sb.present_slot].data = &ctx->dummy_word;
            }
        }
        if (ctx->uma_session_pool) {
            crt_uma_free_locked(ws, ctx->uma_session_pool);
            ctx->uma_session_pool = nullptr;
            ctx->uma_session_pool_active = 0;
        }
        if (ctx->counted_active && ctx->shared) {
            ctx->counted_active = false;
            if (ctx->shared->active_sessions > 0) ctx->shared->active_sessions -= 1;
            if (ctx->shared->active_sessions == 0) {
                crt_shared_unpin_all_locked(ws, *ctx->shared);
                if (ctx->shared->is_mmapped && ctx->shared->mmap_base && ctx->shared->mmap_size > 0) {
                    should_madvise_dontneed = true;
                    madv_base = ctx->shared->mmap_base;
                    madv_size = ctx->shared->mmap_size;
                }
            }
        }
    }
    for (uint32_t a = 0; a < ctx->num_arena_buffers; ++a) {
        std::vector<uint8_t>().swap(ctx->arena_bufs[a]);
        ctx->arena_ptrs_raw[a] = nullptr;
    }
    for (uint32_t s = 0; s < ctx->num_slots; ++s) {
        if (ctx->slot_kinds[s] == OTPLAN_STORAGE_ARENA_POOL) ctx->slots[s].data = &ctx->dummy_word;
    }
    ctx->cur_state_seq = 0;
    ctx->shapes_dirty = 0;
    if (should_madvise_dontneed && madv_base && madv_size > 0) {
#if defined(MADV_DONTNEED)
        (void)madvise(madv_base, madv_size, MADV_DONTNEED);
#endif
    }
    ctx->is_hibernated = 1;
    return 1;
}

int otplan_wake(void* handle, int prefetch_weights) {
    auto* ctx = (CudaOTPlanContext*)handle;
    if (!ctx) return 0;
    if (!ctx->is_hibernated) return 1;
    if (prefetch_weights && ctx->shared && ctx->shared->is_mmapped &&
        ctx->shared->mmap_base && ctx->shared->mmap_size > 0) {
#if defined(MADV_WILLNEED)
        (void)madvise(ctx->shared->mmap_base, ctx->shared->mmap_size, MADV_WILLNEED);
#endif
    }
    std::vector<std::vector<uint8_t>> new_arenas(ctx->num_arena_buffers);
    for (uint32_t a = 0; a < ctx->num_arena_buffers; ++a) {
        size_t csz = (a < ctx->arena_caps_saved.size() && ctx->arena_caps_saved[a] >= 64U) ? ctx->arena_caps_saved[a] : 64U;
        new_arenas[a].assign(csz, 0);
    }
    std::vector<std::vector<uint8_t>> new_state_bufs(ctx->states.size());
    for (size_t i = 0; i < ctx->states.size(); ++i) {
        size_t csz = ctx->states[i].cap_bytes > 64U ? ctx->states[i].cap_bytes : 64U;
        new_state_bufs[i].assign(csz, 0);
    }

    const char* fw = getenv("ONNX_CUDA_SIMULATE_WAKE_ALLOC_FAIL");
    bool inject_state_fail = (fw && (strcmp(fw, "state") == 0 || strcmp(fw, "1") == 0));

    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        bool did_pin_family = false;
        if (ctx->shared && ctx->shared->active_sessions == 0) {
            if (!crt_shared_pin_all_locked(ws, *ctx->shared, true)) {
                return 0;
            }
            did_pin_family = true;
        }
        std::vector<void*> new_dev_ptrs(ctx->states.size(), nullptr);
        bool state_ok = true;
        for (size_t i = 0; i < ctx->states.size(); ++i) {
            const auto& sb = ctx->states[i];
            if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ ||
                sb.kind == OTPLAN_STORAGE_PERSISTENT_STATE ||
                sb.kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
                if (inject_state_fail && i + 1 == ctx->states.size()) {
                    state_ok = false;
                    break;
                }
                size_t cap_al = (sb.cap_bytes + 63U) & ~(size_t)63U;
                void* dp = crt_raw_device_alloc(cap_al);
                if (!dp) {
                    state_ok = false;
                    break;
                }
#if defined(__CUDACC__)
                cudaMemset(dp, 0, cap_al);
#else
                memset(dp, 0, cap_al);
#endif
                new_dev_ptrs[i] = dp;
            }
        }
        if (state_ok && inject_state_fail && ctx->states.empty()) {
            state_ok = false;
        }
        if (!state_ok) {
            for (void* dp : new_dev_ptrs) {
                if (dp) crt_raw_device_free(dp);
            }
            if (did_pin_family && ctx->shared) {
                crt_shared_unpin_all_locked(ws, *ctx->shared);
            }
            return 0;
        }

        // All allocations & pins succeeded: commit atomically.
        for (uint32_t a = 0; a < ctx->num_arena_buffers; ++a) {
            ctx->arena_bufs[a].swap(new_arenas[a]);
            ctx->arena_ptrs_raw[a] = ctx->arena_bufs[a].data();
        }
        for (uint32_t s = 0; s < ctx->num_slots; ++s) {
            int nd = ctx->init_ndims[s];
            ctx->slots[s].ndim = nd;
            ctx->slots[s].size = ctx->init_sizes[s];
            for (int d = 0; d < nd && d < 8; ++d) {
                ctx->slots[s].shape[d] = ctx->init_shapes[(size_t)s * 8U + (size_t)d];
            }
            if (ctx->slot_kinds[s] == OTPLAN_STORAGE_ARENA_POOL) {
                int aid = (s < ctx->slot_arena_ids.size()) ? ctx->slot_arena_ids[s] : -1;
                if (aid >= 0 && (uint32_t)aid < ctx->num_arena_buffers && ctx->slot_caps[s] > 0) {
                    ctx->slots[s].data = ctx->arena_ptrs_raw[(size_t)aid];
                } else {
                    ctx->slots[s].data = &ctx->dummy_word;
                }
            }
        }
        for (size_t i = 0; i < ctx->states.size(); ++i) {
            auto& sb = ctx->states[i];
            sb.buf.swap(new_state_bufs[i]);
            sb.uma_ptr = nullptr;
            ctx->slots[(size_t)sb.past_slot].data = sb.data_ptr();
            sb.dev_ptr = new_dev_ptrs[i];
            if (sb.dev_ptr) {
                ws.persistent_state_dev[sb.data_ptr()] = sb.dev_ptr;
            }
            if (sb.in_place_alias && sb.present_slot >= 0 && (uint32_t)sb.present_slot < ctx->num_slots) {
                ctx->slots[(size_t)sb.present_slot].data = sb.data_ptr();
            }
            int ps = sb.past_slot;
            int nd = ctx->init_ndims[(size_t)ps];
            ctx->slots[(size_t)ps].ndim = nd;
            for (int d = 0; d < nd; ++d) ctx->slots[(size_t)ps].shape[d] = ctx->init_shapes[(size_t)ps * 8U + (size_t)d];
            if (sb.kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && nd == 4) {
                ctx->slots[(size_t)ps].shape[2] = 0;
                ctx->slots[(size_t)ps].size = 0;
            } else {
                ctx->slots[(size_t)ps].size = ctx->init_sizes[(size_t)ps];
            }
        }
        ctx->cur_state_seq = 0;
        ctx->shapes_dirty = 0;
        ctx->is_hibernated = 0;
        if (ctx->shared && !ctx->counted_active) {
            ctx->shared->active_sessions += 1;
            ctx->counted_active = true;
        }
    }
    crt_prof_refresh_cuda_session_peak();
    return 1;
}
