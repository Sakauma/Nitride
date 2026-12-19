#include "tensor_ops_internal.h"
#include "internal/fast_math.h"

int try_log_mel_rfft_f32(
    const float* wav_p, const float* win_p, const float* mf_p, float* out_p,
    int B, int N_samples, int win_len, int n_mels, int n_freqs,
    int n_fft, int hop_length, int pad, int n_frames, float floor_v
);

static inline double qkv_read_scale_strided(const Tensor* sc, int B, int KV_H, int S_kv, int seq_stride, int b, int kvh, int sk) {
    if (!sc || !sc->data || sc->size == 0) return 1.0;
    if (sc->size == 1) return get_value_as_double(sc, 0);
    size_t full_tok = (size_t)B * (size_t)KV_H * (size_t)S_kv;
    if (sc->size >= full_tok) {
        return get_value_as_double(sc, ((size_t)b * (size_t)KV_H + (size_t)kvh) * (size_t)seq_stride + (size_t)sk);
    }
    if (sc->size == (size_t)B * (size_t)KV_H) {
        return get_value_as_double(sc, (size_t)b * (size_t)KV_H + (size_t)kvh);
    }
    if (sc->size == (size_t)KV_H) return get_value_as_double(sc, (size_t)kvh);
    return get_value_as_double(sc, 0);
}

static inline double qkv_read_bias(
    const Tensor* bias, int B, int Q_H, int S_q, int S_kv, int b, int qh, int sq, int sk
) {
    if (!bias || !bias->data || bias->size == 0) return 0.0;
    size_t idx = 0;
    if (bias->ndim == 4) {
        int bb = (bias->shape[0] == 1) ? 0 : b;
        int bh = (bias->shape[1] == 1) ? 0 : qh;
        int bq = (bias->shape[2] == 1) ? 0 : sq;
        int bk = (bias->shape[3] == 1) ? 0 : sk;
        idx = (((size_t)bb * (size_t)bias->shape[1] + (size_t)bh) * (size_t)bias->shape[2] + (size_t)bq) * (size_t)bias->shape[3] + (size_t)bk;
    } else if (bias->ndim == 2) {
        int bq = (bias->shape[0] == 1) ? 0 : sq;
        int bk = (bias->shape[1] == 1) ? 0 : sk;
        idx = (size_t)bq * (size_t)bias->shape[1] + (size_t)bk;
    } else {
        (void)B; (void)Q_H; (void)S_q; (void)S_kv;
        idx = (size_t)sk % bias->size;
    }
    if (bias->dtype == DTYPE_BOOL) return (((const uint8_t*)bias->data)[idx] != 0) ? 0.0 : -INFINITY;
    return get_value_as_double(bias, idx);
}

TENSOR_TARGET_CLONES
static inline float qkv_dot_i8_f32(const float* __restrict qp, const int8_t* __restrict kp, int dim) {
    float df = 0.0f;
    for (int d = 0; d < dim; ++d) df += qp[d] * (float)kp[d];
    return df;
}

void quantized_kv_attention_strided_forward(const Tensor* Q, const Tensor* K_quant,
                                            const Tensor* V_quant, const Tensor* K_scale,
                                            const Tensor* V_scale, const Tensor* attn_bias,
                                            Tensor* Y, int q_num_heads, int kv_num_heads,
                                            float scale, int is_causal, int window_size, float softcap, int kv_seq_stride) {
    if (!Q || !K_quant || !V_quant || !K_scale || !V_scale || !Y) return;
    if (!Q->data || !K_quant->data || !V_quant->data || !K_scale->data || !V_scale->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || K_quant->ndim != 4 || V_quant->ndim != 4) return;

    int rank = Q->ndim;
    int B = Q->shape[0];
    int Q_H = (rank == 4) ? Q->shape[1] : q_num_heads;
    int S_q = (rank == 4) ? Q->shape[2] : Q->shape[1];
    int KV_H = K_quant->shape[1];
    int S_kv = K_quant->shape[2];
    int D_h = K_quant->shape[3];
    int D_v = V_quant->shape[3];
    if (B <= 0 || Q_H <= 0 || KV_H <= 0 || Q_H % KV_H != 0 || S_q <= 0 || S_kv <= 0 || D_h <= 0 || D_v <= 0) return;
    if (kv_num_heads > 0 && kv_num_heads != KV_H) return;
    if (K_quant->shape[0] != B || V_quant->shape[0] != B || V_quant->shape[1] != KV_H || V_quant->shape[2] != S_kv) return;
    if ((rank == 4 && Q->shape[3] != D_h) || (rank == 3 && Q->shape[2] != Q_H * D_h)) return;

    int rep = Q_H / KV_H;
    int past_len = (S_kv >= S_q) ? (S_kv - S_q) : 0;
    double eff_scale = (scale == 0.0f) ? (1.0 / sqrt((double)D_h)) : (double)scale;
    int has_bias = (attn_bias && attn_bias->data && attn_bias->size > 0);
    int q_f32 = (Q->dtype == DTYPE_FLOAT32);
    int kv_i8 = (K_quant->dtype == DTYPE_INT8 && V_quant->dtype == DTYPE_INT8);
    int kv_fp8 = (K_quant->dtype == DTYPE_FLOAT8_E4M3 && V_quant->dtype == DTYPE_FLOAT8_E4M3);
    float fp8_lut[256];
    if (kv_fp8) {
        for (int u = 0; u < 256; ++u) fp8_lut[u] = fp8_e4m3_to_float((uint8_t)u);
    }

    #pragma omp parallel for collapse(3) if((size_t)B * (size_t)Q_H * (size_t)S_q >= 8)
    for (int b = 0; b < B; ++b) {
        for (int qh = 0; qh < Q_H; ++qh) {
            for (int sq = 0; sq < S_q; ++sq) {
                int kvh = qh / rep;
                size_t q_off = (rank == 4)
                    ? ((((size_t)b * (size_t)Q_H + (size_t)qh) * (size_t)S_q + (size_t)sq) * (size_t)D_h)
                    : ((((size_t)b * (size_t)S_q + (size_t)sq) * (size_t)Q_H + (size_t)qh) * (size_t)D_h);
                size_t y_off = (rank == 4)
                    ? ((((size_t)b * (size_t)Q_H + (size_t)qh) * (size_t)S_q + (size_t)sq) * (size_t)D_v)
                    : ((((size_t)b * (size_t)S_q + (size_t)sq) * (size_t)Q_H + (size_t)qh) * (size_t)D_v);

                int q_abs = past_len + sq;
                int sk_start = (window_size >= 0 && q_abs - window_size > 0) ? (q_abs - window_size) : 0;
                int sk_end = is_causal ? (q_abs + 1) : S_kv;
                if (sk_end > S_kv) sk_end = S_kv;

                double stack_acc[256];
                double* acc = (D_v <= 256) ? stack_acc : (double*)malloc((size_t)D_v * sizeof(double));
                if (!acc) continue;
                for (int dv = 0; dv < D_v; ++dv) acc[dv] = 0.0;

                int seq_stride = (kv_seq_stride >= S_kv) ? kv_seq_stride : S_kv;
                double m_i = -INFINITY, l_i = 0.0;
                size_t kh_base = ((size_t)b * (size_t)KV_H + (size_t)kvh) * (size_t)seq_stride * (size_t)D_h;
                size_t vh_base = ((size_t)b * (size_t)KV_H + (size_t)kvh) * (size_t)seq_stride * (size_t)D_v;

                for (int sk = sk_start; sk < sk_end; ++sk) {
                    double k_sc = qkv_read_scale_strided(K_scale, B, KV_H, S_kv, seq_stride, b, kvh, sk);
                    double v_sc = qkv_read_scale_strided(V_scale, B, KV_H, S_kv, seq_stride, b, kvh, sk);
                    size_t ko = kh_base + (size_t)sk * (size_t)D_h;
                    double dot = 0.0;
                    if (q_f32 && kv_i8) {
                        dot = (double)qkv_dot_i8_f32(((const float*)Q->data) + q_off, ((const int8_t*)K_quant->data) + ko, D_h) * k_sc;
                    } else if (q_f32 && kv_fp8) {
                        const float* qp = ((const float*)Q->data) + q_off;
                        const uint8_t* kp = ((const uint8_t*)K_quant->data) + ko;
                        float df = 0.0f;
                        for (int d = 0; d < D_h; ++d) df += qp[d] * fp8_lut[kp[d]];
                        dot = (double)df * k_sc;
                    } else {
                        for (int d = 0; d < D_h; ++d) {
                            dot += get_value_as_double(Q, q_off + (size_t)d) * (get_value_as_double(K_quant, ko + (size_t)d) * k_sc);
                        }
                    }

                    double sc = dot * eff_scale;
                    if (softcap > 0.0f) sc = (double)softcap * tanh(sc / (double)softcap);
                    if (has_bias) {
                        double bv = qkv_read_bias(attn_bias, B, Q_H, S_q, S_kv, b, qh, sq, sk);
                        if (isinf(bv) && bv < 0.0) continue;
                        sc += bv;
                    }

                    double mn = (sc > m_i) ? sc : m_i;
                    double al = isfinite(m_i) ? exp(m_i - mn) : 0.0;
                    double p = exp(sc - mn);
                    l_i = l_i * al + p;
                    m_i = mn;

                    size_t vo = vh_base + (size_t)sk * (size_t)D_v;
                    double pv_sc = p * v_sc;
                    if (kv_i8) {
                        const int8_t* vp = ((const int8_t*)V_quant->data) + vo;
                        for (int dv = 0; dv < D_v; ++dv) acc[dv] = acc[dv] * al + pv_sc * (double)vp[dv];
                    } else if (kv_fp8) {
                        const uint8_t* vp = ((const uint8_t*)V_quant->data) + vo;
                        for (int dv = 0; dv < D_v; ++dv) acc[dv] = acc[dv] * al + pv_sc * (double)fp8_lut[vp[dv]];
                    } else {
                        for (int dv = 0; dv < D_v; ++dv) {
                            acc[dv] = acc[dv] * al + pv_sc * get_value_as_double(V_quant, vo + (size_t)dv);
                        }
                    }
                }

                double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
                for (int dv = 0; dv < D_v; ++dv) set_tensor_value_from_float(Y, y_off + (size_t)dv, acc[dv] * inv_l);
                if (acc != stack_acc) free(acc);
            }
        }
    }
}

static inline int reflect_sample_idx(int idx, int n_samples) {
    if (n_samples <= 1) return 0;
    while (idx < 0 || idx >= n_samples) {
        if (idx < 0) idx = -idx;
        if (idx >= n_samples) idx = 2 * n_samples - 2 - idx;
    }
    return idx;
}

void log_mel_filterbank_forward(const Tensor* waveform, const Tensor* window,
                                const Tensor* mel_filters, Tensor* out,
                                int n_fft, int hop_length, int center_pad, float log_floor) {
    if (!waveform || !window || !mel_filters || !out) return;
    if (!waveform->data || !window->data || !mel_filters->data || !out->data) return;
    if ((waveform->ndim != 1 && waveform->ndim != 2) || window->ndim != 1 || mel_filters->ndim != 2 || out->ndim != 3) return;
    if (n_fft <= 0 || hop_length <= 0) return;

    int B = (waveform->ndim == 2) ? waveform->shape[0] : 1;
    int N_samples = waveform->shape[waveform->ndim - 1];
    int win_len = window->shape[0];
    int n_mels = mel_filters->shape[0];
    int n_freqs = n_fft / 2 + 1;
    if (B <= 0 || N_samples <= 0 || win_len <= 0 || win_len > n_fft || n_mels <= 0 || mel_filters->shape[1] != n_freqs) return;

    int pad = center_pad ? (n_fft / 2) : 0;
    int padded_len = N_samples + 2 * pad;
    if (padded_len < n_fft) return;
    int n_frames = (padded_len - n_fft) / hop_length + 1;
    if (out->shape[0] != B || out->shape[1] != n_mels || out->shape[2] != n_frames) return;

    double floor_v = (log_floor > 0.0f) ? (double)log_floor : 1e-10;
    if (waveform->dtype == DTYPE_FLOAT32 && window->dtype == DTYPE_FLOAT32 &&
        mel_filters->dtype == DTYPE_FLOAT32 && out->dtype == DTYPE_FLOAT32) {
        if (try_log_mel_rfft_f32(
                (const float*)waveform->data, (const float*)window->data,
                (const float*)mel_filters->data, (float*)out->data,
                B, N_samples, win_len, n_mels, n_freqs, n_fft, hop_length, pad, n_frames, (float)floor_v)) {
            return;
        }
    }

    int win_off = (n_fft - win_len) / 2;
    double* cos_tbl = (double*)malloc((size_t)n_freqs * (size_t)win_len * sizeof(double));
    double* sin_tbl = (double*)malloc((size_t)n_freqs * (size_t)win_len * sizeof(double));
    if (!cos_tbl || !sin_tbl) { free(cos_tbl); free(sin_tbl); return; }

    for (int f = 0; f < n_freqs; ++f) {
        for (int n = 0; n < win_len; ++n) {
            double wv = get_value_as_double(window, (size_t)n);
            double ang = TWO_PI * (double)f * (double)(n + win_off) / (double)n_fft;
            cos_tbl[(size_t)f * (size_t)win_len + (size_t)n] = wv * cos(ang);
            sin_tbl[(size_t)f * (size_t)win_len + (size_t)n] = wv * sin(ang);
        }
    }

    #pragma omp parallel for collapse(2) if((size_t)B * (size_t)n_frames >= 8)
    for (int b = 0; b < B; ++b) {
        for (int fr = 0; fr < n_frames; ++fr) {
            double* power = (double*)malloc((size_t)n_freqs * sizeof(double));
            double* samples = (double*)malloc((size_t)win_len * sizeof(double));
            if (!power || !samples) { free(power); free(samples); continue; }
            size_t b_off = (size_t)b * (size_t)N_samples;
            int start_pad = fr * hop_length + win_off - pad;
            for (int n = 0; n < win_len; ++n) {
                int raw_idx = start_pad + n;
                int s_idx = (raw_idx >= 0 && raw_idx < N_samples) ? raw_idx : reflect_sample_idx(raw_idx, N_samples);
                samples[n] = get_value_as_double(waveform, b_off + (size_t)s_idx);
            }
            for (int f = 0; f < n_freqs; ++f) {
                const double* cr = cos_tbl + (size_t)f * (size_t)win_len;
                const double* sr = sin_tbl + (size_t)f * (size_t)win_len;
                double re = 0.0, im = 0.0;
                for (int n = 0; n < win_len; ++n) { re += samples[n] * cr[n]; im -= samples[n] * sr[n]; }
                power[f] = re * re + im * im;
            }
            for (int m = 0; m < n_mels; ++m) {
                size_t mf_base = (size_t)m * (size_t)n_freqs;
                double mel_e = 0.0;
                for (int f = 0; f < n_freqs; ++f) mel_e += get_value_as_double(mel_filters, mf_base + (size_t)f) * power[f];
                if (mel_e < floor_v) mel_e = floor_v;
                set_tensor_value_from_float(out, ((size_t)b * (size_t)n_mels + (size_t)m) * (size_t)n_frames + (size_t)fr, log10(mel_e));
            }
            free(samples); free(power);
        }
    }
    free(sin_tbl); free(cos_tbl);
}

void quantized_kv_attention_forward(const Tensor* Q, const Tensor* K_quant,
                                    const Tensor* V_quant, const Tensor* K_scale,
                                    const Tensor* V_scale, const Tensor* attn_bias,
                                    Tensor* Y, int q_num_heads, int kv_num_heads,
                                    float scale, int is_causal, int window_size, float softcap) {
    quantized_kv_attention_strided_forward(
        Q, K_quant, V_quant, K_scale, V_scale, attn_bias, Y,
        q_num_heads, kv_num_heads, scale, is_causal, window_size, softcap, 0
    );
}
