#include "tensor_ops_internal.h"

typedef struct {
    int n_fft;
    int num_stages;
    int radices[32];
    int L_vals[32];
    int M_vals[32];
    size_t tw_offsets[32];
    double* tw_re;
    double* tw_im;
} StockhamPlanF64;

static int stockham_plan_init(StockhamPlanF64* p, int n_fft) {
    memset(p, 0, sizeof(*p));
    if (n_fft < 2 || n_fft > 65536) return 0;
    int rem = n_fft, ns = 0;
    while (rem % 4 == 0 && ns < 32) { p->radices[ns++] = 4; rem /= 4; }
    while (rem % 2 == 0 && ns < 32) { p->radices[ns++] = 2; rem /= 2; }
    while (rem % 5 == 0 && ns < 32) { p->radices[ns++] = 5; rem /= 5; }
    while (rem % 3 == 0 && ns < 32) { p->radices[ns++] = 3; rem /= 3; }
    if (rem != 1 || ns == 0) return 0;

    p->n_fft = n_fft;
    p->num_stages = ns;
    int cur_L = 1;
    size_t total_tw = 0;
    for (int s = 0; s < ns; ++s) {
        int R = p->radices[s];
        p->L_vals[s] = cur_L;
        p->M_vals[s] = n_fft / (cur_L * R);
        p->tw_offsets[s] = total_tw;
        total_tw += (size_t)cur_L * (size_t)(R - 1);
        cur_L *= R;
    }
    p->tw_re = (double*)malloc((total_tw > 0 ? total_tw : 1) * sizeof(double));
    p->tw_im = (double*)malloc((total_tw > 0 ? total_tw : 1) * sizeof(double));
    if (!p->tw_re || !p->tw_im) {
        free(p->tw_re); free(p->tw_im);
        return 0;
    }
    for (int s = 0; s < ns; ++s) {
        int R = p->radices[s];
        int L = p->L_vals[s];
        int RL = R * L;
        size_t base = p->tw_offsets[s];
        for (int j = 0; j < L; ++j) {
            for (int r = 1; r < R; ++r) {
                double ang = -TWO_PI * (double)(j * r) / (double)RL;
                size_t idx = base + (size_t)j * (size_t)(R - 1) + (size_t)(r - 1);
                p->tw_re[idx] = cos(ang);
                p->tw_im[idx] = sin(ang);
            }
        }
    }
    return 1;
}

static void stockham_plan_free(StockhamPlanF64* p) {
    free(p->tw_re);
    free(p->tw_im);
    p->tw_re = NULL;
    p->tw_im = NULL;
}

static void stockham_cfft_exec(const StockhamPlanF64* p, double* re_a, double* im_a, double* re_b, double* im_b) {
    double* in_re = re_a;
    double* in_im = im_a;
    double* out_re = re_b;
    double* out_im = im_b;
    const double c3_1 = -0.5, s3_1 = -0.86602540378443864676;
    const double c5_1 = 0.30901699437494742410, s5_1 = -0.95105651629515357212;
    const double c5_2 = -0.80901699437494742410, s5_2 = -0.58778525229247312917;

    for (int s = 0; s < p->num_stages; ++s) {
        int R = p->radices[s];
        int L = p->L_vals[s];
        int M = p->M_vals[s];
        const double* twr = p->tw_re + p->tw_offsets[s];
        const double* twi = p->tw_im + p->tw_offsets[s];

        for (int j = 0; j < L; ++j) {
            const double* jr = twr + (size_t)j * (size_t)(R - 1);
            const double* ji = twi + (size_t)j * (size_t)(R - 1);
            for (int m = 0; m < M; ++m) {
                double br[5], bi[5];
                int i0 = m + M * (R * j);
                br[0] = in_re[i0];
                bi[0] = in_im[i0];
                for (int r = 1; r < R; ++r) {
                    int ir = m + M * (r + R * j);
                    double ar = in_re[ir], ai = in_im[ir];
                    double wr = jr[r - 1], wi = ji[r - 1];
                    br[r] = (j == 0) ? ar : (ar * wr - ai * wi);
                    bi[r] = (j == 0) ? ai : (ar * wi + ai * wr);
                }

                if (R == 2) {
                    int o0 = m + M * j, o1 = m + M * (j + L);
                    out_re[o0] = br[0] + br[1]; out_im[o0] = bi[0] + bi[1];
                    out_re[o1] = br[0] - br[1]; out_im[o1] = bi[0] - bi[1];
                } else if (R == 4) {
                    double t0r = br[0] + br[2], t0i = bi[0] + bi[2];
                    double t1r = br[0] - br[2], t1i = bi[0] - bi[2];
                    double t2r = br[1] + br[3], t2i = bi[1] + bi[3];
                    double t3r = br[1] - br[3], t3i = bi[1] - bi[3];
                    int o0 = m + M * j, o1 = m + M * (j + L), o2 = m + M * (j + 2 * L), o3 = m + M * (j + 3 * L);
                    out_re[o0] = t0r + t2r; out_im[o0] = t0i + t2i;
                    out_re[o2] = t0r - t2r; out_im[o2] = t0i - t2i;
                    out_re[o1] = t1r + t3i; out_im[o1] = t1i - t3r;
                    out_re[o3] = t1r - t3i; out_im[o3] = t1i + t3r;
                } else if (R == 3) {
                    double sr = br[1] + br[2], si = bi[1] + bi[2];
                    double dr = br[1] - br[2], di = bi[1] - bi[2];
                    int o0 = m + M * j, o1 = m + M * (j + L), o2 = m + M * (j + 2 * L);
                    out_re[o0] = br[0] + sr; out_im[o0] = bi[0] + si;
                    double cr = br[0] + c3_1 * sr, ci = bi[0] + c3_1 * si;
                    out_re[o1] = cr - s3_1 * di; out_im[o1] = ci + s3_1 * dr;
                    out_re[o2] = cr + s3_1 * di; out_im[o2] = ci - s3_1 * dr;
                } else {
                    double s1r = br[1] + br[4], s1i = bi[1] + bi[4];
                    double d1r = br[1] - br[4], d1i = bi[1] - bi[4];
                    double s2r = br[2] + br[3], s2i = bi[2] + bi[3];
                    double d2r = br[2] - br[3], d2i = bi[2] - bi[3];
                    int o0 = m + M * j, o1 = m + M * (j + L), o2 = m + M * (j + 2 * L), o3 = m + M * (j + 3 * L), o4 = m + M * (j + 4 * L);
                    out_re[o0] = br[0] + s1r + s2r; out_im[o0] = bi[0] + s1i + s2i;
                    double r1r = br[0] + c5_1 * s1r + c5_2 * s2r, r1i = bi[0] + c5_1 * s1i + c5_2 * s2i;
                    double i1r = -(s5_1 * d1i + s5_2 * d2i), i1i = s5_1 * d1r + s5_2 * d2r;
                    out_re[o1] = r1r + i1r; out_im[o1] = r1i + i1i;
                    out_re[o4] = r1r - i1r; out_im[o4] = r1i - i1i;
                    double r2r = br[0] + c5_2 * s1r + c5_1 * s2r, r2i = bi[0] + c5_2 * s1i + c5_1 * s2i;
                    double i2r = -(s5_2 * d1i - s5_1 * d2i), i2i = s5_2 * d1r - s5_1 * d2r;
                    out_re[o2] = r2r + i2r; out_im[o2] = r2i + i2i;
                    out_re[o3] = r2r - i2r; out_im[o3] = r2i - i2i;
                }
            }
        }
        double* tr = in_re; in_re = out_re; out_re = tr;
        double* ti = in_im; in_im = out_im; out_im = ti;
    }
    if (in_re != re_a) {
        memcpy(re_a, in_re, (size_t)p->n_fft * sizeof(double));
        memcpy(im_a, in_im, (size_t)p->n_fft * sizeof(double));
    }
}

static inline int rfft_reflect_idx(int idx, int n_samples) {
    if (n_samples <= 1) return 0;
    while (idx < 0 || idx >= n_samples) {
        if (idx < 0) idx = -idx;
        if (idx >= n_samples) idx = 2 * n_samples - 2 - idx;
    }
    return idx;
}

int try_log_mel_rfft_f32(
    const float* wav_p, const float* win_p, const float* mf_p, float* out_p,
    int B, int N_samples, int win_len, int n_mels, int n_freqs,
    int n_fft, int hop_length, int pad, int n_frames, float floor_v
) {
    StockhamPlanF64 plan;
    if (!stockham_plan_init(&plan, n_fft)) return 0;

    int M_fr = B * n_frames;
    int n_pairs = (M_fr + 1) / 2;
    int win_off = (n_fft - win_len) / 2;

    float* power_mat = (float*)malloc((size_t)M_fr * (size_t)n_freqs * sizeof(float));
    float* mel_t = (float*)malloc((size_t)n_freqs * (size_t)n_mels * sizeof(float));
    float* mel_e = (float*)malloc((size_t)M_fr * (size_t)n_mels * sizeof(float));
    if (!power_mat || !mel_t || !mel_e) {
        free(mel_e); free(mel_t); free(power_mat);
        stockham_plan_free(&plan);
        return 0;
    }

    for (int m = 0; m < n_mels; ++m) {
        for (int f = 0; f < n_freqs; ++f) {
            mel_t[(size_t)f * (size_t)n_mels + (size_t)m] = mf_p[(size_t)m * (size_t)n_freqs + (size_t)f];
        }
    }

    #pragma omp parallel if(n_pairs >= 8)
    {
        double* buf_re = (double*)malloc((size_t)n_fft * 4U * sizeof(double));
        if (buf_re) {
            double* buf_im = buf_re + n_fft;
            double* scr_re = buf_im + n_fft;
            double* scr_im = scr_re + n_fft;

            #pragma omp for
            for (int pr = 0; pr < n_pairs; ++pr) {
                int f0 = pr * 2;
                int f1 = f0 + 1;
                int has_f1 = (f1 < M_fr);
                memset(buf_re, 0, (size_t)n_fft * sizeof(double));
                memset(buf_im, 0, (size_t)n_fft * sizeof(double));

                int b0 = f0 / n_frames, fr0 = f0 % n_frames;
                const float* wb0 = wav_p + (size_t)b0 * (size_t)N_samples;
                int sp0 = fr0 * hop_length - pad;
                for (int n = 0; n < win_len; ++n) {
                    int ri = sp0 + win_off + n;
                    int si = (ri >= 0 && ri < N_samples) ? ri : rfft_reflect_idx(ri, N_samples);
                    buf_re[win_off + n] = (double)wb0[si] * (double)win_p[n];
                }
                if (has_f1) {
                    int b1 = f1 / n_frames, fr1 = f1 % n_frames;
                    const float* wb1 = wav_p + (size_t)b1 * (size_t)N_samples;
                    int sp1 = fr1 * hop_length - pad;
                    for (int n = 0; n < win_len; ++n) {
                        int ri = sp1 + win_off + n;
                        int si = (ri >= 0 && ri < N_samples) ? ri : rfft_reflect_idx(ri, N_samples);
                        buf_im[win_off + n] = (double)wb1[si] * (double)win_p[n];
                    }
                }

                stockham_cfft_exec(&plan, buf_re, buf_im, scr_re, scr_im);

                float* p0 = power_mat + (size_t)f0 * (size_t)n_freqs;
                float* p1 = has_f1 ? (power_mat + (size_t)f1 * (size_t)n_freqs) : NULL;
                p0[0] = (float)(buf_re[0] * buf_re[0]);
                if (p1) p1[0] = (float)(buf_im[0] * buf_im[0]);
                for (int f = 1; f < n_freqs; ++f) {
                    int k = n_fft - f;
                    double zr_f = buf_re[f], zi_f = buf_im[f];
                    double zr_k = buf_re[k], zi_k = buf_im[k];
                    double x0r = 0.5 * (zr_f + zr_k);
                    double x0i = 0.5 * (zi_f - zi_k);
                    p0[f] = (float)(x0r * x0r + x0i * x0i);
                    if (p1) {
                        double x1r = 0.5 * (zi_f + zi_k);
                        double x1i = -0.5 * (zr_f - zr_k);
                        p1[f] = (float)(x1r * x1r + x1i * x1i);
                    }
                }
            }
            free(buf_re);
        }
    }

    sgemm_nn_tiled_f32(power_mat, mel_t, mel_e, M_fr, n_freqs, n_mels, 1);

    for (int b = 0; b < B; ++b) {
        for (int fr = 0; fr < n_frames; ++fr) {
            const float* src = mel_e + ((size_t)b * (size_t)n_frames + (size_t)fr) * (size_t)n_mels;
            for (int m = 0; m < n_mels; ++m) {
                float v = src[m] < floor_v ? floor_v : src[m];
                out_p[((size_t)b * (size_t)n_mels + (size_t)m) * (size_t)n_frames + (size_t)fr] = log10f(v);
            }
        }
    }

    free(mel_e);
    free(mel_t);
    free(power_mat);
    stockham_plan_free(&plan);
    return 1;
}
