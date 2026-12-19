#include "internal/q4k_common.h"
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2")))
static int32_t q4k_dot32_avx2(const int8_t* aq32, const uint8_t* q16) {
    __m128i raw16 = _mm_loadu_si128((const __m128i*)q16);
    __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(raw16, mask0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
    __m256i w32 = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
    __m256i a32 = _mm256_loadu_si256((const __m256i*)aq32);
    __m256i p16 = _mm256_maddubs_epi16(w32, a32);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s128);
}
#elif defined(__aarch64__)
static int32_t q4k_dot32_neon(const int8_t* aq32, const uint8_t* q16) {
    uint8x16_t raw = vld1q_u8(q16);
    uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint8x16_t lo = vandq_u8(raw, m0f);
    uint8x16_t hi = vshrq_n_u8(raw, 4);
    uint8x16x2_t zp = vzipq_u8(lo, hi);
    int8x16_t w0 = vreinterpretq_s8_u8(zp.val[0]);
    int8x16_t w1 = vreinterpretq_s8_u8(zp.val[1]);
    int8x16_t a0 = vld1q_s8(aq32);
    int8x16_t a1 = vld1q_s8(aq32 + 16);
    int16x8_t prod = vmull_s8(vget_low_s8(w0), vget_low_s8(a0));
    prod = vmlal_s8(prod, vget_high_s8(w0), vget_high_s8(a0));
    prod = vmlal_s8(prod, vget_low_s8(w1), vget_low_s8(a1));
    prod = vmlal_s8(prod, vget_high_s8(w1), vget_high_s8(a1));
    return vaddvq_s32(vpaddlq_s16(prod));
}
#endif

static inline int32_t q4k_dot_sub32_i8(const int8_t* aq32, const uint8_t* q16, int vk) {
    if (vk == 32) {
#if defined(__x86_64__) && defined(__GNUC__)
        static int checked = 0, has_avx2 = 0;
        if (!checked) { __builtin_cpu_init(); has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0; checked = 1; }
        if (has_avx2) return q4k_dot32_avx2(aq32, q16);
#elif defined(__aarch64__)
        return q4k_dot32_neon(aq32, q16);
#endif
    }
    int32_t s = 0;
    for (int j = 0; j < vk; ++j) {
        uint8_t bv = q16[j >> 1];
        int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
        s += (int32_t)aq32[j] * qv;
    }
    return s;
}

void matmul_nbits_q4k_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int n_sup = (K + 255) / 256;
    int has_bias = (bias != NULL && bias->data != NULL && bias->size >= (size_t)N);
    const uint8_t* q_base = (const uint8_t*)B_quant->data;
    const uint8_t* s_base = (const uint8_t*)scales->data;

    if (A->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32) {
        const float* a_ptr = (const float*)A->data;
        float* y_ptr = (float*)Y->data;
        const float* b_f32 = (has_bias && bias->dtype == DTYPE_FLOAT32) ? (const float*)bias->data : NULL;
        size_t n_sub_tot = (size_t)n_sup * 8U;
        float* sub_sums = (float*)malloc(M * n_sub_tot * sizeof(float));
        if (!sub_sums) return;
        for (size_t m = 0; m < M; ++m) {
            const float* ar = a_ptr + m * (size_t)K;
            float* sr = sub_sums + m * n_sub_tot;
            for (int sp = 0; sp < n_sup; ++sp) {
                for (int sb = 0; sb < 8; ++sb) {
                    int k0 = sp * 256 + sb * 32;
                    int vk = (k0 >= K) ? 0 : ((k0 + 32 <= K) ? 32 : (K - k0));
                    float s = 0.0f;
                    for (int j = 0; j < vk; ++j) s += ar[k0 + j];
                    sr[sp * 8 + sb] = s;
                }
            }
        }
        size_t work = M * (size_t)N * (size_t)K;
        #pragma omp parallel for collapse(2) if(work >= 32768)
        for (size_t m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                const float* ar = a_ptr + m * (size_t)K;
                const float* sr = sub_sums + m * n_sub_tot;
                const uint8_t* q_n = q_base + (size_t)n * (size_t)n_sup * 128U;
                const uint8_t* s_n = s_base + (size_t)n * (size_t)n_sup * 16U;
                float total = has_bias ? (b_f32 ? b_f32[n] : get_value_as_float(bias, (size_t)n)) : 0.0f;
                for (int sp = 0; sp < n_sup; ++sp) {
                    float eff_sc[8], eff_min[8];
                    q4k_decode_super_header(s_n + (size_t)sp * 16U, eff_sc, eff_min);
                    const uint8_t* q_sp = q_n + (size_t)sp * 128U;
                    for (int sb = 0; sb < 8; ++sb) {
                        int k0 = sp * 256 + sb * 32;
                        if (k0 >= K) break;
                        int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                        const uint8_t* q_sb = q_sp + (size_t)sb * 16U;
                        const float* a_sb = ar + k0;
                        float dot = 0.0f;
                        int pairs = vk >> 1;
                        for (int j = 0; j < pairs; ++j) {
                            uint8_t bv = q_sb[j];
                            dot += a_sb[2 * j] * (float)(bv & 0x0FU) + a_sb[2 * j + 1] * (float)((bv >> 4) & 0x0FU);
                        }
                        if (vk & 1) dot += a_sb[vk - 1] * (float)(q_sb[pairs] & 0x0FU);
                        total += eff_sc[sb] * dot - eff_min[sb] * sr[sp * 8 + sb];
                    }
                }
                y_ptr[m * (size_t)N + (size_t)n] = total;
            }
        }
        free(sub_sums);
        return;
    }

    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const uint8_t* q_n = q_base + (size_t)n * (size_t)n_sup * 128U;
            const uint8_t* s_n = s_base + (size_t)n * (size_t)n_sup * 16U;
            double total = has_bias ? get_value_as_double(bias, (size_t)n) : 0.0;
            size_t a_base = m * (size_t)K;
            for (int sp = 0; sp < n_sup; ++sp) {
                float eff_sc[8], eff_min[8];
                q4k_decode_super_header(s_n + (size_t)sp * 16U, eff_sc, eff_min);
                const uint8_t* q_sp = q_n + (size_t)sp * 128U;
                for (int sb = 0; sb < 8; ++sb) {
                    int k0 = sp * 256 + sb * 32;
                    if (k0 >= K) break;
                    int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                    const uint8_t* q_sb = q_sp + (size_t)sb * 16U;
                    for (int j = 0; j < vk; ++j) {
                        uint8_t bv = q_sb[j >> 1];
                        int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                        double wv = (double)eff_sc[sb] * (double)qv - (double)eff_min[sb];
                        total += get_value_as_double(A, a_base + (size_t)(k0 + j)) * wv;
                    }
                }
            }
            set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, total);
        }
    }
}

void matmul_nbits_q4k_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int n_sup = (K + 255) / 256;
    size_t n_sub = (size_t)n_sup * 8U;
    int has_bias = (bias != NULL && bias->data != NULL && bias->size >= (size_t)N);

    int8_t* aq_all = (int8_t*)calloc(M * n_sub * 32U, sizeof(int8_t));
    float* asc_all = (float*)calloc(M * n_sub, sizeof(float));
    int32_t* asum_all = (int32_t*)calloc(M * n_sub, sizeof(int32_t));
    if (!aq_all || !asc_all || !asum_all) {
        free(aq_all); free(asc_all); free(asum_all);
        return;
    }

    for (size_t m = 0; m < M; ++m) {
        size_t a_off = m * (size_t)K;
        for (size_t sbi = 0; sbi < n_sub; ++sbi) {
            int k0 = (int)sbi * 32;
            if (k0 >= K) break;
            int vk = (k0 + 32 <= K) ? 32 : (K - k0);
            float amax = 0.0f;
            for (int j = 0; j < vk; ++j) {
                float av = fabsf(get_value_as_float(A, a_off + (size_t)(k0 + j)));
                if (av > amax) amax = av;
            }
            if (amax <= 1e-16f) continue;
            float sc = amax / 127.0f;
            float inv = 127.0f / amax;
            int8_t* dst = aq_all + (m * n_sub + sbi) * 32U;
            int32_t s_acc = 0;
            for (int j = 0; j < vk; ++j) {
                int q = (int)lrintf(get_value_as_float(A, a_off + (size_t)(k0 + j)) * inv);
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                dst[j] = (int8_t)q;
                s_acc += q;
            }
            asc_all[m * n_sub + sbi] = sc;
            asum_all[m * n_sub + sbi] = s_acc;
        }
    }

    const uint8_t* q_base = (const uint8_t*)B_quant->data;
    const uint8_t* s_base = (const uint8_t*)scales->data;
    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const uint8_t* q_n = q_base + (size_t)n * (size_t)n_sup * 128U;
            const uint8_t* s_n = s_base + (size_t)n * (size_t)n_sup * 16U;
            float total = has_bias ? get_value_as_float(bias, (size_t)n) : 0.0f;
            for (int sp = 0; sp < n_sup; ++sp) {
                float eff_sc[8], eff_min[8];
                q4k_decode_super_header(s_n + (size_t)sp * 16U, eff_sc, eff_min);
                const uint8_t* q_sp = q_n + (size_t)sp * 128U;
                for (int sb = 0; sb < 8; ++sb) {
                    int k0 = sp * 256 + sb * 32;
                    if (k0 >= K) break;
                    size_t sbi = (size_t)sp * 8U + (size_t)sb;
                    float a_sc = asc_all[m * n_sub + sbi];
                    if (a_sc == 0.0f) continue;
                    int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                    int32_t dot = q4k_dot_sub32_i8(aq_all + (m * n_sub + sbi) * 32U, q_sp + (size_t)sb * 16U, vk);
                    total += a_sc * (eff_sc[sb] * (float)dot - eff_min[sb] * (float)asum_all[m * n_sub + sbi]);
                }
            }
            if (Y->dtype == DTYPE_FLOAT32) ((float*)Y->data)[m * (size_t)N + (size_t)n] = total;
            else set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, (double)total);
        }
    }
    free(aq_all);
    free(asc_all);
    free(asum_all);
}
