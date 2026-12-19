#include "internal/q4k_common.h"
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2")))
static int32_t dot_i8_avx2(const int8_t* w_i8, const int8_t* a_i8, int len) {
    if (len == 32) {
        __m256i vw0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)w_i8));
        __m256i va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)a_i8));
        __m256i vw1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w_i8 + 16)));
        __m256i va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a_i8 + 16)));
        __m256i p = _mm256_add_epi32(_mm256_madd_epi16(vw0, va0), _mm256_madd_epi16(vw1, va1));
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
    }
    __m256i vw = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)w_i8));
    __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)a_i8));
    __m256i p = _mm256_madd_epi16(vw, va);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

static inline int32_t dot_i8_pair(const int8_t* w_i8, const int8_t* a_i8, int len) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (len == 32 || len == 16) {
        static int checked = 0, has_avx2 = 0;
        if (!checked) { __builtin_cpu_init(); has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0; checked = 1; }
        if (has_avx2) return dot_i8_avx2(w_i8, a_i8, len);
    }
#elif defined(__aarch64__)
    if (len == 16) {
        int8x16_t vw = vld1q_s8(w_i8);
        int8x16_t va = vld1q_s8(a_i8);
        int16x8_t p = vmull_s8(vget_low_s8(vw), vget_low_s8(va));
        p = vmlal_s8(p, vget_high_s8(vw), vget_high_s8(va));
        return vaddvq_s32(vpaddlq_s16(p));
    }
#endif
    int32_t acc = 0;
    for (int i = 0; i < len; ++i) acc += (int32_t)w_i8[i] * (int32_t)a_i8[i];
    return acc;
}

static inline float quant_sub_act_i8(const Tensor* A, size_t a_off, int vk, int8_t* dst) {
    float amax = 0.0f;
    for (int j = 0; j < vk; ++j) {
        float av = fabsf(get_value_as_float(A, a_off + (size_t)j));
        if (av > amax) amax = av;
    }
    memset(dst, 0, 32);
    if (amax <= 1e-16f) return 0.0f;
    float sc = amax / 127.0f;
    float inv = 127.0f / amax;
    for (int j = 0; j < vk; ++j) {
        int q = (int)lrintf(get_value_as_float(A, a_off + (size_t)j) * inv);
        dst[j] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
    return sc;
}

void matmul_nbits_iq4nl_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int n_blk = (K + 31) / 32;
    int has_bias = (bias != NULL && bias->data != NULL && bias->size >= (size_t)N);
    const uint8_t* q_base = (const uint8_t*)B_quant->data;
    const uint8_t* s_base = (const uint8_t*)scales->data;

    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double total = has_bias ? get_value_as_double(bias, (size_t)n) : 0.0;
            const uint8_t* q_n = q_base + (size_t)n * (size_t)n_blk * 16U;
            const uint8_t* s_n = s_base + (size_t)n * (size_t)n_blk * 2U;
            size_t a_row = m * (size_t)K;
            for (int blk = 0; blk < n_blk; ++blk) {
                int k0 = blk * 32;
                int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                const uint8_t* ds = s_n + (size_t)blk * 2U;
                float d = q4k_fp16_bits_to_f32((uint16_t)ds[0] | ((uint16_t)ds[1] << 8));
                const uint8_t* qb = q_n + (size_t)blk * 16U;
                double bsum = 0.0;
                for (int j = 0; j < 16 && j < vk; ++j) {
                    bsum += get_value_as_double(A, a_row + (size_t)(k0 + j)) * (double)KVALUES_IQ4NL[qb[j] & 0x0FU];
                }
                for (int j = 0; j < 16 && (j + 16) < vk; ++j) {
                    bsum += get_value_as_double(A, a_row + (size_t)(k0 + 16 + j)) * (double)KVALUES_IQ4NL[(qb[j] >> 4) & 0x0FU];
                }
                total += (double)d * bsum;
            }
            set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, total);
        }
    }
}

void matmul_nbits_iq4nl_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int n_blk = (K + 31) / 32;
    int has_bias = (bias != NULL && bias->data != NULL && bias->size >= (size_t)N);

    int8_t* aq_all = (int8_t*)calloc(M * (size_t)n_blk * 32U, sizeof(int8_t));
    float* asc_all = (float*)calloc(M * (size_t)n_blk, sizeof(float));
    if (!aq_all || !asc_all) { free(aq_all); free(asc_all); return; }

    for (size_t m = 0; m < M; ++m) {
        for (int blk = 0; blk < n_blk; ++blk) {
            int k0 = blk * 32;
            int vk = (k0 + 32 <= K) ? 32 : (K - k0);
            size_t idx = m * (size_t)n_blk + (size_t)blk;
            asc_all[idx] = quant_sub_act_i8(A, m * (size_t)K + (size_t)k0, vk, aq_all + idx * 32U);
        }
    }

    const uint8_t* q_base = (const uint8_t*)B_quant->data;
    const uint8_t* s_base = (const uint8_t*)scales->data;
    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float total = has_bias ? get_value_as_float(bias, (size_t)n) : 0.0f;
            const uint8_t* q_n = q_base + (size_t)n * (size_t)n_blk * 16U;
            const uint8_t* s_n = s_base + (size_t)n * (size_t)n_blk * 2U;
            for (int blk = 0; blk < n_blk; ++blk) {
                size_t idx = m * (size_t)n_blk + (size_t)blk;
                float a_sc = asc_all[idx];
                if (a_sc == 0.0f) continue;
                int k0 = blk * 32;
                int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                const uint8_t* ds = s_n + (size_t)blk * 2U;
                float d = q4k_fp16_bits_to_f32((uint16_t)ds[0] | ((uint16_t)ds[1] << 8));
                const uint8_t* qb = q_n + (size_t)blk * 16U;
                int8_t w_i8[32];
                for (int j = 0; j < 16; ++j) {
                    w_i8[j] = KVALUES_IQ4NL[qb[j] & 0x0FU];
                    w_i8[j + 16] = KVALUES_IQ4NL[(qb[j] >> 4) & 0x0FU];
                }
                int32_t dot = dot_i8_pair(w_i8, aq_all + idx * 32U, vk);
                total += (a_sc * d) * (float)dot;
            }
            set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, (double)total);
        }
    }
    free(aq_all);
    free(asc_all);
}

void matmul_nbits_q3k_forward(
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

    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double total = has_bias ? get_value_as_double(bias, (size_t)n) : 0.0;
            const uint8_t* q_n = q_base + (size_t)n * (size_t)n_sup * 96U;
            const uint8_t* s_n = s_base + (size_t)n * (size_t)n_sup * 14U;
            size_t a_row = m * (size_t)K;
            for (int sp = 0; sp < n_sup; ++sp) {
                float eff_sc[16];
                q3k_decode_super_header(s_n + (size_t)sp * 14U, eff_sc);
                const uint8_t* qb = q_n + (size_t)sp * 96U;
                for (int sb = 0; sb < 16; ++sb) {
                    int k0 = sp * 256 + sb * 16;
                    if (k0 >= K) break;
                    int vk = (k0 + 16 <= K) ? 16 : (K - k0);
                    double s_acc = 0.0;
                    for (int j = 0; j < vk; ++j) {
                        s_acc += get_value_as_double(A, a_row + (size_t)(k0 + j)) * (double)q3k_unpack_q3(qb, sb * 16 + j);
                    }
                    total += (double)eff_sc[sb] * s_acc;
                }
            }
            set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, total);
        }
    }
}

void matmul_nbits_q3k_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int n_sup = (K + 255) / 256;
    size_t n_sub32 = (size_t)n_sup * 8U;
    int has_bias = (bias != NULL && bias->data != NULL && bias->size >= (size_t)N);

    int8_t* aq_all = (int8_t*)calloc(M * n_sub32 * 32U, sizeof(int8_t));
    float* asc_all = (float*)calloc(M * n_sub32, sizeof(float));
    if (!aq_all || !asc_all) { free(aq_all); free(asc_all); return; }

    for (size_t m = 0; m < M; ++m) {
        for (size_t s32 = 0; s32 < n_sub32; ++s32) {
            int k0 = (int)s32 * 32;
            if (k0 >= K) break;
            int vk = (k0 + 32 <= K) ? 32 : (K - k0);
            asc_all[m * n_sub32 + s32] = quant_sub_act_i8(A, m * (size_t)K + (size_t)k0, vk, aq_all + (m * n_sub32 + s32) * 32U);
        }
    }

    const uint8_t* q_base = (const uint8_t*)B_quant->data;
    const uint8_t* s_base = (const uint8_t*)scales->data;
    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float total = has_bias ? get_value_as_float(bias, (size_t)n) : 0.0f;
            const uint8_t* q_n = q_base + (size_t)n * (size_t)n_sup * 96U;
            const uint8_t* s_n = s_base + (size_t)n * (size_t)n_sup * 14U;
            for (int sp = 0; sp < n_sup; ++sp) {
                float eff_sc[16];
                q3k_decode_super_header(s_n + (size_t)sp * 14U, eff_sc);
                const uint8_t* qb = q_n + (size_t)sp * 96U;
                for (int sb = 0; sb < 16; ++sb) {
                    int k0 = sp * 256 + sb * 16;
                    if (k0 >= K) break;
                    size_t s32 = (size_t)sp * 8U + (size_t)(sb >> 1);
                    float a_sc = asc_all[m * n_sub32 + s32];
                    if (a_sc == 0.0f) continue;
                    int vk = (k0 + 16 <= K) ? 16 : (K - k0);
                    int8_t w_i8[16];
                    for (int j = 0; j < vk; ++j) w_i8[j] = q3k_unpack_q3(qb, sb * 16 + j);
                    const int8_t* a_sub = aq_all + (m * n_sub32 + s32) * 32U + (sb & 1) * 16;
                    int32_t dot = dot_i8_pair(w_i8, a_sub, vk);
                    total += (a_sc * eff_sc[sb]) * (float)dot;
                }
            }
            set_tensor_value_from_float(Y, m * (size_t)N + (size_t)n, (double)total);
        }
    }
    free(aq_all);
    free(asc_all);
}
