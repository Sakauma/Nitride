#include "tensor_ops_internal.h"

#define SGEMM_MC 32
#define SGEMM_KC 128
#define SGEMM_NC 64

TENSOR_TARGET_CLONES
static void sgemm_panel_tile_f32(
    const float* __restrict A,
    const float* __restrict B,
    float* __restrict Y,
    int K,
    int N,
    int m_start,
    int m_end,
    int n_start,
    int n_end
) {
    int m = m_start;
    for (; m + 4 <= m_end; m += 4) {
        const float* __restrict a0 = A + (size_t)(m + 0) * (size_t)K;
        const float* __restrict a1 = A + (size_t)(m + 1) * (size_t)K;
        const float* __restrict a2 = A + (size_t)(m + 2) * (size_t)K;
        const float* __restrict a3 = A + (size_t)(m + 3) * (size_t)K;
        float* __restrict y0 = Y + (size_t)(m + 0) * (size_t)N;
        float* __restrict y1 = Y + (size_t)(m + 1) * (size_t)N;
        float* __restrict y2 = Y + (size_t)(m + 2) * (size_t)N;
        float* __restrict y3 = Y + (size_t)(m + 3) * (size_t)N;

        int n = n_start;
        for (; n + 32 <= n_end; n += 32) {
            float c0[32] = {0.0f};
            float c1[32] = {0.0f};
            float c2[32] = {0.0f};
            float c3[32] = {0.0f};
            for (int k0 = 0; k0 < K; k0 += SGEMM_KC) {
                int k_end = (k0 + SGEMM_KC < K) ? (k0 + SGEMM_KC) : K;
                for (int k = k0; k < k_end; ++k) {
                    float av0 = a0[k];
                    float av1 = a1[k];
                    float av2 = a2[k];
                    float av3 = a3[k];
                    const float* __restrict bk = B + (size_t)k * (size_t)N + (size_t)n;
                    for (int j = 0; j < 32; ++j) {
                        float bv = bk[j];
                        c0[j] += av0 * bv;
                        c1[j] += av1 * bv;
                        c2[j] += av2 * bv;
                        c3[j] += av3 * bv;
                    }
                }
            }
            for (int j = 0; j < 32; ++j) {
                y0[n + j] = c0[j];
                y1[n + j] = c1[j];
                y2[n + j] = c2[j];
                y3[n + j] = c3[j];
            }
        }
        if (n < n_end) {
            int rem = n_end - n;
            float c0[32] = {0.0f};
            float c1[32] = {0.0f};
            float c2[32] = {0.0f};
            float c3[32] = {0.0f};
            for (int k0 = 0; k0 < K; k0 += SGEMM_KC) {
                int k_end = (k0 + SGEMM_KC < K) ? (k0 + SGEMM_KC) : K;
                for (int k = k0; k < k_end; ++k) {
                    float av0 = a0[k];
                    float av1 = a1[k];
                    float av2 = a2[k];
                    float av3 = a3[k];
                    const float* __restrict bk = B + (size_t)k * (size_t)N + (size_t)n;
                    for (int j = 0; j < rem; ++j) {
                        float bv = bk[j];
                        c0[j] += av0 * bv;
                        c1[j] += av1 * bv;
                        c2[j] += av2 * bv;
                        c3[j] += av3 * bv;
                    }
                }
            }
            for (int j = 0; j < rem; ++j) {
                y0[n + j] = c0[j];
                y1[n + j] = c1[j];
                y2[n + j] = c2[j];
                y3[n + j] = c3[j];
            }
        }
    }

    for (; m < m_end; ++m) {
        const float* __restrict am = A + (size_t)m * (size_t)K;
        float* __restrict ym = Y + (size_t)m * (size_t)N;
        int n = n_start;
        for (; n + 32 <= n_end; n += 32) {
            float c0[32] = {0.0f};
            for (int k0 = 0; k0 < K; k0 += SGEMM_KC) {
                int k_end = (k0 + SGEMM_KC < K) ? (k0 + SGEMM_KC) : K;
                for (int k = k0; k < k_end; ++k) {
                    float av = am[k];
                    const float* __restrict bk = B + (size_t)k * (size_t)N + (size_t)n;
                    for (int j = 0; j < 32; ++j) {
                        c0[j] += av * bk[j];
                    }
                }
            }
            for (int j = 0; j < 32; ++j) {
                ym[n + j] = c0[j];
            }
        }
        if (n < n_end) {
            int rem = n_end - n;
            float c0[32] = {0.0f};
            for (int k = 0; k < K; ++k) {
                float av = am[k];
                const float* __restrict bk = B + (size_t)k * (size_t)N + (size_t)n;
                for (int j = 0; j < rem; ++j) {
                    c0[j] += av * bk[j];
                }
            }
            for (int j = 0; j < rem; ++j) {
                ym[n + j] = c0[j];
            }
        }
    }
}

void sgemm_nn_tiled_f32(
    const float* A,
    const float* B,
    float* Y,
    int M,
    int K,
    int N,
    int use_omp
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        memset(Y, 0, (size_t)M * (size_t)N * sizeof(float));
        return;
    }
    if (!use_omp || ((M <= SGEMM_MC) && (N <= SGEMM_NC))) {
        sgemm_panel_tile_f32(A, B, Y, K, N, 0, M, 0, N);
        return;
    }
    int m_tiles = (M + SGEMM_MC - 1) / SGEMM_MC;
    int n_tiles = (N + SGEMM_NC - 1) / SGEMM_NC;
    int total_tiles = m_tiles * n_tiles;
    #pragma omp parallel for schedule(static) if(total_tiles > 1)
    for (int t = 0; t < total_tiles; ++t) {
        int mt = t / n_tiles;
        int nt = t % n_tiles;
        int m0 = mt * SGEMM_MC;
        int m1 = (m0 + SGEMM_MC < M) ? (m0 + SGEMM_MC) : M;
        int n0 = nt * SGEMM_NC;
        int n1 = (n0 + SGEMM_NC < N) ? (n0 + SGEMM_NC) : N;
        sgemm_panel_tile_f32(A, B, Y, K, N, m0, m1, n0, n1);
    }
}

TENSOR_TARGET_CLONES
static void dgemm_panel_tile_f64(
    const double* __restrict A,
    const double* __restrict B,
    double* __restrict Y,
    int K,
    int N,
    int m_start,
    int m_end,
    int n_start,
    int n_end
) {
    int m = m_start;
    for (; m + 4 <= m_end; m += 4) {
        const double* __restrict a0 = A + (size_t)(m + 0) * (size_t)K;
        const double* __restrict a1 = A + (size_t)(m + 1) * (size_t)K;
        const double* __restrict a2 = A + (size_t)(m + 2) * (size_t)K;
        const double* __restrict a3 = A + (size_t)(m + 3) * (size_t)K;
        double* __restrict y0 = Y + (size_t)(m + 0) * (size_t)N;
        double* __restrict y1 = Y + (size_t)(m + 1) * (size_t)N;
        double* __restrict y2 = Y + (size_t)(m + 2) * (size_t)N;
        double* __restrict y3 = Y + (size_t)(m + 3) * (size_t)N;

        int n = n_start;
        for (; n + 16 <= n_end; n += 16) {
            double c0[16] = {0.0};
            double c1[16] = {0.0};
            double c2[16] = {0.0};
            double c3[16] = {0.0};
            for (int k0 = 0; k0 < K; k0 += 64) {
                int k_end = (k0 + 64 < K) ? (k0 + 64) : K;
                for (int k = k0; k < k_end; ++k) {
                    double av0 = a0[k], av1 = a1[k], av2 = a2[k], av3 = a3[k];
                    const double* __restrict bk = B + (size_t)k * (size_t)N + (size_t)n;
                    for (int j = 0; j < 16; ++j) {
                        double bv = bk[j];
                        c0[j] += av0 * bv;
                        c1[j] += av1 * bv;
                        c2[j] += av2 * bv;
                        c3[j] += av3 * bv;
                    }
                }
            }
            for (int j = 0; j < 16; ++j) {
                y0[n + j] = c0[j];
                y1[n + j] = c1[j];
                y2[n + j] = c2[j];
                y3[n + j] = c3[j];
            }
        }
        if (n < n_end) {
            int rem = n_end - n;
            double c0[16] = {0.0}, c1[16] = {0.0}, c2[16] = {0.0}, c3[16] = {0.0};
            for (int k = 0; k < K; ++k) {
                double av0 = a0[k], av1 = a1[k], av2 = a2[k], av3 = a3[k];
                const double* __restrict bk = B + (size_t)k * (size_t)N + (size_t)n;
                for (int j = 0; j < rem; ++j) {
                    double bv = bk[j];
                    c0[j] += av0 * bv;
                    c1[j] += av1 * bv;
                    c2[j] += av2 * bv;
                    c3[j] += av3 * bv;
                }
            }
            for (int j = 0; j < rem; ++j) {
                y0[n + j] = c0[j];
                y1[n + j] = c1[j];
                y2[n + j] = c2[j];
                y3[n + j] = c3[j];
            }
        }
    }
    for (; m < m_end; ++m) {
        const double* __restrict am = A + (size_t)m * (size_t)K;
        double* __restrict ym = Y + (size_t)m * (size_t)N;
        for (int n = n_start; n < n_end; n += 16) {
            int rem = (n + 16 < n_end) ? 16 : (n_end - n);
            double c0[16] = {0.0};
            for (int k = 0; k < K; ++k) {
                double av = am[k];
                const double* __restrict bk = B + (size_t)k * (size_t)N + (size_t)n;
                for (int j = 0; j < rem; ++j) c0[j] += av * bk[j];
            }
            for (int j = 0; j < rem; ++j) ym[n + j] = c0[j];
        }
    }
}

void dgemm_nn_tiled_f64(
    const double* A,
    const double* B,
    double* Y,
    int M,
    int K,
    int N,
    int use_omp
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        memset(Y, 0, (size_t)M * (size_t)N * sizeof(double));
        return;
    }
    if (!use_omp || ((M <= 32) && (N <= 32))) {
        dgemm_panel_tile_f64(A, B, Y, K, N, 0, M, 0, N);
        return;
    }
    int m_tiles = (M + 32 - 1) / 32;
    int n_tiles = (N + 32 - 1) / 32;
    int total_tiles = m_tiles * n_tiles;
    #pragma omp parallel for schedule(static) if(total_tiles > 1)
    for (int t = 0; t < total_tiles; ++t) {
        int mt = t / n_tiles;
        int nt = t % n_tiles;
        int m0 = mt * 32;
        int m1 = (m0 + 32 < M) ? (m0 + 32) : M;
        int n0 = nt * 32;
        int n1 = (n0 + 32 < N) ? (n0 + 32) : N;
        dgemm_panel_tile_f64(A, B, Y, K, N, m0, m1, n0, n1);
    }
}
