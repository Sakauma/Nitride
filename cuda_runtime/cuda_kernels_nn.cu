#include "cuda_runtime_internal.cuh"

#define CRT_TILE 16

#if defined(__CUDACC__)
static cudaStream_t crt_nn_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}

CRT_GLOBAL static void crt_matmul_f32_tiled_kernel(
    const float* A, const float* B, float* Y,
    int M, int K, int N, int batch_count,
    CrtShapeArr sa, CrtShapeArr sb, CrtShapeArr sy, int bcast_batch
) {
    __shared__ float As[CRT_TILE][CRT_TILE];
    __shared__ float Bs[CRT_TILE][CRT_TILE];

    int batch = (int)blockIdx.z;
    if (batch >= batch_count) return;
    int row = (int)blockIdx.y * CRT_TILE + (int)threadIdx.y;
    int col = (int)blockIdx.x * CRT_TILE + (int)threadIdx.x;

    size_t a_batch_off = 0, b_batch_off = 0;
    if (!bcast_batch) {
        a_batch_off = (sa.ndim <= 2) ? 0 : (size_t)batch * (size_t)M * (size_t)K;
        b_batch_off = (sb.ndim <= 2) ? 0 : (size_t)batch * (size_t)K * (size_t)N;
    } else {
        int bdims = sy.ndim - 2;
        int rem = batch;
        int off_a = bdims - (sa.ndim - 2);
        int off_b = bdims - (sb.ndim - 2);
        size_t str_a = (size_t)M * (size_t)K;
        size_t str_b = (size_t)K * (size_t)N;
        int coords[CUDA_RT_MAX_NDIM] = {0};
        for (int d = bdims - 1; d >= 0; --d) {
            int sz = sy.dims[d] > 0 ? sy.dims[d] : 1;
            coords[d] = rem % sz;
            rem /= sz;
        }
        for (int d = sa.ndim - 3; d >= 0; --d) {
            int c = (sa.dims[d] == 1) ? 0 : coords[d + off_a];
            a_batch_off += (size_t)c * str_a;
            str_a *= (size_t)(sa.dims[d] > 0 ? sa.dims[d] : 1);
        }
        for (int d = sb.ndim - 3; d >= 0; --d) {
            int c = (sb.dims[d] == 1) ? 0 : coords[d + off_b];
            b_batch_off += (size_t)c * str_b;
            str_b *= (size_t)(sb.dims[d] > 0 ? sb.dims[d] : 1);
        }
    }

    float acc = 0.0f;
    int num_tiles = (K + CRT_TILE - 1) / CRT_TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int ak = t * CRT_TILE + (int)threadIdx.x;
        int bk = t * CRT_TILE + (int)threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[a_batch_off + (size_t)row * (size_t)K + (size_t)ak] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[b_batch_off + (size_t)bk * (size_t)N + (size_t)col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < CRT_TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        Y[((size_t)batch * (size_t)M + (size_t)row) * (size_t)N + (size_t)col] = acc;
    }
}

CRT_GLOBAL static void crt_matmul_generic_kernel(
    const void* da, int dta, CrtShapeArr sa,
    const void* db, int dtb, CrtShapeArr sb,
    void* dy, int dty, CrtShapeArr sy,
    int M, int K, int N, int batch_count
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)batch_count * (size_t)M * (size_t)N;
    if (tid >= total) return;
    int col = (int)(tid % (size_t)N);
    size_t tmp = tid / (size_t)N;
    int row = (int)(tmp % (size_t)M);
    int batch = (int)(tmp / (size_t)M);

    int bdims = sy.ndim >= 2 ? (sy.ndim - 2) : 0;
    int coords[CUDA_RT_MAX_NDIM] = {0};
    int rem = batch;
    for (int d = bdims - 1; d >= 0; --d) {
        int sz = sy.dims[d] > 0 ? sy.dims[d] : 1;
        coords[d] = rem % sz;
        rem /= sz;
    }
    size_t a_off = 0, b_off = 0;
    int off_a = bdims - (sa.ndim - 2);
    int off_b = bdims - (sb.ndim - 2);
    size_t str_a = (size_t)M * (size_t)K, str_b = (size_t)K * (size_t)N;
    for (int d = sa.ndim - 3; d >= 0; --d) {
        int c = (sa.dims[d] == 1) ? 0 : coords[d + off_a];
        a_off += (size_t)c * str_a;
        str_a *= (size_t)(sa.dims[d] > 0 ? sa.dims[d] : 1);
    }
    for (int d = sb.ndim - 3; d >= 0; --d) {
        int c = (sb.dims[d] == 1) ? 0 : coords[d + off_b];
        b_off += (size_t)c * str_b;
        str_b *= (size_t)(sb.dims[d] > 0 ? sb.dims[d] : 1);
    }
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        double va = crt_read_as_double(da, dta, a_off + (size_t)row * (size_t)K + (size_t)k);
        double vb = crt_read_as_double(db, dtb, b_off + (size_t)k * (size_t)N + (size_t)col);
        acc += va * vb;
    }
    crt_write_from_double(dy, dty, tid, acc);
}

CRT_GLOBAL static void crt_gemm_kernel(
    const void* da, int dta, const void* db, int dtb,
    const void* dc, int dtc, CrtShapeArr sc, int has_c,
    void* dy, int dty, CrtShapeArr sy,
    int M, int K, int N, float alpha, float beta, int transA, int transB
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)M * (size_t)N;
    if (tid >= total) return;
    int col = (int)(tid % (size_t)N);
    int row = (int)(tid / (size_t)N);
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        size_t ia = transA ? ((size_t)k * (size_t)M + (size_t)row) : ((size_t)row * (size_t)K + (size_t)k);
        size_t ib = transB ? ((size_t)col * (size_t)K + (size_t)k) : ((size_t)k * (size_t)N + (size_t)col);
        acc += crt_read_as_double(da, dta, ia) * crt_read_as_double(db, dtb, ib);
    }
    acc *= (double)alpha;
    if (has_c && beta != 0.0f) {
        size_t ic = crt_bcast_offset(tid, sy, sc);
        acc += (double)beta * crt_read_as_double(dc, dtc, ic);
    }
    crt_write_from_double(dy, dty, tid, acc);
}

CRT_GLOBAL static void crt_conv2d_kernel(
    const void* dx, int dtx, const void* dw, int dtw,
    const void* db, int dtb, int has_b, void* dy, int dty,
    int N, int IC, int IH, int IW, int OC, int KH, int KW, int OH, int OW,
    int pad_t, int pad_l, int str_h, int str_w, int dil_h, int dil_w, int group
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)N * (size_t)OC * (size_t)OH * (size_t)OW;
    if (tid >= total) return;
    int ow = (int)(tid % (size_t)OW);
    size_t tmp = tid / (size_t)OW;
    int oh = (int)(tmp % (size_t)OH);
    tmp /= (size_t)OH;
    int oc = (int)(tmp % (size_t)OC);
    int n = (int)(tmp / (size_t)OC);

    int oc_per_g = OC / group;
    int ic_per_g = IC / group;
    int g = oc / oc_per_g;
    int ic_start = g * ic_per_g;

    double acc = has_b ? crt_read_as_double(db, dtb, (size_t)oc) : 0.0;
    for (int ic = 0; ic < ic_per_g; ++ic) {
        size_t x_ch = ((size_t)n * (size_t)IC + (size_t)(ic_start + ic)) * (size_t)IH * (size_t)IW;
        size_t w_ch = ((size_t)oc * (size_t)ic_per_g + (size_t)ic) * (size_t)KH * (size_t)KW;
        for (int kh = 0; kh < KH; ++kh) {
            int ih = oh * str_h - pad_t + kh * dil_h;
            if (ih < 0 || ih >= IH) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int iw = ow * str_w - pad_l + kw * dil_w;
                if (iw < 0 || iw >= IW) continue;
                acc += crt_read_as_double(dx, dtx, x_ch + (size_t)ih * (size_t)IW + (size_t)iw)
                     * crt_read_as_double(dw, dtw, w_ch + (size_t)kh * (size_t)KW + (size_t)kw);
            }
        }
    }
    crt_write_from_double(dy, dty, tid, acc);
}

CRT_GLOBAL static void crt_softmax_kernel(
    const void* din, int dtin, void* dout, int dtout,
    size_t outer, size_t axis_dim, size_t inner, int is_log
) {
    size_t slice_idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (slice_idx >= outer * inner) return;
    size_t o = slice_idx / inner;
    size_t in_k = slice_idx % inner;
    size_t base = o * axis_dim * inner + in_k;

    double max_v = -INFINITY;
    int has_nan = 0;
    for (size_t c = 0; c < axis_dim; ++c) {
        double v = crt_read_as_double(din, dtin, base + c * inner);
        if (isnan(v)) { has_nan = 1; break; }
        if (v > max_v) max_v = v;
    }
    if (has_nan) {
        for (size_t c = 0; c < axis_dim; ++c) crt_write_from_double(dout, dtout, base + c * inner, NAN);
        return;
    }
    double sum = 0.0;
    for (size_t c = 0; c < axis_dim; ++c) {
        double v = crt_read_as_double(din, dtin, base + c * inner);
        sum += exp(v - max_v);
    }
    if (is_log) {
        double lse = max_v + log(sum);
        for (size_t c = 0; c < axis_dim; ++c) {
            double v = crt_read_as_double(din, dtin, base + c * inner);
            crt_write_from_double(dout, dtout, base + c * inner, v - lse);
        }
    } else {
        double inv = sum > 0.0 ? (1.0 / sum) : 0.0;
        for (size_t c = 0; c < axis_dim; ++c) {
            double v = crt_read_as_double(din, dtin, base + c * inner);
            crt_write_from_double(dout, dtout, base + c * inner, exp(v - max_v) * inv);
        }
    }
}

CRT_GLOBAL static void crt_layernorm_kernel(
    const void* din, int dtin, const void* dsc, int dtsc,
    const void* db, int dtb, int has_b, void* dout, int dtout,
    size_t outer, size_t norm_size, float eps, int is_rms
) {
    size_t row = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (row >= outer) return;
    size_t base = row * norm_size;
    double mean = 0.0;
    if (!is_rms) {
        for (size_t i = 0; i < norm_size; ++i) mean += crt_read_as_double(din, dtin, base + i);
        mean /= (double)norm_size;
    }
    double sq = 0.0;
    for (size_t i = 0; i < norm_size; ++i) {
        double d = crt_read_as_double(din, dtin, base + i) - mean;
        sq += d * d;
    }
    double inv_std = 1.0 / sqrt(sq / (double)norm_size + (double)eps);
    for (size_t i = 0; i < norm_size; ++i) {
        double x = crt_read_as_double(din, dtin, base + i);
        double sc = crt_read_as_double(dsc, dtsc, i);
        double b = has_b ? crt_read_as_double(db, dtb, i) : 0.0;
        crt_write_from_double(dout, dtout, base + i, (x - mean) * inv_std * sc + b);
    }
}
#endif

struct CrtPermArr { int p[CUDA_RT_MAX_NDIM]; };

CRT_HOST_DEVICE static inline void crt_copy_elem_any(void* dout, int dt_out, size_t dst_i, const void* din, int dt_in, size_t src_i, size_t eb) {
    if (dt_in == dt_out) {
        const uint8_t* s = (const uint8_t*)din + src_i * eb;
        uint8_t* d = (uint8_t*)dout + dst_i * eb;
        for (size_t b = 0; b < eb; ++b) d[b] = s[b];
    } else {
        crt_write_from_double(dout, dt_out, dst_i, crt_read_as_double(din, dt_in, src_i));
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_gather_dev_kernel(
    size_t total_out, size_t axis_dim, size_t idx_count, size_t inner, size_t eb,
    const void* dd, int dtd, const void* di, int dti, void* dout, int dto
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= total_out) return;
    size_t k = tid % inner;
    size_t rem = tid / inner;
    size_t j = rem % idx_count;
    size_t o = rem / idx_count;
    int64_t g = crt_read_as_int64(di, dti, j);
    if (g < 0) g += (int64_t)axis_dim;
    if (g < 0 || g >= (int64_t)axis_dim) return;
    size_t src_idx = (o * axis_dim + (size_t)g) * inner + k;
    crt_copy_elem_any(dout, dto, tid, dd, dtd, src_idx, eb);
}

CRT_GLOBAL static void crt_transpose_dev_kernel(
    size_t total_out, CrtShapeArr sin, CrtShapeArr sout, CrtPermArr pa, size_t eb,
    const void* din, int dtin, void* dout, int dtout
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total_out) return;
    size_t rem = idx, in_flat = 0;
    int out_c[CUDA_RT_MAX_NDIM];
    for (int d = sout.ndim - 1; d >= 0; --d) {
        out_c[d] = (int)(rem % (size_t)sout.dims[d]);
        rem /= (size_t)sout.dims[d];
    }
    for (int d = 0; d < sout.ndim; ++d) {
        in_flat += (size_t)out_c[d] * (size_t)sin.strides[pa.p[d]];
    }
    crt_copy_elem_any(dout, dtout, idx, din, dtin, in_flat, eb);
}
#endif

extern "C" {

void matmul_forward(const Tensor* A, const Tensor* B, Tensor* Y) {
    if (!A || !B || !Y || !A->data || !B->data || !Y->data || Y->size == 0) return;
    int a_1d = (A->ndim == 1), b_1d = (B->ndim == 1);
    int M = a_1d ? 1 : A->shape[A->ndim - 2];
    int K = A->shape[A->ndim - 1];
    int N = b_1d ? 1 : B->shape[B->ndim - 1];
    if (K == 0) {
        memset(Y->data, 0, Y->size * crt_dtype_bytes(Y->dtype));
        return;
    }
    int batch_count = (int)(Y->size / ((size_t)M * (size_t)N));
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const void* db = crt_upload_input(1, B);
    void* dy = crt_prepare_output(2, Y);
    if (!da || !db || !dy) return;

    CrtShapeArr sa = crt_make_shape(A), sb = crt_make_shape(B), sy = crt_make_shape(Y);
    if (a_1d) { sa.ndim = 2; sa.dims[0] = 1; sa.dims[1] = K; }
    if (b_1d) { sb.ndim = 2; sb.dims[0] = K; sb.dims[1] = 1; }
    if (a_1d && b_1d) { sy.ndim = 2; sy.dims[0] = 1; sy.dims[1] = 1; }
    else if (a_1d) {
        sy.ndim = Y->ndim + 1;
        for (int i = 0; i < Y->ndim - 1; ++i) sy.dims[i] = Y->shape[i];
        sy.dims[Y->ndim - 1] = 1;
        sy.dims[Y->ndim] = N;
    } else if (b_1d) {
        sy.ndim = Y->ndim + 1;
        for (int i = 0; i < Y->ndim; ++i) sy.dims[i] = Y->shape[i];
        sy.dims[Y->ndim] = 1;
    }

    if (crt_try_orin_tc_matmul(ws, A, da, B, db, Y, dy, M, K, N, batch_count, sa, sb, sy, 1)) {
        crt_download_output(Y, dy);
        return;
    }
#if defined(__CUDACC__)
    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32) {
        dim3 block(CRT_TILE, CRT_TILE, 1);
        dim3 grid((N + CRT_TILE - 1) / CRT_TILE, (M + CRT_TILE - 1) / CRT_TILE, batch_count);
        crt_matmul_f32_tiled_kernel<<<grid, block, 0, crt_nn_stream(ws)>>>(
            (const float*)da, (const float*)db, (float*)dy, M, K, N, batch_count, sa, sb, sy, 1
        );
    } else {
        int threads = 256;
        int blocks = (int)((Y->size + (size_t)threads - 1) / (size_t)threads);
        crt_matmul_generic_kernel<<<blocks, threads, 0, crt_nn_stream(ws)>>>(
            da, (int)A->dtype, sa, db, (int)B->dtype, sb, dy, (int)Y->dtype, sy, M, K, N, batch_count
        );
    }
#else
    int bdims = sy.ndim - 2;
    int off_a = bdims - (sa.ndim - 2), off_b = bdims - (sb.ndim - 2);
    for (int batch = 0; batch < batch_count; ++batch) {
        int coords[CUDA_RT_MAX_NDIM] = {0};
        int rem = batch;
        for (int d = bdims - 1; d >= 0; --d) {
            int sz = sy.dims[d] > 0 ? sy.dims[d] : 1;
            coords[d] = rem % sz;
            rem /= sz;
        }
        size_t a_off = 0, b_off = 0;
        size_t str_a = (size_t)M * (size_t)K, str_b = (size_t)K * (size_t)N;
        for (int d = sa.ndim - 3; d >= 0; --d) {
            int c = (sa.dims[d] == 1) ? 0 : coords[d + off_a];
            a_off += (size_t)c * str_a;
            str_a *= (size_t)(sa.dims[d] > 0 ? sa.dims[d] : 1);
        }
        for (int d = sb.ndim - 3; d >= 0; --d) {
            int c = (sb.dims[d] == 1) ? 0 : coords[d + off_b];
            b_off += (size_t)c * str_b;
            str_b *= (size_t)(sb.dims[d] > 0 ? sb.dims[d] : 1);
        }
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += crt_read_as_double(da, (int)A->dtype, a_off + (size_t)r * (size_t)K + (size_t)k)
                         * crt_read_as_double(db, (int)B->dtype, b_off + (size_t)k * (size_t)N + (size_t)c);
                }
                crt_write_from_double(dy, (int)Y->dtype, ((size_t)batch * (size_t)M + (size_t)r) * (size_t)N + (size_t)c, acc);
            }
        }
    }
#endif
    crt_download_output(Y, dy);
}

void gemm_forward(const Tensor* A, const Tensor* B, const Tensor* C, Tensor* Y,
                  float alpha, float beta, int transA, int transB) {
    if (!A || !B || !Y || !A->data || !B->data || !Y->data || Y->size == 0) return;
    int M = transA ? A->shape[1] : A->shape[0];
    int K = transA ? A->shape[0] : A->shape[1];
    int N = transB ? B->shape[0] : B->shape[1];
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const void* db = crt_upload_input(1, B);
    int has_c = (C && C->data && C->size > 0) ? 1 : 0;
    const void* dc = has_c ? crt_upload_input(2, C) : nullptr;
    void* dy = crt_prepare_output(3, Y);
    if (!da || !db || !dy) return;
    CrtShapeArr sc = has_c ? crt_make_shape(C) : CrtShapeArr{};
    CrtShapeArr sy = crt_make_shape(Y);
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((Y->size + (size_t)threads - 1) / (size_t)threads);
    crt_gemm_kernel<<<blocks, threads, 0, crt_nn_stream(ws)>>>(
        da, (int)A->dtype, db, (int)B->dtype, dc, has_c ? (int)C->dtype : 0, sc, has_c,
        dy, (int)Y->dtype, sy, M, K, N, alpha, beta, transA, transB
    );
#else
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
            size_t tid = (size_t)r * (size_t)N + (size_t)c;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                size_t ia = transA ? ((size_t)k * (size_t)M + (size_t)r) : ((size_t)r * (size_t)K + (size_t)k);
                size_t ib = transB ? ((size_t)c * (size_t)K + (size_t)k) : ((size_t)k * (size_t)N + (size_t)c);
                acc += crt_read_as_double(da, (int)A->dtype, ia) * crt_read_as_double(db, (int)B->dtype, ib);
            }
            acc *= (double)alpha;
            if (has_c && beta != 0.0f) {
                size_t ic = crt_bcast_offset(tid, sy, sc);
                acc += (double)beta * crt_read_as_double(dc, (int)C->dtype, ic);
            }
            crt_write_from_double(dy, (int)Y->dtype, tid, acc);
        }
    }
#endif
    crt_download_output(Y, dy);
}

void conv2d_forward(const Tensor* X, const Tensor* W, const Tensor* B, Tensor* Y, ConvParams* params) {
    if (!X || !W || !Y || !params || !X->data || !W->data || !Y->data || Y->size == 0) return;
    if (X->ndim != 4 || W->ndim != 4 || Y->ndim != 4) return;
    int N = X->shape[0], IC = X->shape[1], IH = X->shape[2], IW = X->shape[3];
    int OC = W->shape[0], KH = W->shape[2], KW = W->shape[3];
    int OH = Y->shape[2], OW = Y->shape[3];
    int pad_t = params->pads[0], pad_l = params->pads[1];
    int str_h = params->strides[0], str_w = params->strides[1];
    int dil_h = params->dilations[0], dil_w = params->dilations[1];
    int group = params->group > 0 ? params->group : 1;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dx = crt_upload_input(0, X);
    const void* dw = crt_upload_input(1, W);
    int has_b = (B && B->data && B->size >= (size_t)OC) ? 1 : 0;
    const void* db = has_b ? crt_upload_input(2, B) : nullptr;
    void* dy = crt_prepare_output(3, Y);
    if (!dx || !dw || !dy) return;
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((Y->size + (size_t)threads - 1) / (size_t)threads);
    crt_conv2d_kernel<<<blocks, threads, 0, crt_nn_stream(ws)>>>(
        dx, (int)X->dtype, dw, (int)W->dtype, db, has_b ? (int)B->dtype : 0, has_b,
        dy, (int)Y->dtype, N, IC, IH, IW, OC, KH, KW, OH, OW,
        pad_t, pad_l, str_h, str_w, dil_h, dil_w, group
    );
#else
    int oc_per_g = OC / group, ic_per_g = IC / group;
    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < OC; ++oc) {
            int g = oc / oc_per_g;
            int ic_start = g * ic_per_g;
            double bval = has_b ? crt_read_as_double(db, (int)B->dtype, (size_t)oc) : 0.0;
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    double acc = bval;
                    for (int ic = 0; ic < ic_per_g; ++ic) {
                        size_t x_ch = ((size_t)n * (size_t)IC + (size_t)(ic_start + ic)) * (size_t)IH * (size_t)IW;
                        size_t w_ch = ((size_t)oc * (size_t)ic_per_g + (size_t)ic) * (size_t)KH * (size_t)KW;
                        for (int kh = 0; kh < KH; ++kh) {
                            int ih = oh * str_h - pad_t + kh * dil_h;
                            if (ih < 0 || ih >= IH) continue;
                            for (int kw = 0; kw < KW; ++kw) {
                                int iw = ow * str_w - pad_l + kw * dil_w;
                                if (iw < 0 || iw >= IW) continue;
                                acc += crt_read_as_double(dx, (int)X->dtype, x_ch + (size_t)ih * (size_t)IW + (size_t)iw)
                                     * crt_read_as_double(dw, (int)W->dtype, w_ch + (size_t)kh * (size_t)KW + (size_t)kw);
                            }
                        }
                    }
                    size_t out_idx = (((size_t)n * (size_t)OC + (size_t)oc) * (size_t)OH + (size_t)oh) * (size_t)OW + (size_t)ow;
                    crt_write_from_double(dy, (int)Y->dtype, out_idx, acc);
                }
            }
        }
    }
#endif
    crt_download_output(Y, dy);
}

static void crt_run_softmax(const Tensor* input, Tensor* output, int axis, int is_log) {
    if (!input || !output || !input->data || !output->data || output->size == 0) return;
    int ax = axis < 0 ? (axis + input->ndim) : axis;
    if (ax < 0 || ax >= input->ndim) return;
    size_t outer = 1, axis_dim = (size_t)input->shape[ax], inner = 1;
    for (int i = 0; i < ax; ++i) outer *= (size_t)input->shape[i];
    for (int i = ax + 1; i < input->ndim; ++i) inner *= (size_t)input->shape[i];

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;
#if defined(__CUDACC__)
    size_t slices = outer * inner;
    int threads = 256;
    int blocks = (int)((slices + (size_t)threads - 1) / (size_t)threads);
    crt_softmax_kernel<<<blocks, threads, 0, crt_nn_stream(ws)>>>(
        din, (int)input->dtype, dout, (int)output->dtype, outer, axis_dim, inner, is_log
    );
#else
    for (size_t o = 0; o < outer; ++o) {
        for (size_t k = 0; k < inner; ++k) {
            size_t base = o * axis_dim * inner + k;
            double max_v = -INFINITY;
            int has_nan = 0;
            for (size_t c = 0; c < axis_dim; ++c) {
                double v = crt_read_as_double(din, (int)input->dtype, base + c * inner);
                if (isnan(v)) { has_nan = 1; break; }
                if (v > max_v) max_v = v;
            }
            if (has_nan) {
                for (size_t c = 0; c < axis_dim; ++c) crt_write_from_double(dout, (int)output->dtype, base + c * inner, NAN);
                continue;
            }
            double sum = 0.0;
            for (size_t c = 0; c < axis_dim; ++c) sum += exp(crt_read_as_double(din, (int)input->dtype, base + c * inner) - max_v);
            if (is_log) {
                double lse = max_v + log(sum);
                for (size_t c = 0; c < axis_dim; ++c) {
                    crt_write_from_double(dout, (int)output->dtype, base + c * inner, crt_read_as_double(din, (int)input->dtype, base + c * inner) - lse);
                }
            } else {
                double inv = sum > 0.0 ? (1.0 / sum) : 0.0;
                for (size_t c = 0; c < axis_dim; ++c) {
                    crt_write_from_double(dout, (int)output->dtype, base + c * inner, exp(crt_read_as_double(din, (int)input->dtype, base + c * inner) - max_v) * inv);
                }
            }
        }
    }
#endif
    crt_download_output(output, dout);
}

void softmax_forward(const Tensor* input, Tensor* output, int axis) { crt_run_softmax(input, output, axis, 0); }
void log_softmax_forward(const Tensor* input, Tensor* output, int axis) { crt_run_softmax(input, output, axis, 1); }

static void crt_run_norm(const Tensor* input, const Tensor* scale, const Tensor* B,
                         Tensor* output, int axis, float epsilon, int is_rms, int stash_type = 1) {
    if (!input || !scale || !output || !input->data || !scale->data || !output->data || output->size == 0) return;
    int ax = axis < 0 ? (axis + input->ndim) : axis;
    if (ax < 0 || ax >= input->ndim) return;
    size_t outer = 1, norm_size = 1;
    if (is_rms && stash_type == -1 && scale->ndim == 1 && scale->shape[0] > 0 && (input->size % (size_t)scale->shape[0]) == 0) {
        norm_size = (size_t)scale->shape[0];
        outer = input->size / norm_size;
    } else {
        for (int i = 0; i < ax; ++i) outer *= (size_t)input->shape[i];
        for (int i = ax; i < input->ndim; ++i) norm_size *= (size_t)input->shape[i];
    }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    const void* dsc = crt_upload_input(1, scale);
    int has_b = (B && B->data && B->size >= norm_size) ? 1 : 0;
    const void* db = has_b ? crt_upload_input(2, B) : nullptr;
    void* dout = crt_prepare_output(3, output);
    if (!din || !dsc || !dout) return;
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((outer + (size_t)threads - 1) / (size_t)threads);
    crt_layernorm_kernel<<<blocks, threads, 0, crt_nn_stream(ws)>>>(
        din, (int)input->dtype, dsc, (int)scale->dtype, db, has_b ? (int)B->dtype : 0, has_b,
        dout, (int)output->dtype, outer, norm_size, epsilon, is_rms
    );
#else
    for (size_t r = 0; r < outer; ++r) {
        size_t base = r * norm_size;
        double mean = 0.0;
        if (!is_rms) {
            for (size_t i = 0; i < norm_size; ++i) mean += crt_read_as_double(din, (int)input->dtype, base + i);
            mean /= (double)norm_size;
        }
        double sq = 0.0;
        for (size_t i = 0; i < norm_size; ++i) {
            double d = crt_read_as_double(din, (int)input->dtype, base + i) - mean;
            sq += d * d;
        }
        double inv_std = 1.0 / sqrt(sq / (double)norm_size + (double)epsilon);
        for (size_t i = 0; i < norm_size; ++i) {
            double x = crt_read_as_double(din, (int)input->dtype, base + i);
            double sc = crt_read_as_double(dsc, (int)scale->dtype, i);
            double b = has_b ? crt_read_as_double(db, (int)B->dtype, i) : 0.0;
            crt_write_from_double(dout, (int)output->dtype, base + i, (x - mean) * inv_std * sc + b);
        }
    }
#endif
    crt_download_output(output, dout);
}

void layer_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                        Tensor* output, int axis, float epsilon) {
    crt_run_norm(input, scale, B, output, axis, epsilon, 0);
}

void layer_norm_float_stash_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                    Tensor* output, int axis, float epsilon) {
    crt_run_norm(input, scale, B, output, axis, epsilon, 0);
}

void rms_normalization_forward(const Tensor* input, const Tensor* scale, Tensor* output,
                               int axis, float epsilon, int stash_type) {
    crt_run_norm(input, scale, nullptr, output, axis, epsilon, 1, stash_type);
}

void batch_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                        const Tensor* mean, const Tensor* var, Tensor* output, float epsilon) {
    if (!input || !scale || !B || !mean || !var || !output) return;
    if (!input->data || !output->data || output->size == 0 || input->ndim < 2) return;
    int N = input->shape[0], C = input->shape[1];
    size_t spatial = output->size / ((size_t)N * (size_t)C);
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    const void* dsc = crt_upload_input(1, scale);
    const void* db = crt_upload_input(2, B);
    const void* dm = crt_upload_input(3, mean);
    const void* dv = crt_upload_input(4, var);
    void* dout = crt_prepare_output(5, output);
    if (!din || !dsc || !db || !dm || !dv || !dout) return;
#if defined(__CUDACC__)
    std::vector<uint8_t> hin(input->size * crt_dtype_bytes(input->dtype));
    std::vector<uint8_t> hsc(scale->size * crt_dtype_bytes(scale->dtype));
    std::vector<uint8_t> hb(B->size * crt_dtype_bytes(B->dtype));
    std::vector<uint8_t> hm(mean->size * crt_dtype_bytes(mean->dtype));
    std::vector<uint8_t> hv(var->size * crt_dtype_bytes(var->dtype));
    std::vector<uint8_t> hout(output->size * crt_dtype_bytes(output->dtype));
    crt_raw_d2h(hin.data(), din, hin.size());
    crt_raw_d2h(hsc.data(), dsc, hsc.size());
    crt_raw_d2h(hb.data(), db, hb.size());
    crt_raw_d2h(hm.data(), dm, hm.size());
    crt_raw_d2h(hv.data(), dv, hv.size());
    const void* pin = hin.data(); const void* psc = hsc.data(); const void* pb = hb.data();
    const void* pm = hm.data(); const void* pv = hv.data(); void* pout = hout.data();
#else
    const void* pin = din; const void* psc = dsc; const void* pb = db;
    const void* pm = dm; const void* pv = dv; void* pout = dout;
#endif
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            double a = crt_read_as_double(psc, (int)scale->dtype, (size_t)c)
                     / sqrt(crt_read_as_double(pv, (int)var->dtype, (size_t)c) + (double)epsilon);
            double k = crt_read_as_double(pb, (int)B->dtype, (size_t)c)
                     - crt_read_as_double(pm, (int)mean->dtype, (size_t)c) * a;
            size_t base = ((size_t)n * (size_t)C + (size_t)c) * spatial;
            for (size_t s = 0; s < spatial; ++s) {
                double x = crt_read_as_double(pin, (int)input->dtype, base + s);
                crt_write_from_double(pout, (int)output->dtype, base + s, x * a + k);
            }
        }
    }
#if defined(__CUDACC__)
    crt_raw_h2d(dout, hout.data(), hout.size());
#endif
    crt_download_output(output, dout);
}

void global_average_pool_forward(const Tensor* input, Tensor* output) {
    if (!input || !output || !input->data || !output->data || output->size == 0 || input->ndim < 2) return;
    size_t nc = (size_t)input->shape[0] * (size_t)input->shape[1];
    size_t spatial = input->size / nc;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;
#if defined(__CUDACC__)
    std::vector<uint8_t> hin(input->size * crt_dtype_bytes(input->dtype));
    std::vector<uint8_t> hout(output->size * crt_dtype_bytes(output->dtype));
    crt_raw_d2h(hin.data(), din, hin.size());
    for (size_t c = 0; c < nc; ++c) {
        double sum = 0.0;
        for (size_t s = 0; s < spatial; ++s) sum += crt_read_as_double(hin.data(), (int)input->dtype, c * spatial + s);
        crt_write_from_double(hout.data(), (int)output->dtype, c, sum / (double)spatial);
    }
    crt_raw_h2d(dout, hout.data(), hout.size());
#else
    for (size_t c = 0; c < nc; ++c) {
        double sum = 0.0;
        for (size_t s = 0; s < spatial; ++s) sum += crt_read_as_double(din, (int)input->dtype, c * spatial + s);
        crt_write_from_double(dout, (int)output->dtype, c, sum / (double)spatial);
    }
#endif
    crt_download_output(output, dout);
}

void max_pool_forward(const Tensor* X, Tensor* Y, PoolParams* params) {
    if (!X || !Y || !params || !X->data || !Y->data || Y->size == 0 || X->ndim != 4) return;
    int N = X->shape[0], C = X->shape[1], IH = X->shape[2], IW = X->shape[3];
    int OH = Y->shape[2], OW = Y->shape[3];
    int kh = params->kernel_shape[0], kw = params->kernel_shape[1];
    int pt = params->pads[0], pl = params->pads[1];
    int sh = params->strides[0], sw = params->strides[1];
    int dh = params->dilations[0], dw = params->dilations[1];
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dx = crt_upload_input(0, X);
    void* dy = crt_prepare_output(1, Y);
    if (!dx || !dy) return;
#if defined(__CUDACC__)
    std::vector<uint8_t> hx(X->size * crt_dtype_bytes(X->dtype));
    std::vector<uint8_t> hy(Y->size * crt_dtype_bytes(Y->dtype));
    crt_raw_d2h(hx.data(), dx, hx.size());
    const void* px = hx.data(); void* py = hy.data();
#else
    const void* px = dx; void* py = dy;
#endif
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            size_t ch_off = ((size_t)n * (size_t)C + (size_t)c) * (size_t)IH * (size_t)IW;
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    double best = -INFINITY;
                    int has_nan = 0;
                    for (int r = 0; r < kh; ++r) {
                        int ih = oh * sh - pt + r * dh;
                        if (ih < 0 || ih >= IH) continue;
                        for (int s = 0; s < kw; ++s) {
                            int iw = ow * sw - pl + s * dw;
                            if (iw < 0 || iw >= IW) continue;
                            double v = crt_read_as_double(px, (int)X->dtype, ch_off + (size_t)ih * (size_t)IW + (size_t)iw);
                            if (isnan(v)) { has_nan = 1; break; }
                            if (v > best) best = v;
                        }
                        if (has_nan) break;
                    }
                    size_t o_idx = (((size_t)n * (size_t)C + (size_t)c) * (size_t)OH + (size_t)oh) * (size_t)OW + (size_t)ow;
                    crt_write_from_double(py, (int)Y->dtype, o_idx, has_nan ? NAN : best);
                }
            }
        }
    }
#if defined(__CUDACC__)
    crt_raw_h2d(dy, hy.data(), hy.size());
#endif
    crt_download_output(Y, dy);
}

void gather_forward(const Tensor* data, const Tensor* indices, Tensor* output, int axis) {
    if (!data || !indices || !output || !data->data || !indices->data || !output->data || output->size == 0) return;
    int ax = axis < 0 ? (axis + data->ndim) : axis;
    if (ax < 0 || ax >= data->ndim) return;
    size_t axis_dim = (size_t)data->shape[ax], inner = 1;
    for (int d = ax + 1; d < data->ndim; ++d) inner *= (size_t)data->shape[d];
    size_t idx_count = indices->size;
    size_t eb = crt_dtype_bytes(output->dtype);

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dd = crt_upload_input(0, data);
    const void* di = crt_upload_input(1, indices);
    void* dout = crt_prepare_output(2, output);
    if (!dd || !di || !dout) return;
#if defined(__CUDACC__)
    size_t total_out = output->size;
    crt_gather_dev_kernel<<<(unsigned int)((total_out + 255) / 256), 256, 0, crt_nn_stream(ws)>>>(
        total_out, axis_dim, idx_count, inner, eb,
        dd, (int)data->dtype, di, (int)indices->dtype, dout, (int)output->dtype
    );
#else
    size_t outer = data->size / (axis_dim * inner);
    for (size_t o = 0; o < outer; ++o) {
        for (size_t j = 0; j < idx_count; ++j) {
            int64_t g = crt_read_as_int64(di, (int)indices->dtype, j);
            if (g < 0) g += (int64_t)axis_dim;
            if (g < 0 || g >= (int64_t)axis_dim) continue;
            size_t src_base = (o * axis_dim + (size_t)g) * inner;
            size_t dst_base = (o * idx_count + j) * inner;
            if (data->dtype == output->dtype) {
                memcpy((uint8_t*)dout + dst_base * eb, (const uint8_t*)dd + src_base * eb, inner * eb);
            } else {
                for (size_t k = 0; k < inner; ++k) {
                    crt_write_from_double(dout, (int)output->dtype, dst_base + k, crt_read_as_double(dd, (int)data->dtype, src_base + k));
                }
            }
        }
    }
#endif
    crt_download_output(output, dout);
}

void transpose_forward(const Tensor* input, Tensor* output, int* perm) {
    if (!input || !output || !perm || !input->data || !output->data || output->size == 0) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;
    CrtShapeArr sin = crt_make_shape(input), sout = crt_make_shape(output);
    size_t eb = crt_dtype_bytes(output->dtype);
#if defined(__CUDACC__)
    CrtPermArr pa{};
    for (int d = 0; d < sout.ndim && d < CUDA_RT_MAX_NDIM; ++d) pa.p[d] = perm[d];
    size_t total_out = output->size;
    crt_transpose_dev_kernel<<<(unsigned int)((total_out + 255) / 256), 256, 0, crt_nn_stream(ws)>>>(
        total_out, sin, sout, pa, eb, din, (int)input->dtype, dout, (int)output->dtype
    );
#else
    for (size_t idx = 0; idx < output->size; ++idx) {
        size_t rem = idx, in_flat = 0;
        int out_c[CUDA_RT_MAX_NDIM] = {0};
        for (int d = sout.ndim - 1; d >= 0; --d) {
            out_c[d] = (int)(rem % (size_t)sout.dims[d]);
            rem /= (size_t)sout.dims[d];
        }
        for (int d = 0; d < sout.ndim; ++d) {
            in_flat += (size_t)out_c[d] * (size_t)sin.strides[perm[d]];
        }
        crt_copy_elem_any(dout, (int)output->dtype, idx, din, (int)input->dtype, in_flat, eb);
    }
#endif
    crt_download_output(output, dout);
}

static void crt_run_reduce(const Tensor* input, Tensor* output, ReduceParams* params, int is_mean) {
    if (!input || !output || !params || !input->data || !output->data || output->size == 0) return;
    int reduced[CUDA_RT_MAX_NDIM] = {0};
    if (params->num_axes == 0) {
        for (int d = 0; d < input->ndim; ++d) reduced[d] = 1;
    } else {
        for (int i = 0; i < params->num_axes; ++i) {
            int a = params->axes[i] < 0 ? (params->axes[i] + input->ndim) : params->axes[i];
            if (a >= 0 && a < input->ndim) reduced[a] = 1;
        }
    }
    int kept_shape[CUDA_RT_MAX_NDIM];
    int kept_strides[CUDA_RT_MAX_NDIM];
    for (int d = 0; d < input->ndim; ++d) kept_shape[d] = reduced[d] ? 1 : input->shape[d];
    if (input->ndim > 0) {
        kept_strides[input->ndim - 1] = 1;
        for (int d = input->ndim - 2; d >= 0; --d) kept_strides[d] = kept_strides[d + 1] * kept_shape[d + 1];
    }
    size_t reduce_cnt = input->size / output->size;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;
    std::vector<double> sums(output->size, 0.0);
#if defined(__CUDACC__)
    std::vector<uint8_t> hin(input->size * crt_dtype_bytes(input->dtype));
    std::vector<uint8_t> hout(output->size * crt_dtype_bytes(output->dtype));
    crt_raw_d2h(hin.data(), din, hin.size());
    const void* pin = hin.data(); void* pout = hout.data();
#else
    const void* pin = din; void* pout = dout;
#endif
    for (size_t i = 0; i < input->size; ++i) {
        size_t rem = i, out_flat = 0;
        for (int d = input->ndim - 1; d >= 0; --d) {
            int c = (int)(rem % (size_t)input->shape[d]);
            rem /= (size_t)input->shape[d];
            if (!reduced[d]) out_flat += (size_t)c * (size_t)kept_strides[d];
        }
        sums[out_flat] += crt_read_as_double(pin, (int)input->dtype, i);
    }
    double denom = (is_mean && reduce_cnt > 0) ? (double)reduce_cnt : 1.0;
    for (size_t i = 0; i < output->size; ++i) {
        crt_write_from_double(pout, (int)output->dtype, i, sums[i] / denom);
    }
#if defined(__CUDACC__)
    crt_raw_h2d(dout, hout.data(), hout.size());
#endif
    crt_download_output(output, dout);
}

void reduce_sum_forward(const Tensor* input, Tensor* output, ReduceParams* params) { crt_run_reduce(input, output, params, 0); }
void reduce_mean_forward(const Tensor* input, Tensor* output, ReduceParams* params) { crt_run_reduce(input, output, params, 1); }

}
