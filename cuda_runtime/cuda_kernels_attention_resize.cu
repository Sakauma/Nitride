#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
static cudaStream_t crt_ar_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

CRT_HOST_DEVICE static inline double crt_attn_round_dtype(double val, int dtype) {
    if (dtype < 0 || dtype == (int)DTYPE_FLOAT64) return val;
    if (dtype == (int)DTYPE_FLOAT32) return (double)(float)val;
    if (dtype == (int)DTYPE_FLOAT16) return (double)crt_f16_to_f32(crt_f32_to_f16((float)val));
    if (dtype == (int)DTYPE_BFLOAT16) return (double)crt_bf16_to_f32(crt_f32_to_bf16((float)val));
    return val;
}

CRT_HOST_DEVICE static inline size_t crt_kv_off(
    int input_rank, int batch, int kh, int s, int kv_heads, int kv_seq, int dim_sz
) {
    if (input_rank == 4) {
        return (((size_t)batch * (size_t)kv_heads + (size_t)kh) * (size_t)kv_seq + (size_t)s) * (size_t)dim_sz;
    }
    return (((size_t)batch * (size_t)kv_seq + (size_t)s) * (size_t)kv_heads + (size_t)kh) * (size_t)dim_sz;
}

CRT_HOST_DEVICE static inline double crt_mask_val(
    const void* dmask, int dtmask, CrtShapeArr sm,
    int batch, int q_head, int query, int key, int total_seq
) {
    if (!dmask || sm.ndim <= 0 || sm.ndim > 4) return 0.0;
    int last_sz = sm.dims[sm.ndim - 1];
    if (last_sz <= 0) return -INFINITY;
    int kc = 0;
    if (last_sz < total_seq) {
        if (key >= last_sz) return -INFINITY;
        kc = key;
    } else if (last_sz == 1) {
        kc = 0;
    } else {
        if (key < 0 || key >= last_sz) return -INFINITY;
        kc = key;
    }
    int target[3] = {batch, q_head, query};
    int off = 4 - sm.ndim;
    size_t flat = (size_t)kc;
    size_t stride = (size_t)last_sz;
    for (int dim = sm.ndim - 2; dim >= 0; --dim) {
        int sz = sm.dims[dim];
        if (sz <= 0) return -INFINITY;
        int c = (sz == 1) ? 0 : target[dim + off];
        if (c < 0 || c >= sz) return -INFINITY;
        flat += (size_t)c * stride;
        stride *= (size_t)sz;
    }
    if (dtmask == DTYPE_BOOL) {
        return crt_read_as_double(dmask, dtmask, flat) == 0.0 ? -INFINITY : 0.0;
    }
    return crt_read_as_double(dmask, dtmask, flat);
}

struct CrtAttnConfig {
    int input_rank;
    int batch_size;
    int q_heads;
    int kv_heads;
    int q_seq;
    int past_seq;
    int kv_seq;
    int total_seq;
    int head_size;
    int v_head_size;
    int is_causal;
    int softmax_precision;
    int qk_mode;
    int left_win;
    int right_win;
    int has_mask;
    int has_nonpad;
    int has_qk_out;
    double score_scale;
    double cap;
    int dt_q;
    int dt_k;
    int dt_v;
    int dt_pk;
    int dt_pv;
    int dt_mask;
    int dt_nonpad;
    int dt_y;
    CrtShapeArr mask_shape;
};

CRT_HOST_DEVICE static void crt_eval_attention_row(
    size_t row_tid, const CrtAttnConfig& cfg,
    const void* dq, const void* dk, const void* dv,
    const void* dmask, const void* dpk, const void* dpv,
    const void* dnonpad, void* dy, void* dqk
) {
    int query = (int)(row_tid % (size_t)cfg.q_seq);
    size_t tmp = row_tid / (size_t)cfg.q_seq;
    int q_head = (int)(tmp % (size_t)cfg.q_heads);
    int batch = (int)(tmp / (size_t)cfg.q_heads);
    int kv_head = q_head / (cfg.q_heads / cfg.kv_heads);

    int64_t nonpad_b = cfg.has_nonpad ? crt_read_as_int64(dnonpad, cfg.dt_nonpad, (size_t)batch) : 0;
    int64_t offset_b = (cfg.past_seq == 0 && cfg.has_nonpad) ? (nonpad_b - (int64_t)cfg.q_seq) : (int64_t)cfg.past_seq;

    size_t q_base = (cfg.input_rank == 4)
        ? ((((size_t)batch * (size_t)cfg.q_heads + (size_t)q_head) * (size_t)cfg.q_seq + (size_t)query) * (size_t)cfg.head_size)
        : ((((size_t)batch * (size_t)cfg.q_seq + (size_t)query) * (size_t)cfg.q_heads + (size_t)q_head) * (size_t)cfg.head_size);
    size_t y_base = (cfg.input_rank == 4)
        ? ((((size_t)batch * (size_t)cfg.q_heads + (size_t)q_head) * (size_t)cfg.q_seq + (size_t)query) * (size_t)cfg.v_head_size)
        : ((((size_t)batch * (size_t)cfg.q_seq + (size_t)query) * (size_t)cfg.q_heads + (size_t)q_head) * (size_t)cfg.v_head_size);
    size_t qk_base = (((size_t)batch * (size_t)cfg.q_heads + (size_t)q_head) * (size_t)cfg.q_seq + (size_t)query) * (size_t)cfg.total_seq;

    int all_bias_neginf = 1, has_nan = 0;
    double max_score = -INFINITY;

    for (int key = 0; key < cfg.total_seq; ++key) {
        const void* k_ptr = (key < cfg.past_seq) ? dpk : dk;
        int k_dt = (key < cfg.past_seq) ? cfg.dt_pk : cfg.dt_k;
        size_t k_base = (key < cfg.past_seq)
            ? ((((size_t)batch * (size_t)cfg.kv_heads + (size_t)kv_head) * (size_t)cfg.past_seq + (size_t)key) * (size_t)cfg.head_size)
            : crt_kv_off(cfg.input_rank, batch, kv_head, key - cfg.past_seq, cfg.kv_heads, cfg.kv_seq, cfg.head_size);

        double dot = 0.0;
        for (int d = 0; d < cfg.head_size; ++d) {
            dot += crt_read_as_double(dq, cfg.dt_q, q_base + (size_t)d)
                 * crt_read_as_double(k_ptr, k_dt, k_base + (size_t)d);
        }
        double raw_s = dot * cfg.score_scale;
        double capped_s = (cfg.cap > 0.0) ? (tanh(raw_s / cfg.cap) * cfg.cap) : raw_s;

        double bias = cfg.has_mask ? crt_mask_val(dmask, cfg.dt_mask, cfg.mask_shape, batch, q_head, query, key, cfg.total_seq) : 0.0;
        if (cfg.is_causal && (int64_t)key > (int64_t)query + offset_b) bias += -INFINITY;
        if (cfg.left_win >= 0 || cfg.right_win >= 0) {
            int64_t diff = ((int64_t)query + offset_b) - (int64_t)key;
            if ((cfg.left_win >= 0 && diff > (int64_t)cfg.left_win) ||
                (cfg.right_win >= 0 && (-diff) > (int64_t)cfg.right_win)) {
                bias += -INFINITY;
            }
        }
        if (cfg.has_nonpad && (int64_t)key >= nonpad_b) bias += -INFINITY;
        if (!(isinf(bias) && bias < 0.0)) all_bias_neginf = 0;

        double with_bias = capped_s + bias;
        if (cfg.has_qk_out && cfg.qk_mode != 3) {
            crt_write_from_double(dqk, cfg.dt_y, qk_base + (size_t)key, (cfg.qk_mode == 2) ? with_bias : capped_s);
        }
        double sm_in = crt_attn_round_dtype(with_bias, cfg.softmax_precision);
        if (isnan(sm_in)) has_nan = 1;
        else if (sm_in > max_score) max_score = sm_in;
    }

    if (all_bias_neginf || (!has_nan && isinf(max_score) && max_score < 0.0)) {
        if (cfg.has_qk_out && cfg.qk_mode == 3) {
            for (int key = 0; key < cfg.total_seq; ++key) crt_write_from_double(dqk, cfg.dt_y, qk_base + (size_t)key, 0.0);
        }
        for (int vd = 0; vd < cfg.v_head_size; ++vd) crt_write_from_double(dy, cfg.dt_y, y_base + (size_t)vd, 0.0);
        return;
    }
    if (has_nan) {
        if (cfg.has_qk_out && cfg.qk_mode == 3) {
            for (int key = 0; key < cfg.total_seq; ++key) crt_write_from_double(dqk, cfg.dt_y, qk_base + (size_t)key, NAN);
        }
        for (int vd = 0; vd < cfg.v_head_size; ++vd) crt_write_from_double(dy, cfg.dt_y, y_base + (size_t)vd, NAN);
        return;
    }

    double denom = 0.0;
    for (int key = 0; key < cfg.total_seq; ++key) {
        const void* k_ptr = (key < cfg.past_seq) ? dpk : dk;
        int k_dt = (key < cfg.past_seq) ? cfg.dt_pk : cfg.dt_k;
        size_t k_base = (key < cfg.past_seq)
            ? ((((size_t)batch * (size_t)cfg.kv_heads + (size_t)kv_head) * (size_t)cfg.past_seq + (size_t)key) * (size_t)cfg.head_size)
            : crt_kv_off(cfg.input_rank, batch, kv_head, key - cfg.past_seq, cfg.kv_heads, cfg.kv_seq, cfg.head_size);
        double dot = 0.0;
        for (int d = 0; d < cfg.head_size; ++d) dot += crt_read_as_double(dq, cfg.dt_q, q_base + (size_t)d) * crt_read_as_double(k_ptr, k_dt, k_base + (size_t)d);
        double capped_s = (cfg.cap > 0.0) ? (tanh((dot * cfg.score_scale) / cfg.cap) * cfg.cap) : (dot * cfg.score_scale);
        double bias = cfg.has_mask ? crt_mask_val(dmask, cfg.dt_mask, cfg.mask_shape, batch, q_head, query, key, cfg.total_seq) : 0.0;
        if (cfg.is_causal && (int64_t)key > (int64_t)query + offset_b) bias += -INFINITY;
        if (cfg.left_win >= 0 || cfg.right_win >= 0) {
            int64_t diff = ((int64_t)query + offset_b) - (int64_t)key;
            if ((cfg.left_win >= 0 && diff > (int64_t)cfg.left_win) || (cfg.right_win >= 0 && (-diff) > (int64_t)cfg.right_win)) bias += -INFINITY;
        }
        if (cfg.has_nonpad && (int64_t)key >= nonpad_b) bias += -INFINITY;
        double sm_in = crt_attn_round_dtype(capped_s + bias, cfg.softmax_precision);
        if (!(isinf(sm_in) && sm_in < 0.0)) denom += exp(sm_in - max_score);
    }

    double inv_denom = (denom > 0.0) ? (1.0 / denom) : 0.0;
    for (int vd = 0; vd < cfg.v_head_size; ++vd) crt_write_from_double(dy, cfg.dt_y, y_base + (size_t)vd, 0.0);

    for (int key = 0; key < cfg.total_seq; ++key) {
        const void* k_ptr = (key < cfg.past_seq) ? dpk : dk;
        int k_dt = (key < cfg.past_seq) ? cfg.dt_pk : cfg.dt_k;
        size_t k_base = (key < cfg.past_seq)
            ? ((((size_t)batch * (size_t)cfg.kv_heads + (size_t)kv_head) * (size_t)cfg.past_seq + (size_t)key) * (size_t)cfg.head_size)
            : crt_kv_off(cfg.input_rank, batch, kv_head, key - cfg.past_seq, cfg.kv_heads, cfg.kv_seq, cfg.head_size);
        double dot = 0.0;
        for (int d = 0; d < cfg.head_size; ++d) dot += crt_read_as_double(dq, cfg.dt_q, q_base + (size_t)d) * crt_read_as_double(k_ptr, k_dt, k_base + (size_t)d);
        double capped_s = (cfg.cap > 0.0) ? (tanh((dot * cfg.score_scale) / cfg.cap) * cfg.cap) : (dot * cfg.score_scale);
        double bias = cfg.has_mask ? crt_mask_val(dmask, cfg.dt_mask, cfg.mask_shape, batch, q_head, query, key, cfg.total_seq) : 0.0;
        if (cfg.is_causal && (int64_t)key > (int64_t)query + offset_b) bias += -INFINITY;
        if (cfg.left_win >= 0 || cfg.right_win >= 0) {
            int64_t diff = ((int64_t)query + offset_b) - (int64_t)key;
            if ((cfg.left_win >= 0 && diff > (int64_t)cfg.left_win) || (cfg.right_win >= 0 && (-diff) > (int64_t)cfg.right_win)) bias += -INFINITY;
        }
        if (cfg.has_nonpad && (int64_t)key >= nonpad_b) bias += -INFINITY;
        double sm_in = crt_attn_round_dtype(capped_s + bias, cfg.softmax_precision);
        double w = (isinf(sm_in) && sm_in < 0.0) ? 0.0 : (exp(sm_in - max_score) * inv_denom);
        double p = crt_attn_round_dtype(w, cfg.softmax_precision);
        if (cfg.has_qk_out && cfg.qk_mode == 3) {
            crt_write_from_double(dqk, cfg.dt_y, qk_base + (size_t)key, p);
        }
        double pw = crt_attn_round_dtype(p, cfg.dt_q);
        if (pw == 0.0) continue;

        const void* v_ptr = (key < cfg.past_seq) ? dpv : dv;
        int v_dt = (key < cfg.past_seq) ? cfg.dt_pv : cfg.dt_v;
        size_t v_base = (key < cfg.past_seq)
            ? ((((size_t)batch * (size_t)cfg.kv_heads + (size_t)kv_head) * (size_t)cfg.past_seq + (size_t)key) * (size_t)cfg.v_head_size)
            : crt_kv_off(cfg.input_rank, batch, kv_head, key - cfg.past_seq, cfg.kv_heads, cfg.kv_seq, cfg.v_head_size);
        for (int vd = 0; vd < cfg.v_head_size; ++vd) {
            double cur = crt_read_as_double(dy, cfg.dt_y, y_base + (size_t)vd);
            crt_write_from_double(dy, cfg.dt_y, y_base + (size_t)vd, cur + pw * crt_read_as_double(v_ptr, v_dt, v_base + (size_t)vd));
        }
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_attention_ext_kernel(
    size_t total_rows, CrtAttnConfig cfg,
    const void* dq, const void* dk, const void* dv,
    const void* dmask, const void* dpk, const void* dpv,
    const void* dnonpad, void* dy, void* dqk
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= total_rows) return;
    crt_eval_attention_row(tid, cfg, dq, dk, dv, dmask, dpk, dpv, dnonpad, dy, dqk);
}
#endif

static void crt_copy_present_host(
    const Tensor* past_t, const Tensor* cur_t, Tensor* pres_t,
    int input_rank, int batch_size, int kv_heads, int past_seq, int cur_seq, int dim_sz
) {
    if (!pres_t || !pres_t->data || pres_t->size == 0) return;
    int total_seq = past_seq + cur_seq;
    size_t eb = crt_dtype_bytes(pres_t->dtype);
    for (int b = 0; b < batch_size; ++b) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            size_t dst_h = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)total_seq * (size_t)dim_sz;
            if (past_seq > 0 && past_t && past_t->data) {
                size_t src_p = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_seq * (size_t)dim_sz;
                size_t cnt = (size_t)past_seq * (size_t)dim_sz;
                if (past_t->dtype == pres_t->dtype) {
                    memcpy((uint8_t*)pres_t->data + dst_h * eb, (const uint8_t*)past_t->data + src_p * eb, cnt * eb);
                } else {
                    for (size_t i = 0; i < cnt; ++i) crt_write_from_double(pres_t->data, (int)pres_t->dtype, dst_h + i, crt_read_as_double(past_t->data, (int)past_t->dtype, src_p + i));
                }
            }
            if (cur_seq > 0 && cur_t && cur_t->data) {
                size_t dst_c = dst_h + (size_t)past_seq * (size_t)dim_sz;
                for (int s = 0; s < cur_seq; ++s) {
                    size_t src_off = crt_kv_off(input_rank, b, kh, s, kv_heads, cur_seq, dim_sz);
                    size_t dst_off = dst_c + (size_t)s * (size_t)dim_sz;
                    if (cur_t->dtype == pres_t->dtype) {
                        memcpy((uint8_t*)pres_t->data + dst_off * eb, (const uint8_t*)cur_t->data + src_off * eb, (size_t)dim_sz * eb);
                    } else {
                        for (int d = 0; d < dim_sz; ++d) crt_write_from_double(pres_t->data, (int)pres_t->dtype, dst_off + (size_t)d, crt_read_as_double(cur_t->data, (int)cur_t->dtype, src_off + (size_t)d));
                    }
                }
            }
        }
    }
}

extern "C" {

void attention_ext_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                           const Tensor* attn_mask, const Tensor* past_key,
                           const Tensor* past_value, const Tensor* nonpad_kv_seqlen,
                           Tensor* Y, Tensor* present_key, Tensor* present_value,
                           Tensor* qk_output, int q_num_heads, int kv_num_heads,
                           float scale, int is_causal, float softcap,
                           int softmax_precision, int qk_matmul_output_mode,
                           int left_window_size, int right_window_size) {
    if (!Q || !K || !V || !Y || !Q->data || !K->data || !V->data || !Y->data) return;
    int input_rank = Q->ndim;
    if ((input_rank != 3 && input_rank != 4) || K->ndim != input_rank || V->ndim != input_rank || Y->ndim != input_rank) return;
    int batch_size = Q->shape[0];
    int q_heads = (input_rank == 4) ? Q->shape[1] : q_num_heads;
    int kv_heads = (input_rank == 4) ? K->shape[1] : kv_num_heads;
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0) return;

    int q_seq = (input_rank == 4) ? Q->shape[2] : Q->shape[1];
    int kv_seq = (input_rank == 4) ? K->shape[2] : K->shape[1];
    int head_size = (input_rank == 4) ? Q->shape[3] : (Q->shape[2] / q_heads);
    int v_head_size = (input_rank == 4) ? V->shape[3] : (V->shape[2] / kv_heads);
    int past_seq = (past_key && past_key->data && past_key->ndim == 4) ? past_key->shape[2] : 0;
    int total_seq = past_seq + kv_seq;

    crt_copy_present_host(past_key, K, present_key, input_rank, batch_size, kv_heads, past_seq, kv_seq, head_size);
    crt_copy_present_host(past_value, V, present_value, input_rank, batch_size, kv_heads, past_seq, kv_seq, v_head_size);

    if (batch_size <= 0 || q_seq <= 0 || head_size <= 0 || v_head_size <= 0) return;
    if (total_seq <= 0) {
        memset(Y->data, 0, Y->size * crt_dtype_bytes(Y->dtype));
        return;
    }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dq = crt_upload_input(0, Q);
    const void* dk = crt_upload_input(1, K);
    const void* dv = crt_upload_input(2, V);
    const void* dm = (attn_mask && attn_mask->data && attn_mask->size > 0) ? crt_upload_input(3, attn_mask) : nullptr;
    const void* dpk = (past_seq > 0 && past_key) ? crt_upload_input(4, past_key) : nullptr;
    const void* dpv = (past_seq > 0 && past_value) ? crt_upload_input(5, past_value) : nullptr;
    const void* dnp = (nonpad_kv_seqlen && nonpad_kv_seqlen->data && nonpad_kv_seqlen->size >= (size_t)batch_size) ? crt_upload_input(6, nonpad_kv_seqlen) : nullptr;
    void* dy = crt_prepare_output(7, Y);
    void* dqk = (qk_output && qk_output->data && qk_output->size > 0) ? crt_prepare_output(8, qk_output) : nullptr;
    if (!dq || !dk || !dv || !dy) return;

    CrtAttnConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.input_rank = input_rank;
    cfg.batch_size = batch_size;
    cfg.q_heads = q_heads;
    cfg.kv_heads = kv_heads;
    cfg.q_seq = q_seq;
    cfg.past_seq = past_seq;
    cfg.kv_seq = kv_seq;
    cfg.total_seq = total_seq;
    cfg.head_size = head_size;
    cfg.v_head_size = v_head_size;
    cfg.is_causal = is_causal;
    cfg.softmax_precision = softmax_precision;
    cfg.qk_mode = qk_matmul_output_mode;
    cfg.left_win = left_window_size;
    cfg.right_win = right_window_size;
    cfg.has_mask = dm != nullptr ? 1 : 0;
    cfg.has_nonpad = dnp != nullptr ? 1 : 0;
    cfg.has_qk_out = dqk != nullptr ? 1 : 0;
    cfg.score_scale = scale >= 0.0f ? (double)scale : (1.0 / sqrt((double)head_size));
    cfg.cap = softcap > 0.0f ? (double)softcap : 0.0;
    cfg.dt_q = (int)Q->dtype;
    cfg.dt_k = (int)K->dtype;
    cfg.dt_v = (int)V->dtype;
    cfg.dt_pk = past_key ? (int)past_key->dtype : 0;
    cfg.dt_pv = past_value ? (int)past_value->dtype : 0;
    cfg.dt_mask = attn_mask ? (int)attn_mask->dtype : 0;
    cfg.dt_nonpad = nonpad_kv_seqlen ? (int)nonpad_kv_seqlen->dtype : 0;
    cfg.dt_y = (int)Y->dtype;
    cfg.mask_shape = attn_mask ? crt_make_shape(attn_mask) : CrtShapeArr{};

    size_t total_rows = (size_t)batch_size * (size_t)q_heads * (size_t)q_seq;
#if defined(__CUDACC__)
    int threads = 128;
    int blocks = (int)((total_rows + (size_t)threads - 1) / (size_t)threads);
    crt_attention_ext_kernel<<<blocks, threads, 0, crt_ar_stream(ws)>>>(
        total_rows, cfg, dq, dk, dv, dm, dpk, dpv, dnp, dy, dqk
    );
#else
    for (size_t tid = 0; tid < total_rows; ++tid) {
        crt_eval_attention_row(tid, cfg, dq, dk, dv, dm, dpk, dpv, dnp, dy, dqk);
    }
#endif
    crt_download_output(Y, dy);
    if (dqk) crt_download_output(qk_output, dqk);
}

void attention_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                       const Tensor* attn_mask, Tensor* Y,
                       int q_num_heads, int kv_num_heads,
                       float scale, int is_causal, float softcap) {
    attention_ext_forward(
        Q, K, V, attn_mask, nullptr, nullptr, nullptr,
        Y, nullptr, nullptr, nullptr,
        q_num_heads, kv_num_heads, scale, is_causal, softcap,
        -1, 0, -1, -1
    );
}

}
