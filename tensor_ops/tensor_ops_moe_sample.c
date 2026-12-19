#include "tensor_ops_internal.h"
#include "internal/fast_math.h"

static void moe_eval_swiglu_expert(
    const Tensor* hidden, size_t x_off, int D,
    const Tensor* gate_up, size_t gu_base, int I,
    const Tensor* down, size_t dn_base,
    double weight, double* acc_out, float* inter_buf
) {
    int two_I = 2 * I;
    if (hidden->dtype == DTYPE_FLOAT32 && gate_up->dtype == DTYPE_FLOAT32 && down->dtype == DTYPE_FLOAT32) {
        const float* xp = ((const float*)hidden->data) + x_off;
        const float* gup = ((const float*)gate_up->data) + gu_base;
        const float* dnp = ((const float*)down->data) + dn_base;
        float* up_tmp = inter_buf + I;
        for (int i = 0; i < I; ++i) { inter_buf[i] = 0.0f; up_tmp[i] = 0.0f; }
        for (int d = 0; d < D; ++d) {
            float xv = xp[d];
            const float* row = gup + (size_t)d * (size_t)two_I;
            for (int i = 0; i < I; ++i) {
                inter_buf[i] += xv * row[i];
                up_tmp[i] += xv * row[I + i];
            }
        }
        for (int i = 0; i < I; ++i) {
            double scaled = (double)(fast_swishf_ieee(inter_buf[i], 1.0f) * up_tmp[i]) * weight;
            const float* drow = dnp + (size_t)i * (size_t)D;
            for (int d = 0; d < D; ++d) acc_out[d] += scaled * (double)drow[d];
        }
        return;
    }

    for (int i = 0; i < I; ++i) {
        double g_sum = 0.0, u_sum = 0.0;
        for (int d = 0; d < D; ++d) {
            double xv = get_value_as_double(hidden, x_off + (size_t)d);
            size_t r_off = gu_base + (size_t)d * (size_t)two_I;
            g_sum += xv * get_value_as_double(gate_up, r_off + (size_t)i);
            u_sum += xv * get_value_as_double(gate_up, r_off + (size_t)(I + i));
        }
        double h_val = (g_sum / (1.0 + exp(-g_sum))) * u_sum * weight;
        size_t dr_off = dn_base + (size_t)i * (size_t)D;
        for (int d = 0; d < D; ++d) acc_out[d] += h_val * get_value_as_double(down, dr_off + (size_t)d);
    }
}

void moe_ffn_forward(const Tensor* hidden_states, const Tensor* router_logits,
                     const Tensor* expert_gate_up, const Tensor* expert_down,
                     const Tensor* shared_gate_up, const Tensor* shared_down,
                     Tensor* Y, int top_k, int renorm, int scoring_mode,
                     float routed_scale) {
    if (!hidden_states || !router_logits || !expert_gate_up || !expert_down || !Y) return;
    if (!hidden_states->data || !router_logits->data || !expert_gate_up->data || !expert_down->data || !Y->data) return;
    if (hidden_states->ndim < 2 || router_logits->ndim < 2 || expert_gate_up->ndim != 3 || expert_down->ndim != 3) return;

    int D = hidden_states->shape[hidden_states->ndim - 1];
    int E = router_logits->shape[router_logits->ndim - 1];
    if (D <= 0 || E <= 0 || top_k <= 0) return;
    int K_sel = (top_k < E) ? top_k : E;
    size_t T = hidden_states->size / (size_t)D;
    if (T == 0 || router_logits->size != T * (size_t)E || Y->size != T * (size_t)D) return;

    int two_I = expert_gate_up->shape[2];
    if (expert_gate_up->shape[0] != E || expert_gate_up->shape[1] != D || (two_I & 1) != 0) return;
    int I = two_I / 2;
    if (expert_down->shape[0] != E || expert_down->shape[1] != I || expert_down->shape[2] != D) return;

    int has_shared = (shared_gate_up && shared_down && shared_gate_up->data && shared_down->data &&
                      shared_gate_up->ndim == 2 && shared_down->ndim == 2 &&
                      shared_gate_up->shape[0] == D && (shared_gate_up->shape[1] & 1) == 0);
    int I_shared = has_shared ? (shared_gate_up->shape[1] / 2) : 0;
    if (has_shared && (shared_down->shape[0] != I_shared || shared_down->shape[1] != D)) has_shared = 0;

    int max_I = (I > I_shared) ? I : I_shared;
    float scale_f = (routed_scale == 0.0f) ? 1.0f : routed_scale;

    #pragma omp parallel for if(T >= 4)
    for (size_t t = 0; t < T; ++t) {
        double* scores = (double*)malloc((size_t)E * sizeof(double));
        double* acc_y = (double*)calloc((size_t)D, sizeof(double));
        float* scratch = (float*)malloc((size_t)(2 * max_I + 2) * sizeof(float));
        int* chosen_idx = (int*)malloc((size_t)K_sel * sizeof(int));
        double* chosen_w = (double*)malloc((size_t)K_sel * sizeof(double));
        if (!scores || !acc_y || !scratch || !chosen_idx || !chosen_w) {
            free(scores); free(acc_y); free(scratch); free(chosen_idx); free(chosen_w);
            continue;
        }

        size_t r_base = t * (size_t)E;
        if (scoring_mode == 1) {
            for (int e = 0; e < E; ++e) {
                scores[e] = 1.0 / (1.0 + exp(-get_value_as_double(router_logits, r_base + (size_t)e)));
            }
        } else {
            double mx = -INFINITY, sum_e = 0.0;
            for (int e = 0; e < E; ++e) {
                double lv = get_value_as_double(router_logits, r_base + (size_t)e);
                scores[e] = lv;
                if (lv > mx) mx = lv;
            }
            for (int e = 0; e < E; ++e) {
                scores[e] = isfinite(mx) ? exp(scores[e] - mx) : 0.0;
                sum_e += scores[e];
            }
            double inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
            for (int e = 0; e < E; ++e) scores[e] *= inv_s;
        }

        double w_sum = 0.0;
        for (int k = 0; k < K_sel; ++k) {
            int best_e = 0;
            double best_v = -INFINITY;
            for (int e = 0; e < E; ++e) {
                if (scores[e] > best_v) { best_v = scores[e]; best_e = e; }
            }
            chosen_idx[k] = best_e;
            chosen_w[k] = best_v;
            w_sum += best_v;
            scores[best_e] = -INFINITY;
        }
        if (renorm && w_sum > 0.0) {
            for (int k = 0; k < K_sel; ++k) chosen_w[k] /= w_sum;
        }

        size_t x_off = t * (size_t)D;
        size_t gu_stride = (size_t)D * (size_t)two_I;
        size_t dn_stride = (size_t)I * (size_t)D;
        for (int k = 0; k < K_sel; ++k) {
            double w = chosen_w[k] * (double)scale_f;
            if (w != 0.0) {
                moe_eval_swiglu_expert(
                    hidden_states, x_off, D, expert_gate_up, (size_t)chosen_idx[k] * gu_stride, I,
                    expert_down, (size_t)chosen_idx[k] * dn_stride, w, acc_y, scratch
                );
            }
        }
        if (has_shared) {
            moe_eval_swiglu_expert(
                hidden_states, x_off, D, shared_gate_up, 0, I_shared,
                shared_down, 0, 1.0, acc_y, scratch
            );
        }
        for (int d = 0; d < D; ++d) set_tensor_value_from_float(Y, x_off + (size_t)d, acc_y[d]);
        free(chosen_w); free(chosen_idx); free(scratch); free(acc_y); free(scores);
    }
}

typedef struct { double prob; int id; } SampleCand;

static int cmp_sample_cand_desc(const void* a, const void* b) {
    const SampleCand* ca = (const SampleCand*)a;
    const SampleCand* cb = (const SampleCand*)b;
    if (ca->prob != cb->prob) return (ca->prob > cb->prob) ? -1 : 1;
    return (ca->id < cb->id) ? -1 : ((ca->id > cb->id) ? 1 : 0);
}

void llm_sample_logits_forward(const Tensor* logits, const Tensor* token_history,
                               const Tensor* rng_uniform, Tensor* sampled_ids,
                               int top_k, float temperature, float top_p,
                               float min_p, float repetition_penalty,
                               float presence_penalty, float frequency_penalty) {
    if (!logits || !sampled_ids || !logits->data || !sampled_ids->data) return;
    if (logits->ndim != 2 && logits->ndim != 3) return;

    int B = logits->shape[0];
    int S = (logits->ndim == 3) ? logits->shape[1] : 1;
    int V = logits->shape[logits->ndim - 1];
    if (B <= 0 || S <= 0 || V <= 0 || sampled_ids->size < (size_t)B) return;

    int has_hist = (token_history && token_history->data &&
                    token_history->ndim == 2 && token_history->shape[0] == B && token_history->shape[1] > 0);
    int H = has_hist ? token_history->shape[1] : 0;
    int has_rng = (rng_uniform && rng_uniform->data && rng_uniform->size > 0);

    for (int b = 0; b < B; ++b) {
        size_t row_off = ((size_t)b * (size_t)S + (size_t)(S - 1)) * (size_t)V;
        double* work = (double*)malloc((size_t)V * sizeof(double));
        int* counts = has_hist ? (int*)calloc((size_t)V, sizeof(int)) : NULL;
        if (!work || (has_hist && !counts)) { free(work); free(counts); return; }

        for (int v = 0; v < V; ++v) work[v] = get_value_as_double(logits, row_off + (size_t)v);

        if (has_hist) {
            size_t h_base = (size_t)b * (size_t)H;
            for (int h = 0; h < H; ++h) {
                int64_t tid = get_value_as_int64(token_history, h_base + (size_t)h);
                if (tid >= 0 && tid < (int64_t)V) counts[tid] += 1;
            }
            double rep = (repetition_penalty > 0.0f) ? (double)repetition_penalty : 1.0;
            for (int v = 0; v < V; ++v) {
                if (counts[v] > 0) {
                    if (rep != 1.0) work[v] = (work[v] > 0.0) ? (work[v] / rep) : (work[v] * rep);
                    work[v] -= (double)presence_penalty + (double)frequency_penalty * (double)counts[v];
                }
            }
        }

        if (temperature <= 0.0f || top_k == 1) {
            int best_id = 0;
            double best_v = work[0];
            for (int v = 1; v < V; ++v) {
                if (work[v] > best_v) { best_v = work[v]; best_id = v; }
            }
            set_tensor_value_from_int(sampled_ids, (size_t)b, (int64_t)best_id);
            free(counts); free(work);
            continue;
        }

        double inv_temp = 1.0 / (double)temperature;
        double mx = -INFINITY;
        for (int v = 0; v < V; ++v) {
            work[v] *= inv_temp;
            if (work[v] > mx) mx = work[v];
        }

        SampleCand* cands = (SampleCand*)malloc((size_t)V * sizeof(SampleCand));
        if (!cands) { free(counts); free(work); return; }

        double sum_exp = 0.0;
        for (int v = 0; v < V; ++v) {
            double ev = isfinite(mx) ? exp(work[v] - mx) : 0.0;
            cands[v].prob = ev;
            cands[v].id = v;
            sum_exp += ev;
        }
        double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
        for (int v = 0; v < V; ++v) cands[v].prob *= inv_sum;

        qsort(cands, (size_t)V, sizeof(SampleCand), cmp_sample_cand_desc);

        int kept = (top_k > 0 && top_k < V) ? top_k : V;
        if (min_p > 0.0f && kept > 1) {
            double thresh = cands[0].prob * (double)min_p;
            int mk = 1;
            while (mk < kept && cands[mk].prob >= thresh) mk++;
            kept = mk;
        }
        if (top_p > 0.0f && top_p < 1.0f && kept > 1) {
            double cum = 0.0;
            int pk = 0;
            while (pk < kept) {
                cum += cands[pk].prob;
                pk++;
                if (cum >= (double)top_p) break;
            }
            kept = (pk < 1) ? 1 : pk;
        }

        double kept_sum = 0.0;
        for (int i = 0; i < kept; ++i) kept_sum += cands[i].prob;
        double u = 0.0;
        if (has_rng) {
            size_t r_idx = ((size_t)b < rng_uniform->size) ? (size_t)b : 0;
            u = get_value_as_double(rng_uniform, r_idx);
            if (u < 0.0) u = 0.0;
            if (u >= 1.0) u = 0.9999999403953552;
        }

        int chosen = cands[0].id;
        if (kept_sum > 0.0) {
            double target = u * kept_sum, acc_p = 0.0;
            chosen = cands[kept - 1].id;
            for (int i = 0; i < kept; ++i) {
                acc_p += cands[i].prob;
                if (target < acc_p) { chosen = cands[i].id; break; }
            }
        }
        set_tensor_value_from_int(sampled_ids, (size_t)b, (int64_t)chosen);
        free(cands); free(counts); free(work);
    }
}
