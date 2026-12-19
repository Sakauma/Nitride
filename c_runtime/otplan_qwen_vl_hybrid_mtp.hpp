#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_QWEN_VL_HYBRID_MTP_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_QWEN_VL_HYBRID_MTP_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "otplan_vlm.hpp"

namespace ot {

struct QwenVLHybridMTPConfig {
    int patch_size = 16;
    int temporal_patch_size = 2;
    int spatial_merge_size = 2;
    int min_pixels = 1024;
    int max_pixels = 1048576;
    int32_t image_token_id = 248056;
    int32_t video_token_id = 248057;
    float visual_keep_ratio = 1.0f;
    int dart_num_pivots = 4;
    int spec_k = 2;
    int prefill_chunk_size = 256;
    bool auto_hibernate_vision = true;
    bool enable_uma = false;
};

struct QwenVLHybridMTPStreamToken {
    int step_index = 0;
    int32_t token_id = 0;
    int burst_index = 0;
    int burst_size = 1;
    bool from_mtp_draft = false;
    int committed_seq_len = 0;
    int mrope_pos = 0;
    bool vision_hibernated = false;
};

struct QwenVLHybridMTPStats {
    int raw_vision_tokens = 0;
    int kept_vision_tokens = 0;
    int pruned_vision_tokens = 0;
    int prefill_tokens = 0;
    int generated_tokens = 0;
    int decode_steps = 0;
    int backbone_forward_passes = 0;
    int mtp_forward_passes = 0;
    int spec_drafted_tokens = 0;
    int spec_accepted_tokens = 0;
    int spec_rollbacks = 0;
    double acceptance_rate = 0.0;
    int mrope_next_pos = 0;
    int final_kv_seq_len = 0;
    size_t vision_resident_bytes_peak = 0;
    size_t vision_resident_bytes_decode = 0;
    bool vision_hibernated = false;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
};

class QwenVLHybridMTPEngine {
public:
    QwenVLHybridMTPEngine(
        const std::string& backbone_plan_path,
        const std::string& vision_plan_path,
        const std::string& embed_bin_path,
        const std::string& mtp_plan_path,
        const std::string& backend_so_path,
        const QwenVLHybridMTPConfig& cfg = {},
        uint64_t seed = 20261218ULL
    )
        : m_backbone(backbone_plan_path, backend_so_path, cfg.enable_uma),
          m_vision(vision_plan_path, backend_so_path, cfg.enable_uma),
          m_sampler(backend_so_path),
          m_embed_bin_path(embed_bin_path),
          m_cfg(cfg),
          m_rng_seed(seed) {
        if ((m_backbone.num_inputs() != 1 && m_backbone.num_inputs() != 2) || m_backbone.num_outputs() < 1) {
            throw std::runtime_error("QwenVLHybridMTPEngine requires 1 or 2 backbone inputs and >= 1 output");
        }
        m_has_mrope_input = (m_backbone.num_inputs() == 2);
        m_has_hidden = (m_backbone.num_outputs() >= 2);
        TensorInfo bi = m_backbone.input_info(0);
        TensorInfo bo = m_backbone.output_info(0);
        if (bi.shape.size() != 3 || bo.shape.size() != 3) {
            throw std::runtime_error("QwenVLHybridMTPEngine expects 3D inputs_embeds and 3D logits");
        }
        m_max_seq = bi.shape[1];
        m_hidden = bi.shape[2];
        m_max_out_seq = bo.shape[1] > 0 ? bo.shape[1] : m_max_seq;
        m_vocab = bo.shape[2];

        TensorInfo vo = m_vision.output_info(0);
        if (vo.shape.size() != 3 || vo.shape[2] != m_hidden) {
            throw std::runtime_error("Vision out_hidden_size mismatch with hybrid backbone hidden_size");
        }

        if (!mtp_plan_path.empty()) {
            if (!m_has_hidden) {
                throw std::runtime_error("MTP requires backbone exported with return_hidden_states=true");
            }
            m_mtp = std::make_unique<Session>(mtp_plan_path, backend_so_path, cfg.enable_uma);
            if (m_mtp->num_inputs() < 2 || m_mtp->num_inputs() > 3 || m_mtp->num_outputs() < 1) {
                throw std::runtime_error("MTP .otplan must have 2 or 3 inputs and >= 1 output");
            }
            TensorInfo mi0 = m_mtp->input_info(0);
            m_mtp_uses_embeds = (mi0.shape.size() == 3);
            m_mtp_has_mrope = (m_mtp->num_inputs() == 3);
            m_mtp_max_seq = mi0.shape[1];
            m_mtp_has_hidden_out = (m_mtp->num_outputs() >= 2);
        }

        load_embed_table();
        alloc_scratch();
        *(void**)(&m_dart_fn) = dlsym(m_vision.raw_api().dl_handle, "dart_visual_prune_forward");
    }

    void reset_state() {
        m_backbone.reset_state();
        if (m_mtp) m_mtp->reset_state();
        m_cur_mrope_pos = 0;
        m_has_prev_tail_h = false;
    }

    void set_visual_keep_ratio(float r) noexcept { m_cfg.visual_keep_ratio = r; }
    void set_spec_k(int k) noexcept { m_cfg.spec_k = std::max(0, k); }
    void set_auto_hibernate_vision(bool v) noexcept { m_cfg.auto_hibernate_vision = v; }

    int cur_mrope_pos() const noexcept { return m_cur_mrope_pos; }
    int backbone_seq_len() const { return m_backbone.state_seq_len(); }
    bool is_vision_hibernated() const noexcept { return m_vision.is_hibernated(); }
    bool is_hibernated() const noexcept { return m_hibernated; }

    void hibernate_vision() {
        if (!m_vision.is_hibernated()) m_vision.hibernate();
    }

    void wake_vision(bool prefetch = true) {
        if (m_vision.is_hibernated()) m_vision.wake(prefetch);
    }

    size_t footprint_bytes() const {
        size_t tot = m_backbone.footprint_bytes() + m_vision.footprint_bytes();
        if (m_mtp) tot += m_mtp->footprint_bytes();
        tot += static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden) * sizeof(float);
        tot += static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab) * sizeof(float);
        if (m_has_hidden) tot += static_cast<size_t>(m_max_seq) * static_cast<size_t>(m_hidden) * sizeof(float);
        if (m_mtp) {
            tot += static_cast<size_t>(m_mtp_max_seq) * static_cast<size_t>(m_vocab) * sizeof(float);
            if (m_mtp_has_hidden_out) tot += static_cast<size_t>(m_mtp_max_seq) * static_cast<size_t>(m_hidden) * sizeof(float);
        }
        return tot;
    }

    size_t active_resident_bytes() const {
        if (m_hibernated) return 0ULL;
        size_t tot = m_backbone.active_resident_bytes() + m_vision.active_resident_bytes();
        if (m_mtp) tot += m_mtp->active_resident_bytes();
        tot += (m_embed_table.capacity() + m_bb_logits.capacity() + m_bb_hidden.capacity() +
                m_mtp_logits.capacity() + m_mtp_hidden.capacity()) * sizeof(float);
        return tot;
    }

    void hibernate() {
        if (m_hibernated) return;
        m_backbone.hibernate();
        m_vision.hibernate();
        if (m_mtp) m_mtp->hibernate();
        std::vector<float>().swap(m_embed_table);
        std::vector<float>().swap(m_bb_logits);
        std::vector<float>().swap(m_bb_hidden);
        std::vector<float>().swap(m_mtp_logits);
        std::vector<float>().swap(m_mtp_hidden);
        std::vector<float>().swap(m_prev_tail_h);
        m_cur_mrope_pos = 0;
        m_has_prev_tail_h = false;
        m_hibernated = true;
    }

    void wake(bool prefetch = true) {
        if (!m_hibernated) return;
        m_backbone.wake(prefetch);
        m_vision.wake(prefetch);
        if (m_mtp) m_mtp->wake(prefetch);
        load_embed_table();
        alloc_scratch();
        m_cur_mrope_pos = 0;
        m_has_prev_tail_h = false;
        m_hibernated = false;
    }

    std::vector<int32_t> stream_generate(
        std::span<const int32_t> prompt_ids,
        std::span<const QwenVLMediaInput> media_inputs,
        int max_new_tokens,
        const std::function<bool(const QwenVLHybridMTPStreamToken&)>& on_token,
        const SamplingParams& sp = SamplingParams{.top_k = 1, .temperature = 0.0f, .top_p = 1.0f},
        QwenVLHybridMTPStats* out_stats = nullptr,
        bool use_mtp = true,
        const std::unordered_set<int32_t>& stop_ids = {},
        bool reset_kv = true
    ) {
        if (m_hibernated) wake(true);
        if (reset_kv) reset_state();
        if (prompt_ids.empty()) {
            throw std::invalid_argument("QwenVLHybridMTPEngine requires non-empty prompt_ids");
        }

        auto t_pre0 = std::chrono::steady_clock::now();
        size_t vis_peak = m_vision.active_resident_bytes();
        std::vector<EncodedMedia> enc_imgs;
        std::vector<EncodedMedia> enc_vids;
        if (!media_inputs.empty()) {
            if (m_vision.is_hibernated()) m_vision.wake(true);
            vis_peak = std::max(vis_peak, m_vision.active_resident_bytes());
            for (const auto& mi : media_inputs) {
                if (mi.is_video) enc_vids.push_back(encode_one_media(mi));
                else enc_imgs.push_back(encode_one_media(mi));
            }
            if (m_cfg.auto_hibernate_vision) {
                m_vision.hibernate();
            }
        }
        size_t vis_decode_bytes = m_vision.active_resident_bytes();

        std::vector<int32_t> expanded_ids;
        std::vector<int64_t> expanded_ids64;
        std::vector<float> mm_emb;
        std::vector<const EncodedMedia*> ordered_specs;
        size_t img_i = 0, vid_i = 0, idx_p = 0;
        while (idx_p < prompt_ids.size()) {
            int32_t tid = prompt_ids[idx_p];
            if (tid == m_cfg.image_token_id && img_i < enc_imgs.size()) {
                while (idx_p < prompt_ids.size() && prompt_ids[idx_p] == m_cfg.image_token_id) idx_p++;
                const auto& item = enc_imgs[img_i++];
                ordered_specs.push_back(&item);
                for (int r = 0; r < item.kept_tokens; ++r) {
                    expanded_ids.push_back(m_cfg.image_token_id);
                    expanded_ids64.push_back(m_cfg.image_token_id);
                }
                mm_emb.insert(mm_emb.end(), item.embeds.begin(), item.embeds.end());
                continue;
            }
            if (tid == m_cfg.video_token_id && vid_i < enc_vids.size()) {
                while (idx_p < prompt_ids.size() && prompt_ids[idx_p] == m_cfg.video_token_id) idx_p++;
                const auto& item = enc_vids[vid_i++];
                ordered_specs.push_back(&item);
                for (int r = 0; r < item.kept_tokens; ++r) {
                    expanded_ids.push_back(m_cfg.video_token_id);
                    expanded_ids64.push_back(m_cfg.video_token_id);
                }
                mm_emb.insert(mm_emb.end(), item.embeds.begin(), item.embeds.end());
                continue;
            }
            expanded_ids.push_back(tid);
            int safe_id = norm_tok(tid);
            expanded_ids64.push_back(safe_id);
            const float* row = embed_row(safe_id);
            mm_emb.insert(mm_emb.end(), row, row + m_hidden);
            idx_p++;
        }

        int total_toks = static_cast<int>(expanded_ids.size());
        int turn_start_seq = m_backbone.state_seq_len();
        if (total_toks <= 0 || turn_start_seq + total_toks >= m_max_seq) {
            throw std::runtime_error("QwenVLHybridMTPEngine prefill exceeds max_seq_len");
        }

        std::vector<int64_t> pos_3d(static_cast<size_t>(3 * total_toks), 0);
        int cur_pos = m_cur_mrope_pos;
        size_t p_cur = 0, spec_i = 0;
        while (p_cur < expanded_ids.size()) {
            int32_t tid = expanded_ids[p_cur];
            if ((tid == m_cfg.image_token_id || tid == m_cfg.video_token_id) && spec_i < ordered_specs.size()) {
                size_t run_end = p_cur;
                while (run_end < expanded_ids.size() && expanded_ids[run_end] == tid) run_end++;
                const EncodedMedia* sp_item = ordered_specs[spec_i++];
                int sp_area = sp_item->mh * sp_item->mw;
                size_t count = std::min(run_end - p_cur, sp_item->kept_indices.size());
                for (size_t k = 0; k < count; ++k) {
                    int64_t flat = sp_item->kept_indices[k];
                    int tt = static_cast<int>(flat / sp_area);
                    int rem = static_cast<int>(flat % sp_area);
                    int hh = rem / sp_item->mw;
                    int ww = rem % sp_item->mw;
                    size_t dst = p_cur + k;
                    pos_3d[0 * static_cast<size_t>(total_toks) + dst] = cur_pos + tt;
                    pos_3d[1 * static_cast<size_t>(total_toks) + dst] = cur_pos + hh;
                    pos_3d[2 * static_cast<size_t>(total_toks) + dst] = cur_pos + ww;
                }
                cur_pos += std::max({sp_item->gt, sp_item->mh, sp_item->mw});
                p_cur = run_end;
            } else {
                pos_3d[0 * static_cast<size_t>(total_toks) + p_cur] = cur_pos;
                pos_3d[1 * static_cast<size_t>(total_toks) + p_cur] = cur_pos;
                pos_3d[2 * static_cast<size_t>(total_toks) + p_cur] = cur_pos;
                cur_pos++;
                p_cur++;
            }
        }

        if (max_new_tokens <= 0) {
            m_cur_mrope_pos = cur_pos;
            return {};
        }

        bool eff_mtp = use_mtp && (m_mtp != nullptr) && (m_cfg.spec_k >= 1);
        int eff_k = eff_mtp ? m_cfg.spec_k : 0;
        int csz = std::max(1, std::min(m_cfg.prefill_chunk_size > 0 ? m_cfg.prefill_chunk_size : 256, m_max_seq));
        int bb_passes = 0;
        int mtp_passes = 0;
        int last_out_s = 1;
        std::vector<float> full_h;
        if (m_has_hidden) {
            full_h.reserve(static_cast<size_t>(total_toks) * static_cast<size_t>(m_hidden));
        }

        for (int s = 0; s < total_toks; s += csz) {
            int clen = std::min(csz, total_toks - s);
            std::vector<int64_t> cpos = slice_pos_3d(pos_3d, total_toks, s, clen);
            last_out_s = run_backbone_step(
                mm_emb.data() + static_cast<size_t>(s) * static_cast<size_t>(m_hidden),
                cpos.data(),
                clen
            );
            bb_passes++;
            if (m_has_hidden) {
                size_t nf = static_cast<size_t>(clen) * static_cast<size_t>(m_hidden);
                full_h.insert(full_h.end(), m_bb_hidden.begin(), m_bb_hidden.begin() + static_cast<ptrdiff_t>(nf));
            }
        }

        std::vector<float> last_h(static_cast<size_t>(m_hidden), 0.0f);
        bool has_last_h = false;
        if (!full_h.empty()) {
            std::memcpy(
                last_h.data(),
                full_h.data() + static_cast<size_t>(total_toks - 1) * static_cast<size_t>(m_hidden),
                static_cast<size_t>(m_hidden) * sizeof(float)
            );
            has_last_h = true;
        }

        if (eff_mtp && !full_h.empty()) {
            if (turn_start_seq > 0 && m_has_prev_tail_h && m_mtp->state_seq_len() == turn_start_seq - 1) {
                std::vector<float> mtp_in_h(static_cast<size_t>(total_toks) * static_cast<size_t>(m_hidden), 0.0f);
                std::memcpy(mtp_in_h.data(), m_prev_tail_h.data(), static_cast<size_t>(m_hidden) * sizeof(float));
                if (total_toks > 1) {
                    std::memcpy(
                        mtp_in_h.data() + static_cast<size_t>(m_hidden),
                        full_h.data(),
                        static_cast<size_t>(total_toks - 1) * static_cast<size_t>(m_hidden) * sizeof(float)
                    );
                }
                int m_cap = std::max(1, m_mtp_max_seq - 1);
                for (int ms = 0; ms < total_toks; ms += m_cap) {
                    int mcl = std::min(m_cap, total_toks - ms);
                    std::vector<int64_t> mpos = slice_pos_3d(pos_3d, total_toks, ms, mcl);
                    run_mtp_step(
                        mm_emb.data() + static_cast<size_t>(ms) * static_cast<size_t>(m_hidden),
                        expanded_ids64.data() + ms,
                        mtp_in_h.data() + static_cast<size_t>(ms) * static_cast<size_t>(m_hidden),
                        mpos.data(),
                        mcl
                    );
                    mtp_passes++;
                }
            } else if (total_toks > 1) {
                int m_cap = std::max(1, m_mtp_max_seq - 1);
                int m_tot = total_toks - 1;
                for (int ms = 0; ms < m_tot; ms += m_cap) {
                    int mcl = std::min(m_cap, m_tot - ms);
                    std::vector<int64_t> mpos = slice_pos_3d(pos_3d, total_toks, ms + 1, mcl);
                    run_mtp_step(
                        mm_emb.data() + static_cast<size_t>(ms + 1) * static_cast<size_t>(m_hidden),
                        expanded_ids64.data() + ms + 1,
                        full_h.data() + static_cast<size_t>(ms) * static_cast<size_t>(m_hidden),
                        mpos.data(),
                        mcl
                    );
                    mtp_passes++;
                }
            }
        }

        auto t_pre1 = std::chrono::steady_clock::now();
        double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
        auto t_dec0 = t_pre1;

        int turn_prefill_end_seq = m_backbone.state_seq_len();
        int turn_end_mrope_pos = cur_pos;
        auto mrope_for_seq = [&](int seq_idx) -> int {
            return turn_end_mrope_pos + (seq_idx - turn_prefill_end_seq);
        };

        std::vector<int64_t> hist;
        for (int32_t tid : expanded_ids) {
            if (tid != m_cfg.image_token_id && tid != m_cfg.video_token_id) {
                hist.push_back(norm_tok(tid));
            }
        }

        uint64_t rng_st = m_rng_seed | 1ULL;
        const float* pre_row = m_bb_logits.data() + static_cast<size_t>(last_out_s - 1) * static_cast<size_t>(m_vocab);
        int64_t next_tok = sample_row(pre_row, hist, sp, rng_st);

        int committed_seq = turn_prefill_end_seq;
        std::vector<int32_t> uncommitted;
        std::vector<uint8_t> saved_rec_snap;
        int saved_rec_seq = -1;
        const bool has_bb_rec = m_backbone.recurrent_state_bytes() > 0;
        const bool has_mtp_rec = m_mtp ? (m_mtp->recurrent_state_bytes() > 0) : false;

        int spec_drafted = 0;
        int spec_accepted = 0;
        int spec_rollbacks = 0;
        int decode_steps = 0;
        std::vector<int32_t> gen;

        while (static_cast<int>(gen.size()) < max_new_tokens) {
            int32_t tok32 = static_cast<int32_t>(next_tok);
            if (stop_ids.contains(tok32)) break;

            int cur_logical_seq = committed_seq + static_cast<int>(uncommitted.size());
            int cur_tok_mrope = mrope_for_seq(cur_logical_seq);
            gen.push_back(tok32);
            hist.push_back(next_tok);
            int step_idx = decode_steps++;

            auto emit_one = [&](int32_t t_emit, int b_idx, int b_sz, bool is_draft, int mp) -> bool {
                if (!on_token) return true;
                return on_token(QwenVLHybridMTPStreamToken{
                    .step_index = step_idx,
                    .token_id = t_emit,
                    .burst_index = b_idx,
                    .burst_size = b_sz,
                    .from_mtp_draft = is_draft,
                    .committed_seq_len = committed_seq,
                    .mrope_pos = mp,
                    .vision_hibernated = m_vision.is_hibernated()
                });
            };

            if (static_cast<int>(gen.size()) >= max_new_tokens || cur_logical_seq + 1 >= m_max_seq) {
                (void)emit_one(tok32, 0, 1, false, cur_tok_mrope);
                break;
            }

            if (!eff_mtp) {
                if (!emit_one(tok32, 0, 1, false, cur_tok_mrope)) break;
                int64_t p1[3] = {cur_tok_mrope, cur_tok_mrope, cur_tok_mrope};
                int ds = run_backbone_step(embed_row(norm_tok(tok32)), p1, 1);
                bb_passes++;
                if (m_has_hidden) {
                    std::memcpy(last_h.data(), m_bb_hidden.data(), static_cast<size_t>(m_hidden) * sizeof(float));
                    has_last_h = true;
                }
                committed_seq = m_backbone.state_seq_len();
                const float* drow = m_bb_logits.data() + static_cast<size_t>(ds - 1) * static_cast<size_t>(m_vocab);
                next_tok = sample_row(drow, hist, sp, rng_st);
                continue;
            }

            if (static_cast<int>(uncommitted.size()) >= 6 ||
                (static_cast<int>(uncommitted.size()) + 1 + eff_k > m_max_out_seq)) {
                flush_tokens_to_backbone(uncommitted, mrope_for_seq(committed_seq), last_h, has_last_h);
                bb_passes++;
                committed_seq = m_backbone.state_seq_len();
                uncommitted.clear();
                saved_rec_snap.clear();
                saved_rec_seq = -1;
                cur_logical_seq = committed_seq;
            }

            int rem_gen = max_new_tokens - static_cast<int>(gen.size());
            int rem_ctx = m_max_seq - cur_logical_seq - 1;
            int max_by_out = std::max(0, m_max_out_seq - static_cast<int>(uncommitted.size()) - 1);
            int cur_k = std::min({eff_k, rem_gen, rem_ctx, max_by_out});
            if (m_mtp && (m_mtp->state_seq_len() + 1 + cur_k > m_mtp_max_seq)) {
                cur_k = 0;
            }

            if (cur_k <= 0 || !has_last_h || !m_mtp) {
                if (!emit_one(tok32, 0, 1, false, cur_tok_mrope)) break;
                std::vector<float> prev_h = last_h;
                bool had_prev_h = has_last_h;
                std::vector<int32_t> step_seq = uncommitted;
                step_seq.push_back(tok32);
                int start_mp = mrope_for_seq(committed_seq);
                uncommitted.clear();
                int ds = flush_tokens_to_backbone(step_seq, start_mp, last_h, has_last_h);
                bb_passes++;
                committed_seq = m_backbone.state_seq_len();
                saved_rec_snap.clear();
                saved_rec_seq = -1;
                if (m_mtp && had_prev_h && m_mtp->state_seq_len() + 1 <= m_mtp_max_seq) {
                    int64_t t64 = norm_tok(tok32);
                    int64_t mp3[3] = {cur_tok_mrope, cur_tok_mrope, cur_tok_mrope};
                    run_mtp_step(embed_row(static_cast<int>(t64)), &t64, prev_h.data(), mp3, 1);
                    mtp_passes++;
                }
                if (m_has_hidden) {
                    std::memcpy(
                        last_h.data(),
                        m_bb_hidden.data() + static_cast<size_t>(step_seq.size() - 1) * static_cast<size_t>(m_hidden),
                        static_cast<size_t>(m_hidden) * sizeof(float)
                    );
                    has_last_h = true;
                }
                const float* drow = m_bb_logits.data() + static_cast<size_t>(ds - 1) * static_cast<size_t>(m_vocab);
                next_tok = sample_row(drow, hist, sp, rng_st);
                continue;
            }

            int64_t t0_64 = norm_tok(tok32);
            int64_t mp0_3[3] = {cur_tok_mrope, cur_tok_mrope, cur_tok_mrope};
            int ms0 = run_mtp_step(embed_row(static_cast<int>(t0_64)), &t0_64, last_h.data(), mp0_3, 1);
            mtp_passes++;
            int mtp_base_seq = m_mtp->state_seq_len();
            int32_t d1 = argmax_row(m_mtp_logits.data() + static_cast<size_t>(ms0 - 1) * static_cast<size_t>(m_vocab));
            std::vector<int32_t> drafts = {d1};

            if (cur_k > 1 && m_mtp_has_hidden_out) {
                std::vector<uint8_t> mtp_rec_snap = has_mtp_rec ? m_mtp->export_recurrent_state() : std::vector<uint8_t>{};
                int32_t cur_d = d1;
                std::vector<float> cur_mh(m_mtp_hidden.begin(), m_mtp_hidden.begin() + m_hidden);
                for (int di = 1; di < cur_k; ++di) {
                    int dmp = cur_tok_mrope + di;
                    int64_t d64 = norm_tok(cur_d);
                    int64_t dmp3[3] = {dmp, dmp, dmp};
                    int msi = run_mtp_step(embed_row(static_cast<int>(d64)), &d64, cur_mh.data(), dmp3, 1);
                    mtp_passes++;
                    int32_t nxt_d = argmax_row(m_mtp_logits.data() + static_cast<size_t>(msi - 1) * static_cast<size_t>(m_vocab));
                    drafts.push_back(nxt_d);
                    cur_d = nxt_d;
                    std::memcpy(cur_mh.data(), m_mtp_hidden.data(), static_cast<size_t>(m_hidden) * sizeof(float));
                }
                m_mtp->set_state_seq_len(mtp_base_seq);
                if (has_mtp_rec && !mtp_rec_snap.empty()) {
                    m_mtp->import_recurrent_state(std::span<const uint8_t>(mtp_rec_snap));
                }
            }

            int m_cnt = static_cast<int>(drafts.size());
            spec_drafted += m_cnt;
            if (has_bb_rec && (saved_rec_snap.empty() || saved_rec_seq != committed_seq)) {
                saved_rec_snap = m_backbone.export_recurrent_state();
                saved_rec_seq = committed_seq;
            }

            int u_len = static_cast<int>(uncommitted.size());
            std::vector<int32_t> verify_seq = uncommitted;
            verify_seq.push_back(tok32);
            verify_seq.insert(verify_seq.end(), drafts.begin(), drafts.end());
            int v_start_mp = mrope_for_seq(committed_seq);
            std::vector<float> v_emb = build_embed_batch(verify_seq);
            std::vector<int64_t> v_pos = build_text_pos_3d(v_start_mp, static_cast<int>(verify_seq.size()));
            run_backbone_step(v_emb.data(), v_pos.data(), static_cast<int>(verify_seq.size()));
            bb_passes++;

            int accepted = 0;
            std::vector<std::pair<int32_t, int>> acc_pairs;
            bool hit_stop = false;
            int64_t replacement_tok = 0;
            for (int j = 0; j < m_cnt; ++j) {
                const float* crow = m_bb_logits.data() + static_cast<size_t>(u_len + j) * static_cast<size_t>(m_vocab);
                int64_t cand = sample_row(crow, hist, sp, rng_st);
                if (static_cast<int32_t>(cand) == drafts[static_cast<size_t>(j)]) {
                    accepted++;
                    spec_accepted++;
                    int32_t c32 = static_cast<int32_t>(cand);
                    if (stop_ids.contains(c32)) {
                        next_tok = cand;
                        hit_stop = true;
                        break;
                    }
                    int d_mp = cur_tok_mrope + 1 + j;
                    gen.push_back(c32);
                    hist.push_back(cand);
                    acc_pairs.emplace_back(c32, d_mp);
                    if (static_cast<int>(gen.size()) >= max_new_tokens) {
                        hit_stop = true;
                        break;
                    }
                } else {
                    replacement_tok = cand;
                    break;
                }
            }

            int burst_sz = 1 + static_cast<int>(acc_pairs.size());
            auto emit_burst = [&]() -> bool {
                if (!emit_one(tok32, 0, burst_sz, false, cur_tok_mrope)) return false;
                for (size_t bi = 0; bi < acc_pairs.size(); ++bi) {
                    if (!emit_one(acc_pairs[bi].first, static_cast<int>(bi + 1), burst_sz, true, acc_pairs[bi].second)) {
                        return false;
                    }
                }
                return true;
            };

            if (hit_stop) {
                m_backbone.set_state_seq_len(committed_seq);
                if (has_bb_rec && !saved_rec_snap.empty()) {
                    m_backbone.import_recurrent_state(std::span<const uint8_t>(saved_rec_snap));
                }
                if (accepted > 0) {
                    uncommitted.push_back(tok32);
                    for (int a = 0; a < accepted - 1; ++a) uncommitted.push_back(drafts[static_cast<size_t>(a)]);
                }
                if (accepted < m_cnt) spec_rollbacks++;
                (void)emit_burst();
                break;
            }

            if (accepted == m_cnt) {
                committed_seq = m_backbone.state_seq_len();
                uncommitted.clear();
                saved_rec_snap.clear();
                saved_rec_seq = -1;
                if (m_cnt > 0) {
                    std::vector<float> d_emb = build_embed_batch(drafts);
                    std::vector<int64_t> d_ids64(static_cast<size_t>(m_cnt), 0);
                    for (int j = 0; j < m_cnt; ++j) d_ids64[static_cast<size_t>(j)] = norm_tok(drafts[static_cast<size_t>(j)]);
                    std::vector<int64_t> d_pos = build_text_pos_3d(cur_tok_mrope + 1, m_cnt);
                    run_mtp_step(
                        d_emb.data(),
                        d_ids64.data(),
                        m_bb_hidden.data() + static_cast<size_t>(u_len) * static_cast<size_t>(m_hidden),
                        d_pos.data(),
                        m_cnt
                    );
                    mtp_passes++;
                }
                std::memcpy(
                    last_h.data(),
                    m_bb_hidden.data() + static_cast<size_t>(u_len + m_cnt) * static_cast<size_t>(m_hidden),
                    static_cast<size_t>(m_hidden) * sizeof(float)
                );
                has_last_h = true;
                const float* brow = m_bb_logits.data() + static_cast<size_t>(u_len + m_cnt) * static_cast<size_t>(m_vocab);
                int64_t bonus = sample_row(brow, hist, sp, rng_st);
                if (!emit_burst()) break;
                next_tok = bonus;
            } else {
                m_backbone.set_state_seq_len(committed_seq);
                if (has_bb_rec && !saved_rec_snap.empty()) {
                    m_backbone.import_recurrent_state(std::span<const uint8_t>(saved_rec_snap));
                }
                spec_rollbacks++;
                if (accepted > 0) {
                    std::vector<int32_t> acc_sl(drafts.begin(), drafts.begin() + accepted);
                    std::vector<float> a_emb = build_embed_batch(acc_sl);
                    std::vector<int64_t> a_ids64(static_cast<size_t>(accepted), 0);
                    for (int j = 0; j < accepted; ++j) a_ids64[static_cast<size_t>(j)] = norm_tok(acc_sl[static_cast<size_t>(j)]);
                    std::vector<int64_t> a_pos = build_text_pos_3d(cur_tok_mrope + 1, accepted);
                    run_mtp_step(
                        a_emb.data(),
                        a_ids64.data(),
                        m_bb_hidden.data() + static_cast<size_t>(u_len) * static_cast<size_t>(m_hidden),
                        a_pos.data(),
                        accepted
                    );
                    mtp_passes++;
                }
                std::memcpy(
                    last_h.data(),
                    m_bb_hidden.data() + static_cast<size_t>(u_len + accepted) * static_cast<size_t>(m_hidden),
                    static_cast<size_t>(m_hidden) * sizeof(float)
                );
                has_last_h = true;
                uncommitted.push_back(tok32);
                for (int a = 0; a < accepted; ++a) uncommitted.push_back(drafts[static_cast<size_t>(a)]);
                if (!emit_burst()) break;
                next_tok = replacement_tok;
            }
        }

        if (!uncommitted.empty()) {
            flush_tokens_to_backbone(uncommitted, mrope_for_seq(committed_seq), last_h, has_last_h);
            bb_passes++;
            committed_seq = m_backbone.state_seq_len();
            uncommitted.clear();
        }
        if (has_last_h) {
            m_prev_tail_h = last_h;
            m_has_prev_tail_h = true;
        }
        m_cur_mrope_pos = mrope_for_seq(committed_seq);

        auto t_dec1 = std::chrono::steady_clock::now();
        double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();

        if (out_stats) {
            int raw_v = 0, kept_v = 0;
            for (const auto* it : ordered_specs) {
                raw_v += it->raw_tokens;
                kept_v += it->kept_tokens;
            }
            *out_stats = QwenVLHybridMTPStats{
                .raw_vision_tokens = raw_v,
                .kept_vision_tokens = kept_v,
                .pruned_vision_tokens = raw_v - kept_v,
                .prefill_tokens = total_toks,
                .generated_tokens = static_cast<int>(gen.size()),
                .decode_steps = decode_steps,
                .backbone_forward_passes = bb_passes,
                .mtp_forward_passes = mtp_passes,
                .spec_drafted_tokens = spec_drafted,
                .spec_accepted_tokens = spec_accepted,
                .spec_rollbacks = spec_rollbacks,
                .acceptance_rate = (spec_drafted > 0) ? (static_cast<double>(spec_accepted) / static_cast<double>(spec_drafted)) : 0.0,
                .mrope_next_pos = m_cur_mrope_pos,
                .final_kv_seq_len = m_backbone.state_seq_len(),
                .vision_resident_bytes_peak = vis_peak,
                .vision_resident_bytes_decode = vis_decode_bytes,
                .vision_hibernated = m_vision.is_hibernated(),
                .prefill_ms = prefill_ms,
                .decode_ms = decode_ms
            };
        }
        return gen;
    }

    std::vector<int32_t> generate(
        std::span<const int32_t> prompt_ids,
        std::span<const QwenVLMediaInput> media_inputs,
        int max_new_tokens,
        const SamplingParams& sp = SamplingParams{.top_k = 1, .temperature = 0.0f, .top_p = 1.0f},
        QwenVLHybridMTPStats* out_stats = nullptr,
        bool use_mtp = true,
        const std::unordered_set<int32_t>& stop_ids = {},
        bool reset_kv = true
    ) {
        return stream_generate(prompt_ids, media_inputs, max_new_tokens, nullptr, sp, out_stats, use_mtp, stop_ids, reset_kv);
    }

private:
    struct RawCTensor {
        void* data;
        int* shape;
        int ndim;
        size_t size;
        int dtype;
    };

    using DartPruneFn = void (*)(const RawCTensor*, RawCTensor*, RawCTensor*, int, int);

    struct EncodedMedia {
        int gt = 1;
        int mh = 1;
        int mw = 1;
        int raw_tokens = 0;
        int kept_tokens = 0;
        std::vector<float> embeds;
        std::vector<int64_t> kept_indices;
    };

    void load_embed_table() {
        std::ifstream ifs(m_embed_bin_path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Failed to open embed_tokens.bin: " + m_embed_bin_path);
        std::streamsize sz = ifs.tellg();
        size_t expected = static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden) * sizeof(float);
        if (static_cast<size_t>(sz) != expected) {
            throw std::runtime_error("QwenVLHybridMTPEngine embed_tokens.bin size mismatch");
        }
        ifs.seekg(0, std::ios::beg);
        m_embed_table.resize(static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden));
        ifs.read(reinterpret_cast<char*>(m_embed_table.data()), sz);
    }

    void alloc_scratch() {
        m_bb_logits.assign(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab), 0.0f);
        if (m_has_hidden) {
            m_bb_hidden.assign(static_cast<size_t>(m_max_seq) * static_cast<size_t>(m_hidden), 0.0f);
        }
        if (m_mtp) {
            m_mtp_logits.assign(static_cast<size_t>(m_mtp_max_seq) * static_cast<size_t>(m_vocab), 0.0f);
            if (m_mtp_has_hidden_out) {
                m_mtp_hidden.assign(static_cast<size_t>(m_mtp_max_seq) * static_cast<size_t>(m_hidden), 0.0f);
            }
        }
        m_prev_tail_h.assign(static_cast<size_t>(m_hidden), 0.0f);
    }

    int norm_tok(int32_t tid) const noexcept {
        int r = static_cast<int>(tid % m_vocab);
        return (r < 0) ? (r + m_vocab) : r;
    }

    const float* embed_row(int safe_tok) const noexcept {
        return m_embed_table.data() + static_cast<size_t>(safe_tok) * static_cast<size_t>(m_hidden);
    }

    std::vector<float> build_embed_batch(const std::vector<int32_t>& seq) const {
        std::vector<float> out(seq.size() * static_cast<size_t>(m_hidden), 0.0f);
        for (size_t i = 0; i < seq.size(); ++i) {
            const float* r = embed_row(norm_tok(seq[i]));
            std::memcpy(out.data() + i * static_cast<size_t>(m_hidden), r, static_cast<size_t>(m_hidden) * sizeof(float));
        }
        return out;
    }

    static std::vector<int64_t> build_text_pos_3d(int start_mp, int len) {
        std::vector<int64_t> out(static_cast<size_t>(3 * len), 0);
        for (int i = 0; i < len; ++i) {
            int64_t v = static_cast<int64_t>(start_mp + i);
            out[0 * static_cast<size_t>(len) + static_cast<size_t>(i)] = v;
            out[1 * static_cast<size_t>(len) + static_cast<size_t>(i)] = v;
            out[2 * static_cast<size_t>(len) + static_cast<size_t>(i)] = v;
        }
        return out;
    }

    static std::vector<int64_t> slice_pos_3d(const std::vector<int64_t>& full_pos, int total_len, int start, int clen) {
        std::vector<int64_t> sub(static_cast<size_t>(3 * clen), 0);
        for (int ax = 0; ax < 3; ++ax) {
            std::memcpy(
                sub.data() + static_cast<size_t>(ax * clen),
                full_pos.data() + static_cast<size_t>(ax * total_len + start),
                static_cast<size_t>(clen) * sizeof(int64_t)
            );
        }
        return sub;
    }

    static uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    int32_t argmax_row(const float* row) const noexcept {
        int32_t best = 0;
        float bv = row[0];
        for (int v = 1; v < m_vocab; ++v) {
            if (row[v] > bv) {
                bv = row[v];
                best = v;
            }
        }
        return best;
    }

    int64_t sample_row(
        const float* row,
        const std::vector<int64_t>& hist,
        const SamplingParams& sp,
        uint64_t& rng_st
    ) {
        if (sp.temperature <= 0.0f || sp.top_k == 1) {
            if (sp.repetition_penalty == 1.0f && sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f) {
                return static_cast<int64_t>(argmax_row(row));
            }
            return m_sampler.sample_f32(row, m_vocab, hist, sp, 0.0f);
        }
        float u = static_cast<float>((splitmix64(rng_st) >> 40) * (1.0 / 16777216.0));
        return m_sampler.sample_f32(row, m_vocab, hist, sp, u);
    }

    int flush_tokens_to_backbone(const std::vector<int32_t>& seq, int start_mp, std::vector<float>& last_h, bool& has_last_h) {
        std::vector<float> emb = build_embed_batch(seq);
        std::vector<int64_t> pos = build_text_pos_3d(start_mp, static_cast<int>(seq.size()));
        int ds = run_backbone_step(emb.data(), pos.data(), static_cast<int>(seq.size()));
        if (m_has_hidden && !seq.empty()) {
            std::memcpy(
                last_h.data(),
                m_bb_hidden.data() + (seq.size() - 1) * static_cast<size_t>(m_hidden),
                static_cast<size_t>(m_hidden) * sizeof(float)
            );
            has_last_h = true;
        }
        return ds;
    }

    int run_backbone_step(const float* emb_ptr, const int64_t* pos_3d_ptr, int seq_len) {
        void* out_bufs[2] = {m_bb_logits.data(), m_has_hidden ? m_bb_hidden.data() : nullptr};
        int out_ndims[2] = {0, 0};
        int oshp0[8] = {0};
        int oshp1[8] = {0};
        int* out_shapes[2] = {oshp0, oshp1};
        size_t out_nbytes[2] = {0, 0};
        if (m_has_mrope_input) {
            const void* in_bufs[2] = {emb_ptr, pos_3d_ptr};
            int in_ndims[2] = {3, 3};
            int shp0[3] = {1, seq_len, m_hidden};
            int shp1[3] = {3, 1, seq_len};
            const int* in_shapes[2] = {shp0, shp1};
            m_backbone.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        } else {
            const void* in_bufs[1] = {emb_ptr};
            int in_ndims[1] = {3};
            int shp0[3] = {1, seq_len, m_hidden};
            const int* in_shapes[1] = {shp0};
            m_backbone.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        }
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    int run_mtp_step(const float* emb_ptr, const int64_t* tok_ptr, const float* hid_ptr, const int64_t* pos_3d_ptr, int seq_len) {
        void* out_bufs[2] = {m_mtp_logits.data(), m_mtp_has_hidden_out ? m_mtp_hidden.data() : nullptr};
        int out_ndims[2] = {0, 0};
        int oshp0[8] = {0};
        int oshp1[8] = {0};
        int* out_shapes[2] = {oshp0, oshp1};
        size_t out_nbytes[2] = {0, 0};
        if (m_mtp_uses_embeds) {
            if (m_mtp_has_mrope) {
                const void* in_bufs[3] = {emb_ptr, hid_ptr, pos_3d_ptr};
                int in_ndims[3] = {3, 3, 3};
                int shp0[3] = {1, seq_len, m_hidden};
                int shp1[3] = {1, seq_len, m_hidden};
                int shp2[3] = {3, 1, seq_len};
                const int* in_shapes[3] = {shp0, shp1, shp2};
                m_mtp->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
            } else {
                const void* in_bufs[2] = {emb_ptr, hid_ptr};
                int in_ndims[2] = {3, 3};
                int shp0[3] = {1, seq_len, m_hidden};
                int shp1[3] = {1, seq_len, m_hidden};
                const int* in_shapes[2] = {shp0, shp1};
                m_mtp->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
            }
        } else {
            const void* in_bufs[2] = {tok_ptr, hid_ptr};
            int in_ndims[2] = {2, 3};
            int shp0[2] = {1, seq_len};
            int shp1[3] = {1, seq_len, m_hidden};
            const int* in_shapes[2] = {shp0, shp1};
            m_mtp->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        }
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    static void bilinear_resize_chw(
        const float* src, int C, int in_h, int in_w,
        float* dst, int out_h, int out_w, bool normalize
    ) {
        for (int c = 0; c < C; ++c) {
            const float* sp = src + static_cast<size_t>(c) * in_h * in_w;
            float* dp = dst + static_cast<size_t>(c) * out_h * out_w;
            for (int oy = 0; oy < out_h; ++oy) {
                float fy = (out_h > 1) ? (static_cast<float>(oy) * static_cast<float>(in_h - 1) / static_cast<float>(out_h - 1)) : 0.0f;
                int y0 = static_cast<int>(std::floor(fy));
                int y1 = std::min(y0 + 1, in_h - 1);
                float wy = fy - static_cast<float>(y0);
                for (int ox = 0; ox < out_w; ++ox) {
                    float fx = (out_w > 1) ? (static_cast<float>(ox) * static_cast<float>(in_w - 1) / static_cast<float>(out_w - 1)) : 0.0f;
                    int x0 = static_cast<int>(std::floor(fx));
                    int x1 = std::min(x0 + 1, in_w - 1);
                    float wx = fx - static_cast<float>(x0);
                    float v00 = sp[static_cast<size_t>(y0) * in_w + x0];
                    float v01 = sp[static_cast<size_t>(y0) * in_w + x1];
                    float v10 = sp[static_cast<size_t>(y1) * in_w + x0];
                    float v11 = sp[static_cast<size_t>(y1) * in_w + x1];
                    float val = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
                    if (normalize) val = (val - 0.5f) / 0.5f;
                    dp[static_cast<size_t>(oy) * out_w + ox] = val;
                }
            }
        }
    }

    EncodedMedia encode_one_media(const QwenVLMediaInput& mi) {
        if (mi.T <= 0 || mi.C <= 0 || mi.H <= 0 || mi.W <= 0) {
            throw std::invalid_argument("Invalid QwenVLMediaInput dimensions");
        }
        size_t need_elems = static_cast<size_t>(mi.T) * mi.C * mi.H * mi.W;
        if (mi.frames_tchw.size() < need_elems) {
            throw std::invalid_argument("QwenVLMediaInput span smaller than T*C*H*W");
        }
        int factor = m_cfg.patch_size * m_cfg.spatial_merge_size;
        int out_h = mi.target_h;
        int out_w = mi.target_w;
        if (out_h <= 0 || out_w <= 0) {
            auto hw = QwenVLEngine::smart_resize_hw(mi.H, mi.W, factor, std::max(factor * factor, m_cfg.min_pixels), m_cfg.max_pixels);
            out_h = hw.first;
            out_w = hw.second;
        }
        int pt = m_cfg.temporal_patch_size;
        int eff_t = mi.is_video ? (((mi.T + pt - 1) / pt) * pt) : 1;
        size_t in_frame_sz = static_cast<size_t>(mi.C) * mi.H * mi.W;
        size_t out_frame_sz = static_cast<size_t>(mi.C) * out_h * out_w;
        std::vector<float> proc_frames(static_cast<size_t>(eff_t) * out_frame_sz, 0.0f);
        for (int t = 0; t < eff_t; ++t) {
            int src_t = std::min(t, mi.T - 1);
            bilinear_resize_chw(
                mi.frames_tchw.data() + static_cast<size_t>(src_t) * in_frame_sz,
                mi.C, mi.H, mi.W,
                proc_frames.data() + static_cast<size_t>(t) * out_frame_sz,
                out_h, out_w, mi.normalize
            );
        }

        int gt = (eff_t == 1) ? 1 : (eff_t / pt);
        int gh = out_h / m_cfg.patch_size;
        int gw = out_w / m_cfg.patch_size;
        int ms = m_cfg.spatial_merge_size;
        int npatches = gt * gh * gw;
        std::vector<int64_t> vit_pos(static_cast<size_t>(3 * npatches), 0);
        int hb = gh / ms, wb = gw / ms;
        size_t idx = 0;
        for (int tt = 0; tt < gt; ++tt) {
            for (int bh = 0; bh < hb; ++bh) {
                for (int bw = 0; bw < wb; ++bw) {
                    for (int mh = 0; mh < ms; ++mh) {
                        for (int mw = 0; mw < ms; ++mw) {
                            vit_pos[0 * static_cast<size_t>(npatches) + idx] = tt;
                            vit_pos[1 * static_cast<size_t>(npatches) + idx] = bh * ms + mh;
                            vit_pos[2 * static_cast<size_t>(npatches) + idx] = bw * ms + mw;
                            idx++;
                        }
                    }
                }
            }
        }

        std::vector<DynamicOutput> v_outs;
        if (m_vision.num_inputs() >= 2) {
            v_outs = m_vision.run_dynamic_allocated(
                {proc_frames.data(), vit_pos.data()},
                {{eff_t, mi.C, out_h, out_w}, {3, 1, npatches}}
            );
        } else {
            v_outs = m_vision.run_dynamic_allocated(
                {proc_frames.data()},
                {{eff_t, mi.C, out_h, out_w}}
            );
        }
        auto raw_span = v_outs[0].view_as<float>();
        int raw_tokens = static_cast<int>(raw_span.size() / static_cast<size_t>(m_hidden));

        EncodedMedia res{
            .gt = gt,
            .mh = hb,
            .mw = wb,
            .raw_tokens = raw_tokens,
            .kept_tokens = raw_tokens,
            .embeds = {},
            .kept_indices = {}
        };

        if (m_cfg.visual_keep_ratio < 1.0f && raw_tokens > 1 && m_dart_fn != nullptr) {
            int k = std::max(1, std::min(raw_tokens, static_cast<int>(std::floor(raw_tokens * std::max(0.0f, m_cfg.visual_keep_ratio) + 0.5f))));
            res.kept_tokens = k;
            res.embeds.assign(static_cast<size_t>(k) * m_hidden, 0.0f);
            res.kept_indices.assign(static_cast<size_t>(k), 0);
            int in_shp[3] = {1, raw_tokens, m_hidden};
            int out_shp[3] = {1, k, m_hidden};
            int idx_shp[2] = {1, k};
            RawCTensor t_in{const_cast<float*>(raw_span.data()), in_shp, 3, raw_span.size(), 4};
            RawCTensor t_out{res.embeds.data(), out_shp, 3, res.embeds.size(), 4};
            RawCTensor t_idx{res.kept_indices.data(), idx_shp, 2, res.kept_indices.size(), 11};
            m_dart_fn(&t_in, &t_out, &t_idx, k, m_cfg.dart_num_pivots);
        } else {
            res.embeds.assign(raw_span.begin(), raw_span.end());
            res.kept_indices.resize(static_cast<size_t>(raw_tokens));
            for (int r = 0; r < raw_tokens; ++r) res.kept_indices[static_cast<size_t>(r)] = r;
        }
        return res;
    }

    Session m_backbone;
    Session m_vision;
    std::unique_ptr<Session> m_mtp;
    LLMSampler m_sampler;
    std::string m_embed_bin_path;
    QwenVLHybridMTPConfig m_cfg;
    uint64_t m_rng_seed = 20261218ULL;
    bool m_hibernated = false;
    bool m_has_mrope_input = false;
    bool m_has_hidden = false;
    bool m_mtp_uses_embeds = false;
    bool m_mtp_has_mrope = false;
    bool m_mtp_has_hidden_out = false;
    int m_max_seq = 0;
    int m_hidden = 0;
    int m_max_out_seq = 1;
    int m_vocab = 0;
    int m_mtp_max_seq = 0;
    int m_cur_mrope_pos = 0;
    bool m_has_prev_tail_h = false;
    DartPruneFn m_dart_fn = nullptr;
    std::vector<float> m_embed_table;
    std::vector<float> m_bb_logits;
    std::vector<float> m_bb_hidden;
    std::vector<float> m_mtp_logits;
    std::vector<float> m_mtp_hidden;
    std::vector<float> m_prev_tail_h;
};

}

#endif
