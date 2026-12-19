#ifndef ORINFLOW_C_RUNTIME_OTPLAN_QWEN_HYBRID_MTP_HPP
#define ORINFLOW_C_RUNTIME_OTPLAN_QWEN_HYBRID_MTP_HPP

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "otplan_llm.hpp"

namespace ot {

struct QwenHybridMTPConfig {
    int spec_k = 1;
    int prefill_chunk_size = 256;
    int prefix_cache_block_tokens = 0;
    size_t prefix_cache_max_entries = 64;
    bool enable_uma = false;
    uint64_t seed = 20261217ULL;
};

struct QwenHybridMTPStats {
    int prefill_tokens = 0;
    int cached_tokens = 0;
    int generated_tokens = 0;
    int backbone_forward_passes = 0;
    int mtp_forward_passes = 0;
    int spec_drafted_tokens = 0;
    int spec_accepted_tokens = 0;
    int spec_rollbacks = 0;
    double acceptance_rate = 0.0;
    int committed_seq_len = 0;
    int active_seq_len = 0;
    size_t recurrent_state_bytes = 0;
    size_t kv_bytes_per_token = 0;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    std::string stop_reason;
};

class QwenHybridMTPEngine {
public:
    QwenHybridMTPEngine(
        const std::string& backbone_plan_path,
        const std::string& mtp_plan_path,
        const std::string& backend_so_path,
        const QwenHybridMTPConfig& cfg = {}
    )
        : m_backbone(backbone_plan_path, backend_so_path, cfg.enable_uma),
          m_sampler(backend_so_path),
          m_backend_so(backend_so_path),
          m_cfg(cfg),
          m_rng_seed(cfg.seed ? cfg.seed : 20261217ULL) {
        init_sessions(mtp_plan_path);
    }

    QwenHybridMTPEngine(
        const std::string& bundle_dir,
        const std::string& backend_so_path,
        const QwenHybridMTPConfig& cfg = {}
    )
        : m_backbone((std::filesystem::path(bundle_dir) / "model.otplan").string(), backend_so_path, cfg.enable_uma),
          m_sampler(backend_so_path),
          m_backend_so(backend_so_path),
          m_cfg(cfg),
          m_rng_seed(cfg.seed ? cfg.seed : 20261217ULL) {
        std::filesystem::path mp = std::filesystem::path(bundle_dir) / "mtp.otplan";
        init_sessions(std::filesystem::exists(mp) ? mp.string() : std::string{});
    }

    QwenHybridMTPEngine(const QwenHybridMTPEngine&) = delete;
    QwenHybridMTPEngine& operator=(const QwenHybridMTPEngine&) = delete;

    void enable_prefix_cache(int block_tokens = 4, size_t max_entries = 64) {
        int bt = block_tokens > 0 ? block_tokens : 4;
        size_t me = max_entries > 0 ? max_entries : 64;
        m_prefix_cache = std::make_unique<PrefixKVCache>(bt, me);
        m_mtp_cache.clear();
        m_mtp_lru.clear();
        m_mtp_max_entries = me;
    }

    bool has_prefix_cache() const noexcept { return m_prefix_cache != nullptr; }
    bool has_mtp() const noexcept { return m_mtp != nullptr; }
    int max_seq_len() const noexcept { return m_max_seq_len; }
    int vocab_size() const noexcept { return m_vocab_size; }
    int hidden_size() const noexcept { return m_hidden_size; }
    const Session& backbone_session() const noexcept { return m_backbone; }
    const Session* mtp_session() const noexcept { return m_mtp.get(); }

    void reset_state() {
        m_backbone.reset_state();
        if (m_mtp) m_mtp->reset_state();
    }

    bool is_hibernated() const noexcept { return m_hibernated; }

    size_t footprint_bytes() const {
        size_t tot = m_backbone.footprint_bytes();
        if (m_mtp) tot += m_mtp->footprint_bytes();
        tot += static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab_size) * sizeof(float);
        if (m_has_hidden) {
            tot += static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_hidden_size) * sizeof(float);
        }
        if (m_mtp) {
            tot += static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_vocab_size) * sizeof(float);
            if (m_mtp_has_hidden) {
                tot += static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_hidden_size) * sizeof(float);
            }
        }
        return tot;
    }

    size_t active_resident_bytes() const {
        if (m_hibernated) return 0ULL;
        size_t tot = m_backbone.active_resident_bytes();
        if (m_mtp) tot += m_mtp->active_resident_bytes();
        tot += m_bb_logits_buf.capacity() * sizeof(float);
        tot += m_bb_hidden_buf.capacity() * sizeof(float);
        tot += m_mtp_logits_buf.capacity() * sizeof(float);
        tot += m_mtp_hidden_buf.capacity() * sizeof(float);
        return tot;
    }

    void hibernate() {
        if (m_hibernated) return;
        if (m_prefix_cache) m_prefix_cache->clear();
        m_mtp_cache.clear();
        m_mtp_lru.clear();
        std::vector<float>().swap(m_bb_logits_buf);
        std::vector<float>().swap(m_bb_hidden_buf);
        std::vector<float>().swap(m_mtp_logits_buf);
        std::vector<float>().swap(m_mtp_hidden_buf);
        if (m_mtp) m_mtp->hibernate();
        m_backbone.hibernate();
        m_hibernated = true;
    }

    void wake(bool prefetch = true) {
        if (!m_hibernated) return;
        m_backbone.wake(prefetch);
        if (m_mtp) m_mtp->wake(prefetch);
        alloc_scratch_buffers();
        m_hibernated = false;
    }

    std::vector<int32_t> generate(
        std::span<const int32_t> prompt_ids,
        int max_new_tokens,
        const SamplingParams& sampling = SamplingParams{.top_k = 1, .temperature = 0.0f, .top_p = 1.0f, .min_p = 0.0f, .repetition_penalty = 1.0f},
        QwenHybridMTPStats* out_stats = nullptr,
        bool use_mtp = true,
        const std::unordered_set<int32_t>& stop_ids = {},
        JsonConstraint* grammar = nullptr
    ) {
        if (m_hibernated) wake(true);
        if (prompt_ids.empty()) {
            throw std::invalid_argument("QwenHybridMTPEngine::generate requires at least 1 prompt token");
        }
        int p_len = static_cast<int>(prompt_ids.size());
        if (p_len >= m_max_seq_len) {
            throw std::invalid_argument("Prompt length exceeds backbone max_seq_len");
        }
        if (max_new_tokens <= 0) {
            if (out_stats) {
                *out_stats = QwenHybridMTPStats{};
                out_stats->prefill_tokens = p_len;
                out_stats->recurrent_state_bytes = m_backbone.recurrent_state_bytes();
                out_stats->kv_bytes_per_token = m_backbone.kv_bytes_per_token();
            }
            return {};
        }

        bool eff_mtp = use_mtp && (m_mtp != nullptr) && (m_cfg.spec_k >= 1);
        int eff_k = eff_mtp ? m_cfg.spec_k : 0;
        uint64_t rng_st = m_rng_seed | 1ULL;

        std::vector<int32_t> norm_prompt(static_cast<size_t>(p_len), 0);
        std::vector<int64_t> prompt64(static_cast<size_t>(p_len), 0);
        for (int i = 0; i < p_len; ++i) {
            int64_t t = static_cast<int64_t>(prompt_ids[static_cast<size_t>(i)]) % m_vocab_size;
            if (t < 0) t = 0;
            norm_prompt[static_cast<size_t>(i)] = static_cast<int32_t>(t);
            prompt64[static_cast<size_t>(i)] = t;
        }

        auto t_pre0 = std::chrono::steady_clock::now();
        int bb_passes = 0;
        int mtp_passes = 0;
        int hit_len = 0;
        std::vector<float> last_h(static_cast<size_t>(m_hidden_size), 0.0f);
        bool has_last_h = false;
        int last_out_s = 1;

        const bool has_bb_kv = m_backbone.kv_bytes_per_token() > 0;
        const bool has_bb_rec = m_backbone.recurrent_state_bytes() > 0;
        const bool has_mtp_kv = m_mtp ? (m_mtp->kv_bytes_per_token() > 0) : false;
        const bool has_mtp_rec = m_mtp ? (m_mtp->recurrent_state_bytes() > 0) : false;

        if (!m_prefix_cache) {
            reset_state();
            int csz = std::max(1, std::min(m_cfg.prefill_chunk_size > 0 ? m_cfg.prefill_chunk_size : 256, m_max_seq_len));
            std::vector<float> full_h;
            if (eff_mtp && m_has_hidden) {
                full_h.reserve(static_cast<size_t>(p_len) * static_cast<size_t>(m_hidden_size));
            }
            for (int s = 0; s < p_len; s += csz) {
                int clen = std::min(csz, p_len - s);
                last_out_s = run_backbone(prompt64.data() + s, clen);
                bb_passes++;
                if (eff_mtp && m_has_hidden) {
                    size_t n_fl = static_cast<size_t>(clen) * static_cast<size_t>(m_hidden_size);
                    full_h.insert(full_h.end(), m_bb_hidden_buf.begin(), m_bb_hidden_buf.begin() + static_cast<ptrdiff_t>(n_fl));
                }
            }
            if (eff_mtp && m_has_hidden && !full_h.empty()) {
                if (p_len > 1) {
                    int m_cap = std::max(1, m_mtp_max_seq_len - 1);
                    int m_tot = std::min(p_len - 1, m_mtp_max_seq_len);
                    for (int ms = 0; ms < m_tot; ms += m_cap) {
                        int mcl = std::min(m_cap, m_tot - ms);
                        run_mtp(prompt64.data() + 1 + ms, full_h.data() + static_cast<size_t>(ms) * static_cast<size_t>(m_hidden_size), mcl);
                        mtp_passes++;
                    }
                }
                std::memcpy(
                    last_h.data(),
                    full_h.data() + static_cast<size_t>(p_len - 1) * static_cast<size_t>(m_hidden_size),
                    static_cast<size_t>(m_hidden_size) * sizeof(float)
                );
                has_last_h = true;
            }
        } else {
            int bt = m_prefix_cache->block_tokens();
            std::vector<uint8_t> kv_blob;
            std::vector<uint8_t> rec_blob;
            int cand_len = m_prefix_cache->lookup_longest_hybrid(norm_prompt, 1, kv_blob, rec_blob, has_bb_rec);

            const MtpBoundaryEntry* mtp_hit = nullptr;
            if (cand_len > 0 && eff_mtp) {
                int n_blks = cand_len / bt;
                uint64_t h = 0;
                int best_m = 0;
                for (int bi = 0; bi < n_blks; ++bi) {
                    h = PrefixKVCache::hash_block(h, norm_prompt.data() + bi * bt, bt);
                    auto it = m_mtp_cache.find(h);
                    if (it == m_mtp_cache.end() || static_cast<int>(it->second->prefix.size()) != (bi + 1) * bt ||
                        std::memcmp(it->second->prefix.data(), norm_prompt.data(), static_cast<size_t>((bi + 1) * bt) * sizeof(int32_t)) != 0) {
                        break;
                    }
                    m_mtp_lru.splice(m_mtp_lru.begin(), m_mtp_lru, it->second);
                    best_m = (bi + 1) * bt;
                    mtp_hit = &(*it->second);
                }
                if (best_m < cand_len) {
                    if (best_m > 0) {
                        std::vector<int32_t> sub_p(norm_prompt.begin(), norm_prompt.begin() + best_m + 1);
                        cand_len = m_prefix_cache->lookup_longest_hybrid(sub_p, 1, kv_blob, rec_blob, has_bb_rec);
                    } else {
                        cand_len = 0;
                    }
                }
            }

            std::vector<float> prev_boundary_h(static_cast<size_t>(m_hidden_size), 0.0f);
            bool has_prev_bh = false;

            if (cand_len > 0 && (!has_bb_kv || !kv_blob.empty()) && (!has_bb_rec || !rec_blob.empty())) {
                hit_len = cand_len;
                if (has_bb_kv) {
                    m_backbone.import_kv_prefix(hit_len, std::span<const uint8_t>(kv_blob));
                } else {
                    m_backbone.reset_state();
                    m_backbone.set_state_seq_len(hit_len);
                }
                if (has_bb_rec) {
                    m_backbone.import_recurrent_state(std::span<const uint8_t>(rec_blob));
                }
                if (eff_mtp && mtp_hit != nullptr) {
                    if (has_mtp_kv && mtp_hit->mtp_seq > 0) {
                        m_mtp->import_kv_prefix(mtp_hit->mtp_seq, std::span<const uint8_t>(mtp_hit->mtp_kv));
                    } else {
                        m_mtp->reset_state();
                        m_mtp->set_state_seq_len(mtp_hit->mtp_seq);
                    }
                    if (has_mtp_rec && !mtp_hit->mtp_rec.empty()) {
                        m_mtp->import_recurrent_state(std::span<const uint8_t>(mtp_hit->mtp_rec));
                    }
                    prev_boundary_h = mtp_hit->boundary_h;
                    has_prev_bh = true;
                }
            } else {
                reset_state();
            }

            int n_full = p_len / bt;
            uint64_t h_chain = 0;
            int cur = hit_len;
            for (int bi = 0; bi < n_full; ++bi) {
                int end_pos = (bi + 1) * bt;
                h_chain = PrefixKVCache::hash_block(h_chain, norm_prompt.data() + bi * bt, bt);
                if (end_pos <= cur) continue;
                int seg_len = end_pos - cur;
                last_out_s = run_backbone(prompt64.data() + cur, seg_len);
                bb_passes++;

                if (eff_mtp && m_has_hidden) {
                    if (cur == 0) {
                        if (seg_len > 1) {
                            run_mtp(prompt64.data() + 1, m_bb_hidden_buf.data(), seg_len - 1);
                            mtp_passes++;
                        }
                    } else if (has_prev_bh) {
                        std::vector<float> m_h(static_cast<size_t>(seg_len) * static_cast<size_t>(m_hidden_size), 0.0f);
                        std::memcpy(m_h.data(), prev_boundary_h.data(), static_cast<size_t>(m_hidden_size) * sizeof(float));
                        if (seg_len > 1) {
                            std::memcpy(
                                m_h.data() + static_cast<size_t>(m_hidden_size),
                                m_bb_hidden_buf.data(),
                                static_cast<size_t>(seg_len - 1) * static_cast<size_t>(m_hidden_size) * sizeof(float)
                            );
                        }
                        run_mtp(prompt64.data() + cur, m_h.data(), seg_len);
                        mtp_passes++;
                    }
                    std::memcpy(
                        prev_boundary_h.data(),
                        m_bb_hidden_buf.data() + static_cast<size_t>(seg_len - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    has_prev_bh = true;
                    last_h = prev_boundary_h;
                    has_last_h = true;

                    int m_seq = m_mtp->state_seq_len();
                    std::vector<uint8_t> m_kv_b = (has_mtp_kv && m_seq > 0) ? m_mtp->export_kv_prefix(m_seq) : std::vector<uint8_t>{};
                    std::vector<uint8_t> m_rec_b = has_mtp_rec ? m_mtp->export_recurrent_state() : std::vector<uint8_t>{};
                    store_mtp_boundary(
                        h_chain,
                        std::vector<int32_t>(norm_prompt.begin(), norm_prompt.begin() + end_pos),
                        m_seq,
                        std::move(m_kv_b),
                        std::move(m_rec_b),
                        prev_boundary_h
                    );
                }

                std::vector<uint8_t> b_kv = has_bb_kv ? m_backbone.export_kv_prefix(end_pos) : std::vector<uint8_t>{};
                std::vector<uint8_t> b_rec = has_bb_rec ? m_backbone.export_recurrent_state() : std::vector<uint8_t>{};
                m_prefix_cache->store_boundary_entry(
                    std::vector<int32_t>(norm_prompt.begin(), norm_prompt.begin() + end_pos),
                    std::move(b_kv),
                    std::move(b_rec)
                );
                cur = end_pos;
            }

            if (cur < p_len) {
                int tail_len = p_len - cur;
                last_out_s = run_backbone(prompt64.data() + cur, tail_len);
                bb_passes++;
                if (eff_mtp && m_has_hidden) {
                    if (cur == 0) {
                        if (tail_len > 1) {
                            run_mtp(prompt64.data() + 1, m_bb_hidden_buf.data(), tail_len - 1);
                            mtp_passes++;
                        }
                    } else if (has_prev_bh) {
                        std::vector<float> m_h(static_cast<size_t>(tail_len) * static_cast<size_t>(m_hidden_size), 0.0f);
                        std::memcpy(m_h.data(), prev_boundary_h.data(), static_cast<size_t>(m_hidden_size) * sizeof(float));
                        if (tail_len > 1) {
                            std::memcpy(
                                m_h.data() + static_cast<size_t>(m_hidden_size),
                                m_bb_hidden_buf.data(),
                                static_cast<size_t>(tail_len - 1) * static_cast<size_t>(m_hidden_size) * sizeof(float)
                            );
                        }
                        run_mtp(prompt64.data() + cur, m_h.data(), tail_len);
                        mtp_passes++;
                    }
                    std::memcpy(
                        last_h.data(),
                        m_bb_hidden_buf.data() + static_cast<size_t>(tail_len - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    has_last_h = true;
                }
            }
        }

        if (grammar) grammar->reset();

        std::vector<int64_t> history_ids = prompt64;
        auto sample_row = [&](const float* logits_row) -> int64_t {
            float u = next_u(rng_st);
            if (grammar) {
                const auto& bm = grammar->compute_bitmask();
                return m_sampler.sample_f32_masked(logits_row, m_vocab_size, bm, history_ids, sampling, u);
            }
            if (sampling.temperature <= 0.0f || sampling.top_k == 1) {
                if (sampling.repetition_penalty == 1.0f && sampling.presence_penalty == 0.0f && sampling.frequency_penalty == 0.0f) {
                    int best_i = 0;
                    float best_v = logits_row[0];
                    for (int v = 1; v < m_vocab_size; ++v) {
                        if (logits_row[v] > best_v) {
                            best_v = logits_row[v];
                            best_i = v;
                        }
                    }
                    return static_cast<int64_t>(best_i);
                }
            }
            return m_sampler.sample_f32(logits_row, m_vocab_size, history_ids, sampling, u);
        };

        const float* pre_logits = m_bb_logits_buf.data() + static_cast<size_t>(last_out_s - 1) * static_cast<size_t>(m_vocab_size);
        int64_t next_tok = sample_row(pre_logits);
        auto t_pre1 = std::chrono::steady_clock::now();
        double ttft_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

        std::vector<int32_t> gen_ids;
        gen_ids.reserve(static_cast<size_t>(max_new_tokens));

        int committed_seq = m_backbone.state_seq_len();
        std::vector<int64_t> uncommitted;
        std::vector<uint8_t> saved_rec_snap;
        int saved_rec_seq = -1;

        int spec_drafted = 0;
        int spec_accepted = 0;
        int spec_rollbacks = 0;
        std::string stop_reason = "max_new_tokens";

        while (static_cast<int>(gen_ids.size()) < max_new_tokens) {
            int32_t tok32 = static_cast<int32_t>(next_tok);
            if (stop_ids.contains(tok32) && (!grammar || grammar->is_complete())) {
                stop_reason = "stop_token";
                break;
            }
            if (grammar && !grammar->commit_token(tok32)) {
                stop_reason = "grammar_complete";
                break;
            }
            gen_ids.push_back(tok32);
            history_ids.push_back(next_tok);
            if (grammar && grammar->is_self_delimited_complete()) {
                stop_reason = "grammar_complete";
                break;
            }
            if (static_cast<int>(gen_ids.size()) >= max_new_tokens) {
                break;
            }

            int cur_logical_seq = committed_seq + static_cast<int>(uncommitted.size());
            if (cur_logical_seq + 1 > m_max_seq_len) {
                stop_reason = "context_limit";
                break;
            }

            if (!eff_mtp) {
                int out_s = run_backbone(&next_tok, 1);
                bb_passes++;
                committed_seq = m_backbone.state_seq_len();
                next_tok = sample_row(m_bb_logits_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_vocab_size));
                continue;
            }

            if (static_cast<int>(uncommitted.size()) >= 6 ||
                static_cast<int>(uncommitted.size()) + 1 + eff_k > m_max_out_seq) {
                run_backbone(uncommitted.data(), static_cast<int>(uncommitted.size()));
                bb_passes++;
                committed_seq = m_backbone.state_seq_len();
                uncommitted.clear();
                saved_rec_snap.clear();
                saved_rec_seq = -1;
                cur_logical_seq = committed_seq;
            }

            int rem_gen = max_new_tokens - static_cast<int>(gen_ids.size());
            int rem_ctx = m_max_seq_len - cur_logical_seq - 1;
            int rem_out = std::max(0, m_max_out_seq - static_cast<int>(uncommitted.size()) - 1);
            int cur_k = std::min({eff_k, rem_gen, rem_ctx, rem_out});
            if (m_mtp->state_seq_len() + 1 + cur_k > m_mtp_max_seq_len) {
                cur_k = 0;
            }

            if (cur_k <= 0 || !has_last_h) {
                std::vector<int64_t> step_seq = uncommitted;
                step_seq.push_back(next_tok);
                uncommitted.clear();
                int out_s = run_backbone(step_seq.data(), static_cast<int>(step_seq.size()));
                bb_passes++;
                committed_seq = m_backbone.state_seq_len();
                saved_rec_snap.clear();
                saved_rec_seq = -1;
                if (has_last_h && m_mtp->state_seq_len() + 1 <= m_mtp_max_seq_len) {
                    run_mtp(&next_tok, last_h.data(), 1);
                    mtp_passes++;
                }
                if (m_has_hidden) {
                    std::memcpy(
                        last_h.data(),
                        m_bb_hidden_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    has_last_h = true;
                }
                next_tok = sample_row(m_bb_logits_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_vocab_size));
                continue;
            }

            int m_os0 = run_mtp(&next_tok, last_h.data(), 1);
            mtp_passes++;
            int mtp_base_seq = m_mtp->state_seq_len();
            const float* m_row0 = m_mtp_logits_buf.data() + static_cast<size_t>(m_os0 - 1) * static_cast<size_t>(m_vocab_size);

            JsonConstraint::State probe_st{};
            if (grammar) probe_st = grammar->state();

            auto pick_mtp_argmax = [&](const float* m_row) -> int64_t {
                if (grammar) {
                    std::vector<uint32_t> bm;
                    grammar->compute_bitmask_for_state(probe_st, bm);
                    int best_id = 0;
                    float best_v = -1e30f;
                    for (int v = 0; v < m_vocab_size; ++v) {
                        if (((bm[static_cast<size_t>(v) >> 5] >> (v & 31)) & 1U) != 0U && m_row[v] > best_v) {
                            best_v = m_row[v];
                            best_id = v;
                        }
                    }
                    return static_cast<int64_t>(best_id);
                }
                int best_id = 0;
                float best_v = m_row[0];
                for (int v = 1; v < m_vocab_size; ++v) {
                    if (m_row[v] > best_v) {
                        best_v = m_row[v];
                        best_id = v;
                    }
                }
                return static_cast<int64_t>(best_id);
            };

            std::vector<int64_t> drafts;
            int64_t d1 = pick_mtp_argmax(m_row0);
            if (!grammar || grammar->try_advance_token(probe_st, static_cast<int32_t>(d1))) {
                drafts.push_back(d1);
            }

            if (cur_k > 1 && m_mtp_has_hidden && !drafts.empty()) {
                std::vector<float> cur_mh(
                    m_mtp_hidden_buf.begin() + static_cast<ptrdiff_t>((m_os0 - 1) * m_hidden_size),
                    m_mtp_hidden_buf.begin() + static_cast<ptrdiff_t>(m_os0 * m_hidden_size)
                );
                std::vector<uint8_t> mtp_rec_snap = has_mtp_rec ? m_mtp->export_recurrent_state() : std::vector<uint8_t>{};
                int64_t cur_d = d1;
                for (int step_i = 1; step_i < cur_k; ++step_i) {
                    if (grammar && JsonConstraint::is_state_complete(probe_st) &&
                        probe_st.depth == 0 && probe_st.lex == JsonConstraint::LexKind::None && probe_st.root_self_delimited) {
                        break;
                    }
                    int mos_i = run_mtp(&cur_d, cur_mh.data(), 1);
                    mtp_passes++;
                    const float* mrow_i = m_mtp_logits_buf.data() + static_cast<size_t>(mos_i - 1) * static_cast<size_t>(m_vocab_size);
                    int64_t nxt_d = pick_mtp_argmax(mrow_i);
                    if (grammar && !grammar->try_advance_token(probe_st, static_cast<int32_t>(nxt_d))) {
                        break;
                    }
                    drafts.push_back(nxt_d);
                    cur_d = nxt_d;
                    std::memcpy(
                        cur_mh.data(),
                        m_mtp_hidden_buf.data() + static_cast<size_t>(mos_i - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                }
                m_mtp->set_state_seq_len(mtp_base_seq);
                if (has_mtp_rec && !mtp_rec_snap.empty()) {
                    m_mtp->import_recurrent_state(std::span<const uint8_t>(mtp_rec_snap));
                }
            }

            if (drafts.empty()) {
                std::vector<int64_t> step_seq = uncommitted;
                step_seq.push_back(next_tok);
                uncommitted.clear();
                int out_s = run_backbone(step_seq.data(), static_cast<int>(step_seq.size()));
                bb_passes++;
                committed_seq = m_backbone.state_seq_len();
                saved_rec_snap.clear();
                saved_rec_seq = -1;
                std::memcpy(
                    last_h.data(),
                    m_bb_hidden_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_hidden_size),
                    static_cast<size_t>(m_hidden_size) * sizeof(float)
                );
                next_tok = sample_row(m_bb_logits_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_vocab_size));
                continue;
            }

            int m_cnt = static_cast<int>(drafts.size());
            spec_drafted += m_cnt;
            if (has_bb_rec && (saved_rec_snap.empty() || saved_rec_seq != committed_seq)) {
                saved_rec_snap = m_backbone.export_recurrent_state();
                saved_rec_seq = committed_seq;
            }

            int u_len = static_cast<int>(uncommitted.size());
            std::vector<int64_t> verify_seq;
            verify_seq.reserve(static_cast<size_t>(u_len + 1 + m_cnt));
            verify_seq.insert(verify_seq.end(), uncommitted.begin(), uncommitted.end());
            verify_seq.push_back(next_tok);
            verify_seq.insert(verify_seq.end(), drafts.begin(), drafts.end());

            run_backbone(verify_seq.data(), static_cast<int>(verify_seq.size()));
            bb_passes++;

            int accepted = 0;
            bool hit_stop = false;
            int64_t replacement_tok = 0;
            for (int j = 0; j < m_cnt; ++j) {
                const float* row_j = m_bb_logits_buf.data() + static_cast<size_t>(u_len + j) * static_cast<size_t>(m_vocab_size);
                int64_t cand_t = sample_row(row_j);
                if (cand_t == drafts[static_cast<size_t>(j)]) {
                    accepted++;
                    spec_accepted++;
                    int32_t c32 = static_cast<int32_t>(cand_t);
                    if (stop_ids.contains(c32) && (!grammar || grammar->is_complete())) {
                        next_tok = cand_t;
                        stop_reason = "stop_token";
                        hit_stop = true;
                        break;
                    }
                    if (grammar && !grammar->commit_token(c32)) {
                        stop_reason = "grammar_complete";
                        hit_stop = true;
                        break;
                    }
                    gen_ids.push_back(c32);
                    history_ids.push_back(cand_t);
                    if (grammar && grammar->is_self_delimited_complete()) {
                        stop_reason = "grammar_complete";
                        hit_stop = true;
                        break;
                    }
                    if (static_cast<int>(gen_ids.size()) >= max_new_tokens) {
                        hit_stop = true;
                        break;
                    }
                } else {
                    replacement_tok = cand_t;
                    break;
                }
            }

            if (hit_stop) {
                if (accepted < m_cnt) {
                    m_backbone.set_state_seq_len(committed_seq);
                    if (has_bb_rec && !saved_rec_snap.empty()) {
                        m_backbone.import_recurrent_state(std::span<const uint8_t>(saved_rec_snap));
                    }
                    uncommitted.push_back(next_tok);
                    for (int a = 0; a < accepted; ++a) uncommitted.push_back(drafts[static_cast<size_t>(a)]);
                    spec_rollbacks++;
                } else {
                    committed_seq = m_backbone.state_seq_len();
                    uncommitted.clear();
                    saved_rec_snap.clear();
                    saved_rec_seq = -1;
                }
                break;
            }

            if (accepted == m_cnt) {
                committed_seq = m_backbone.state_seq_len();
                uncommitted.clear();
                saved_rec_snap.clear();
                saved_rec_seq = -1;
                if (m_cnt > 0 && m_mtp->state_seq_len() + m_cnt <= m_mtp_max_seq_len) {
                    run_mtp(
                        drafts.data(),
                        m_bb_hidden_buf.data() + static_cast<size_t>(u_len) * static_cast<size_t>(m_hidden_size),
                        m_cnt
                    );
                    mtp_passes++;
                }
                std::memcpy(
                    last_h.data(),
                    m_bb_hidden_buf.data() + static_cast<size_t>(u_len + m_cnt) * static_cast<size_t>(m_hidden_size),
                    static_cast<size_t>(m_hidden_size) * sizeof(float)
                );
                next_tok = sample_row(m_bb_logits_buf.data() + static_cast<size_t>(u_len + m_cnt) * static_cast<size_t>(m_vocab_size));
            } else {
                m_backbone.set_state_seq_len(committed_seq);
                if (has_bb_rec && !saved_rec_snap.empty()) {
                    m_backbone.import_recurrent_state(std::span<const uint8_t>(saved_rec_snap));
                }
                spec_rollbacks++;
                if (accepted > 0 && m_mtp->state_seq_len() + accepted <= m_mtp_max_seq_len) {
                    run_mtp(
                        drafts.data(),
                        m_bb_hidden_buf.data() + static_cast<size_t>(u_len) * static_cast<size_t>(m_hidden_size),
                        accepted
                    );
                    mtp_passes++;
                }
                uncommitted.push_back(next_tok);
                for (int a = 0; a < accepted; ++a) uncommitted.push_back(drafts[static_cast<size_t>(a)]);
                std::memcpy(
                    last_h.data(),
                    m_bb_hidden_buf.data() + static_cast<size_t>(u_len + accepted) * static_cast<size_t>(m_hidden_size),
                    static_cast<size_t>(m_hidden_size) * sizeof(float)
                );
                next_tok = replacement_tok;
            }
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_pre1).count();

        if (out_stats) {
            out_stats->prefill_tokens = p_len;
            out_stats->cached_tokens = hit_len;
            out_stats->generated_tokens = static_cast<int>(gen_ids.size());
            out_stats->backbone_forward_passes = bb_passes;
            out_stats->mtp_forward_passes = mtp_passes;
            out_stats->spec_drafted_tokens = spec_drafted;
            out_stats->spec_accepted_tokens = spec_accepted;
            out_stats->spec_rollbacks = spec_rollbacks;
            out_stats->acceptance_rate = (spec_drafted > 0)
                ? (static_cast<double>(spec_accepted) / static_cast<double>(spec_drafted))
                : 0.0;
            out_stats->committed_seq_len = committed_seq;
            out_stats->active_seq_len = committed_seq + static_cast<int>(uncommitted.size());
            out_stats->recurrent_state_bytes = m_backbone.recurrent_state_bytes();
            out_stats->kv_bytes_per_token = m_backbone.kv_bytes_per_token();
            out_stats->ttft_ms = ttft_ms;
            out_stats->decode_ms = dec_ms;
            out_stats->stop_reason = stop_reason;
        }
        return gen_ids;
    }

private:
    struct MtpBoundaryEntry {
        uint64_t key = 0;
        std::vector<int32_t> prefix;
        int mtp_seq = 0;
        std::vector<uint8_t> mtp_kv;
        std::vector<uint8_t> mtp_rec;
        std::vector<float> boundary_h;
    };

    static float next_u(uint64_t& s) noexcept {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        uint64_t r = s * 0x2545F4914F6CDD1DULL;
        return static_cast<float>((r >> 40) & 0xFFFFFFULL) / static_cast<float>(0x1000000ULL);
    }

    void init_sessions(const std::string& mtp_plan_path) {
        if (m_backbone.num_inputs() != 1 || m_backbone.num_outputs() < 1) {
            throw std::invalid_argument("QwenHybridMTPEngine requires 1-input backbone .otplan");
        }
        TensorInfo bi0 = m_backbone.input_info(0);
        TensorInfo bo0 = m_backbone.output_info(0);
        if (bi0.shape.size() != 2 || bo0.shape.size() != 3) {
            throw std::invalid_argument("Backbone .otplan must have [B, S] input_ids and [B, out_S, V] logits");
        }
        m_max_seq_len = bi0.shape[1];
        m_max_out_seq = bo0.shape[1] > 0 ? bo0.shape[1] : m_max_seq_len;
        m_vocab_size = bo0.shape[2];
        m_has_hidden = (m_backbone.num_outputs() >= 2);
        if (m_has_hidden) {
            TensorInfo bo1 = m_backbone.output_info(1);
            m_hidden_size = bo1.shape.back();
        }

        if (!mtp_plan_path.empty()) {
            if (!m_has_hidden) {
                throw std::invalid_argument("MTP speculative decoding requires backbone .otplan exported with pre_norm_hidden");
            }
            m_mtp = std::make_unique<Session>(mtp_plan_path, m_backend_so, m_cfg.enable_uma);
            if (m_mtp->num_inputs() != 2 || m_mtp->num_outputs() < 1) {
                throw std::invalid_argument("MTP .otplan must have 2 inputs (token_ids, pre_norm_hidden) and >= 1 output");
            }
            TensorInfo mi0 = m_mtp->input_info(0);
            TensorInfo mo0 = m_mtp->output_info(0);
            m_mtp_max_seq_len = (mi0.shape.size() >= 2) ? mi0.shape[1] : m_max_seq_len;
            m_mtp_max_out_seq = (mo0.shape.size() >= 2 && mo0.shape[1] > 0) ? mo0.shape[1] : m_mtp_max_seq_len;
            m_mtp_has_hidden = (m_mtp->num_outputs() >= 2);
        }

        alloc_scratch_buffers();
        if (m_cfg.prefix_cache_block_tokens > 0) {
            enable_prefix_cache(m_cfg.prefix_cache_block_tokens, m_cfg.prefix_cache_max_entries);
        }
    }

    void alloc_scratch_buffers() {
        m_bb_logits_buf.assign(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab_size), 0.0f);
        if (m_has_hidden) {
            m_bb_hidden_buf.assign(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_hidden_size), 0.0f);
        }
        if (m_mtp) {
            m_mtp_logits_buf.assign(static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_vocab_size), 0.0f);
            if (m_mtp_has_hidden) {
                m_mtp_hidden_buf.assign(static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_hidden_size), 0.0f);
            }
        }
    }

    int run_backbone(const int64_t* ids_ptr, int seq_len) {
        const void* in_bufs[1] = {ids_ptr};
        int in_ndims[1] = {2};
        int shp0[2] = {1, seq_len};
        const int* in_shapes[1] = {shp0};
        if (m_has_hidden) {
            void* out_bufs[2] = {m_bb_logits_buf.data(), m_bb_hidden_buf.data()};
            int out_ndims[2] = {0, 0};
            int oshp0[8] = {0};
            int oshp1[8] = {0};
            int* out_shapes[2] = {oshp0, oshp1};
            size_t out_nb[2] = {0, 0};
            m_backbone.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
            return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
        }
        void* out_bufs[1] = {m_bb_logits_buf.data()};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nb[1] = {0};
        m_backbone.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    int run_mtp(const int64_t* ids_ptr, const float* hid_ptr, int seq_len) {
        const void* in_bufs[2] = {ids_ptr, hid_ptr};
        int in_ndims[2] = {2, 3};
        int shp0[2] = {1, seq_len};
        int shp1[3] = {1, seq_len, m_hidden_size};
        const int* in_shapes[2] = {shp0, shp1};
        if (m_mtp_has_hidden) {
            void* out_bufs[2] = {m_mtp_logits_buf.data(), m_mtp_hidden_buf.data()};
            int out_ndims[2] = {0, 0};
            int oshp0[8] = {0};
            int oshp1[8] = {0};
            int* out_shapes[2] = {oshp0, oshp1};
            size_t out_nb[2] = {0, 0};
            m_mtp->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
            return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
        }
        void* out_bufs[1] = {m_mtp_logits_buf.data()};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nb[1] = {0};
        m_mtp->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    void store_mtp_boundary(
        uint64_t key,
        std::vector<int32_t> prefix,
        int mtp_seq,
        std::vector<uint8_t> mtp_kv,
        std::vector<uint8_t> mtp_rec,
        const std::vector<float>& boundary_h
    ) {
        auto it = m_mtp_cache.find(key);
        if (it != m_mtp_cache.end()) {
            m_mtp_lru.erase(it->second);
            m_mtp_cache.erase(it);
        }
        MtpBoundaryEntry ent;
        ent.key = key;
        ent.prefix = std::move(prefix);
        ent.mtp_seq = mtp_seq;
        ent.mtp_kv = std::move(mtp_kv);
        ent.mtp_rec = std::move(mtp_rec);
        ent.boundary_h = boundary_h;
        m_mtp_lru.push_front(std::move(ent));
        m_mtp_cache[key] = m_mtp_lru.begin();
        while (m_mtp_lru.size() > m_mtp_max_entries) {
            uint64_t old_k = m_mtp_lru.back().key;
            m_mtp_cache.erase(old_k);
            m_mtp_lru.pop_back();
        }
    }

    Session m_backbone;
    std::unique_ptr<Session> m_mtp;
    LLMSampler m_sampler;
    std::string m_backend_so;
    QwenHybridMTPConfig m_cfg;
    uint64_t m_rng_seed = 20261217ULL;
    int m_max_seq_len = 0;
    int m_max_out_seq = 0;
    int m_vocab_size = 0;
    int m_hidden_size = 0;
    bool m_has_hidden = false;
    int m_mtp_max_seq_len = 0;
    int m_mtp_max_out_seq = 0;
    bool m_mtp_has_hidden = false;
    bool m_hibernated = false;
    std::vector<float> m_bb_logits_buf;
    std::vector<float> m_bb_hidden_buf;
    std::vector<float> m_mtp_logits_buf;
    std::vector<float> m_mtp_hidden_buf;
    std::unique_ptr<PrefixKVCache> m_prefix_cache;
    size_t m_mtp_max_entries = 64;
    std::list<MtpBoundaryEntry> m_mtp_lru;
    std::unordered_map<uint64_t, typename std::list<MtpBoundaryEntry>::iterator> m_mtp_cache;
};

}

#endif
