#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_LLM_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_LLM_HPP

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "otplan_cpp.hpp"
#include "otplan_json_grammar.hpp"
#include "otplan_tokenizer.hpp"

namespace ot {

struct SamplingParams {
    int top_k = 50;
    float temperature = 1.0f;
    float top_p = 0.9f;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
};

class LLMSampler {
public:
    explicit LLMSampler(const std::string& backend_so_path) {
#ifdef RTLD_NODELETE
        int dl_flags = RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE;
#else
        int dl_flags = RTLD_NOW | RTLD_LOCAL;
#endif
        m_dl = dlopen(backend_so_path.c_str(), dl_flags);
        if (!m_dl) {
            throw std::runtime_error("Failed to open backend library for LLMSampler: " + backend_so_path);
        }
        *(void**)(&m_fn) = dlsym(m_dl, "llm_sample_logits_forward");
        *(void**)(&m_fn_masked) = dlsym(m_dl, "llm_sample_logits_masked_forward");
        if (!m_fn) {
            dlclose(m_dl);
            m_dl = nullptr;
            throw std::runtime_error("Symbol llm_sample_logits_forward not found in: " + backend_so_path);
        }
    }

    LLMSampler(const LLMSampler&) = delete;
    LLMSampler& operator=(const LLMSampler&) = delete;

    ~LLMSampler() {
        if (m_dl) dlclose(m_dl);
    }

    int64_t sample_f32(
        const float* logits,
        int vocab_size,
        const std::vector<int64_t>& history = {},
        const SamplingParams& params = SamplingParams{},
        float uniform_u = 0.0f
    ) const {
        if (!logits || vocab_size <= 0) {
            throw std::invalid_argument("Invalid logits buffer or vocab_size");
        }
        RawTensor t_logits{};
        int l_shape[2] = {1, vocab_size};
        t_logits.data = const_cast<float*>(logits);
        t_logits.shape = l_shape;
        t_logits.ndim = 2;
        t_logits.size = static_cast<size_t>(vocab_size);
        t_logits.dtype = 4;

        RawTensor t_hist{};
        int h_shape[2] = {1, static_cast<int>(history.size())};
        const RawTensor* p_hist = nullptr;
        if (!history.empty()) {
            t_hist.data = const_cast<int64_t*>(history.data());
            t_hist.shape = h_shape;
            t_hist.ndim = 2;
            t_hist.size = history.size();
            t_hist.dtype = 11;
            p_hist = &t_hist;
        }

        RawTensor t_rng{};
        int r_shape[1] = {1};
        float u_val = uniform_u;
        t_rng.data = &u_val;
        t_rng.shape = r_shape;
        t_rng.ndim = 1;
        t_rng.size = 1;
        t_rng.dtype = 4;

        int64_t out_id = 0;
        RawTensor t_out{};
        int o_shape[1] = {1};
        t_out.data = &out_id;
        t_out.shape = o_shape;
        t_out.ndim = 1;
        t_out.size = 1;
        t_out.dtype = 11;

        m_fn(
            &t_logits, p_hist, &t_rng, &t_out,
            params.top_k, params.temperature, params.top_p, params.min_p,
            params.repetition_penalty, params.presence_penalty, params.frequency_penalty
        );
        return out_id;
    }

    int64_t sample_f32_masked(
        const float* logits,
        int vocab_size,
        const std::vector<uint32_t>& bitmask,
        const std::vector<int64_t>& history = {},
        const SamplingParams& params = SamplingParams{},
        float uniform_u = 0.0f
    ) const {
        if (bitmask.empty()) {
            return sample_f32(logits, vocab_size, history, params, uniform_u);
        }
        if (m_fn_masked) {
            RawTensor t_logits{};
            int l_shape[2] = {1, vocab_size};
            t_logits.data = const_cast<float*>(logits);
            t_logits.shape = l_shape;
            t_logits.ndim = 2;
            t_logits.size = static_cast<size_t>(vocab_size);
            t_logits.dtype = 4;

            RawTensor t_hist{};
            int h_shape[2] = {1, static_cast<int>(history.size())};
            const RawTensor* p_hist = nullptr;
            if (!history.empty()) {
                t_hist.data = const_cast<int64_t*>(history.data());
                t_hist.shape = h_shape;
                t_hist.ndim = 2;
                t_hist.size = history.size();
                t_hist.dtype = 11;
                p_hist = &t_hist;
            }

            RawTensor t_rng{};
            int r_shape[1] = {1};
            float u_val = uniform_u;
            t_rng.data = &u_val;
            t_rng.shape = r_shape;
            t_rng.ndim = 1;
            t_rng.size = 1;
            t_rng.dtype = 4;

            int64_t out_id = 0;
            RawTensor t_out{};
            int o_shape[1] = {1};
            t_out.data = &out_id;
            t_out.shape = o_shape;
            t_out.ndim = 1;
            t_out.size = 1;
            t_out.dtype = 11;

            m_fn_masked(
                &t_logits, p_hist, &t_rng,
                bitmask.data(), static_cast<int>(bitmask.size()),
                &t_out,
                params.top_k, params.temperature, params.top_p, params.min_p,
                params.repetition_penalty, params.presence_penalty, params.frequency_penalty
            );
            return out_id;
        }
        std::vector<float> tmp(logits, logits + vocab_size);
        bool any_ok = false;
        size_t max_words = std::min(bitmask.size(), static_cast<size_t>((vocab_size + 31) / 32));
        for (size_t w = 0; w < max_words; ++w) {
            uint32_t word = bitmask[w];
            if (word != 0U) {
                int first_v = static_cast<int>(w * 32U) + std::countr_zero(word);
                if (first_v < vocab_size) {
                    any_ok = true;
                    break;
                }
            }
        }
        if (any_ok) {
            for (int v = 0; v < vocab_size; ++v) {
                size_t w = static_cast<size_t>(v >> 5);
                if (w >= bitmask.size() || ((bitmask[w] >> (v & 31)) & 1U) == 0U) {
                    tmp[static_cast<size_t>(v)] = -1e30f;
                }
            }
        }
        return sample_f32(tmp.data(), vocab_size, history, params, uniform_u);
    }

private:
    struct RawTensor {
        void* data;
        int* shape;
        int ndim;
        size_t size;
        int dtype;
    };

    using SampleFn = void (*)(
        const RawTensor*, const RawTensor*, const RawTensor*, RawTensor*,
        int, float, float, float, float, float, float
    );

    using SampleMaskedFn = void (*)(
        const RawTensor*, const RawTensor*, const RawTensor*,
        const uint32_t*, int, RawTensor*,
        int, float, float, float, float, float, float
    );

    void* m_dl = nullptr;
    SampleFn m_fn = nullptr;
    SampleMaskedFn m_fn_masked = nullptr;
};

class PagedKVPool {
public:
    PagedKVPool(int num_blocks, int kv_heads, int block_size, int head_dim)
        : m_num_blocks(num_blocks),
          m_kv_heads(kv_heads),
          m_block_size(block_size),
          m_head_dim(head_dim),
          m_ref_counts(static_cast<size_t>(num_blocks), 0),
          m_key_pool(static_cast<size_t>(num_blocks) * kv_heads * block_size * head_dim, 0.0f),
          m_val_pool(static_cast<size_t>(num_blocks) * kv_heads * block_size * head_dim, 0.0f) {
        if (num_blocks <= 0 || kv_heads <= 0 || block_size <= 0 || head_dim <= 0) {
            throw std::invalid_argument("Invalid PagedKVPool dimensions");
        }
        m_free_blocks.reserve(static_cast<size_t>(num_blocks));
        for (int b = num_blocks - 1; b >= 0; --b) m_free_blocks.push_back(b);
    }

    int allocate_sequence() {
        int sid = m_next_seq_id++;
        m_seq_tables[sid] = {};
        m_seq_lens[sid] = 0;
        return sid;
    }

    int fork_sequence(int src_seq_id) {
        auto it = m_seq_tables.find(src_seq_id);
        if (it == m_seq_tables.end()) throw std::out_of_range("Unknown sequence id");
        int sid = m_next_seq_id++;
        m_seq_tables[sid] = it->second;
        m_seq_lens[sid] = m_seq_lens[src_seq_id];
        for (int blk : it->second) m_ref_counts[static_cast<size_t>(blk)]++;
        return sid;
    }

    void free_sequence(int seq_id) {
        auto it = m_seq_tables.find(seq_id);
        if (it == m_seq_tables.end()) return;
        for (int blk : it->second) release_block(blk);
        m_seq_tables.erase(it);
        m_seq_lens.erase(seq_id);
    }

    void append_token_kv(int seq_id, const float* k_heads, const float* v_heads) {
        auto it = m_seq_tables.find(seq_id);
        if (it == m_seq_tables.end()) throw std::out_of_range("Unknown sequence id");
        int cur_len = m_seq_lens[seq_id];
        int lb = cur_len / m_block_size;
        int bo = cur_len % m_block_size;
        auto& tbl = it->second;

        if (lb >= static_cast<int>(tbl.size())) {
            tbl.push_back(acquire_block());
        } else if (m_ref_counts[static_cast<size_t>(tbl[static_cast<size_t>(lb)])] > 1) {
            int old_blk = tbl[static_cast<size_t>(lb)];
            int new_blk = acquire_block();
            size_t blk_elems = static_cast<size_t>(m_kv_heads) * m_block_size * m_head_dim;
            std::memcpy(&m_key_pool[static_cast<size_t>(new_blk) * blk_elems], &m_key_pool[static_cast<size_t>(old_blk) * blk_elems], blk_elems * sizeof(float));
            std::memcpy(&m_val_pool[static_cast<size_t>(new_blk) * blk_elems], &m_val_pool[static_cast<size_t>(old_blk) * blk_elems], blk_elems * sizeof(float));
            release_block(old_blk);
            tbl[static_cast<size_t>(lb)] = new_blk;
        }

        int pblk = tbl[static_cast<size_t>(lb)];
        for (int h = 0; h < m_kv_heads; ++h) {
            size_t dst = ((static_cast<size_t>(pblk) * m_kv_heads + h) * m_block_size + bo) * m_head_dim;
            std::memcpy(&m_key_pool[dst], k_heads + static_cast<size_t>(h) * m_head_dim, static_cast<size_t>(m_head_dim) * sizeof(float));
            std::memcpy(&m_val_pool[dst], v_heads + static_cast<size_t>(h) * m_head_dim, static_cast<size_t>(m_head_dim) * sizeof(float));
        }
        m_seq_lens[seq_id] = cur_len + 1;
    }

    int context_len(int seq_id) const { return m_seq_lens.at(seq_id); }
    int free_block_count() const { return static_cast<int>(m_free_blocks.size()); }
    const float* key_cache_data() const { return m_key_pool.data(); }
    const float* value_cache_data() const { return m_val_pool.data(); }
    std::span<const float> key_cache_span() const noexcept { return m_key_pool; }
    std::span<const float> value_cache_span() const noexcept { return m_val_pool; }
    const std::vector<int32_t>& block_table(int seq_id) const { return m_seq_tables.at(seq_id); }
    std::span<const int32_t> block_table_span(int seq_id) const { return m_seq_tables.at(seq_id); }

private:
    int acquire_block() {
        if (m_free_blocks.empty()) throw std::runtime_error("PagedKVPool out of KV blocks");
        int b = m_free_blocks.back();
        m_free_blocks.pop_back();
        m_ref_counts[static_cast<size_t>(b)] = 1;
        return b;
    }

    void release_block(int b) {
        size_t idx = static_cast<size_t>(b);
        if (m_ref_counts[idx] > 0) {
            m_ref_counts[idx]--;
            if (m_ref_counts[idx] == 0) m_free_blocks.push_back(b);
        }
    }

    int m_num_blocks;
    int m_kv_heads;
    int m_block_size;
    int m_head_dim;
    int m_next_seq_id = 1;
    std::vector<int> m_free_blocks;
    std::vector<int> m_ref_counts;
    std::vector<float> m_key_pool;
    std::vector<float> m_val_pool;
    std::unordered_map<int, std::vector<int32_t>> m_seq_tables;
    std::unordered_map<int, int> m_seq_lens;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

class PrefixKVCache {
public:
    PrefixKVCache(int block_tokens = 4, size_t max_entries = 64)
        : m_block_tokens(block_tokens > 0 ? block_tokens : 4),
          m_max_entries(max_entries > 0 ? max_entries : 64) {}

    static uint64_t hash_block(uint64_t parent_h, const int32_t* toks, int count) {
        uint64_t h = parent_h ^ 0xCBF29CE484222325ULL;
        for (int i = 0; i < count; ++i) {
            uint32_t v = static_cast<uint32_t>(toks[i]);
            for (int s = 0; s < 32; s += 8) {
                h ^= static_cast<uint64_t>((v >> s) & 0xFFU);
                h *= 0x100000001B3ULL;
            }
        }
        return h;
    }

    int lookup_longest_hybrid(
        const std::vector<int32_t>& tokens,
        int leave_tail,
        std::vector<uint8_t>& out_kv_blob,
        std::vector<uint8_t>& out_rec_blob,
        bool require_rec = false
    ) {
        int cap = static_cast<int>(tokens.size()) - (leave_tail > 0 ? leave_tail : 0);
        if (cap < m_block_tokens) {
            m_misses++;
            return 0;
        }
        int n_full = cap / m_block_tokens;
        uint64_t h = 0;
        int best_len = 0;
        const Entry* best_ent = nullptr;
        for (int bi = 0; bi < n_full; ++bi) {
            int s = bi * m_block_tokens;
            int e = s + m_block_tokens;
            h = hash_block(h, tokens.data() + s, m_block_tokens);
            auto it = m_map.find(h);
            if (it == m_map.end() || static_cast<int>(it->second->prefix.size()) != e) break;
            if (std::memcmp(it->second->prefix.data(), tokens.data(), static_cast<size_t>(e) * sizeof(int32_t)) != 0) break;
            if (require_rec && it->second->rec_blob.empty()) break;
            m_lru.splice(m_lru.begin(), m_lru, it->second);
            best_len = e;
            best_ent = &(*it->second);
        }
        if (best_len > 0 && best_ent) {
            out_kv_blob = best_ent->blob;
            out_rec_blob = best_ent->rec_blob;
            m_hits++;
        } else {
            m_misses++;
        }
        return best_len;
    }

    int lookup_longest(const std::vector<int32_t>& tokens, int leave_tail, std::vector<uint8_t>& out_blob) {
        std::vector<uint8_t> rec_unused;
        return lookup_longest_hybrid(tokens, leave_tail, out_blob, rec_unused, false);
    }

    bool store_boundary_entry(
        const std::vector<int32_t>& prefix_toks,
        std::vector<uint8_t> kv_blob,
        std::vector<uint8_t> rec_blob = {}
    ) {
        int e = static_cast<int>(prefix_toks.size());
        if (e <= 0 || (e % m_block_tokens) != 0) return false;
        int n_full = e / m_block_tokens;
        uint64_t h = 0;
        for (int bi = 0; bi < n_full; ++bi) {
            h = hash_block(h, prefix_toks.data() + bi * m_block_tokens, m_block_tokens);
        }
        auto it = m_map.find(h);
        if (it != m_map.end()) {
            m_lru.erase(it->second);
            m_map.erase(it);
        }
        Entry ent;
        ent.key = h;
        ent.prefix = prefix_toks;
        ent.blob = std::move(kv_blob);
        ent.rec_blob = std::move(rec_blob);
        m_lru.push_front(std::move(ent));
        m_map[h] = m_lru.begin();
        while (m_lru.size() > m_max_entries) {
            uint64_t old_k = m_lru.back().key;
            m_map.erase(old_k);
            m_lru.pop_back();
        }
        return true;
    }

    int store_prefixes(const Session& sess, const std::vector<int32_t>& tokens) {
        bool has_kv = sess.kv_bytes_per_token() > 0;
        bool has_rec = sess.recurrent_state_bytes() > 0;
        if (!has_kv && !has_rec) return 0;
        int avail = static_cast<int>(tokens.size());
        int cur_kv = sess.state_seq_len();
        if (cur_kv < avail) avail = cur_kv;
        int n_full = avail / m_block_tokens;
        uint64_t h = 0;
        int added = 0;
        for (int bi = 0; bi < n_full; ++bi) {
            int s = bi * m_block_tokens;
            int e = s + m_block_tokens;
            h = hash_block(h, tokens.data() + s, m_block_tokens);
            if (has_rec && e != cur_kv) continue;
            auto it = m_map.find(h);
            if (it != m_map.end() && static_cast<int>(it->second->prefix.size()) == e &&
                std::memcmp(it->second->prefix.data(), tokens.data(), static_cast<size_t>(e) * sizeof(int32_t)) == 0 &&
                (!has_rec || !it->second->rec_blob.empty())) {
                m_lru.splice(m_lru.begin(), m_lru, it->second);
                continue;
            }
            if (it != m_map.end()) {
                m_lru.erase(it->second);
                m_map.erase(it);
            }
            Entry ent;
            ent.key = h;
            ent.prefix.assign(tokens.begin(), tokens.begin() + e);
            ent.blob = has_kv ? sess.export_kv_prefix(e) : std::vector<uint8_t>{};
            ent.rec_blob = has_rec ? sess.export_recurrent_state() : std::vector<uint8_t>{};
            m_lru.push_front(std::move(ent));
            m_map[h] = m_lru.begin();
            added++;
            while (m_lru.size() > m_max_entries) {
                uint64_t old_k = m_lru.back().key;
                m_map.erase(old_k);
                m_lru.pop_back();
            }
        }
        return added;
    }

    void clear() {
        m_lru.clear();
        m_map.clear();
    }

    size_t size() const { return m_lru.size(); }
    int block_tokens() const { return m_block_tokens; }
    size_t hits() const { return m_hits; }
    size_t misses() const { return m_misses; }

private:
    struct Entry {
        uint64_t key = 0;
        std::vector<int32_t> prefix;
        std::vector<uint8_t> blob;
        std::vector<uint8_t> rec_blob;
    };
    int m_block_tokens;
    size_t m_max_entries;
    size_t m_hits = 0;
    size_t m_misses = 0;
    std::list<Entry> m_lru;
    std::unordered_map<uint64_t, typename std::list<Entry>::iterator> m_map;
};

enum class ChatTemplateKind {
    Auto = 0,
    ChatML = 1,
    Llama3 = 2,
    Raw = 3
};

struct GenerationStats {
    int prefill_tokens = 0;
    int generated_tokens = 0;
    int active_kv_seq_len = 0;
    double ttft_ms = 0.0;
    double decode_total_ms = 0.0;
    double decode_tok_per_sec = 0.0;
    bool is_mmapped = false;
    bool is_cuda = false;
    bool uma_zero_copy = false;
    bool uma_session_pool = false;
    bool uma_ro_fallback = false;
    bool kv_inplace = false;
    size_t uma_zero_copy_hits = 0;
    int prefill_chunks = 1;
    int forward_passes = 0;
    int spec_drafted_tokens = 0;
    int spec_accepted_tokens = 0;
    int spec_rollbacks = 0;
    int kv_evictions = 0;
    int cuda_graph_launches = 0;
    bool grammar_constrained = false;
    int prefix_cache_hit_tokens = 0;
    bool draft_model_enabled = false;
    bool mtp_enabled = false;
    std::string stop_reason;
};

inline std::string decode_utf8_stream_chunk(const std::string& raw, size_t& cursor, bool final_flush) {
    std::string out;
    size_t n = raw.size();
    size_t i = cursor;
    auto is_cont = [](uint8_t c) -> bool { return (c & 0xC0U) == 0x80U; };
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(raw[i]);
        if (b0 < 0x80U) {
            out.push_back(static_cast<char>(b0));
            i += 1;
            continue;
        }
        if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (i + 1 >= n) {
                if (!final_flush) break;
                out.append("\xEF\xBF\xBD", 3);
                i += 1;
                continue;
            }
            uint8_t b1 = static_cast<uint8_t>(raw[i + 1]);
            if (is_cont(b1)) {
                out.append(raw, i, 2);
                i += 2;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                i += 1;
            }
            continue;
        }
        if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (i + 1 < n) {
                uint8_t b1 = static_cast<uint8_t>(raw[i + 1]);
                if (!is_cont(b1) || (b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 >= 0xA0U)) {
                    out.append("\xEF\xBF\xBD", 3);
                    i += 1;
                    continue;
                }
            }
            if (i + 2 >= n) {
                if (!final_flush) break;
                out.append("\xEF\xBF\xBD", 3);
                i += 1;
                continue;
            }
            uint8_t b2 = static_cast<uint8_t>(raw[i + 2]);
            if (is_cont(b2)) {
                out.append(raw, i, 3);
                i += 3;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                i += 1;
            }
            continue;
        }
        if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (i + 1 < n) {
                uint8_t b1 = static_cast<uint8_t>(raw[i + 1]);
                if (!is_cont(b1) || (b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 >= 0x90U)) {
                    out.append("\xEF\xBF\xBD", 3);
                    i += 1;
                    continue;
                }
            }
            if (i + 2 < n && !is_cont(static_cast<uint8_t>(raw[i + 2]))) {
                out.append("\xEF\xBF\xBD", 3);
                i += 1;
                continue;
            }
            if (i + 3 >= n) {
                if (!final_flush) break;
                out.append("\xEF\xBF\xBD", 3);
                i += 1;
                continue;
            }
            if (is_cont(static_cast<uint8_t>(raw[i + 3]))) {
                out.append(raw, i, 4);
                i += 4;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                i += 1;
            }
            continue;
        }
        out.append("\xEF\xBF\xBD", 3);
        i += 1;
    }
    cursor = i;
    return out;
}

class StreamingChatEngine {
public:
    StreamingChatEngine(
        const std::string& plan_path,
        const std::string& otbpe_path,
        const std::string& backend_so_path,
        ChatTemplateKind tmpl = ChatTemplateKind::Auto,
        bool enable_uma = false,
        uint64_t rng_seed = 0x20261211ULL,
        const std::string& trt_shim_path = "",
        const std::string& trt_plugin_path = ""
    )
        : m_session(plan_path, backend_so_path, enable_uma, trt_shim_path, trt_plugin_path),
          m_tokenizer(otbpe_path, backend_so_path),
          m_sampler(backend_so_path),
          m_backend_so_path(backend_so_path),
          m_rng_state(rng_seed ? rng_seed : 0x9E3779B97F4A7C15ULL) {
        if (m_session.num_inputs() != 1 || m_session.num_outputs() < 1 || m_session.num_outputs() > 2) {
            throw std::runtime_error("StreamingChatEngine expects a 1-input (input_ids) / 1- or 2-output stateful .otplan");
        }
        TensorInfo in_info = m_session.input_info(0);
        TensorInfo out_info = m_session.output_info(0);
        if (in_info.shape.size() != 2 || out_info.shape.size() != 3) {
            throw std::runtime_error("Expected input_ids [B, max_S] and logits [B, out_S, V]");
        }
        m_max_seq_len = in_info.shape[1];
        m_max_out_seq = out_info.shape[1] > 0 ? out_info.shape[1] : 1;
        m_model_vocab_size = out_info.shape[2];
        m_has_hidden = (m_session.num_outputs() >= 2);
        if (m_has_hidden) {
            TensorInfo hid_info = m_session.output_info(1);
            m_hidden_size = hid_info.shape.back();
            m_host_hid_buf.resize(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_hidden_size), 0.0f);
        }

        size_t in_cap = static_cast<size_t>(m_max_seq_len) * sizeof(int64_t);
        size_t out_cap = static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_model_vocab_size) * sizeof(float);

        if (m_session.is_cuda() && m_session.uma_zero_copy_enabled()) {
            m_uma_in_ptr = static_cast<int64_t*>(m_session.alloc_uma_buffer(in_cap));
            m_uma_out_ptr = static_cast<float*>(m_session.alloc_uma_buffer(out_cap));
        }
        if (!m_uma_in_ptr) m_host_in_buf.resize(static_cast<size_t>(m_max_seq_len), 0);
        if (!m_uma_out_ptr) m_host_out_buf.resize(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_model_vocab_size), 0.0f);

        m_template = (tmpl == ChatTemplateKind::Auto) ? detect_template() : tmpl;
        init_stop_tokens();
    }

    ~StreamingChatEngine() {
        if (m_uma_in_ptr) m_session.free_uma_buffer(m_uma_in_ptr);
        if (m_uma_out_ptr) m_session.free_uma_buffer(m_uma_out_ptr);
    }

    StreamingChatEngine(const StreamingChatEngine&) = delete;
    StreamingChatEngine& operator=(const StreamingChatEngine&) = delete;

    void set_system_prompt(const std::string& sys_prompt) {
        reset();
        m_system_prompt = sys_prompt;
    }

    void set_prefill_chunk_size(int chunk_sz) {
        m_prefill_chunk_size = chunk_sz > 0 ? chunk_sz : 0;
    }

    void set_speculative_ngram(int draft_k, int ngram_max = 3) {
        m_spec_draft_k = draft_k > 0 ? draft_k : 0;
        m_spec_ngram_max = ngram_max >= 1 ? ngram_max : 3;
    }

    void set_sliding_kv_window(int sink_tokens, int keep_recent) {
        m_sink_tokens = sink_tokens >= 0 ? sink_tokens : 0;
        m_sliding_keep_recent = keep_recent > 0 ? keep_recent : 0;
    }

    void add_stop_token_id(int32_t tok_id) {
        if (tok_id >= 0) m_stop_ids.insert(tok_id);
    }

    void set_json_mode(bool enable) {
        if (!enable) {
            m_grammar.reset();
            return;
        }
        m_grammar = std::make_unique<JsonConstraint>(
            JsonConstraint::from_json_mode(m_tokenizer, m_model_vocab_size, m_stop_ids)
        );
    }

    void set_json_schema(const std::string& schema_json) {
        if (schema_json.empty()) {
            m_grammar.reset();
            return;
        }
        m_grammar = std::make_unique<JsonConstraint>(
            JsonConstraint::from_schema(schema_json, m_tokenizer, m_model_vocab_size, m_stop_ids)
        );
    }

    void clear_grammar() {
        m_grammar.reset();
    }

    bool has_grammar_constraint() const { return m_grammar != nullptr; }

    void enable_prefix_cache(int block_tokens = 4, size_t max_entries = 64) {
        m_prefix_cache = std::make_unique<PrefixKVCache>(block_tokens, max_entries);
        m_mtp_cache.clear();
        m_mtp_lru.clear();
        m_mtp_cache_max = max_entries > 0 ? max_entries : 64;
    }

    bool has_prefix_cache() const { return m_prefix_cache != nullptr; }

    void enable_mtp_model(
        const std::string& mtp_plan_path,
        const std::string& mtp_backend_so = "",
        int spec_k = 1
    ) {
        if (!m_has_hidden) {
            throw std::runtime_error("Native MTP requires backbone .otplan exported with pre_norm_hidden output");
        }
        std::string b_so = mtp_backend_so.empty() ? m_backend_so_path : mtp_backend_so;
        m_mtp_session = std::make_unique<Session>(mtp_plan_path, b_so, m_session.uma_zero_copy_enabled());
        if (m_mtp_session->num_inputs() != 2 || m_mtp_session->num_outputs() < 1) {
            throw std::runtime_error("MTP .otplan must have 2 inputs (token_ids, pre_norm_hidden) and >= 1 output");
        }
        TensorInfo mi0 = m_mtp_session->input_info(0);
        TensorInfo mo0 = m_mtp_session->output_info(0);
        m_mtp_max_seq = (mi0.shape.size() >= 2) ? mi0.shape[1] : m_max_seq_len;
        int mos = (mo0.shape.size() >= 2 && mo0.shape[1] > 0) ? mo0.shape[1] : m_mtp_max_seq;
        m_mtp_vocab_size = mo0.shape.back();
        m_mtp_has_hidden = (m_mtp_session->num_outputs() >= 2);
        m_mtp_out_buf.resize(static_cast<size_t>(mos) * static_cast<size_t>(m_mtp_vocab_size), 0.0f);
        if (m_mtp_has_hidden) {
            m_mtp_hid_buf.resize(static_cast<size_t>(mos) * static_cast<size_t>(m_hidden_size), 0.0f);
        }
        m_last_backbone_h.assign(static_cast<size_t>(m_hidden_size), 0.0f);
        m_has_last_backbone_h = false;
        m_mtp_spec_k = spec_k > 0 ? spec_k : 1;
    }

    bool has_mtp_model() const noexcept { return m_mtp_session != nullptr; }

    void save_kv_snapshot(const std::string& path) const {
        std::vector<int32_t> toks;
        toks.reserve(m_history_ids.size());
        for (int64_t v : m_history_ids) toks.push_back(static_cast<int32_t>(v));
        int cur_kv = m_session.state_seq_len();
        if (static_cast<int>(toks.size()) > cur_kv) toks.resize(static_cast<size_t>(cur_kv));
        m_session.save_kv_snapshot_file(path, toks);
    }

    std::vector<int32_t> load_kv_snapshot(const std::string& path) {
        reset();
        std::vector<int32_t> toks = m_session.load_kv_snapshot_file(path);
        for (int32_t t : toks) m_history_ids.push_back(static_cast<int64_t>(t));
        if (m_draft_session && !toks.empty()) {
            m_draft_session->reset_state();
            std::vector<int64_t> d_in(toks.size(), 0);
            for (size_t i = 0; i < toks.size(); ++i) d_in[i] = static_cast<int64_t>(toks[i]) % m_draft_vocab_size;
            int d_cap = m_draft_max_seq > 1 ? (m_draft_max_seq - 1) : 1;
            for (size_t p = 0; p < d_in.size(); p += static_cast<size_t>(d_cap)) {
                int cl = static_cast<int>(std::min<size_t>(static_cast<size_t>(d_cap), d_in.size() - p));
                run_draft_step(d_in.data() + p, cl);
            }
        }
        return toks;
    }

    void enable_draft_model(
        const std::string& draft_plan_path,
        const std::string& draft_backend_so = "",
        int draft_k = 4
    ) {
        std::string b_so = draft_backend_so.empty() ? m_backend_so_path : draft_backend_so;
        m_draft_session = std::make_unique<Session>(draft_plan_path, b_so, false);
        if (m_draft_session->num_inputs() != 1 || m_draft_session->num_outputs() != 1) {
            throw std::runtime_error("Draft .otplan must have 1 input (input_ids) and 1 output (logits)");
        }
        TensorInfo di = m_draft_session->input_info(0);
        TensorInfo do_info = m_draft_session->output_info(0);
        if (di.shape.size() != 2 || do_info.shape.size() != 3) {
            throw std::runtime_error("Draft .otplan must have 2D input_ids and 3D logits");
        }
        m_draft_max_seq = di.shape[1];
        int d_out_s = do_info.shape[1] > 0 ? do_info.shape[1] : 1;
        m_draft_vocab_size = do_info.shape[2];
        m_draft_out_buf.resize(static_cast<size_t>(d_out_s) * static_cast<size_t>(m_draft_vocab_size), 0.0f);
        if (draft_k > 0) m_spec_draft_k = draft_k;
        else if (m_spec_draft_k <= 0) m_spec_draft_k = 4;
    }

    bool has_draft_model() const { return m_draft_session != nullptr; }

    std::string format_messages(const std::vector<ChatMessage>& messages) const {
        if (m_template == ChatTemplateKind::ChatML) {
            std::string s;
            for (const auto& m : messages) {
                std::string r = m.role.empty() ? "user" : m.role;
                s += "<|im_start|>" + r + "\n" + m.content + "<|im_end|>\n";
            }
            s += "<|im_start|>assistant\n";
            return s;
        }
        if (m_template == ChatTemplateKind::Llama3) {
            std::string s = "<|begin_of_text|>";
            for (const auto& m : messages) {
                std::string r = m.role.empty() ? "user" : m.role;
                s += "<|start_header_id|>" + r + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            }
            s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            return s;
        }
        std::string s;
        for (size_t i = 0; i < messages.size(); ++i) {
            if (i > 0) s.push_back('\n');
            s += messages[i].content;
        }
        return s;
    }

    std::string complete_messages(
        const std::vector<ChatMessage>& messages,
        int max_new_tokens,
        const SamplingParams& sampling,
        const std::function<void(const std::string&)>& on_chunk = nullptr,
        GenerationStats* out_stats = nullptr
    ) {
        reset();
        std::string prompt = format_messages(messages);
        bool add_bos = (m_template == ChatTemplateKind::Raw && m_tokenizer.bos_id() >= 0);
        std::vector<int32_t> prompt_ids = m_tokenizer.encode(prompt, add_bos, false);
        if (prompt_ids.empty()) prompt_ids.push_back(0);
        return generate_from_token_delta(prompt_ids, max_new_tokens, sampling, on_chunk, out_stats);
    }

    void reset() {
        m_session.reset_state();
        if (m_draft_session) m_draft_session->reset_state();
        if (m_mtp_session) m_mtp_session->reset_state();
        m_has_last_backbone_h = false;
        m_history_ids.clear();
        m_turns_completed = 0;
        m_total_evictions = 0;
    }

    int max_seq_len() const { return m_max_seq_len; }
    int max_out_seq() const { return m_max_out_seq; }
    int model_vocab_size() const { return m_model_vocab_size; }
    int kv_seq_len() const { return m_session.state_seq_len(); }
    ChatTemplateKind active_template() const { return m_template; }
    const Session& session() const { return m_session; }

    void attach_lora_file(const std::string& lora_path, float scale_mult = 1.0f) {
        m_active_lora = std::make_unique<LoraAdapter>(lora_path, m_backend_so_path);
        m_session.attach_lora(*m_active_lora, scale_mult);
    }

    void detach_lora() {
        m_session.detach_lora();
        m_active_lora.reset();
    }

    int active_lora_entries() const {
        return m_session.active_lora_entries();
    }
    const BPETokenizer& tokenizer() const { return m_tokenizer; }

    std::string format_turn_delta(const std::string& user_message) const {
        if (m_template == ChatTemplateKind::ChatML) {
            std::string s;
            if (m_turns_completed == 0 && !m_system_prompt.empty()) {
                s += "<|im_start|>system\n" + m_system_prompt + "<|im_end|>\n";
            } else if (m_turns_completed > 0) {
                s += "<|im_end|>\n";
            }
            s += "<|im_start|>user\n" + user_message + "<|im_end|>\n<|im_start|>assistant\n";
            return s;
        }
        if (m_template == ChatTemplateKind::Llama3) {
            std::string s;
            if (m_turns_completed == 0) {
                s += "<|begin_of_text|>";
                if (!m_system_prompt.empty()) {
                    s += "<|start_header_id|>system<|end_header_id|>\n\n" + m_system_prompt + "<|eot_id|>";
                }
            } else {
                s += "<|eot_id|>";
            }
            s += "<|start_header_id|>user<|end_header_id|>\n\n" + user_message +
                 "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
            return s;
        }
        return user_message;
    }

    std::string chat_stream(
        const std::string& user_message,
        int max_new_tokens,
        const SamplingParams& sampling,
        const std::function<void(const std::string&)>& on_chunk = nullptr,
        GenerationStats* out_stats = nullptr
    ) {
        std::string formatted = format_turn_delta(user_message);
        bool add_bos = (m_template == ChatTemplateKind::Raw && m_turns_completed == 0 && m_tokenizer.bos_id() >= 0);
        std::vector<int32_t> prompt_ids = m_tokenizer.encode(formatted, add_bos, false);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(0);
        }
        std::string reply = generate_from_token_delta(prompt_ids, max_new_tokens, sampling, on_chunk, out_stats);
        m_turns_completed++;
        return reply;
    }

    std::string generate_from_token_delta(
        const std::vector<int32_t>& delta_ids,
        int max_new_tokens,
        const SamplingParams& sampling,
        const std::function<void(const std::string&)>& on_chunk = nullptr,
        GenerationStats* out_stats = nullptr
    ) {
        if (delta_ids.empty()) return {};
        int n_prefill = static_cast<int>(delta_ids.size());

        if (m_session.state_seq_len() < static_cast<int>(m_history_ids.size()) && m_sliding_keep_recent <= 0) {
            int gap = static_cast<int>(m_history_ids.size()) - m_session.state_seq_len();
            int64_t* in_tmp = m_uma_in_ptr ? m_uma_in_ptr : m_host_in_buf.data();
            float* out_tmp = m_uma_out_ptr ? m_uma_out_ptr : m_host_out_buf.data();
            size_t start_idx = m_history_ids.size() - static_cast<size_t>(gap);
            for (int gi = 0; gi < gap; ++gi) {
                in_tmp[gi] = m_history_ids[start_idx + static_cast<size_t>(gi)];
            }
            int g_os = run_step(in_tmp, gap, out_tmp);
            if (m_mtp_session && m_has_hidden) {
                if (m_has_last_backbone_h && m_mtp_session->state_seq_len() + gap <= m_mtp_max_seq) {
                    std::vector<float> m_h(static_cast<size_t>(gap) * static_cast<size_t>(m_hidden_size), 0.0f);
                    std::memcpy(m_h.data(), m_last_backbone_h.data(), static_cast<size_t>(m_hidden_size) * sizeof(float));
                    if (gap > 1) {
                        std::memcpy(
                            m_h.data() + static_cast<size_t>(m_hidden_size),
                            m_host_hid_buf.data(),
                            static_cast<size_t>(gap - 1) * static_cast<size_t>(m_hidden_size) * sizeof(float)
                        );
                    }
                    run_mtp_step(in_tmp, m_h.data(), gap);
                }
                std::memcpy(
                    m_last_backbone_h.data(),
                    m_host_hid_buf.data() + static_cast<size_t>(g_os - 1) * static_cast<size_t>(m_hidden_size),
                    static_cast<size_t>(m_hidden_size) * sizeof(float)
                );
                m_has_last_backbone_h = true;
            }
        }

        if (m_sliding_keep_recent <= 0 && m_session.state_seq_len() + n_prefill >= m_max_seq_len) {
            throw std::runtime_error("Prompt tokens exceed .otplan max_seq_len KV capacity; enable sliding window or call reset()");
        }

        int64_t* in_ptr = m_uma_in_ptr ? m_uma_in_ptr : m_host_in_buf.data();
        float* out_ptr = m_uma_out_ptr ? m_uma_out_ptr : m_host_out_buf.data();
        int evictions_this_call = 0;

        auto ensure_headroom = [&](int needed_tokens) -> bool {
            int cur_kv = m_session.state_seq_len();
            if (cur_kv + needed_tokens <= m_max_seq_len) return true;
            if (m_sliding_keep_recent <= 0) return false;
            int max_keep = m_max_seq_len - m_sink_tokens - needed_tokens;
            if (max_keep <= 0) return false;
            int keep_w = (m_sliding_keep_recent < max_keep) ? m_sliding_keep_recent : max_keep;
            m_session.evict_kv_window(m_sink_tokens, keep_w);
            evictions_this_call++;
            m_total_evictions++;
            return m_session.state_seq_len() + needed_tokens <= m_max_seq_len;
        };

        auto t_start = std::chrono::steady_clock::now();
        int eff_chunk = (m_prefill_chunk_size > 0 && m_prefill_chunk_size < m_max_seq_len)
                            ? m_prefill_chunk_size
                            : (m_max_seq_len > 1 ? (m_max_seq_len - 1) : 1);
        if (m_sliding_keep_recent > 0) {
            int max_step_cap = m_max_seq_len - m_sink_tokens - 1;
            if (max_step_cap >= 1 && eff_chunk > max_step_cap) eff_chunk = max_step_cap;
        }

        int prefill_chunks = 0;
        int forward_passes = 0;
        int last_out_seq = 1;
        int prefix_hit_tokens = 0;
        int prefill_start = 0;

        std::vector<int32_t> norm_delta(static_cast<size_t>(n_prefill), 0);
        for (int i = 0; i < n_prefill; ++i) {
            int64_t tid = static_cast<int64_t>(delta_ids[static_cast<size_t>(i)]) % m_model_vocab_size;
            if (tid < 0) tid = 0;
            norm_delta[static_cast<size_t>(i)] = static_cast<int32_t>(tid);
        }

        const bool has_bb_kv = m_session.kv_bytes_per_token() > 0;
        const bool has_bb_rec = m_session.recurrent_state_bytes() > 0;
        const bool use_native_mtp = (m_mtp_session != nullptr) && (m_mtp_spec_k >= 1) && (m_sliding_keep_recent <= 0);
        const bool has_mtp_kv = (m_mtp_session != nullptr) ? (m_mtp_session->kv_bytes_per_token() > 0) : false;
        const bool has_mtp_rec = (m_mtp_session != nullptr) ? (m_mtp_session->recurrent_state_bytes() > 0) : false;

        if (m_prefix_cache && m_session.state_seq_len() == 0 && (has_bb_kv || has_bb_rec)) {
            int bt = m_prefix_cache->block_tokens();
            std::vector<uint8_t> cached_kv;
            std::vector<uint8_t> cached_rec;
            int hit = m_prefix_cache->lookup_longest_hybrid(norm_delta, 1, cached_kv, cached_rec, has_bb_rec);
            const MtpBoundaryEntry* mtp_hit = nullptr;
            if (hit > 0 && use_native_mtp) {
                int n_blks = hit / bt;
                uint64_t h_m = 0;
                int best_m = 0;
                for (int bi = 0; bi < n_blks; ++bi) {
                    h_m = PrefixKVCache::hash_block(h_m, norm_delta.data() + bi * bt, bt);
                    auto it = m_mtp_cache.find(h_m);
                    if (it == m_mtp_cache.end() || static_cast<int>(it->second->prefix.size()) != (bi + 1) * bt ||
                        std::memcmp(it->second->prefix.data(), norm_delta.data(), static_cast<size_t>((bi + 1) * bt) * sizeof(int32_t)) != 0) {
                        break;
                    }
                    m_mtp_lru.splice(m_mtp_lru.begin(), m_mtp_lru, it->second);
                    best_m = (bi + 1) * bt;
                    mtp_hit = &(*it->second);
                }
                if (best_m < hit) {
                    if (best_m > 0) {
                        std::vector<int32_t> sub_p(norm_delta.begin(), norm_delta.begin() + best_m + 1);
                        hit = m_prefix_cache->lookup_longest_hybrid(sub_p, 1, cached_kv, cached_rec, has_bb_rec);
                    } else {
                        hit = 0;
                    }
                }
            }

            if (hit > 0 && (!has_bb_kv || !cached_kv.empty()) && (!has_bb_rec || !cached_rec.empty())) {
                if (has_bb_kv) {
                    m_session.import_kv_prefix(hit, cached_kv.data(), cached_kv.size());
                } else {
                    m_session.reset_state();
                    m_session.set_state_seq_len(hit);
                }
                if (has_bb_rec) {
                    m_session.import_recurrent_state(std::span<const uint8_t>(cached_rec));
                }
                if (use_native_mtp && mtp_hit != nullptr) {
                    if (has_mtp_kv && mtp_hit->mtp_seq > 0) {
                        m_mtp_session->import_kv_prefix(mtp_hit->mtp_seq, std::span<const uint8_t>(mtp_hit->mtp_kv));
                    } else {
                        m_mtp_session->reset_state();
                        m_mtp_session->set_state_seq_len(mtp_hit->mtp_seq);
                    }
                    if (has_mtp_rec && !mtp_hit->mtp_rec.empty()) {
                        m_mtp_session->import_recurrent_state(std::span<const uint8_t>(mtp_hit->mtp_rec));
                    }
                    m_last_backbone_h = mtp_hit->boundary_h;
                    m_has_last_backbone_h = true;
                }
                for (int i = 0; i < hit; ++i) {
                    m_history_ids.push_back(static_cast<int64_t>(norm_delta[static_cast<size_t>(i)]));
                }
                prefix_hit_tokens = hit;
                prefill_start = hit;
            }
        }

        const bool step_boundary_blocks = m_prefix_cache && m_total_evictions == 0 &&
            (static_cast<int>(m_history_ids.size()) == prefill_start) && (has_bb_rec || use_native_mtp);

        if (step_boundary_blocks) {
            int bt = m_prefix_cache->block_tokens();
            int n_full = n_prefill / bt;
            uint64_t h_chain = 0;
            int cur = prefill_start;
            for (int bi = 0; bi < n_full; ++bi) {
                int end_pos = (bi + 1) * bt;
                h_chain = PrefixKVCache::hash_block(h_chain, norm_delta.data() + bi * bt, bt);
                if (end_pos <= cur) continue;
                int seg_len = end_pos - cur;
                if (!ensure_headroom(seg_len)) {
                    throw std::runtime_error("Unable to free enough KV headroom for prefill block");
                }
                for (int i = 0; i < seg_len; ++i) {
                    int64_t tid = static_cast<int64_t>(norm_delta[static_cast<size_t>(cur + i)]);
                    in_ptr[i] = tid;
                    m_history_ids.push_back(tid);
                }
                last_out_seq = run_step(in_ptr, seg_len, out_ptr);
                prefill_chunks++;
                forward_passes++;

                if (use_native_mtp && m_has_hidden) {
                    if (cur == 0) {
                        if (seg_len > 1 && m_mtp_session->state_seq_len() + seg_len - 1 <= m_mtp_max_seq) {
                            run_mtp_step(in_ptr + 1, m_host_hid_buf.data(), seg_len - 1);
                        }
                    } else if (m_has_last_backbone_h && m_mtp_session->state_seq_len() + seg_len <= m_mtp_max_seq) {
                        std::vector<float> m_h(static_cast<size_t>(seg_len) * static_cast<size_t>(m_hidden_size), 0.0f);
                        std::memcpy(m_h.data(), m_last_backbone_h.data(), static_cast<size_t>(m_hidden_size) * sizeof(float));
                        if (seg_len > 1) {
                            std::memcpy(
                                m_h.data() + static_cast<size_t>(m_hidden_size),
                                m_host_hid_buf.data(),
                                static_cast<size_t>(seg_len - 1) * static_cast<size_t>(m_hidden_size) * sizeof(float)
                            );
                        }
                        run_mtp_step(in_ptr, m_h.data(), seg_len);
                    }
                    std::memcpy(
                        m_last_backbone_h.data(),
                        m_host_hid_buf.data() + static_cast<size_t>(seg_len - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    m_has_last_backbone_h = true;

                    int m_seq = m_mtp_session->state_seq_len();
                    std::vector<uint8_t> m_kv_b = (has_mtp_kv && m_seq > 0) ? m_mtp_session->export_kv_prefix(m_seq) : std::vector<uint8_t>{};
                    std::vector<uint8_t> m_rec_b = has_mtp_rec ? m_mtp_session->export_recurrent_state() : std::vector<uint8_t>{};
                    store_mtp_boundary(
                        h_chain,
                        std::vector<int32_t>(norm_delta.begin(), norm_delta.begin() + end_pos),
                        m_seq,
                        std::move(m_kv_b),
                        std::move(m_rec_b),
                        m_last_backbone_h
                    );
                }

                std::vector<uint8_t> b_kv = has_bb_kv ? m_session.export_kv_prefix(end_pos) : std::vector<uint8_t>{};
                std::vector<uint8_t> b_rec = has_bb_rec ? m_session.export_recurrent_state() : std::vector<uint8_t>{};
                m_prefix_cache->store_boundary_entry(
                    std::vector<int32_t>(norm_delta.begin(), norm_delta.begin() + end_pos),
                    std::move(b_kv),
                    std::move(b_rec)
                );
                cur = end_pos;
            }
            for (int p0 = cur; p0 < n_prefill; p0 += eff_chunk) {
                int clen = (p0 + eff_chunk <= n_prefill) ? eff_chunk : (n_prefill - p0);
                if (!ensure_headroom(clen)) {
                    throw std::runtime_error("Unable to free enough KV headroom for prefill tail");
                }
                for (int i = 0; i < clen; ++i) {
                    int64_t tid = static_cast<int64_t>(norm_delta[static_cast<size_t>(p0 + i)]);
                    in_ptr[i] = tid;
                    m_history_ids.push_back(tid);
                }
                last_out_seq = run_step(in_ptr, clen, out_ptr);
                prefill_chunks++;
                forward_passes++;
                if (use_native_mtp && m_has_hidden) {
                    if (p0 == 0) {
                        if (clen > 1 && m_mtp_session->state_seq_len() + clen - 1 <= m_mtp_max_seq) {
                            run_mtp_step(in_ptr + 1, m_host_hid_buf.data(), clen - 1);
                        }
                    } else if (m_has_last_backbone_h && m_mtp_session->state_seq_len() + clen <= m_mtp_max_seq) {
                        std::vector<float> m_h(static_cast<size_t>(clen) * static_cast<size_t>(m_hidden_size), 0.0f);
                        std::memcpy(m_h.data(), m_last_backbone_h.data(), static_cast<size_t>(m_hidden_size) * sizeof(float));
                        if (clen > 1) {
                            std::memcpy(
                                m_h.data() + static_cast<size_t>(m_hidden_size),
                                m_host_hid_buf.data(),
                                static_cast<size_t>(clen - 1) * static_cast<size_t>(m_hidden_size) * sizeof(float)
                            );
                        }
                        run_mtp_step(in_ptr, m_h.data(), clen);
                    }
                    std::memcpy(
                        m_last_backbone_h.data(),
                        m_host_hid_buf.data() + static_cast<size_t>(clen - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    m_has_last_backbone_h = true;
                }
            }
        } else {
            for (int p0 = prefill_start; p0 < n_prefill; p0 += eff_chunk) {
                int clen = (p0 + eff_chunk <= n_prefill) ? eff_chunk : (n_prefill - p0);
                if (!ensure_headroom(clen)) {
                    throw std::runtime_error("Unable to free enough KV headroom for prefill chunk");
                }
                int pre_step_seq = m_session.state_seq_len();
                for (int i = 0; i < clen; ++i) {
                    int64_t tid = static_cast<int64_t>(norm_delta[static_cast<size_t>(p0 + i)]);
                    in_ptr[i] = tid;
                    m_history_ids.push_back(tid);
                }
                last_out_seq = run_step(in_ptr, clen, out_ptr);
                prefill_chunks++;
                forward_passes++;
                if (use_native_mtp && m_has_hidden) {
                    if (pre_step_seq == 0) {
                        if (clen > 1 && m_mtp_session->state_seq_len() + clen - 1 <= m_mtp_max_seq) {
                            run_mtp_step(in_ptr + 1, m_host_hid_buf.data(), clen - 1);
                        }
                    } else if (m_has_last_backbone_h && m_mtp_session->state_seq_len() + clen <= m_mtp_max_seq) {
                        std::vector<float> m_h(static_cast<size_t>(clen) * static_cast<size_t>(m_hidden_size), 0.0f);
                        std::memcpy(m_h.data(), m_last_backbone_h.data(), static_cast<size_t>(m_hidden_size) * sizeof(float));
                        if (clen > 1) {
                            std::memcpy(
                                m_h.data() + static_cast<size_t>(m_hidden_size),
                                m_host_hid_buf.data(),
                                static_cast<size_t>(clen - 1) * static_cast<size_t>(m_hidden_size) * sizeof(float)
                            );
                        }
                        run_mtp_step(in_ptr, m_h.data(), clen);
                    }
                    std::memcpy(
                        m_last_backbone_h.data(),
                        m_host_hid_buf.data() + static_cast<size_t>(clen - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    m_has_last_backbone_h = true;
                }
            }

            if (m_prefix_cache && m_total_evictions == 0 && static_cast<int>(m_history_ids.size()) == m_session.state_seq_len()) {
                std::vector<int32_t> all_toks;
                all_toks.reserve(m_history_ids.size());
                for (int64_t v : m_history_ids) all_toks.push_back(static_cast<int32_t>(v));
                m_prefix_cache->store_prefixes(m_session, all_toks);
            }
        }

        if (m_draft_session && !use_native_mtp) {
            int d_cap = m_draft_max_seq > 1 ? (m_draft_max_seq - 1) : 1;
            std::vector<int64_t> d_chunk(static_cast<size_t>(d_cap), 0);
            for (int p0 = 0; p0 < n_prefill; p0 += d_cap) {
                int clen = (p0 + d_cap <= n_prefill) ? d_cap : (n_prefill - p0);
                if (m_draft_session->state_seq_len() + clen >= m_draft_max_seq) break;
                for (int i = 0; i < clen; ++i) {
                    d_chunk[static_cast<size_t>(i)] = static_cast<int64_t>(norm_delta[static_cast<size_t>(p0 + i)]) % m_draft_vocab_size;
                }
                run_draft_step(d_chunk.data(), clen);
            }
        }

        if (m_grammar) {
            m_grammar->reset();
        }
        auto sample_row = [&](const float* logits_row) -> int64_t {
            if (m_grammar) {
                const auto& bm = m_grammar->compute_bitmask();
                return m_sampler.sample_f32_masked(logits_row, m_model_vocab_size, bm, m_history_ids, sampling, next_uniform_f32());
            }
            return m_sampler.sample_f32(logits_row, m_model_vocab_size, m_history_ids, sampling, next_uniform_f32());
        };

        const float* last_logits = out_ptr + static_cast<size_t>(last_out_seq - 1) * static_cast<size_t>(m_model_vocab_size);
        int64_t next_tok = sample_row(last_logits);
        auto t_first = std::chrono::steady_clock::now();
        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();

        std::vector<int32_t> gen_ids;
        std::string sanitized_reply;
        size_t raw_cursor = 0;
        std::string stop_reason = "max_new_tokens";

        auto emit_token = [&](int64_t tok) {
            if (m_grammar) {
                m_grammar->commit_token(static_cast<int32_t>(tok));
            }
            gen_ids.push_back(static_cast<int32_t>(tok));
            m_history_ids.push_back(tok);
            std::string decoded_raw = m_tokenizer.decode(gen_ids, true);
            std::string chunk = decode_utf8_stream_chunk(decoded_raw, raw_cursor, false);
            if (!chunk.empty()) {
                sanitized_reply += chunk;
                if (on_chunk) on_chunk(chunk);
            }
        };

        auto t_dec_start = std::chrono::steady_clock::now();
        int decode_generated_after_first = 0;
        int spec_drafted_total = 0;
        int spec_accepted_total = 0;
        int spec_rollbacks_total = 0;

        if (use_native_mtp) {
            int committed_seq = m_session.state_seq_len();
            std::vector<int64_t> uncommitted;
            std::vector<uint8_t> saved_rec_snap;
            int saved_rec_seq = -1;

            while (static_cast<int>(gen_ids.size()) < max_new_tokens) {
                if (m_stop_ids.count(static_cast<int32_t>(next_tok)) > 0 && (!m_grammar || m_grammar->is_complete())) {
                    stop_reason = "stop_token";
                    break;
                }
                emit_token(next_tok);
                if (m_grammar && m_grammar->is_self_delimited_complete()) {
                    stop_reason = "grammar_complete";
                    break;
                }
                if (static_cast<int>(gen_ids.size()) >= max_new_tokens) {
                    break;
                }

                int cur_logical = committed_seq + static_cast<int>(uncommitted.size());
                if (cur_logical + 1 > m_max_seq_len) {
                    stop_reason = "kv_capacity_limit";
                    break;
                }

                if (static_cast<int>(uncommitted.size()) >= 6 ||
                    static_cast<int>(uncommitted.size()) + 1 + m_mtp_spec_k > m_max_out_seq) {
                    for (size_t ui = 0; ui < uncommitted.size(); ++ui) in_ptr[ui] = uncommitted[ui];
                    run_step(in_ptr, static_cast<int>(uncommitted.size()), out_ptr);
                    forward_passes++;
                    committed_seq = m_session.state_seq_len();
                    uncommitted.clear();
                    saved_rec_snap.clear();
                    saved_rec_seq = -1;
                    cur_logical = committed_seq;
                }

                int rem_gen = max_new_tokens - static_cast<int>(gen_ids.size());
                int rem_ctx = m_max_seq_len - cur_logical - 1;
                int rem_out = std::max(0, m_max_out_seq - static_cast<int>(uncommitted.size()) - 1);
                int cur_k = std::min({m_mtp_spec_k, rem_gen, rem_ctx, rem_out});
                if (m_mtp_session->state_seq_len() + 1 + cur_k > m_mtp_max_seq) {
                    cur_k = 0;
                }

                if (cur_k <= 0 || !m_has_last_backbone_h) {
                    int step_len = static_cast<int>(uncommitted.size()) + 1;
                    for (size_t ui = 0; ui < uncommitted.size(); ++ui) in_ptr[ui] = uncommitted[ui];
                    in_ptr[uncommitted.size()] = next_tok;
                    uncommitted.clear();
                    int d_os = run_step(in_ptr, step_len, out_ptr);
                    forward_passes++;
                    committed_seq = m_session.state_seq_len();
                    saved_rec_snap.clear();
                    saved_rec_seq = -1;
                    if (m_has_last_backbone_h && m_mtp_session->state_seq_len() + 1 <= m_mtp_max_seq) {
                        run_mtp_step(&next_tok, m_last_backbone_h.data(), 1);
                    }
                    std::memcpy(
                        m_last_backbone_h.data(),
                        m_host_hid_buf.data() + static_cast<size_t>(d_os - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    m_has_last_backbone_h = true;
                    next_tok = sample_row(out_ptr + static_cast<size_t>(d_os - 1) * static_cast<size_t>(m_model_vocab_size));
                    decode_generated_after_first++;
                    continue;
                }

                int mos0 = run_mtp_step(&next_tok, m_last_backbone_h.data(), 1);
                int mtp_base_seq = m_mtp_session->state_seq_len();
                const float* mrow0 = m_mtp_out_buf.data() + static_cast<size_t>(mos0 - 1) * static_cast<size_t>(m_mtp_vocab_size);

                JsonConstraint::State probe_st{};
                if (m_grammar) probe_st = m_grammar->state();

                auto pick_mtp_id = [&](const float* row_p) -> int64_t {
                    int lim = std::min(m_mtp_vocab_size, m_model_vocab_size);
                    if (m_grammar) {
                        std::vector<uint32_t> bm;
                        m_grammar->compute_bitmask_for_state(probe_st, bm);
                        int best_id = 0;
                        float best_v = -1e30f;
                        for (int v = 0; v < lim; ++v) {
                            if (((bm[static_cast<size_t>(v) >> 5] >> (v & 31)) & 1U) != 0U && row_p[v] > best_v) {
                                best_v = row_p[v];
                                best_id = v;
                            }
                        }
                        return static_cast<int64_t>(best_id);
                    }
                    int best_id = 0;
                    float best_v = row_p[0];
                    for (int v = 1; v < lim; ++v) {
                        if (row_p[v] > best_v) {
                            best_v = row_p[v];
                            best_id = v;
                        }
                    }
                    return static_cast<int64_t>(best_id);
                };

                std::vector<int64_t> drafts;
                int64_t d1 = pick_mtp_id(mrow0);
                if (!m_grammar || m_grammar->try_advance_token(probe_st, static_cast<int32_t>(d1))) {
                    drafts.push_back(d1);
                }

                if (cur_k > 1 && m_mtp_has_hidden && !drafts.empty()) {
                    std::vector<float> cur_mh(
                        m_mtp_hid_buf.begin() + static_cast<ptrdiff_t>((mos0 - 1) * m_hidden_size),
                        m_mtp_hid_buf.begin() + static_cast<ptrdiff_t>(mos0 * m_hidden_size)
                    );
                    std::vector<uint8_t> mtp_rec_snap = has_mtp_rec ? m_mtp_session->export_recurrent_state() : std::vector<uint8_t>{};
                    int64_t cur_d = d1;
                    for (int si = 1; si < cur_k; ++si) {
                        if (m_grammar && JsonConstraint::is_state_complete(probe_st) &&
                            probe_st.depth == 0 && probe_st.lex == JsonConstraint::LexKind::None && probe_st.root_self_delimited) {
                            break;
                        }
                        int mos_i = run_mtp_step(&cur_d, cur_mh.data(), 1);
                        const float* mrow_i = m_mtp_out_buf.data() + static_cast<size_t>(mos_i - 1) * static_cast<size_t>(m_mtp_vocab_size);
                        int64_t nxt_d = pick_mtp_id(mrow_i);
                        if (m_grammar && !m_grammar->try_advance_token(probe_st, static_cast<int32_t>(nxt_d))) {
                            break;
                        }
                        drafts.push_back(nxt_d);
                        cur_d = nxt_d;
                        std::memcpy(
                            cur_mh.data(),
                            m_mtp_hid_buf.data() + static_cast<size_t>(mos_i - 1) * static_cast<size_t>(m_hidden_size),
                            static_cast<size_t>(m_hidden_size) * sizeof(float)
                        );
                    }
                    m_mtp_session->set_state_seq_len(mtp_base_seq);
                    if (has_mtp_rec && !mtp_rec_snap.empty()) {
                        m_mtp_session->import_recurrent_state(std::span<const uint8_t>(mtp_rec_snap));
                    }
                }

                if (drafts.empty()) {
                    int step_len = static_cast<int>(uncommitted.size()) + 1;
                    for (size_t ui = 0; ui < uncommitted.size(); ++ui) in_ptr[ui] = uncommitted[ui];
                    in_ptr[uncommitted.size()] = next_tok;
                    uncommitted.clear();
                    int d_os = run_step(in_ptr, step_len, out_ptr);
                    forward_passes++;
                    committed_seq = m_session.state_seq_len();
                    saved_rec_snap.clear();
                    saved_rec_seq = -1;
                    std::memcpy(
                        m_last_backbone_h.data(),
                        m_host_hid_buf.data() + static_cast<size_t>(d_os - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    next_tok = sample_row(out_ptr + static_cast<size_t>(d_os - 1) * static_cast<size_t>(m_model_vocab_size));
                    decode_generated_after_first++;
                    continue;
                }

                int m_cnt = static_cast<int>(drafts.size());
                spec_drafted_total += m_cnt;
                if (has_bb_rec && (saved_rec_snap.empty() || saved_rec_seq != committed_seq)) {
                    saved_rec_snap = m_session.export_recurrent_state();
                    saved_rec_seq = committed_seq;
                }

                int u_len = static_cast<int>(uncommitted.size());
                for (int ui = 0; ui < u_len; ++ui) in_ptr[ui] = uncommitted[static_cast<size_t>(ui)];
                in_ptr[u_len] = next_tok;
                for (int j = 0; j < m_cnt; ++j) in_ptr[u_len + 1 + j] = drafts[static_cast<size_t>(j)];
                run_step(in_ptr, u_len + 1 + m_cnt, out_ptr);
                forward_passes++;

                int accepted = 0;
                bool hit_stop = false;
                bool hit_grammar_done = false;
                int64_t replacement_tok = 0;
                for (int j = 0; j < m_cnt; ++j) {
                    const float* row_j = out_ptr + static_cast<size_t>(u_len + j) * static_cast<size_t>(m_model_vocab_size);
                    int64_t cand_t = sample_row(row_j);
                    if (cand_t == drafts[static_cast<size_t>(j)]) {
                        accepted++;
                        spec_accepted_total++;
                        decode_generated_after_first++;
                        if (m_stop_ids.count(static_cast<int32_t>(cand_t)) > 0 && (!m_grammar || m_grammar->is_complete())) {
                            next_tok = cand_t;
                            hit_stop = true;
                            break;
                        }
                        emit_token(cand_t);
                        if (m_grammar && m_grammar->is_self_delimited_complete()) {
                            hit_grammar_done = true;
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

                if (hit_grammar_done || hit_stop) {
                    if (accepted < m_cnt) {
                        m_session.set_state_seq_len(committed_seq);
                        if (has_bb_rec && !saved_rec_snap.empty()) {
                            m_session.import_recurrent_state(std::span<const uint8_t>(saved_rec_snap));
                        }
                        uncommitted.push_back(next_tok);
                        for (int a = 0; a < accepted; ++a) uncommitted.push_back(drafts[static_cast<size_t>(a)]);
                        spec_rollbacks_total++;
                    } else {
                        committed_seq = m_session.state_seq_len();
                        uncommitted.clear();
                    }
                    if (hit_grammar_done) {
                        stop_reason = "grammar_complete";
                    } else if (static_cast<int>(gen_ids.size()) < max_new_tokens) {
                        stop_reason = "stop_token";
                    }
                    break;
                }

                if (accepted == m_cnt) {
                    committed_seq = m_session.state_seq_len();
                    uncommitted.clear();
                    saved_rec_snap.clear();
                    saved_rec_seq = -1;
                    if (m_cnt > 0 && m_mtp_session->state_seq_len() + m_cnt <= m_mtp_max_seq) {
                        run_mtp_step(
                            drafts.data(),
                            m_host_hid_buf.data() + static_cast<size_t>(u_len) * static_cast<size_t>(m_hidden_size),
                            m_cnt
                        );
                    }
                    std::memcpy(
                        m_last_backbone_h.data(),
                        m_host_hid_buf.data() + static_cast<size_t>(u_len + m_cnt) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    next_tok = sample_row(out_ptr + static_cast<size_t>(u_len + m_cnt) * static_cast<size_t>(m_model_vocab_size));
                    decode_generated_after_first++;
                } else {
                    m_session.set_state_seq_len(committed_seq);
                    if (has_bb_rec && !saved_rec_snap.empty()) {
                        m_session.import_recurrent_state(std::span<const uint8_t>(saved_rec_snap));
                    }
                    spec_rollbacks_total++;
                    if (accepted > 0 && m_mtp_session->state_seq_len() + accepted <= m_mtp_max_seq) {
                        run_mtp_step(
                            drafts.data(),
                            m_host_hid_buf.data() + static_cast<size_t>(u_len) * static_cast<size_t>(m_hidden_size),
                            accepted
                        );
                    }
                    uncommitted.push_back(next_tok);
                    for (int a = 0; a < accepted; ++a) uncommitted.push_back(drafts[static_cast<size_t>(a)]);
                    std::memcpy(
                        m_last_backbone_h.data(),
                        m_host_hid_buf.data() + static_cast<size_t>(u_len + accepted) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    next_tok = replacement_tok;
                    decode_generated_after_first++;
                }
            }

            if (!uncommitted.empty() && m_session.state_seq_len() + static_cast<int>(uncommitted.size()) <= m_max_seq_len) {
                for (size_t ui = 0; ui < uncommitted.size(); ++ui) in_ptr[ui] = uncommitted[ui];
                int fl_os = run_step(in_ptr, static_cast<int>(uncommitted.size()), out_ptr);
                forward_passes++;
                std::memcpy(
                    m_last_backbone_h.data(),
                    m_host_hid_buf.data() + static_cast<size_t>(fl_os - 1) * static_cast<size_t>(m_hidden_size),
                    static_cast<size_t>(m_hidden_size) * sizeof(float)
                );
                m_has_last_backbone_h = true;
            }
        } else {
            int max_spec_k = (m_spec_draft_k > 0 && m_max_out_seq > 1 && !has_bb_rec)
                                 ? ((m_spec_draft_k < m_max_out_seq - 1) ? m_spec_draft_k : (m_max_out_seq - 1))
                                 : 0;

            while (static_cast<int>(gen_ids.size()) < max_new_tokens) {
                if (m_stop_ids.count(static_cast<int32_t>(next_tok)) > 0) {
                    stop_reason = "stop_token";
                    break;
                }
                emit_token(next_tok);
                if (m_grammar && m_grammar->is_self_delimited_complete()) {
                    stop_reason = "grammar_complete";
                    break;
                }
                if (static_cast<int>(gen_ids.size()) >= max_new_tokens) {
                    break;
                }

                int rem_budget = max_new_tokens - static_cast<int>(gen_ids.size());
                int cur_spec_cap = (max_spec_k > 0 && rem_budget > 1)
                                       ? ((max_spec_k < rem_budget - 1) ? max_spec_k : (rem_budget - 1))
                                       : 0;
                std::vector<int64_t> drafts;
                bool used_draft_model = false;
                int draft_base_kv = m_draft_session ? m_draft_session->state_seq_len() : 0;
                if (cur_spec_cap > 0 && m_draft_session && (draft_base_kv + 1 + cur_spec_cap < m_draft_max_seq)) {
                    used_draft_model = true;
                    int64_t d_cur = next_tok % m_draft_vocab_size;
                    JsonConstraint::State probe_st{};
                    if (m_grammar) probe_st = m_grammar->state();
                    for (int di = 0; di < cur_spec_cap; ++di) {
                        int d_os = run_draft_step(&d_cur, 1);
                        const float* d_row = m_draft_out_buf.data() + static_cast<size_t>(d_os - 1) * static_cast<size_t>(m_draft_vocab_size);
                        int best_id = 0;
                        if (m_grammar) {
                            std::vector<uint32_t> bm;
                            m_grammar->compute_bitmask_for_state(probe_st, bm);
                            int lim = std::min(m_draft_vocab_size, m_model_vocab_size);
                            float best_v = -1e30f;
                            for (int v = 0; v < lim; ++v) {
                                if (((bm[static_cast<size_t>(v) >> 5] >> (v & 31)) & 1U) != 0U && d_row[v] > best_v) {
                                    best_v = d_row[v];
                                    best_id = v;
                                }
                            }
                            if (!m_grammar->try_advance_token(probe_st, static_cast<int32_t>(best_id))) break;
                            drafts.push_back(static_cast<int64_t>(best_id));
                            if (JsonConstraint::is_state_complete(probe_st) && probe_st.depth == 0 && probe_st.lex == JsonConstraint::LexKind::None && probe_st.root_self_delimited) {
                                break;
                            }
                        } else {
                            int lim = std::min(m_draft_vocab_size, m_model_vocab_size);
                            float best_v = d_row[0];
                            for (int v = 1; v < lim; ++v) {
                                if (d_row[v] > best_v) {
                                    best_v = d_row[v];
                                    best_id = v;
                                }
                            }
                            drafts.push_back(static_cast<int64_t>(best_id));
                        }
                        d_cur = static_cast<int64_t>(best_id);
                    }
                    if (drafts.empty()) {
                        m_draft_session->set_state_seq_len(draft_base_kv);
                        used_draft_model = false;
                    }
                } else if (cur_spec_cap > 0) {
                    drafts = propose_ngram_draft(cur_spec_cap);
                    if (m_grammar && !drafts.empty()) {
                        JsonConstraint::State probe_st = m_grammar->state();
                        size_t valid_n = 0;
                        for (size_t di = 0; di < drafts.size(); ++di) {
                            if (!m_grammar->try_advance_token(probe_st, static_cast<int32_t>(drafts[di]))) break;
                            valid_n++;
                            if (JsonConstraint::is_state_complete(probe_st) && probe_st.depth == 0 && probe_st.lex == JsonConstraint::LexKind::None && probe_st.root_self_delimited) {
                                break;
                            }
                        }
                        drafts.resize(valid_n);
                    }
                }

                if (!drafts.empty()) {
                    int v_len = 1 + static_cast<int>(drafts.size());
                    if (!ensure_headroom(v_len)) {
                        if (used_draft_model && m_draft_session) m_draft_session->set_state_seq_len(draft_base_kv);
                        used_draft_model = false;
                        drafts.clear();
                    }
                }

                if (!drafts.empty()) {
                    int m_draft = static_cast<int>(drafts.size());
                    int base_kv = m_session.state_seq_len();
                    in_ptr[0] = next_tok;
                    for (int j = 0; j < m_draft; ++j) in_ptr[1 + j] = drafts[static_cast<size_t>(j)];
                    int v_out_seq = run_step(in_ptr, 1 + m_draft, out_ptr);
                    forward_passes++;
                    spec_drafted_total += m_draft;

                    if (v_out_seq < 1 + m_draft) {
                        m_session.set_state_seq_len(base_kv + 1);
                        if (used_draft_model && m_draft_session) m_draft_session->set_state_seq_len(draft_base_kv + 1);
                        const float* r0 = out_ptr + static_cast<size_t>(v_out_seq - 1) * static_cast<size_t>(m_model_vocab_size);
                        next_tok = sample_row(r0);
                        decode_generated_after_first++;
                        continue;
                    }

                    int accepted = 0;
                    bool hit_stop = false;
                    bool hit_grammar_done = false;
                    int64_t replacement_tok = 0;
                    for (int j = 0; j < m_draft; ++j) {
                        const float* row_j = out_ptr + static_cast<size_t>(j) * static_cast<size_t>(m_model_vocab_size);
                        int64_t cand_t = sample_row(row_j);
                        if (cand_t == drafts[static_cast<size_t>(j)]) {
                            accepted++;
                            spec_accepted_total++;
                            decode_generated_after_first++;
                            if (m_stop_ids.count(static_cast<int32_t>(cand_t)) > 0) {
                                next_tok = cand_t;
                                hit_stop = true;
                                break;
                            }
                            emit_token(cand_t);
                            if (m_grammar && m_grammar->is_self_delimited_complete()) {
                                hit_grammar_done = true;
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

                    if (hit_grammar_done) {
                        m_session.set_state_seq_len(base_kv + 1 + accepted);
                        if (used_draft_model && m_draft_session) m_draft_session->set_state_seq_len(draft_base_kv + 1 + accepted);
                        stop_reason = "grammar_complete";
                        break;
                    }

                    if (hit_stop) {
                        m_session.set_state_seq_len(base_kv + 1 + accepted);
                        if (used_draft_model && m_draft_session) m_draft_session->set_state_seq_len(draft_base_kv + 1 + accepted);
                        if (static_cast<int>(gen_ids.size()) >= max_new_tokens) break;
                        stop_reason = "stop_token";
                        break;
                    }

                    if (accepted < m_draft) {
                        m_session.set_state_seq_len(base_kv + 1 + accepted);
                        if (used_draft_model && m_draft_session) {
                            m_draft_session->set_state_seq_len(draft_base_kv + 1 + accepted);
                        }
                        spec_rollbacks_total++;
                        next_tok = replacement_tok;
                        decode_generated_after_first++;
                    } else {
                        if (used_draft_model && m_draft_session) {
                            int64_t last_d = drafts.back() % m_draft_vocab_size;
                            if (m_draft_session->state_seq_len() == draft_base_kv + m_draft && m_draft_session->state_seq_len() + 1 < m_draft_max_seq) {
                                run_draft_step(&last_d, 1);
                            }
                        }
                        const float* row_m = out_ptr + static_cast<size_t>(m_draft) * static_cast<size_t>(m_model_vocab_size);
                        next_tok = sample_row(row_m);
                        decode_generated_after_first++;
                    }
                    continue;
                }

                if (!ensure_headroom(1)) {
                    stop_reason = "kv_capacity_limit";
                    break;
                }
                if (m_draft_session && m_draft_session->state_seq_len() + 1 < m_draft_max_seq) {
                    int64_t d_in = next_tok % m_draft_vocab_size;
                    run_draft_step(&d_in, 1);
                }

                if (!m_has_hidden && m_grammar && m_session.has_step_decode_sample_masked()) {
                    const auto& bm = m_grammar->compute_bitmask();
                    next_tok = m_session.step_decode_sample_masked_one(
                        next_tok,
                        m_history_ids,
                        bm,
                        sampling.top_k,
                        sampling.temperature,
                        sampling.top_p,
                        sampling.min_p,
                        sampling.repetition_penalty,
                        sampling.presence_penalty,
                        sampling.frequency_penalty,
                        next_uniform_f32()
                    );
                } else if (!m_has_hidden && !m_grammar && m_session.has_step_decode_sample()) {
                    next_tok = m_session.step_decode_sample_one(
                        next_tok,
                        m_history_ids,
                        sampling.top_k,
                        sampling.temperature,
                        sampling.top_p,
                        sampling.min_p,
                        sampling.repetition_penalty,
                        sampling.presence_penalty,
                        sampling.frequency_penalty,
                        next_uniform_f32()
                    );
                } else {
                    in_ptr[0] = next_tok;
                    int d_out_s = run_step(in_ptr, 1, out_ptr);
                    const float* d_logits = out_ptr + static_cast<size_t>(d_out_s - 1) * static_cast<size_t>(m_model_vocab_size);
                    next_tok = sample_row(d_logits);
                }
                forward_passes++;
                decode_generated_after_first++;
            }
        }

        auto t_dec_end = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t_dec_end - t_dec_start).count();

        std::string final_raw = m_tokenizer.decode(gen_ids, true);
        std::string tail_chunk = decode_utf8_stream_chunk(final_raw, raw_cursor, true);
        if (!tail_chunk.empty()) {
            sanitized_reply += tail_chunk;
            if (on_chunk) on_chunk(tail_chunk);
        }

        if (out_stats) {
            out_stats->prefill_tokens = n_prefill;
            out_stats->generated_tokens = static_cast<int>(gen_ids.size());
            out_stats->active_kv_seq_len = m_session.state_seq_len();
            out_stats->ttft_ms = ttft_ms;
            out_stats->decode_total_ms = dec_ms;
            out_stats->decode_tok_per_sec = (decode_generated_after_first > 0 && dec_ms > 0.0) ? (decode_generated_after_first * 1000.0 / dec_ms) : 0.0;
            out_stats->is_mmapped = m_session.is_mmapped();
            out_stats->is_cuda = m_session.is_cuda();
            out_stats->uma_zero_copy = m_session.uma_zero_copy_enabled();
            out_stats->uma_session_pool = m_session.uma_session_pool_active();
            out_stats->uma_ro_fallback = m_session.uma_ro_fallback_used();
            out_stats->kv_inplace = m_session.kv_inplace_active();
            out_stats->uma_zero_copy_hits = m_session.uma_zero_copy_hits();
            out_stats->prefill_chunks = prefill_chunks;
            out_stats->forward_passes = forward_passes;
            out_stats->spec_drafted_tokens = spec_drafted_total;
            out_stats->spec_accepted_tokens = spec_accepted_total;
            out_stats->spec_rollbacks = spec_rollbacks_total;
            out_stats->kv_evictions = evictions_this_call;
            out_stats->cuda_graph_launches = m_session.cuda_graph_launches();
            out_stats->grammar_constrained = (m_grammar != nullptr);
            out_stats->prefix_cache_hit_tokens = prefix_hit_tokens;
            out_stats->draft_model_enabled = (m_draft_session != nullptr) || use_native_mtp;
            out_stats->mtp_enabled = use_native_mtp;
            out_stats->stop_reason = stop_reason;
        }
        return sanitized_reply;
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
        while (m_mtp_lru.size() > m_mtp_cache_max) {
            uint64_t old_k = m_mtp_lru.back().key;
            m_mtp_cache.erase(old_k);
            m_mtp_lru.pop_back();
        }
    }

    int run_draft_step(const int64_t* ids_ptr, int seq_len) {
        const void* in_bufs[1] = {ids_ptr};
        int in_ndims[1] = {2};
        int shp0[2] = {1, seq_len};
        const int* in_shapes[1] = {shp0};
        void* out_bufs[1] = {m_draft_out_buf.data()};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nbytes[1] = {0};
        m_draft_session->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    int run_mtp_step(const int64_t* ids_ptr, const float* hid_ptr, int seq_len) {
        const void* in_bufs[2] = {ids_ptr, hid_ptr};
        int in_ndims[2] = {2, 3};
        int shp0[2] = {1, seq_len};
        int shp1[3] = {1, seq_len, m_hidden_size};
        const int* in_shapes[2] = {shp0, shp1};
        if (m_mtp_has_hidden) {
            void* out_bufs[2] = {m_mtp_out_buf.data(), m_mtp_hid_buf.data()};
            int out_ndims[2] = {0, 0};
            int oshp0[8] = {0};
            int oshp1[8] = {0};
            int* out_shapes[2] = {oshp0, oshp1};
            size_t out_nbytes[2] = {0, 0};
            m_mtp_session->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
            return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
        }
        void* out_bufs[1] = {m_mtp_out_buf.data()};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nbytes[1] = {0};
        m_mtp_session->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    int run_step(const int64_t* ids_ptr, int seq_len, float* logits_out) {
        const void* in_bufs[1] = {ids_ptr};
        int in_ndims[1] = {2};
        int shp0[2] = {1, seq_len};
        const int* in_shapes[1] = {shp0};
        if (m_has_hidden) {
            void* out_bufs[2] = {logits_out, m_host_hid_buf.data()};
            int out_ndims[2] = {0, 0};
            int oshp0[8] = {0};
            int oshp1[8] = {0};
            int* out_shapes[2] = {oshp0, oshp1};
            size_t out_nbytes[2] = {0, 0};
            m_session.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
            return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
        }
        void* out_bufs[1] = {logits_out};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nbytes[1] = {0};
        m_session.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    std::vector<int64_t> propose_ngram_draft(int max_k) const {
        std::vector<int64_t> draft;
        int hsz = static_cast<int>(m_history_ids.size());
        if (hsz < 2 || max_k <= 0) return draft;
        int max_n = m_spec_ngram_max < (hsz - 1) ? m_spec_ngram_max : (hsz - 1);
        for (int n = max_n; n >= 1; --n) {
            int suffix_start = hsz - n;
            for (int pos = hsz - n - 1; pos >= 0; --pos) {
                bool match = true;
                for (int k = 0; k < n; ++k) {
                    if (m_history_ids[static_cast<size_t>(pos + k)] != m_history_ids[static_cast<size_t>(suffix_start + k)]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    int cand_start = pos + n;
                    for (int c = 0; c < max_k && (cand_start + c) < hsz; ++c) {
                        draft.push_back(m_history_ids[static_cast<size_t>(cand_start + c)]);
                    }
                    if (!draft.empty()) return draft;
                }
            }
        }
        return draft;
    }

    ChatTemplateKind detect_template() const {
        auto probe_single = [this](const std::string& tok) -> bool {
            auto ids = m_tokenizer.encode(tok, false, false);
            return ids.size() == 1 && m_tokenizer.decode(ids, false) == tok;
        };
        if (probe_single("<|im_start|>") && probe_single("<|im_end|>")) {
            return ChatTemplateKind::ChatML;
        }
        if (probe_single("<|start_header_id|>") && probe_single("<|eot_id|>")) {
            return ChatTemplateKind::Llama3;
        }
        return ChatTemplateKind::Raw;
    }

    void init_stop_tokens() {
        if (m_tokenizer.eos_id() >= 0) {
            m_stop_ids.insert(static_cast<int32_t>(m_tokenizer.eos_id()));
        }
        const char* candidates[] = {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eos|>", "</s>"};
        for (const char* cand : candidates) {
            auto ids = m_tokenizer.encode(cand, false, false);
            if (ids.size() == 1 && m_tokenizer.decode(ids, false) == cand) {
                m_stop_ids.insert(ids[0]);
            }
        }
    }

    float next_uniform_f32() {
        uint64_t x = m_rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        m_rng_state = x;
        uint64_t r = x * 0x2545F4914F6CDD1DULL;
        return static_cast<float>((r >> 40) & 0xFFFFFFULL) / static_cast<float>(0x1000000ULL);
    }

    Session m_session;
    BPETokenizer m_tokenizer;
    LLMSampler m_sampler;
    std::string m_backend_so_path;
    ChatTemplateKind m_template = ChatTemplateKind::Raw;
    std::string m_system_prompt;
    int m_max_seq_len = 0;
    int m_max_out_seq = 0;
    int m_model_vocab_size = 0;
    int m_hidden_size = 0;
    bool m_has_hidden = false;
    int m_prefill_chunk_size = 256;
    int m_spec_draft_k = 0;
    int m_spec_ngram_max = 3;
    int m_sink_tokens = 4;
    int m_sliding_keep_recent = 0;
    int m_total_evictions = 0;
    int m_turns_completed = 0;
    uint64_t m_rng_state = 1;
    std::vector<int64_t> m_history_ids;
    std::unordered_set<int32_t> m_stop_ids;
    std::vector<int64_t> m_host_in_buf;
    std::vector<float> m_host_out_buf;
    std::vector<float> m_host_hid_buf;
    int64_t* m_uma_in_ptr = nullptr;
    float* m_uma_out_ptr = nullptr;
    std::unique_ptr<JsonConstraint> m_grammar;
    std::unique_ptr<PrefixKVCache> m_prefix_cache;
    std::unique_ptr<Session> m_draft_session;
    std::unique_ptr<Session> m_mtp_session;
    std::unique_ptr<LoraAdapter> m_active_lora;
    int m_draft_max_seq = 0;
    int m_draft_vocab_size = 0;
    std::vector<float> m_draft_out_buf;
    int m_mtp_max_seq = 0;
    int m_mtp_vocab_size = 0;
    int m_mtp_spec_k = 1;
    bool m_mtp_has_hidden = false;
    std::vector<float> m_mtp_out_buf;
    std::vector<float> m_mtp_hid_buf;
    std::vector<float> m_last_backbone_h;
    bool m_has_last_backbone_h = false;
    size_t m_mtp_cache_max = 64;
    std::list<MtpBoundaryEntry> m_mtp_lru;
    std::unordered_map<uint64_t, typename std::list<MtpBoundaryEntry>::iterator> m_mtp_cache;
};

}

#endif
