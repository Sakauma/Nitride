#ifndef ORINFLOW_C_RUNTIME_OTPLAN_PAGED_ENGINE_HPP
#define ORINFLOW_C_RUNTIME_OTPLAN_PAGED_ENGINE_HPP

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "otplan_llm.hpp"

namespace ot {

class RadixPagedKVManager {
public:
    struct BlockKey {
        int parent_node = 0;
        int lora_tag = 0;
        std::vector<int64_t> tokens;

        bool operator==(const BlockKey& o) const = default;
    };

    struct BlockKeyHash {
        size_t operator()(const BlockKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint64_t v) {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix(static_cast<uint64_t>(k.parent_node));
            mix(static_cast<uint64_t>(k.lora_tag));
            for (int64_t t : k.tokens) mix(static_cast<uint64_t>(t));
            return static_cast<size_t>(h);
        }
    };

    struct RadixNode {
        int node_id = 0;
        int parent_id = -1;
        int phys_block = -1;
        int child_count = 0;
        uint64_t last_touch = 0;
        BlockKey edge_key;
        std::vector<uint8_t> recurrent_snapshot;
    };

    RadixPagedKVManager(int max_blocks, int page_tokens, size_t kv_bytes_per_token, size_t recurrent_state_bytes = 0)
        : m_max_blocks(max_blocks > 2 ? max_blocks : 2),
          m_page_tokens(page_tokens > 0 ? page_tokens : 4),
          m_kv_bpt(kv_bytes_per_token),
          m_block_bytes(static_cast<size_t>(m_page_tokens) * kv_bytes_per_token),
          m_rec_bytes(recurrent_state_bytes) {
        if (m_block_bytes > 0) {
            m_pool.assign(static_cast<size_t>(m_max_blocks) * m_block_bytes, 0);
        }
        m_ref_counts.assign(static_cast<size_t>(m_max_blocks), 0);
        size_t bitmap_words = (static_cast<size_t>(m_max_blocks) + 63U) / 64U;
        m_free_bitmap.assign(bitmap_words, 0ULL);
        for (int b = 0; b < m_max_blocks; ++b) {
            mark_block_free_locked(b);
        }
        RadixNode root{
            .node_id = 0,
            .parent_id = -1,
            .phys_block = -1,
            .child_count = 0,
            .last_touch = 0,
            .edge_key = {},
            .recurrent_snapshot = {}
        };
        m_nodes.emplace(0, std::move(root));
    }

    int page_tokens() const noexcept { return m_page_tokens; }
    bool is_power_of_two_page() const noexcept {
        return std::has_single_bit(static_cast<uint32_t>(m_page_tokens));
    }
    size_t kv_bytes_per_token() const noexcept { return m_kv_bpt; }
    size_t block_bytes() const noexcept { return m_block_bytes; }
    size_t recurrent_state_bytes() const noexcept { return m_rec_bytes; }
    int max_blocks() const noexcept { return m_max_blocks; }

    size_t footprint_bytes() const noexcept {
        return static_cast<size_t>(m_max_blocks) * (m_block_bytes + m_rec_bytes);
    }

    size_t active_resident_bytes() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        if (m_hibernated) return 0ULL;
        size_t rec_live = 0;
        for (const auto& kv : m_nodes) rec_live += kv.second.recurrent_snapshot.capacity();
        return m_pool.size() + rec_live;
    }

    bool is_hibernated() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_hibernated;
    }

    void hibernate() {
        std::lock_guard<std::mutex> lk(m_mtx);
        if (m_hibernated) return;
        m_edges.clear();
        m_nodes.clear();
        std::vector<uint8_t>().swap(m_pool);
        std::fill(m_ref_counts.begin(), m_ref_counts.end(), 0);
        std::fill(m_free_bitmap.begin(), m_free_bitmap.end(), 0ULL);
        m_hibernated = true;
    }

    void wake() {
        std::lock_guard<std::mutex> lk(m_mtx);
        if (!m_hibernated) return;
        if (m_block_bytes > 0) {
            m_pool.assign(static_cast<size_t>(m_max_blocks) * m_block_bytes, 0);
        }
        m_ref_counts.assign(static_cast<size_t>(m_max_blocks), 0);
        size_t bitmap_words = (static_cast<size_t>(m_max_blocks) + 63U) / 64U;
        m_free_bitmap.assign(bitmap_words, 0ULL);
        for (int b = 0; b < m_max_blocks; ++b) mark_block_free_locked(b);
        m_edges.clear();
        m_nodes.clear();
        m_next_node_id = 1;
        RadixNode root{.node_id = 0, .parent_id = -1, .phys_block = -1, .child_count = 0, .last_touch = 0, .edge_key = {}, .recurrent_snapshot = {}};
        m_nodes.emplace(0, std::move(root));
        m_hibernated = false;
    }

    int free_block_count() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        int total = 0;
        for (uint64_t w : m_free_bitmap) {
            total += std::popcount(w);
        }
        return total;
    }

    int cached_radix_blocks() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return static_cast<int>(m_nodes.size()) - 1;
    }

    uint64_t cow_forks() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_cow_forks;
    }

    uint64_t cache_hit_tokens_total() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_hit_tokens_total;
    }

    struct PrefixMatch {
        int last_node_id = 0;
        std::vector<int> pinned_blocks;
        int matched_tokens = 0;
        std::vector<uint8_t> recurrent_snapshot;
    };

    PrefixMatch match_and_pin_prefix(std::span<const int64_t> prompt_ids, int lora_tag, bool leave_last_token = true) {
        std::lock_guard<std::mutex> lk(m_mtx);
        PrefixMatch res{};
        if (m_block_bytes == 0 && m_rec_bytes == 0) return res;
        int usable = static_cast<int>(prompt_ids.size());
        if (leave_last_token && usable > 0) usable -= 1;
        int full_pages = usable / m_page_tokens;
        int cur_node = 0;
        uint64_t tick = ++m_clock;
        for (int p = 0; p < full_pages; ++p) {
            auto page_slice = prompt_ids.subspan(static_cast<size_t>(p * m_page_tokens), static_cast<size_t>(m_page_tokens));
            BlockKey key{
                .parent_node = cur_node,
                .lora_tag = lora_tag,
                .tokens = std::vector<int64_t>(page_slice.begin(), page_slice.end())
            };
            auto it = m_edges.find(key);
            if (it == m_edges.end()) break;
            int nxt_id = it->second;
            auto nit = m_nodes.find(nxt_id);
            if (nit == m_nodes.end() || nit->second.phys_block < 0) break;
            if (m_rec_bytes > 0 && nit->second.recurrent_snapshot.size() != m_rec_bytes) break;
            nit->second.last_touch = tick;
            int pb = nit->second.phys_block;
            m_ref_counts[static_cast<size_t>(pb)]++;
            res.pinned_blocks.push_back(pb);
            res.last_node_id = nxt_id;
            res.matched_tokens += m_page_tokens;
            cur_node = nxt_id;
        }
        if (res.last_node_id > 0 && m_rec_bytes > 0) {
            res.recurrent_snapshot = m_nodes.at(res.last_node_id).recurrent_snapshot;
        }
        m_hit_tokens_total += static_cast<uint64_t>(res.matched_tokens);
        return res;
    }

    const uint8_t* block_data(int phys_block) const noexcept {
        if (phys_block < 0 || phys_block >= m_max_blocks || m_block_bytes == 0) return nullptr;
        return m_pool.data() + static_cast<size_t>(phys_block) * m_block_bytes;
    }

    std::span<const uint8_t> block_span(int phys_block) const noexcept {
        const uint8_t* ptr = block_data(phys_block);
        return ptr ? std::span<const uint8_t>(ptr, m_block_bytes) : std::span<const uint8_t>{};
    }

    int block_ref_count(int phys_block) const {
        std::lock_guard<std::mutex> lk(m_mtx);
        if (phys_block < 0 || phys_block >= m_max_blocks) return 0;
        return m_ref_counts[static_cast<size_t>(phys_block)];
    }

    int fork_block_cow(int phys_block) {
        std::lock_guard<std::mutex> lk(m_mtx);
        if (phys_block < 0 || phys_block >= m_max_blocks || m_block_bytes == 0) return -1;
        if (m_ref_counts[static_cast<size_t>(phys_block)] <= 1) return phys_block;
        int nb = alloc_block_locked();
        if (nb < 0) return -1;
        std::memcpy(
            m_pool.data() + static_cast<size_t>(nb) * m_block_bytes,
            m_pool.data() + static_cast<size_t>(phys_block) * m_block_bytes,
            m_block_bytes
        );
        m_ref_counts[static_cast<size_t>(phys_block)]--;
        m_ref_counts[static_cast<size_t>(nb)] = 1;
        m_cow_forks++;
        return nb;
    }

    int commit_page_and_pin(
        int parent_node,
        int lora_tag,
        std::span<const int64_t> page_toks,
        std::span<const uint8_t> kv_page_bytes,
        int* out_phys_block = nullptr,
        std::span<const uint8_t> recurrent_bytes = {}
    ) {
        if (static_cast<int>(page_toks.size()) < m_page_tokens || kv_page_bytes.size() < m_block_bytes) {
            if (out_phys_block) *out_phys_block = -1;
            return parent_node;
        }
        if (m_rec_bytes > 0 && recurrent_bytes.size() != m_rec_bytes) {
            if (out_phys_block) *out_phys_block = -1;
            return parent_node;
        }
        return commit_page_and_pin_raw(
            parent_node,
            lora_tag,
            page_toks.data(),
            kv_page_bytes.empty() ? nullptr : kv_page_bytes.data(),
            recurrent_bytes.empty() ? nullptr : recurrent_bytes.data(),
            recurrent_bytes.size(),
            out_phys_block
        );
    }

    int commit_page_and_pin(
        int parent_node,
        int lora_tag,
        const int64_t* page_toks,
        const uint8_t* kv_page_bytes,
        int* out_phys_block
    ) {
        if (m_rec_bytes > 0) {
            if (out_phys_block) *out_phys_block = -1;
            return parent_node;
        }
        return commit_page_and_pin_raw(parent_node, lora_tag, page_toks, kv_page_bytes, nullptr, 0, out_phys_block);
    }

    void unpin_blocks(std::span<const int> blocks) {
        std::lock_guard<std::mutex> lk(m_mtx);
        for (int pb : blocks) {
            if (pb >= 0 && pb < m_max_blocks && m_ref_counts[static_cast<size_t>(pb)] > 0) {
                m_ref_counts[static_cast<size_t>(pb)]--;
                if (m_ref_counts[static_cast<size_t>(pb)] == 0) {
                    mark_block_free_locked(pb);
                }
            }
        }
    }

    void unpin_blocks(std::initializer_list<int> blocks) {
        unpin_blocks(std::span<const int>(blocks.begin(), blocks.size()));
    }

private:
    int commit_page_and_pin_raw(
        int parent_node,
        int lora_tag,
        const int64_t* page_toks,
        const uint8_t* kv_page_bytes,
        const uint8_t* rec_bytes,
        size_t rec_len,
        int* out_phys_block
    ) {
        std::lock_guard<std::mutex> lk(m_mtx);
        if ((m_block_bytes == 0 && m_rec_bytes == 0) || !page_toks) {
            if (out_phys_block) *out_phys_block = -1;
            return parent_node;
        }
        if (m_block_bytes > 0 && !kv_page_bytes) {
            if (out_phys_block) *out_phys_block = -1;
            return parent_node;
        }
        if (m_rec_bytes > 0 && (!rec_bytes || rec_len != m_rec_bytes)) {
            if (out_phys_block) *out_phys_block = -1;
            return parent_node;
        }

        BlockKey key{
            .parent_node = parent_node,
            .lora_tag = lora_tag,
            .tokens = std::vector<int64_t>(page_toks, page_toks + m_page_tokens)
        };
        uint64_t tick = ++m_clock;

        auto it = m_edges.find(key);
        if (it != m_edges.end()) {
            int nid = it->second;
            auto nit = m_nodes.find(nid);
            if (nit != m_nodes.end() && nit->second.phys_block >= 0) {
                if (m_rec_bytes > 0 && nit->second.recurrent_snapshot.size() != m_rec_bytes) {
                    nit->second.recurrent_snapshot.assign(rec_bytes, rec_bytes + rec_len);
                }
                nit->second.last_touch = tick;
                int pb = nit->second.phys_block;
                m_ref_counts[static_cast<size_t>(pb)]++;
                if (out_phys_block) *out_phys_block = pb;
                return nid;
            }
        }

        auto pit = m_nodes.find(parent_node);
        if (pit == m_nodes.end()) return parent_node;

        int pb = alloc_block_locked();
        if (pb < 0) {
            if (out_phys_block) *out_phys_block = -1;
            return parent_node;
        }
        if (m_block_bytes > 0) {
            std::memcpy(m_pool.data() + static_cast<size_t>(pb) * m_block_bytes, kv_page_bytes, m_block_bytes);
        }
        m_ref_counts[static_cast<size_t>(pb)] = 2;

        int nid = m_next_node_id++;
        RadixNode node{
            .node_id = nid,
            .parent_id = parent_node,
            .phys_block = pb,
            .child_count = 0,
            .last_touch = tick,
            .edge_key = key,
            .recurrent_snapshot = (m_rec_bytes > 0) ? std::vector<uint8_t>(rec_bytes, rec_bytes + rec_len) : std::vector<uint8_t>{}
        };
        pit->second.child_count++;
        m_edges.emplace(std::move(key), nid);
        m_nodes.emplace(nid, std::move(node));
        if (out_phys_block) *out_phys_block = pb;
        return nid;
    }

    void mark_block_free_locked(int pb) noexcept {
        size_t w = static_cast<size_t>(pb) >> 6;
        uint64_t bit = 1ULL << (static_cast<unsigned>(pb) & 63U);
        m_free_bitmap[w] |= bit;
    }

    int pop_free_bitmap_locked() noexcept {
        for (size_t w = 0; w < m_free_bitmap.size(); ++w) {
            uint64_t mask = m_free_bitmap[w];
            if (mask != 0ULL) {
                int bit_idx = std::countr_zero(mask);
                m_free_bitmap[w] &= (mask - 1ULL);
                return static_cast<int>(w * 64U) + bit_idx;
            }
        }
        return -1;
    }

    int alloc_block_locked() {
        int b = pop_free_bitmap_locked();
        if (b >= 0) return b;

        int victim_nid = -1;
        uint64_t oldest_tick = UINT64_MAX;
        for (const auto& kv : m_nodes) {
            const RadixNode& n = kv.second;
            if (n.node_id == 0 || n.child_count > 0 || n.phys_block < 0) continue;
            if (m_ref_counts[static_cast<size_t>(n.phys_block)] == 1) {
                if (n.last_touch < oldest_tick) {
                    oldest_tick = n.last_touch;
                    victim_nid = n.node_id;
                }
            }
        }
        if (victim_nid < 0) return -1;
        RadixNode victim = m_nodes[victim_nid];
        m_edges.erase(victim.edge_key);
        m_nodes.erase(victim_nid);
        auto pit = m_nodes.find(victim.parent_id);
        if (pit != m_nodes.end() && pit->second.child_count > 0) {
            pit->second.child_count--;
        }
        m_ref_counts[static_cast<size_t>(victim.phys_block)] = 0;
        return victim.phys_block;
    }

    int m_max_blocks = 64;
    int m_page_tokens = 4;
    size_t m_kv_bpt = 0;
    size_t m_block_bytes = 0;
    size_t m_rec_bytes = 0;
    mutable std::mutex m_mtx;
    std::vector<uint8_t> m_pool;
    std::vector<int> m_ref_counts;
    std::vector<uint64_t> m_free_bitmap;
    std::unordered_map<BlockKey, int, BlockKeyHash> m_edges;
    std::unordered_map<int, RadixNode> m_nodes;
    int m_next_node_id = 1;
    uint64_t m_clock = 0;
    uint64_t m_cow_forks = 0;
    uint64_t m_hit_tokens_total = 0;
    bool m_hibernated = false;
};

class ContinuousBatchServerEngine {
public:
    struct RequestSpec {
        std::vector<ChatMessage> messages;
        int max_new_tokens = 64;
        SamplingParams sampling{};
        std::string lora_name;
        float lora_scale = 1.0f;
        bool json_mode = false;
        std::string json_schema_str;
        bool has_tools = false;
        std::string tools_schema_json;
    };

    struct RequestState {
        std::mutex mtx;
        std::condition_variable cv;
        std::stop_source cancel_source;
        std::deque<std::string> stream_chunks;
        std::string full_text;
        GenerationStats stats{};
        int jump_forward_tokens = 0;
        std::string error_msg;
        bool finished = false;

        void request_cancel() noexcept {
            cancel_source.request_stop();
        }

        bool is_cancelled() const noexcept {
            return cancel_source.stop_requested();
        }

        std::stop_token stop_token() const noexcept {
            return cancel_source.get_token();
        }
    };

    ContinuousBatchServerEngine(
        const std::string& model_path,
        const std::string& tokenizer_path,
        const std::string& backend_so_path,
        ChatTemplateKind tmpl_kind = ChatTemplateKind::Auto,
        int max_batch_size = 8,
        int page_tokens = 4,
        int max_paged_blocks = 256,
        int prefill_chunk_size = 256,
        bool enable_uma = false,
        uint64_t seed = 20261216ULL,
        const std::string& mtp_model_path = "",
        int mtp_spec_k = 1
    )
        : m_base_session(model_path, backend_so_path, enable_uma),
          m_tokenizer(tokenizer_path, backend_so_path),
          m_sampler(backend_so_path),
          m_backend_path(backend_so_path),
          m_max_batch(max_batch_size > 0 ? max_batch_size : 4),
          m_prefill_chunk(prefill_chunk_size > 0 ? prefill_chunk_size : 128),
          m_enable_uma(enable_uma),
          m_rng_seed(seed ? seed : 1ULL) {
        if (m_base_session.num_inputs() != 1 || m_base_session.num_outputs() < 1 || m_base_session.num_outputs() > 2) {
            throw std::invalid_argument("ContinuousBatchServerEngine requires 1-input 1- or 2-output LLM .otplan");
        }
        TensorInfo in_info = m_base_session.input_info(0);
        TensorInfo out_info = m_base_session.output_info(0);
        m_max_seq_len = (in_info.shape.size() >= 2) ? in_info.shape[1] : 64;
        m_max_out_seq = (out_info.shape.size() >= 2 && out_info.shape[1] > 0) ? out_info.shape[1] : m_max_seq_len;
        m_vocab_size = out_info.shape.back();
        m_has_hidden = (m_base_session.num_outputs() >= 2);
        if (m_has_hidden) {
            TensorInfo hid_info = m_base_session.output_info(1);
            m_hidden_size = hid_info.shape.back();
        }
        m_template = (tmpl_kind == ChatTemplateKind::Auto) ? detect_template() : tmpl_kind;
        init_stop_tokens();

        m_kv_bpt = m_base_session.kv_bytes_per_token();
        m_rec_bytes = m_base_session.recurrent_state_bytes();
        m_radix = std::make_unique<RadixPagedKVManager>(max_paged_blocks, page_tokens, m_kv_bpt, m_rec_bytes);

        if (!mtp_model_path.empty()) {
            init_mtp_base(mtp_model_path, mtp_spec_k);
        }

        m_slots.resize(static_cast<size_t>(m_max_batch));
        for (int i = 0; i < m_max_batch; ++i) {
            auto& sl = m_slots[static_cast<size_t>(i)];
            sl.sess = std::make_unique<Session>(m_base_session.clone_workspace());
            sl.out_buf.assign(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab_size), 0.0f);
            if (m_has_hidden) {
                sl.hid_buf.assign(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_hidden_size), 0.0f);
            }
            if (m_base_mtp) {
                sl.mtp_sess = std::make_unique<Session>(m_base_mtp->clone_workspace());
                sl.mtp_out_buf.assign(static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_mtp_vocab_size), 0.0f);
                if (m_mtp_has_hidden) {
                    sl.mtp_hid_buf.assign(static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_hidden_size), 0.0f);
                }
                sl.last_h.assign(static_cast<size_t>(m_hidden_size), 0.0f);
            }
        }
        m_worker = std::jthread([this](std::stop_token stoken) { scheduler_loop(stoken); });
    }

    ~ContinuousBatchServerEngine() {
        shutdown();
    }

    void shutdown() {
        m_worker.request_stop();
        m_q_cv.notify_all();
        if (m_worker.joinable()) m_worker.join();
    }

    void register_lora(const std::string& alias, const std::string& otlora_path) {
        auto adapter = std::make_unique<LoraAdapter>(otlora_path, m_backend_path);
        std::lock_guard<std::mutex> lk(m_q_mtx);
        int tag = static_cast<int>(m_loras.size()) + 1;
        m_lora_tags[alias] = tag;
        m_loras[alias] = std::move(adapter);
    }

    std::vector<std::string> registered_loras() const {
        std::lock_guard<std::mutex> lk(m_q_mtx);
        std::vector<std::string> names;
        for (const auto& kv : m_loras) names.push_back(kv.first);
        std::sort(names.begin(), names.end());
        return names;
    }

    bool has_lora(const std::string& alias) const {
        std::lock_guard<std::mutex> lk(m_q_mtx);
        return m_loras.contains(alias);
    }

    bool has_mtp_model() const noexcept { return m_base_mtp != nullptr; }
    const Session& base_session() const { return m_base_session; }
    const BPETokenizer& tokenizer() const { return m_tokenizer; }
    const std::unordered_set<int32_t>& stop_ids() const { return m_stop_ids; }
    int model_vocab_size() const { return m_vocab_size; }
    int max_seq_len() const { return m_max_seq_len; }
    int max_batch_size() const { return m_max_batch; }
    const RadixPagedKVManager& radix_manager() const { return *m_radix; }
    int peak_concurrent_batch() const { return m_peak_batch.load(); }
    uint64_t total_jump_forward_tokens() const { return m_total_jump_tokens.load(); }
    uint64_t total_spec_accepted_tokens() const { return m_total_spec_accepted.load(); }
    uint64_t total_spec_drafted_tokens() const { return m_total_spec_drafted.load(); }
    uint64_t total_cancelled_requests() const { return m_cancelled_requests.load(); }
    int active_requests_count() const { return m_active_count.load(); }

    bool is_hibernated() const noexcept { return m_hibernated.load(); }

    size_t footprint_bytes() const {
        size_t tot = m_base_session.footprint_bytes();
        if (m_base_mtp) tot += m_base_mtp->footprint_bytes();
        for (const auto& sl : m_slots) {
            if (sl.sess) tot += sl.sess->footprint_bytes();
            tot += static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab_size) * sizeof(float);
            if (m_has_hidden) {
                tot += static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_hidden_size) * sizeof(float);
            }
            if (sl.mtp_sess) {
                tot += sl.mtp_sess->footprint_bytes();
                tot += static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_mtp_vocab_size) * sizeof(float);
                if (m_mtp_has_hidden) {
                    tot += static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_hidden_size) * sizeof(float);
                }
            }
        }
        if (m_radix) tot += m_radix->footprint_bytes();
        return tot;
    }

    size_t active_resident_bytes() const {
        if (m_hibernated.load()) return 0ULL;
        size_t tot = m_base_session.active_resident_bytes();
        if (m_base_mtp) tot += m_base_mtp->active_resident_bytes();
        for (const auto& sl : m_slots) {
            if (sl.sess) tot += sl.sess->active_resident_bytes();
            tot += sl.out_buf.capacity() * sizeof(float);
            tot += sl.hid_buf.capacity() * sizeof(float);
            if (sl.mtp_sess) {
                tot += sl.mtp_sess->active_resident_bytes();
                tot += sl.mtp_out_buf.capacity() * sizeof(float);
                tot += sl.mtp_hid_buf.capacity() * sizeof(float);
            }
        }
        if (m_radix) tot += m_radix->active_resident_bytes();
        return tot;
    }

    void hibernate() {
        while (m_active_count.load() > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        std::lock_guard<std::mutex> lk(m_q_mtx);
        if (m_hibernated.load()) return;
        for (auto& sl : m_slots) {
            if (sl.sess) sl.sess->hibernate();
            if (sl.mtp_sess) sl.mtp_sess->hibernate();
            std::vector<float>().swap(sl.out_buf);
            std::vector<float>().swap(sl.hid_buf);
            std::vector<float>().swap(sl.mtp_out_buf);
            std::vector<float>().swap(sl.mtp_hid_buf);
        }
        m_mtp_radix_snaps.clear();
        if (m_radix) m_radix->hibernate();
        if (m_base_mtp) m_base_mtp->hibernate();
        m_base_session.hibernate();
        m_hibernated.store(true);
    }

    void wake(bool prefetch = true) {
        std::lock_guard<std::mutex> lk(m_q_mtx);
        if (!m_hibernated.load()) return;
        m_base_session.wake(prefetch);
        if (m_base_mtp) m_base_mtp->wake(prefetch);
        for (auto& sl : m_slots) {
            if (sl.sess) sl.sess->wake(false);
            sl.out_buf.assign(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab_size), 0.0f);
            if (m_has_hidden) {
                sl.hid_buf.assign(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_hidden_size), 0.0f);
            }
            if (sl.mtp_sess) {
                sl.mtp_sess->wake(false);
                sl.mtp_out_buf.assign(static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_mtp_vocab_size), 0.0f);
                if (m_mtp_has_hidden) {
                    sl.mtp_hid_buf.assign(static_cast<size_t>(m_mtp_max_out_seq) * static_cast<size_t>(m_hidden_size), 0.0f);
                }
                sl.last_h.assign(static_cast<size_t>(m_hidden_size), 0.0f);
            }
        }
        if (m_radix) m_radix->wake();
        m_hibernated.store(false);
    }

    std::shared_ptr<RequestState> submit(RequestSpec spec) {
        auto st = std::make_shared<RequestState>();
        PendingItem item{
            .spec = std::move(spec),
            .state = st
        };
        {
            std::lock_guard<std::mutex> lk(m_q_mtx);
            m_pending.push_back(std::move(item));
        }
        m_q_cv.notify_one();
        return st;
    }

private:
    struct MtpRadixSnap {
        int mtp_seq = 0;
        std::vector<uint8_t> mtp_kv;
        std::vector<uint8_t> mtp_rec;
        std::vector<float> boundary_h;
    };

    struct PendingItem {
        RequestSpec spec;
        std::shared_ptr<RequestState> state;
    };

    struct ActiveSlot {
        bool busy = false;
        std::unique_ptr<Session> sess;
        std::unique_ptr<Session> mtp_sess;
        std::vector<float> out_buf;
        std::vector<float> hid_buf;
        std::vector<float> mtp_out_buf;
        std::vector<float> mtp_hid_buf;
        std::vector<float> last_h;
        bool has_last_h = false;
        int committed_seq = 0;
        std::vector<int64_t> uncommitted;
        std::vector<uint8_t> saved_rec_snap;
        int saved_rec_seq = -1;
        bool use_slot_mtp = false;
        std::shared_ptr<RequestState> req_state;
        RequestSpec spec;
        int lora_tag = 0;
        int radix_node = 0;
        int committed_pages = 0;
        std::vector<int> pinned_blocks;
        std::vector<int64_t> all_ids;
        std::vector<int32_t> gen_ids;
        size_t raw_utf8_cursor = 0;
        int64_t next_tok = 0;
        int max_new = 1;
        int prefill_tokens = 0;
        int cached_tokens = 0;
        int prefill_chunks = 0;
        int forward_passes = 0;
        int jump_tokens = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        int spec_rollbacks = 0;
        double ttft_ms = 0.0;
        std::chrono::steady_clock::time_point decode_t0;
        std::unique_ptr<JsonConstraint> grammar;
        uint64_t rng_state = 1;
    };

    void init_mtp_base(const std::string& mtp_model_path, int mtp_spec_k) {
        if (!m_has_hidden) {
            throw std::invalid_argument("ContinuousBatchServerEngine MTP requires backbone exported with pre_norm_hidden");
        }
        m_base_mtp = std::make_unique<Session>(mtp_model_path, m_backend_path, m_enable_uma);
        if (m_base_mtp->num_inputs() != 2 || m_base_mtp->num_outputs() < 1) {
            throw std::invalid_argument("MTP .otplan must have 2 inputs and >= 1 output");
        }
        TensorInfo mi0 = m_base_mtp->input_info(0);
        TensorInfo mo0 = m_base_mtp->output_info(0);
        m_mtp_max_seq = (mi0.shape.size() >= 2) ? mi0.shape[1] : m_max_seq_len;
        m_mtp_max_out_seq = (mo0.shape.size() >= 2 && mo0.shape[1] > 0) ? mo0.shape[1] : m_mtp_max_seq;
        m_mtp_vocab_size = mo0.shape.back();
        m_mtp_has_hidden = (m_base_mtp->num_outputs() >= 2);
        m_mtp_rec_bytes = m_base_mtp->recurrent_state_bytes();
        m_mtp_spec_k = mtp_spec_k > 0 ? mtp_spec_k : 1;
    }

    static float next_u(uint64_t& s) noexcept {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        uint64_t r = s * 0x2545F4914F6CDD1DULL;
        return static_cast<float>((r >> 40) & 0xFFFFFFULL) / static_cast<float>(0x1000000ULL);
    }

    int run_slot_forward(ActiveSlot& sl, std::span<const int64_t> ids) {
        const void* in_bufs[1] = {ids.data()};
        int in_ndims[1] = {2};
        int shp0[2] = {1, static_cast<int>(ids.size())};
        const int* in_shapes[1] = {shp0};
        if (m_has_hidden) {
            void* out_bufs[2] = {sl.out_buf.data(), sl.hid_buf.data()};
            int out_ndims[2] = {0, 0};
            int oshp0[8] = {0};
            int oshp1[8] = {0};
            int* out_shapes[2] = {oshp0, oshp1};
            size_t out_nb[2] = {0, 0};
            sl.sess->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
            sl.forward_passes++;
            return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
        }
        void* out_bufs[1] = {sl.out_buf.data()};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nb[1] = {0};
        sl.sess->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
        sl.forward_passes++;
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    int run_slot_mtp_forward(ActiveSlot& sl, const int64_t* ids_ptr, const float* hid_ptr, int seq_len) {
        const void* in_bufs[2] = {ids_ptr, hid_ptr};
        int in_ndims[2] = {2, 3};
        int shp0[2] = {1, seq_len};
        int shp1[3] = {1, seq_len, m_hidden_size};
        const int* in_shapes[2] = {shp0, shp1};
        if (m_mtp_has_hidden) {
            void* out_bufs[2] = {sl.mtp_out_buf.data(), sl.mtp_hid_buf.data()};
            int out_ndims[2] = {0, 0};
            int oshp0[8] = {0};
            int oshp1[8] = {0};
            int* out_shapes[2] = {oshp0, oshp1};
            size_t out_nb[2] = {0, 0};
            sl.mtp_sess->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
            return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
        }
        void* out_bufs[1] = {sl.mtp_out_buf.data()};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nb[1] = {0};
        sl.mtp_sess->run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    void maybe_commit_new_pages(ActiveSlot& sl) {
        int pt = m_radix->page_tokens();
        size_t bb = m_radix->block_bytes();
        if (pt <= 0 || (bb == 0 && m_rec_bytes == 0)) return;
        int cur_kv = sl.sess->state_seq_len();
        int avail_pages = std::min(cur_kv, static_cast<int>(sl.all_ids.size())) / pt;
        std::vector<uint8_t> page_buf;
        std::span<const int64_t> all_span(sl.all_ids);
        while (sl.committed_pages < avail_pages) {
            int p_start = sl.committed_pages * pt;
            if (m_rec_bytes > 0 && (p_start + pt) != cur_kv) {
                break;
            }
            if (bb > 0) {
                if (page_buf.empty()) page_buf.resize(bb);
                if (!sl.sess->export_kv_range(p_start, pt, std::span<uint8_t>(page_buf))) break;
            }
            std::vector<uint8_t> rec_snap;
            if (m_rec_bytes > 0) {
                rec_snap = sl.sess->export_recurrent_state();
                if (rec_snap.size() != m_rec_bytes) break;
            }
            int pb = -1;
            sl.radix_node = m_radix->commit_page_and_pin(
                sl.radix_node,
                sl.lora_tag,
                all_span.subspan(static_cast<size_t>(p_start), static_cast<size_t>(pt)),
                std::span<const uint8_t>(page_buf),
                &pb,
                std::span<const uint8_t>(rec_snap)
            );
            if (pb >= 0) sl.pinned_blocks.push_back(pb);
            sl.committed_pages++;
        }
    }

    int64_t sample_slot(ActiveSlot& sl, const float* logits) {
        float u = next_u(sl.rng_state);
        if (sl.grammar) {
            const auto& bm = sl.grammar->compute_bitmask();
            return m_sampler.sample_f32_masked(logits, m_vocab_size, bm, sl.all_ids, sl.spec.sampling, u);
        }
        return m_sampler.sample_f32(logits, m_vocab_size, sl.all_ids, sl.spec.sampling, u);
    }

    void emit_stream_delta(ActiveSlot& sl, bool flush_final) {
        std::string decoded = m_tokenizer.decode(std::span<const int32_t>(sl.gen_ids), true);
        if (decoded.size() <= sl.raw_utf8_cursor) return;
        size_t valid_end = decoded.size();
        if (!flush_final) {
            size_t i = decoded.size();
            int cont = 0;
            while (i > sl.raw_utf8_cursor && cont < 3) {
                unsigned char c = static_cast<unsigned char>(decoded[i - 1]);
                if ((c & 0xC0U) == 0x80U) {
                    i--;
                    cont++;
                } else {
                    size_t need = 1;
                    if ((c & 0xE0U) == 0xC0U) need = 2;
                    else if ((c & 0xF0U) == 0xE0U) need = 3;
                    else if ((c & 0xF8U) == 0xF0U) need = 4;
                    if (static_cast<size_t>(cont + 1) < need) valid_end = i - 1;
                    break;
                }
            }
        }
        if (valid_end > sl.raw_utf8_cursor) {
            std::string chunk = decoded.substr(sl.raw_utf8_cursor, valid_end - sl.raw_utf8_cursor);
            sl.raw_utf8_cursor = valid_end;
            if (!chunk.empty()) {
                std::lock_guard<std::mutex> lk(sl.req_state->mtx);
                sl.req_state->full_text += chunk;
                sl.req_state->stream_chunks.push_back(std::move(chunk));
                sl.req_state->cv.notify_all();
            }
        }
    }

    void retire_slot(ActiveSlot& sl, const std::string& reason) {
        if (reason == "cancelled") {
            m_cancelled_requests.fetch_add(1);
        } else {
            emit_stream_delta(sl, true);
        }
        auto t1 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t1 - sl.decode_t0).count();
        int dec_after_first = std::max(0, static_cast<int>(sl.gen_ids.size()) - 1);
        {
            std::lock_guard<std::mutex> lk(sl.req_state->mtx);
            GenerationStats& gs = sl.req_state->stats;
            gs.prefill_tokens = sl.prefill_tokens;
            gs.generated_tokens = static_cast<int>(sl.gen_ids.size());
            gs.active_kv_seq_len = sl.sess->state_seq_len() + static_cast<int>(sl.uncommitted.size());
            gs.ttft_ms = sl.ttft_ms;
            gs.decode_total_ms = dec_ms;
            gs.decode_tok_per_sec = (dec_after_first > 0 && dec_ms > 0.0) ? (dec_after_first * 1000.0 / dec_ms) : 0.0;
            gs.prefix_cache_hit_tokens = sl.cached_tokens;
            gs.prefill_chunks = sl.prefill_chunks;
            gs.forward_passes = sl.forward_passes;
            gs.spec_drafted_tokens = sl.spec_drafted;
            gs.spec_accepted_tokens = sl.spec_accepted;
            gs.spec_rollbacks = sl.spec_rollbacks;
            gs.mtp_enabled = sl.use_slot_mtp;
            gs.draft_model_enabled = sl.use_slot_mtp;
            gs.grammar_constrained = (sl.grammar != nullptr);
            gs.stop_reason = reason;
            sl.req_state->jump_forward_tokens = sl.jump_tokens;
            sl.req_state->finished = true;
        }
        sl.req_state->cv.notify_all();
        m_radix->unpin_blocks(std::span<const int>(sl.pinned_blocks));
        sl.pinned_blocks.clear();
        sl.uncommitted.clear();
        sl.saved_rec_snap.clear();
        sl.sess->detach_lora();
        sl.grammar.reset();
        sl.req_state.reset();
        sl.busy = false;
    }

    std::vector<int64_t> encode_messages(std::span<const ChatMessage> messages) const {
        std::string prompt;
        if (m_template == ChatTemplateKind::ChatML) {
            for (const auto& m : messages) {
                prompt += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
            prompt += "<|im_start|>assistant\n";
        } else if (m_template == ChatTemplateKind::Llama3) {
            for (const auto& m : messages) {
                prompt += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            }
            prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        } else {
            for (size_t i = 0; i < messages.size(); ++i) {
                if (i > 0) prompt += "\n";
                prompt += messages[i].content;
            }
        }
        bool add_bos = (m_template != ChatTemplateKind::ChatML);
        auto ids32 = m_tokenizer.encode(prompt, add_bos, false);
        if (ids32.empty()) ids32.push_back(m_tokenizer.bos_id() >= 0 ? m_tokenizer.bos_id() : 0);
        std::vector<int64_t> out(ids32.begin(), ids32.end());
        int cap = std::max(1, m_max_seq_len - 2);
        if (static_cast<int>(out.size()) > cap) {
            out.erase(out.begin(), out.end() - cap);
        }
        return out;
    }

    void admit_request(ActiveSlot& sl, PendingItem&& item) {
        if (item.state->is_cancelled()) {
            m_cancelled_requests.fetch_add(1);
            {
                std::lock_guard<std::mutex> lk(item.state->mtx);
                item.state->stats.stop_reason = "cancelled";
                item.state->finished = true;
            }
            item.state->cv.notify_all();
            return;
        }
        sl.busy = true;
        sl.spec = std::move(item.spec);
        sl.req_state = std::move(item.state);
        sl.all_ids.clear();
        sl.gen_ids.clear();
        sl.pinned_blocks.clear();
        sl.uncommitted.clear();
        sl.saved_rec_snap.clear();
        sl.saved_rec_seq = -1;
        sl.has_last_h = false;
        sl.committed_seq = 0;
        sl.raw_utf8_cursor = 0;
        sl.committed_pages = 0;
        sl.radix_node = 0;
        sl.prefill_chunks = 0;
        sl.forward_passes = 0;
        sl.jump_tokens = 0;
        sl.spec_drafted = 0;
        sl.spec_accepted = 0;
        sl.spec_rollbacks = 0;
        sl.decode_t0 = std::chrono::steady_clock::now();
        sl.rng_state = (m_rng_seed ^ (++m_req_counter * 0x9E3779B97F4A7C15ULL)) | 1ULL;

        try {
            sl.sess->reset_state();
            if (sl.mtp_sess) sl.mtp_sess->reset_state();
            sl.sess->detach_lora();
            sl.lora_tag = 0;
            if (!sl.spec.lora_name.empty()) {
                std::lock_guard<std::mutex> lk(m_q_mtx);
                auto it = m_loras.find(sl.spec.lora_name);
                if (it == m_loras.end()) {
                    throw std::invalid_argument("Unknown LoRA adapter model: " + sl.spec.lora_name);
                }
                sl.sess->attach_lora(*it->second, sl.spec.lora_scale);
                sl.lora_tag = m_lora_tags[sl.spec.lora_name];
            }

            sl.grammar.reset();
            if (sl.spec.has_tools && !sl.spec.tools_schema_json.empty()) {
                sl.grammar = std::make_unique<JsonConstraint>(
                    JsonConstraint::from_schema(sl.spec.tools_schema_json, m_tokenizer, m_vocab_size, m_stop_ids)
                );
            } else if (!sl.spec.json_schema_str.empty()) {
                sl.grammar = std::make_unique<JsonConstraint>(
                    JsonConstraint::from_schema(sl.spec.json_schema_str, m_tokenizer, m_vocab_size, m_stop_ids)
                );
            } else if (sl.spec.json_mode) {
                sl.grammar = std::make_unique<JsonConstraint>(
                    JsonConstraint::from_json_mode(m_tokenizer, m_vocab_size, m_stop_ids)
                );
            }

            sl.use_slot_mtp = (sl.mtp_sess != nullptr) && (sl.lora_tag == 0) && (sl.grammar == nullptr) && (m_mtp_spec_k >= 1);

            std::vector<int64_t> prompt_ids = encode_messages(sl.spec.messages);
            std::span<const int64_t> prompt_span(prompt_ids);
            sl.prefill_tokens = static_cast<int>(prompt_ids.size());
            int avail_gen = std::max(1, m_max_seq_len - sl.prefill_tokens);
            sl.max_new = std::min(std::max(1, sl.spec.max_new_tokens), avail_gen);

            auto t_pre0 = std::chrono::steady_clock::now();
            auto pm = m_radix->match_and_pin_prefix(prompt_span, sl.lora_tag, true);
            std::vector<float> prev_boundary_h(static_cast<size_t>(m_hidden_size), 0.0f);
            bool has_prev_bh = false;
            if (sl.use_slot_mtp && pm.matched_tokens > 0) {
                auto mit = m_mtp_radix_snaps.find(pm.last_node_id);
                if (mit == m_mtp_radix_snaps.end()) {
                    m_radix->unpin_blocks(std::span<const int>(pm.pinned_blocks));
                    pm = RadixPagedKVManager::PrefixMatch{};
                } else {
                    const auto& msnap = mit->second;
                    if (sl.mtp_sess->kv_bytes_per_token() > 0 && msnap.mtp_seq > 0) {
                        sl.mtp_sess->import_kv_prefix(msnap.mtp_seq, std::span<const uint8_t>(msnap.mtp_kv));
                    } else {
                        sl.mtp_sess->reset_state();
                        sl.mtp_sess->set_state_seq_len(msnap.mtp_seq);
                    }
                    if (m_mtp_rec_bytes > 0 && !msnap.mtp_rec.empty()) {
                        sl.mtp_sess->import_recurrent_state(std::span<const uint8_t>(msnap.mtp_rec));
                    }
                    prev_boundary_h = msnap.boundary_h;
                    has_prev_bh = true;
                }
            }
            sl.radix_node = pm.last_node_id;
            sl.pinned_blocks = pm.pinned_blocks;
            sl.cached_tokens = pm.matched_tokens;
            sl.committed_pages = static_cast<int>(pm.pinned_blocks.size());

            int pt = m_radix->page_tokens();
            if (pm.matched_tokens > 0) {
                if (m_kv_bpt > 0) {
                    for (size_t bi = 0; bi < pm.pinned_blocks.size(); ++bi) {
                        auto pspan = m_radix->block_span(pm.pinned_blocks[bi]);
                        int dst_off = static_cast<int>(bi) * pt;
                        sl.sess->import_kv_range(dst_off, pt, pm.matched_tokens, pspan);
                    }
                } else {
                    sl.sess->set_state_seq_len(pm.matched_tokens);
                }
                if (m_rec_bytes > 0 && !pm.recurrent_snapshot.empty()) {
                    sl.sess->import_recurrent_state(std::span<const uint8_t>(pm.recurrent_snapshot));
                }
            }
            sl.all_ids.assign(prompt_ids.begin(), prompt_ids.begin() + pm.matched_tokens);

            int cur = pm.matched_tokens;
            int last_out_s = 1;
            while (cur < sl.prefill_tokens) {
                if (sl.req_state->is_cancelled()) {
                    retire_slot(sl, "cancelled");
                    return;
                }
                int c_len = std::min(m_prefill_chunk, sl.prefill_tokens - cur);
                if ((m_rec_bytes > 0 || sl.use_slot_mtp) && pt > 0) {
                    int next_page_end = ((cur / pt) + 1) * pt;
                    if (next_page_end <= sl.prefill_tokens && (next_page_end - cur) < c_len) {
                        c_len = next_page_end - cur;
                    }
                }
                last_out_s = run_slot_forward(sl, prompt_span.subspan(static_cast<size_t>(cur), static_cast<size_t>(c_len)));
                if (sl.use_slot_mtp && m_has_hidden) {
                    if (cur == 0) {
                        if (c_len > 1 && sl.mtp_sess->state_seq_len() + c_len - 1 <= m_mtp_max_seq) {
                            run_slot_mtp_forward(sl, prompt_ids.data() + 1, sl.hid_buf.data(), c_len - 1);
                        }
                    } else if (has_prev_bh && sl.mtp_sess->state_seq_len() + c_len <= m_mtp_max_seq) {
                        std::vector<float> m_h(static_cast<size_t>(c_len) * static_cast<size_t>(m_hidden_size), 0.0f);
                        std::memcpy(m_h.data(), prev_boundary_h.data(), static_cast<size_t>(m_hidden_size) * sizeof(float));
                        if (c_len > 1) {
                            std::memcpy(
                                m_h.data() + static_cast<size_t>(m_hidden_size),
                                sl.hid_buf.data(),
                                static_cast<size_t>(c_len - 1) * static_cast<size_t>(m_hidden_size) * sizeof(float)
                            );
                        }
                        run_slot_mtp_forward(sl, prompt_ids.data() + cur, m_h.data(), c_len);
                    }
                    std::memcpy(
                        prev_boundary_h.data(),
                        sl.hid_buf.data() + static_cast<size_t>(c_len - 1) * static_cast<size_t>(m_hidden_size),
                        static_cast<size_t>(m_hidden_size) * sizeof(float)
                    );
                    has_prev_bh = true;
                    sl.last_h = prev_boundary_h;
                    sl.has_last_h = true;
                }
                sl.all_ids.insert(sl.all_ids.end(), prompt_ids.begin() + cur, prompt_ids.begin() + cur + c_len);
                cur += c_len;
                sl.prefill_chunks++;
                int prev_node = sl.radix_node;
                maybe_commit_new_pages(sl);
                if (sl.use_slot_mtp && sl.radix_node != prev_node && sl.radix_node > 0 && cur == sl.committed_pages * pt) {
                    MtpRadixSnap msnap;
                    msnap.mtp_seq = sl.mtp_sess->state_seq_len();
                    if (sl.mtp_sess->kv_bytes_per_token() > 0 && msnap.mtp_seq > 0) {
                        msnap.mtp_kv = sl.mtp_sess->export_kv_prefix(msnap.mtp_seq);
                    }
                    if (m_mtp_rec_bytes > 0) {
                        msnap.mtp_rec = sl.mtp_sess->export_recurrent_state();
                    }
                    msnap.boundary_h = prev_boundary_h;
                    m_mtp_radix_snaps[sl.radix_node] = std::move(msnap);
                }
            }
            sl.committed_seq = sl.sess->state_seq_len();

            if (sl.grammar) {
                auto jf = sl.grammar->try_jump_forward_tokens(m_tokenizer);
                if (!jf.empty()) {
                    std::vector<int64_t> jf64;
                    for (int32_t tid : jf) {
                        if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new) break;
                        if (static_cast<int>(sl.all_ids.size()) >= m_max_seq_len - 1) break;
                        if (!sl.grammar->commit_token(tid)) break;
                        sl.gen_ids.push_back(tid);
                        jf64.push_back(static_cast<int64_t>(tid));
                    }
                    if (!jf64.empty()) {
                        sl.jump_tokens += static_cast<int>(jf64.size());
                        m_total_jump_tokens.fetch_add(jf64.size());
                        last_out_s = run_slot_forward(sl, std::span<const int64_t>(jf64));
                        sl.all_ids.insert(sl.all_ids.end(), jf64.begin(), jf64.end());
                        sl.committed_seq = sl.sess->state_seq_len();
                        maybe_commit_new_pages(sl);
                        emit_stream_delta(sl, false);
                        if (sl.grammar->is_self_delimited_complete()) {
                            auto t_pre1 = std::chrono::steady_clock::now();
                            sl.ttft_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
                            sl.decode_t0 = t_pre1;
                            retire_slot(sl, "grammar_complete");
                            return;
                        }
                        if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new) {
                            auto t_pre1 = std::chrono::steady_clock::now();
                            sl.ttft_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
                            sl.decode_t0 = t_pre1;
                            retire_slot(sl, "max_tokens");
                            return;
                        }
                    }
                }
            }

            const float* last_logits = sl.out_buf.data() + static_cast<size_t>(last_out_s - 1) * static_cast<size_t>(m_vocab_size);
            sl.next_tok = sample_slot(sl, last_logits);
            auto t_pre1 = std::chrono::steady_clock::now();
            sl.ttft_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
            sl.decode_t0 = t_pre1;

            int32_t tok32 = static_cast<int32_t>(sl.next_tok);
            if (m_stop_ids.contains(tok32) && (!sl.grammar || sl.grammar->is_complete())) {
                retire_slot(sl, "stop_token");
                return;
            }
            if (sl.grammar && !sl.grammar->commit_token(tok32)) {
                retire_slot(sl, "grammar_complete");
                return;
            }
            sl.gen_ids.push_back(tok32);
            sl.all_ids.push_back(sl.next_tok);
            emit_stream_delta(sl, false);

            if (sl.grammar && sl.grammar->is_self_delimited_complete()) {
                retire_slot(sl, "grammar_complete");
                return;
            }
            if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new ||
                static_cast<int>(sl.all_ids.size()) >= m_max_seq_len) {
                retire_slot(sl, "max_tokens");
                return;
            }
        } catch (const std::exception& ex) {
            {
                std::lock_guard<std::mutex> lk(sl.req_state->mtx);
                sl.req_state->error_msg = ex.what();
                sl.req_state->finished = true;
            }
            sl.req_state->cv.notify_all();
            m_radix->unpin_blocks(std::span<const int>(sl.pinned_blocks));
            sl.pinned_blocks.clear();
            sl.uncommitted.clear();
            sl.saved_rec_snap.clear();
            sl.sess->detach_lora();
            sl.grammar.reset();
            sl.req_state.reset();
            sl.busy = false;
        }
    }

    void step_decode_slot_mtp(ActiveSlot& sl) {
        int cur_logical = sl.committed_seq + static_cast<int>(sl.uncommitted.size());
        if (cur_logical + 1 > m_max_seq_len) {
            retire_slot(sl, "context_limit");
            return;
        }

        if (static_cast<int>(sl.uncommitted.size()) >= 6 ||
            static_cast<int>(sl.uncommitted.size()) + 1 + m_mtp_spec_k > m_max_out_seq) {
            run_slot_forward(sl, std::span<const int64_t>(sl.uncommitted));
            sl.committed_seq = sl.sess->state_seq_len();
            sl.uncommitted.clear();
            sl.saved_rec_snap.clear();
            sl.saved_rec_seq = -1;
            maybe_commit_new_pages(sl);
            cur_logical = sl.committed_seq;
        }

        int rem_gen = sl.max_new - static_cast<int>(sl.gen_ids.size());
        int rem_ctx = m_max_seq_len - cur_logical - 1;
        int rem_out = std::max(0, m_max_out_seq - static_cast<int>(sl.uncommitted.size()) - 1);
        int cur_k = std::min({m_mtp_spec_k, rem_gen, rem_ctx, rem_out});
        if (sl.mtp_sess->state_seq_len() + 1 + cur_k > m_mtp_max_seq) {
            cur_k = 0;
        }

        if (cur_k <= 0 || !sl.has_last_h) {
            std::vector<int64_t> step_seq = sl.uncommitted;
            step_seq.push_back(sl.next_tok);
            sl.uncommitted.clear();
            int out_s = run_slot_forward(sl, std::span<const int64_t>(step_seq));
            sl.committed_seq = sl.sess->state_seq_len();
            sl.saved_rec_snap.clear();
            sl.saved_rec_seq = -1;
            maybe_commit_new_pages(sl);
            if (sl.has_last_h && sl.mtp_sess->state_seq_len() + 1 <= m_mtp_max_seq) {
                run_slot_mtp_forward(sl, &sl.next_tok, sl.last_h.data(), 1);
            }
            std::memcpy(
                sl.last_h.data(),
                sl.hid_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_hidden_size),
                static_cast<size_t>(m_hidden_size) * sizeof(float)
            );
            sl.has_last_h = true;
            const float* logits = sl.out_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_vocab_size);
            sl.next_tok = sample_slot(sl, logits);
            int32_t tok32 = static_cast<int32_t>(sl.next_tok);
            if (m_stop_ids.contains(tok32)) {
                retire_slot(sl, "stop_token");
                return;
            }
            sl.gen_ids.push_back(tok32);
            sl.all_ids.push_back(sl.next_tok);
            emit_stream_delta(sl, false);
            if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new || sl.committed_seq >= m_max_seq_len) {
                retire_slot(sl, "max_tokens");
            }
            return;
        }

        int mos0 = run_slot_mtp_forward(sl, &sl.next_tok, sl.last_h.data(), 1);
        int mtp_base_seq = sl.mtp_sess->state_seq_len();
        const float* mrow0 = sl.mtp_out_buf.data() + static_cast<size_t>(mos0 - 1) * static_cast<size_t>(m_mtp_vocab_size);
        int lim = std::min(m_mtp_vocab_size, m_vocab_size);
        int best0 = 0;
        float bv0 = mrow0[0];
        for (int v = 1; v < lim; ++v) {
            if (mrow0[v] > bv0) {
                bv0 = mrow0[v];
                best0 = v;
            }
        }
        std::vector<int64_t> drafts;
        drafts.push_back(static_cast<int64_t>(best0));

        if (cur_k > 1 && m_mtp_has_hidden) {
            std::vector<float> cur_mh(
                sl.mtp_hid_buf.begin() + static_cast<ptrdiff_t>((mos0 - 1) * m_hidden_size),
                sl.mtp_hid_buf.begin() + static_cast<ptrdiff_t>(mos0 * m_hidden_size)
            );
            std::vector<uint8_t> mtp_rec_snap = (m_mtp_rec_bytes > 0) ? sl.mtp_sess->export_recurrent_state() : std::vector<uint8_t>{};
            int64_t cur_d = drafts[0];
            for (int si = 1; si < cur_k; ++si) {
                int mos_i = run_slot_mtp_forward(sl, &cur_d, cur_mh.data(), 1);
                const float* mrow_i = sl.mtp_out_buf.data() + static_cast<size_t>(mos_i - 1) * static_cast<size_t>(m_mtp_vocab_size);
                int bi = 0;
                float bvi = mrow_i[0];
                for (int v = 1; v < lim; ++v) {
                    if (mrow_i[v] > bvi) {
                        bvi = mrow_i[v];
                        bi = v;
                    }
                }
                drafts.push_back(static_cast<int64_t>(bi));
                cur_d = static_cast<int64_t>(bi);
                std::memcpy(
                    cur_mh.data(),
                    sl.mtp_hid_buf.data() + static_cast<size_t>(mos_i - 1) * static_cast<size_t>(m_hidden_size),
                    static_cast<size_t>(m_hidden_size) * sizeof(float)
                );
            }
            sl.mtp_sess->set_state_seq_len(mtp_base_seq);
            if (m_mtp_rec_bytes > 0 && !mtp_rec_snap.empty()) {
                sl.mtp_sess->import_recurrent_state(std::span<const uint8_t>(mtp_rec_snap));
            }
        }

        int m_cnt = static_cast<int>(drafts.size());
        sl.spec_drafted += m_cnt;
        m_total_spec_drafted.fetch_add(static_cast<uint64_t>(m_cnt));

        if (m_rec_bytes > 0 && (sl.saved_rec_snap.empty() || sl.saved_rec_seq != sl.committed_seq)) {
            sl.saved_rec_snap = sl.sess->export_recurrent_state();
            sl.saved_rec_seq = sl.committed_seq;
        }

        int u_len = static_cast<int>(sl.uncommitted.size());
        std::vector<int64_t> verify_seq;
        verify_seq.reserve(static_cast<size_t>(u_len + 1 + m_cnt));
        verify_seq.insert(verify_seq.end(), sl.uncommitted.begin(), sl.uncommitted.end());
        verify_seq.push_back(sl.next_tok);
        verify_seq.insert(verify_seq.end(), drafts.begin(), drafts.end());

        run_slot_forward(sl, std::span<const int64_t>(verify_seq));

        int accepted = 0;
        int64_t replacement_tok = 0;
        for (int j = 0; j < m_cnt; ++j) {
            const float* row_j = sl.out_buf.data() + static_cast<size_t>(u_len + j) * static_cast<size_t>(m_vocab_size);
            int64_t cand_t = sample_slot(sl, row_j);
            if (cand_t == drafts[static_cast<size_t>(j)]) {
                accepted++;
                sl.spec_accepted++;
                m_total_spec_accepted.fetch_add(1);
                int32_t c32 = static_cast<int32_t>(cand_t);
                if (m_stop_ids.contains(c32)) {
                    if (accepted < m_cnt) {
                        sl.sess->set_state_seq_len(sl.committed_seq);
                        if (m_rec_bytes > 0 && !sl.saved_rec_snap.empty()) {
                            sl.sess->import_recurrent_state(std::span<const uint8_t>(sl.saved_rec_snap));
                        }
                        sl.uncommitted.push_back(sl.next_tok);
                        for (int a = 0; a < accepted - 1; ++a) sl.uncommitted.push_back(drafts[static_cast<size_t>(a)]);
                        sl.spec_rollbacks++;
                    } else {
                        sl.committed_seq = sl.sess->state_seq_len();
                        sl.uncommitted.clear();
                    }
                    retire_slot(sl, "stop_token");
                    return;
                }
                sl.gen_ids.push_back(c32);
                sl.all_ids.push_back(cand_t);
                emit_stream_delta(sl, false);
                if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new) {
                    if (accepted < m_cnt) {
                        sl.sess->set_state_seq_len(sl.committed_seq);
                        if (m_rec_bytes > 0 && !sl.saved_rec_snap.empty()) {
                            sl.sess->import_recurrent_state(std::span<const uint8_t>(sl.saved_rec_snap));
                        }
                        sl.uncommitted.push_back(sl.next_tok);
                        for (int a = 0; a < accepted; ++a) sl.uncommitted.push_back(drafts[static_cast<size_t>(a)]);
                        sl.spec_rollbacks++;
                    } else {
                        sl.committed_seq = sl.sess->state_seq_len();
                        sl.uncommitted.clear();
                    }
                    retire_slot(sl, "max_tokens");
                    return;
                }
            } else {
                replacement_tok = cand_t;
                break;
            }
        }

        if (accepted == m_cnt) {
            sl.committed_seq = sl.sess->state_seq_len();
            sl.uncommitted.clear();
            sl.saved_rec_snap.clear();
            sl.saved_rec_seq = -1;
            maybe_commit_new_pages(sl);
            if (m_cnt > 0 && sl.mtp_sess->state_seq_len() + m_cnt <= m_mtp_max_seq) {
                run_slot_mtp_forward(
                    sl,
                    drafts.data(),
                    sl.hid_buf.data() + static_cast<size_t>(u_len) * static_cast<size_t>(m_hidden_size),
                    m_cnt
                );
            }
            std::memcpy(
                sl.last_h.data(),
                sl.hid_buf.data() + static_cast<size_t>(u_len + m_cnt) * static_cast<size_t>(m_hidden_size),
                static_cast<size_t>(m_hidden_size) * sizeof(float)
            );
            sl.next_tok = sample_slot(sl, sl.out_buf.data() + static_cast<size_t>(u_len + m_cnt) * static_cast<size_t>(m_vocab_size));
        } else {
            sl.sess->set_state_seq_len(sl.committed_seq);
            if (m_rec_bytes > 0 && !sl.saved_rec_snap.empty()) {
                sl.sess->import_recurrent_state(std::span<const uint8_t>(sl.saved_rec_snap));
            }
            sl.spec_rollbacks++;
            if (accepted > 0 && sl.mtp_sess->state_seq_len() + accepted <= m_mtp_max_seq) {
                run_slot_mtp_forward(
                    sl,
                    drafts.data(),
                    sl.hid_buf.data() + static_cast<size_t>(u_len) * static_cast<size_t>(m_hidden_size),
                    accepted
                );
            }
            sl.uncommitted.push_back(sl.next_tok);
            for (int a = 0; a < accepted; ++a) sl.uncommitted.push_back(drafts[static_cast<size_t>(a)]);
            std::memcpy(
                sl.last_h.data(),
                sl.hid_buf.data() + static_cast<size_t>(u_len + accepted) * static_cast<size_t>(m_hidden_size),
                static_cast<size_t>(m_hidden_size) * sizeof(float)
            );
            sl.next_tok = replacement_tok;
        }

        int32_t bonus32 = static_cast<int32_t>(sl.next_tok);
        if (m_stop_ids.contains(bonus32)) {
            retire_slot(sl, "stop_token");
            return;
        }
        sl.gen_ids.push_back(bonus32);
        sl.all_ids.push_back(sl.next_tok);
        emit_stream_delta(sl, false);
        if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new ||
            (sl.committed_seq + static_cast<int>(sl.uncommitted.size())) >= m_max_seq_len) {
            retire_slot(sl, "max_tokens");
        }
    }

    void step_decode_slot(ActiveSlot& sl) {
        if (sl.req_state->is_cancelled()) {
            retire_slot(sl, "cancelled");
            return;
        }
        try {
            if (sl.use_slot_mtp) {
                step_decode_slot_mtp(sl);
                return;
            }

            std::vector<int64_t> step_tokens;
            step_tokens.push_back(sl.next_tok);

            if (sl.grammar) {
                auto jf = sl.grammar->try_jump_forward_tokens(m_tokenizer);
                for (int32_t tid : jf) {
                    if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new) break;
                    if (sl.sess->state_seq_len() + static_cast<int>(step_tokens.size()) >= m_max_seq_len) break;
                    if (!sl.grammar->commit_token(tid)) break;
                    sl.gen_ids.push_back(tid);
                    sl.all_ids.push_back(static_cast<int64_t>(tid));
                    step_tokens.push_back(static_cast<int64_t>(tid));
                    sl.jump_tokens++;
                    m_total_jump_tokens.fetch_add(1);
                }
                if (step_tokens.size() > 1) emit_stream_delta(sl, false);
                if (sl.grammar->is_self_delimited_complete()) {
                    retire_slot(sl, "grammar_complete");
                    return;
                }
                if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new) {
                    retire_slot(sl, "max_tokens");
                    return;
                }
            }

            if (sl.sess->state_seq_len() + static_cast<int>(step_tokens.size()) > m_max_seq_len) {
                retire_slot(sl, "context_limit");
                return;
            }

            int out_s = run_slot_forward(sl, std::span<const int64_t>(step_tokens));
            sl.committed_seq = sl.sess->state_seq_len();
            maybe_commit_new_pages(sl);

            const float* logits = sl.out_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_vocab_size);
            sl.next_tok = sample_slot(sl, logits);
            int32_t tok32 = static_cast<int32_t>(sl.next_tok);
            if (m_stop_ids.contains(tok32) && (!sl.grammar || sl.grammar->is_complete())) {
                retire_slot(sl, "stop_token");
                return;
            }
            if (sl.grammar && !sl.grammar->commit_token(tok32)) {
                retire_slot(sl, "grammar_complete");
                return;
            }
            sl.gen_ids.push_back(tok32);
            sl.all_ids.push_back(sl.next_tok);
            emit_stream_delta(sl, false);

            if (sl.grammar && sl.grammar->is_self_delimited_complete()) {
                retire_slot(sl, "grammar_complete");
                return;
            }
            if (static_cast<int>(sl.gen_ids.size()) >= sl.max_new ||
                sl.sess->state_seq_len() >= m_max_seq_len) {
                retire_slot(sl, "max_tokens");
                return;
            }
        } catch (const std::exception& ex) {
            {
                std::lock_guard<std::mutex> lk(sl.req_state->mtx);
                sl.req_state->error_msg = ex.what();
                sl.req_state->finished = true;
            }
            sl.req_state->cv.notify_all();
            m_radix->unpin_blocks(std::span<const int>(sl.pinned_blocks));
            sl.pinned_blocks.clear();
            sl.uncommitted.clear();
            sl.saved_rec_snap.clear();
            sl.sess->detach_lora();
            sl.grammar.reset();
            sl.req_state.reset();
            sl.busy = false;
        }
    }

    void scheduler_loop(std::stop_token stoken) {
        while (true) {
            int busy_cnt = 0;
            for (const auto& sl : m_slots) {
                if (sl.busy) busy_cnt++;
            }
            m_active_count.store(busy_cnt);
            {
                std::unique_lock<std::mutex> lk(m_q_mtx);
                if (busy_cnt == 0 && m_pending.empty()) {
                    m_q_cv.wait(lk, stoken, [this]() { return !m_pending.empty(); });
                }
                if (stoken.stop_requested() && busy_cnt == 0 && m_pending.empty()) break;
            }

            for (auto& sl : m_slots) {
                if (sl.busy) continue;
                PendingItem item;
                bool has_item = false;
                {
                    std::lock_guard<std::mutex> lk(m_q_mtx);
                    if (!m_pending.empty()) {
                        item = std::move(m_pending.front());
                        m_pending.pop_front();
                        has_item = true;
                    }
                }
                if (!has_item) break;
                admit_request(sl, std::move(item));
            }

            int active_now = 0;
            for (const auto& sl : m_slots) {
                if (sl.busy) active_now++;
            }
            m_active_count.store(active_now);
            int prev_peak = m_peak_batch.load();
            while (active_now > prev_peak && !m_peak_batch.compare_exchange_weak(prev_peak, active_now)) {}

            for (auto& sl : m_slots) {
                if (sl.busy) {
                    step_decode_slot(sl);
                }
            }
        }
    }

    ChatTemplateKind detect_template() const {
        auto probe_single = [this](std::string_view tok) -> bool {
            auto ids = m_tokenizer.encode(tok, false, false);
            return ids.size() == 1 && m_tokenizer.decode(ids, false) == tok;
        };
        if (probe_single("<|im_start|>") && probe_single("<|im_end|>")) return ChatTemplateKind::ChatML;
        if (probe_single("<|start_header_id|>") && probe_single("<|eot_id|>")) return ChatTemplateKind::Llama3;
        return ChatTemplateKind::Raw;
    }

    void init_stop_tokens() {
        if (m_tokenizer.eos_id() >= 0) m_stop_ids.insert(static_cast<int32_t>(m_tokenizer.eos_id()));
        const char* cands[] = {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eos|>", "</s>"};
        for (const char* c : cands) {
            auto ids = m_tokenizer.encode(c, false, false);
            if (ids.size() == 1 && m_tokenizer.decode(ids, false) == c) m_stop_ids.insert(ids[0]);
        }
    }

    Session m_base_session;
    std::unique_ptr<Session> m_base_mtp;
    BPETokenizer m_tokenizer;
    LLMSampler m_sampler;
    std::string m_backend_path;
    int m_max_batch = 8;
    int m_prefill_chunk = 256;
    bool m_enable_uma = false;
    int m_max_seq_len = 64;
    int m_max_out_seq = 64;
    int m_vocab_size = 0;
    int m_hidden_size = 0;
    bool m_has_hidden = false;
    size_t m_kv_bpt = 0;
    size_t m_rec_bytes = 0;
    int m_mtp_max_seq = 0;
    int m_mtp_max_out_seq = 0;
    int m_mtp_vocab_size = 0;
    int m_mtp_spec_k = 1;
    bool m_mtp_has_hidden = false;
    size_t m_mtp_rec_bytes = 0;
    ChatTemplateKind m_template = ChatTemplateKind::Raw;
    std::unordered_set<int32_t> m_stop_ids;
    std::unique_ptr<RadixPagedKVManager> m_radix;
    std::vector<ActiveSlot> m_slots;
    std::unordered_map<int, MtpRadixSnap> m_mtp_radix_snaps;

    mutable std::mutex m_q_mtx;
    std::condition_variable_any m_q_cv;
    std::deque<PendingItem> m_pending;
    std::unordered_map<std::string, std::unique_ptr<LoraAdapter>> m_loras;
    std::unordered_map<std::string, int> m_lora_tags;
    uint64_t m_rng_seed = 1;
    uint64_t m_req_counter = 0;
    std::atomic<int> m_peak_batch{0};
    std::atomic<int> m_active_count{0};
    std::atomic<uint64_t> m_total_jump_tokens{0};
    std::atomic<uint64_t> m_total_spec_accepted{0};
    std::atomic<uint64_t> m_total_spec_drafted{0};
    std::atomic<uint64_t> m_cancelled_requests{0};
    std::atomic<bool> m_hibernated{false};
    std::jthread m_worker;
};

}

#endif
