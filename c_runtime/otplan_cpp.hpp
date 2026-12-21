#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_CPP_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_CPP_HPP

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "otplan_runtime.h"

namespace ot {

template <typename T>
concept ContiguousTensorElement = std::is_trivially_copyable_v<T> && !std::is_same_v<std::remove_cv_t<T>, bool>;

struct TensorInfo {
    std::string name;
    int dtype = 0;
    std::vector<int> shape;
    size_t nbytes = 0;
};

struct DynamicOutput {
    std::vector<int> shape;
    std::vector<uint8_t> data;

    std::span<const uint8_t> bytes() const noexcept { return data; }
    std::span<uint8_t> writable_bytes() noexcept { return data; }

    template <ContiguousTensorElement T>
    std::span<const T> view_as() const {
        if (data.size() % sizeof(T) != 0) {
            throw std::invalid_argument("DynamicOutput byte size is not aligned to element type");
        }
        return std::span<const T>(reinterpret_cast<const T*>(data.data()), data.size() / sizeof(T));
    }
};

struct GdnWyTelemetryStats {
    bool available = false;
    uint64_t total_calls = 0;
    uint64_t wy_fp16_tc_calls = 0;
    uint64_t wy_bf16_tc_calls = 0;
    uint64_t wy_fp32_calls = 0;
    uint64_t scalar_seq_calls = 0;
    uint64_t total_chunks = 0;
    uint64_t total_tokens = 0;
    uint64_t mma_16x16x16_tiles = 0;
    uint64_t block_ut16_inversions = 0;
    uint64_t state_io_bytes_saved = 0;
    int last_chunk_size = 0;
    int last_effective_tc_mode = 0;
};

struct NsaTelemetryStats {
    bool available = false;
    uint64_t prefill_calls = 0;
    uint64_t paged_decode_calls = 0;
    uint64_t fp16_tc_calls = 0;
    uint64_t bf16_tc_calls = 0;
    uint64_t fp32_calls = 0;
    uint64_t total_candidate_blocks = 0;
    uint64_t selected_active_blocks = 0;
    uint64_t skipped_kv_blocks = 0;
    uint64_t mma_16x16x16_tiles = 0;
    uint64_t kv_bytes_actual_read = 0;
    uint64_t kv_bytes_dense_baseline = 0;
    uint64_t kv_bytes_saved = 0;
    int last_block_size = 0;
    int last_top_k_blocks = 0;
    int last_window_tokens = 0;
    int last_effective_tc_mode = 0;
};

struct NsaInt4TelemetryStats {
    bool available = false;
    uint64_t int4_paged_decode_calls = 0;
    uint64_t hadamard_rotations = 0;
    uint64_t int4_kv_bytes_actual_read = 0;
    uint64_t fp16_nsa_kv_bytes_equiv = 0;
    uint64_t dense_fp16_kv_bytes_baseline = 0;
    uint64_t pool_resident_int4_bytes = 0;
    uint64_t pool_resident_fp16_bytes = 0;
    uint64_t int4_unpacked_vectors = 0;
    int last_use_hadamard = 0;
    int last_key_group_size = 0;
    int last_hadamard_block_dim = 0;
    int last_effective_tc_mode = 0;

    double dram_reduction_vs_dense_fp16() const noexcept {
        return (int4_kv_bytes_actual_read > 0 && dense_fp16_kv_bytes_baseline > 0)
            ? (static_cast<double>(dense_fp16_kv_bytes_baseline) / static_cast<double>(int4_kv_bytes_actual_read))
            : 1.0;
    }

    double dram_reduction_vs_fp16_nsa() const noexcept {
        return (int4_kv_bytes_actual_read > 0 && fp16_nsa_kv_bytes_equiv > 0)
            ? (static_cast<double>(fp16_nsa_kv_bytes_equiv) / static_cast<double>(int4_kv_bytes_actual_read))
            : 1.0;
    }

    double pool_capacity_gain_vs_fp16() const noexcept {
        return (pool_resident_int4_bytes > 0 && pool_resident_fp16_bytes > 0)
            ? (static_cast<double>(pool_resident_fp16_bytes) / static_cast<double>(pool_resident_int4_bytes))
            : 1.0;
    }
};

struct VisionTcTelemetryStats {
    bool available = false;
    uint64_t linear_tc_calls = 0;
    uint64_t patch_tc_calls = 0;
    uint64_t fp16_tc_calls = 0;
    uint64_t bf16_tc_calls = 0;
    uint64_t fp32_calls = 0;
    uint64_t int4_linear_calls = 0;
    uint64_t awq_scaled_calls = 0;
    uint64_t hadamard_rotated_rows = 0;
    uint64_t fused_activation_calls = 0;
    uint64_t mma_16x16x16_tiles = 0;
    uint64_t weight_bytes_actual_read = 0;
    uint64_t weight_bytes_fp32_baseline = 0;
    int last_group_size = 0;
    int last_hadamard_block = 0;
    int last_act_mode = 0;
    int last_effective_tc_mode = 0;

    double weight_dram_reduction_vs_fp32() const noexcept {
        return (weight_bytes_actual_read > 0 && weight_bytes_fp32_baseline > 0)
            ? (static_cast<double>(weight_bytes_fp32_baseline) / static_cast<double>(weight_bytes_actual_read))
            : 1.0;
    }
};

struct SessionOptions {
    bool enable_uma = false;
    std::string trt_shim_path{};
    std::string trt_plugin_path{};
};

class LoraAdapter {
public:
    LoraAdapter(const std::string& lora_path, const std::string& backend_so_path) {
        if (!otplan_backend_open(&m_api, backend_so_path.c_str())) {
            throw std::runtime_error("Failed to open backend for LoraAdapter: " + backend_so_path);
        }
        if (!m_api.lora_load_file) {
            otplan_backend_close(&m_api);
            throw std::runtime_error("Backend does not support otlora_load_file");
        }
        m_lora = m_api.lora_load_file(lora_path.c_str());
        if (!m_lora) {
            otplan_backend_close(&m_api);
            throw std::runtime_error("Failed to load .otlora file: " + lora_path);
        }
    }

    LoraAdapter(std::span<const uint8_t> lora_bytes, const std::string& backend_so_path) {
        if (!otplan_backend_open(&m_api, backend_so_path.c_str())) {
            throw std::runtime_error("Failed to open backend for LoraAdapter: " + backend_so_path);
        }
        if (!m_api.lora_load_buffer) {
            otplan_backend_close(&m_api);
            throw std::runtime_error("Backend does not support otlora_load_buffer");
        }
        m_lora = m_api.lora_load_buffer(lora_bytes.data(), lora_bytes.size());
        if (!m_lora) {
            otplan_backend_close(&m_api);
            throw std::runtime_error("Failed to load .otlora from span");
        }
    }

    LoraAdapter(const LoraAdapter&) = delete;
    LoraAdapter& operator=(const LoraAdapter&) = delete;

    LoraAdapter(LoraAdapter&& o) noexcept : m_api(o.m_api), m_lora(o.m_lora) {
        std::memset(&o.m_api, 0, sizeof(o.m_api));
        o.m_lora = nullptr;
    }

    ~LoraAdapter() {
        if (m_lora && m_api.lora_destroy) m_api.lora_destroy(m_lora);
        otplan_backend_close(&m_api);
    }

    int num_entries() const { return (m_lora && m_api.lora_num_entries) ? m_api.lora_num_entries(m_lora) : 0; }
    const void* raw_handle() const { return m_lora; }

private:
    OTPlanBackend m_api{};
    void* m_lora = nullptr;
};

class Session {
public:
    Session(
        const std::string& plan_path,
        const std::string& backend_so_path,
        bool enable_uma = false,
        const std::string& trt_shim_path = "",
        const std::string& trt_plugin_path = ""
    ) {
        init_backend(backend_so_path, enable_uma, trt_shim_path, trt_plugin_path);
        m_handle = api().load_file(plan_path.c_str());
        if (!m_handle) {
            m_api_holder.reset();
            throw std::runtime_error("Failed to load .otplan model: " + plan_path);
        }
    }

    Session(
        const std::string& plan_path,
        const std::string& backend_so_path,
        const SessionOptions& opts
    ) : Session(plan_path, backend_so_path, opts.enable_uma, opts.trt_shim_path, opts.trt_plugin_path) {}

    Session(
        std::span<const uint8_t> plan_bytes,
        const std::string& backend_so_path,
        const SessionOptions& opts = {}
    ) {
        init_backend(backend_so_path, opts.enable_uma, opts.trt_shim_path, opts.trt_plugin_path);
        m_handle = api().load_buffer(plan_bytes.data(), plan_bytes.size());
        if (!m_handle) {
            m_api_holder.reset();
            throw std::runtime_error("Failed to load .otplan model from memory span");
        }
    }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Session(Session&& other) noexcept
        : m_api_holder(std::move(other.m_api_holder)),
          m_handle(other.m_handle) {
        other.m_handle = nullptr;
    }

    Session& operator=(Session&& other) noexcept {
        if (this != &other) {
            release_session();
            m_api_holder = std::move(other.m_api_holder);
            m_handle = other.m_handle;
            other.m_handle = nullptr;
        }
        return *this;
    }

    ~Session() {
        release_session();
    }

    Session(OTPlanBackend borrowed_api, void* cloned_handle, bool owns_dl)
        : m_api_holder(make_api_holder(borrowed_api, owns_dl)),
          m_handle(cloned_handle) {}

    static constexpr bool is_valid_hadamard_block(size_t block_size) noexcept {
        return std::has_single_bit(block_size);
    }

    Session clone_workspace() const {
        const OTPlanBackend& a = api();
        if (!a.clone_workspace) {
            throw std::runtime_error("Backend does not export otplan_clone_workspace");
        }
        if (!a.workspace_clone_holds_weights || !a.workspace_clone_holds_weights()) {
            throw std::runtime_error("Backend does not confirm independent shared-weight lifetime for clone_workspace");
        }
        if (!m_handle) {
            throw std::runtime_error("Cannot clone empty or moved-from Session");
        }
        void* ch = a.clone_workspace(m_handle);
        if (!ch) {
            throw std::runtime_error("otplan_clone_workspace failed");
        }
        return Session(m_api_holder, ch);
    }

    bool export_kv_range(int start_token, int num_tokens, void* out_buf, size_t buf_cap) const {
        if (!api().export_kv_range) return false;
        return api().export_kv_range(m_handle, start_token, num_tokens, out_buf, buf_cap) != 0;
    }

    bool export_kv_range(int start_token, int num_tokens, std::span<uint8_t> out_buf) const {
        return export_kv_range(start_token, num_tokens, out_buf.data(), out_buf.size());
    }

    bool import_kv_range(int dst_start_token, int num_tokens, int new_total_seq, const void* in_buf, size_t buf_size) {
        if (!api().import_kv_range) return false;
        return api().import_kv_range(m_handle, dst_start_token, num_tokens, new_total_seq, in_buf, buf_size) != 0;
    }

    bool import_kv_range(int dst_start_token, int num_tokens, int new_total_seq, std::span<const uint8_t> in_buf) {
        return import_kv_range(dst_start_token, num_tokens, new_total_seq, in_buf.data(), in_buf.size());
    }

    void attach_lora(const LoraAdapter& lora, float scale_mult = 1.0f) {
        if (!api().attach_lora || !api().attach_lora(m_handle, lora.raw_handle(), scale_mult)) {
            throw std::runtime_error("otplan_attach_lora failed");
        }
    }

    void attach_lora_raw(const void* lora_handle, float scale_mult = 1.0f) {
        if (!api().attach_lora || !api().attach_lora(m_handle, lora_handle, scale_mult)) {
            throw std::runtime_error("otplan_attach_lora failed");
        }
    }

    void detach_lora() {
        if (api().detach_lora) api().detach_lora(m_handle);
    }

    int active_lora_entries() const {
        return api().active_lora_entries ? api().active_lora_entries(m_handle) : 0;
    }

    const OTPlanBackend& raw_api() const { return api(); }
    void* raw_handle() const { return m_handle; }

    int num_inputs() const { return api().num_inputs(m_handle); }
    int num_outputs() const { return api().num_outputs(m_handle); }
    int num_steps() const { return api().num_steps(m_handle); }
    size_t arena_bytes() const { return api().arena_bytes(m_handle); }
    size_t unpooled_bytes() const { return api().unpooled_bytes(m_handle); }
    bool is_cuda() const { return api().is_cuda != 0; }
    bool is_mmapped() const { return api().is_mmapped ? (api().is_mmapped(m_handle) != 0) : false; }
    bool is_hibernated() const { return api().is_hibernated ? (api().is_hibernated(m_handle) != 0) : false; }
    size_t footprint_bytes() const { return api().footprint_bytes ? api().footprint_bytes(m_handle) : (arena_bytes() + unpooled_bytes()); }
    size_t active_resident_bytes() const { return api().active_resident_bytes ? api().active_resident_bytes(m_handle) : footprint_bytes(); }
    void hibernate() { if (api().hibernate && !api().hibernate(m_handle)) throw std::runtime_error("otplan_hibernate failed"); }
    void wake(bool prefetch = true) { if (api().wake && !api().wake(m_handle, prefetch ? 1 : 0)) throw std::runtime_error("otplan_wake failed"); }
    bool uma_session_pool_active() const { return api().uma_session_pool_active ? (api().uma_session_pool_active(m_handle) != 0) : false; }
    bool uma_ro_fallback_used() const { return api().uma_ro_fallback_used ? (api().uma_ro_fallback_used(m_handle) != 0) : false; }
    bool kv_inplace_active() const { return api().kv_inplace_active ? (api().kv_inplace_active(m_handle) != 0) : false; }

    void configure_trt_bridge(const std::string& shim_so, const std::string& plugin_so = "") {
        if (api().set_trt_shim_path) {
            api().set_trt_shim_path(
                shim_so.empty() ? nullptr : shim_so.c_str(),
                plugin_so.empty() ? nullptr : plugin_so.c_str()
            );
        }
    }

    bool cuda_graph_captured() const { return api().cuda_graph_captured ? (api().cuda_graph_captured(m_handle) != 0) : false; }
    int cuda_graph_launches() const { return api().cuda_graph_launches ? api().cuda_graph_launches(m_handle) : 0; }
    bool has_step_decode_sample() const { return api().step_decode_sample != nullptr; }

    void set_state_seq_len(int new_seq_len) {
        if (!api().set_state_seq_len || !api().set_state_seq_len(m_handle, new_seq_len)) {
            throw std::runtime_error("otplan_set_state_seq_len failed");
        }
    }

    void evict_kv_window(int sink_tokens, int keep_recent) {
        if (!api().evict_kv_window || !api().evict_kv_window(m_handle, sink_tokens, keep_recent)) {
            throw std::runtime_error("otplan_evict_kv_window failed");
        }
    }

    int64_t step_decode_sample_one(
        int64_t input_tok,
        std::span<const int64_t> history,
        int top_k,
        float temperature,
        float top_p,
        float min_p,
        float repetition_penalty,
        float presence_penalty,
        float frequency_penalty,
        float rng_u
    ) {
        if (!api().step_decode_sample) {
            throw std::runtime_error("Backend does not export otplan_step_decode_sample");
        }
        int64_t out_tok = 0;
        int ok = api().step_decode_sample(
            m_handle,
            &input_tok,
            1,
            history.empty() ? nullptr : history.data(),
            static_cast<int>(history.size()),
            top_k,
            temperature,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            &rng_u,
            &out_tok
        );
        if (!ok) {
            throw std::runtime_error("otplan_step_decode_sample failed");
        }
        return out_tok;
    }

    bool has_step_decode_sample_masked() const { return api().step_decode_sample_masked != nullptr; }

    int64_t step_decode_sample_masked_one(
        int64_t input_tok,
        std::span<const int64_t> history,
        std::span<const uint32_t> allowed_bitmask,
        int top_k,
        float temperature,
        float top_p,
        float min_p,
        float repetition_penalty,
        float presence_penalty,
        float frequency_penalty,
        float rng_u
    ) {
        if (!api().step_decode_sample_masked) {
            throw std::runtime_error("Backend does not export otplan_step_decode_sample_masked");
        }
        int64_t out_tok = 0;
        int ok = api().step_decode_sample_masked(
            m_handle,
            &input_tok,
            1,
            history.empty() ? nullptr : history.data(),
            static_cast<int>(history.size()),
            allowed_bitmask.empty() ? nullptr : allowed_bitmask.data(),
            static_cast<int>(allowed_bitmask.size()),
            top_k,
            temperature,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            &rng_u,
            &out_tok
        );
        if (!ok) {
            throw std::runtime_error("otplan_step_decode_sample_masked failed");
        }
        return out_tok;
    }

    int state_seq_len() const { return api().state_seq_len ? api().state_seq_len(m_handle) : 0; }

    size_t kv_bytes_per_token() const {
        return api().kv_bytes_per_token ? api().kv_bytes_per_token(m_handle) : 0;
    }

    size_t recurrent_state_bytes() const {
        return api().recurrent_state_bytes ? api().recurrent_state_bytes(m_handle) : 0;
    }

    bool export_recurrent_state(void* out_buf, size_t buf_cap) const {
        if (!api().export_recurrent_state) return false;
        return api().export_recurrent_state(m_handle, out_buf, buf_cap) != 0;
    }

    bool export_recurrent_state(std::span<uint8_t> out_buf) const {
        return export_recurrent_state(out_buf.data(), out_buf.size());
    }

    std::vector<uint8_t> export_recurrent_state() const {
        size_t nb = recurrent_state_bytes();
        if (nb == 0) return {};
        std::vector<uint8_t> out(nb, 0);
        if (!export_recurrent_state(out.data(), out.size())) {
            throw std::runtime_error("otplan_export_recurrent_state failed");
        }
        return out;
    }

    bool import_recurrent_state(const void* in_buf, size_t buf_size) {
        if (!api().import_recurrent_state) return false;
        return api().import_recurrent_state(m_handle, in_buf, buf_size) != 0;
    }

    bool import_recurrent_state(std::span<const uint8_t> in_buf) {
        if (in_buf.empty() && recurrent_state_bytes() == 0) return true;
        return import_recurrent_state(in_buf.data(), in_buf.size());
    }

    std::vector<uint8_t> export_kv_prefix(int num_tokens) const {
        if (!api().export_kv_prefix) {
            throw std::runtime_error("Backend does not export otplan_export_kv_prefix");
        }
        if (num_tokens < 0 || num_tokens > state_seq_len()) {
            throw std::invalid_argument("Invalid num_tokens for export_kv_prefix");
        }
        size_t bpt = kv_bytes_per_token();
        size_t total_b = static_cast<size_t>(num_tokens) * bpt;
        std::vector<uint8_t> out(total_b, 0);
        if (total_b > 0) {
            if (!api().export_kv_prefix(m_handle, num_tokens, out.data(), total_b)) {
                throw std::runtime_error("otplan_export_kv_prefix failed");
            }
        }
        return out;
    }

    void import_kv_prefix(int num_tokens, std::span<const uint8_t> blob) {
        import_kv_prefix(num_tokens, blob.data(), blob.size());
    }

    void import_kv_prefix(int num_tokens, const uint8_t* data, size_t len) {
        if (!api().import_kv_prefix) {
            throw std::runtime_error("Backend does not export otplan_import_kv_prefix");
        }
        size_t bpt = kv_bytes_per_token();
        if (num_tokens < 0 || len != static_cast<size_t>(num_tokens) * bpt) {
            throw std::invalid_argument("KV prefix byte size mismatch");
        }
        if (num_tokens == 0) {
            reset_state();
            return;
        }
        if (!api().import_kv_prefix(m_handle, num_tokens, data, len)) {
            throw std::runtime_error("otplan_import_kv_prefix failed");
        }
    }

    void save_kv_snapshot_file(const std::string& path, std::span<const int32_t> token_ids) const {
        int n_tok = static_cast<int>(token_ids.size());
        size_t bpt_sz = kv_bytes_per_token();
        std::vector<uint8_t> blob = (bpt_sz > 0 && n_tok > 0) ? export_kv_prefix(n_tok) : std::vector<uint8_t>{};
        size_t rec_sz = recurrent_state_bytes();
        uint32_t u_ntok = static_cast<uint32_t>(n_tok);
        uint64_t bpt = static_cast<uint64_t>(bpt_sz);
        uint64_t kv_len = static_cast<uint64_t>(blob.size());
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Failed to open .otkv output file: " + path);
        if (rec_sz > 0) {
            if (n_tok != state_seq_len()) {
                throw std::invalid_argument("Hybrid recurrent .otkv snapshot requires token_ids.size() == state_seq_len()");
            }
            std::vector<uint8_t> rec_blob = export_recurrent_state();
            uint32_t ver = 2;
            uint64_t rec_len = static_cast<uint64_t>(rec_blob.size());
            const char magic2[8] = {'O', 'T', 'K', 'V', '0', '2', '\0', '\0'};
            ofs.write(magic2, 8);
            ofs.write(reinterpret_cast<const char*>(&ver), 4);
            ofs.write(reinterpret_cast<const char*>(&u_ntok), 4);
            ofs.write(reinterpret_cast<const char*>(&bpt), 8);
            ofs.write(reinterpret_cast<const char*>(&kv_len), 8);
            ofs.write(reinterpret_cast<const char*>(&rec_len), 8);
            if (n_tok > 0) {
                ofs.write(reinterpret_cast<const char*>(token_ids.data()), static_cast<std::streamsize>(token_ids.size_bytes()));
            }
            if (!blob.empty()) {
                ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
            }
            if (!rec_blob.empty()) {
                ofs.write(reinterpret_cast<const char*>(rec_blob.data()), static_cast<std::streamsize>(rec_blob.size()));
            }
            return;
        }
        uint32_t ver = 1;
        const char magic[8] = {'O', 'T', 'K', 'V', '0', '1', '\0', '\0'};
        ofs.write(magic, 8);
        ofs.write(reinterpret_cast<const char*>(&ver), 4);
        ofs.write(reinterpret_cast<const char*>(&u_ntok), 4);
        ofs.write(reinterpret_cast<const char*>(&bpt), 8);
        ofs.write(reinterpret_cast<const char*>(&kv_len), 8);
        if (n_tok > 0) {
            ofs.write(reinterpret_cast<const char*>(token_ids.data()), static_cast<std::streamsize>(token_ids.size_bytes()));
        }
        if (!blob.empty()) {
            ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }
    }

    std::vector<int32_t> load_kv_snapshot_file(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Failed to open .otkv snapshot file: " + path);
        char magic[8] = {0};
        uint32_t ver = 0, u_ntok = 0;
        uint64_t bpt = 0, kv_len = 0;
        ifs.read(magic, 8);
        ifs.read(reinterpret_cast<char*>(&ver), 4);
        ifs.read(reinterpret_cast<char*>(&u_ntok), 4);
        ifs.read(reinterpret_cast<char*>(&bpt), 8);
        ifs.read(reinterpret_cast<char*>(&kv_len), 8);
        if (ifs && std::memcmp(magic, "OTKV02\0\0", 8) == 0 && ver == 2) {
            uint64_t rec_len = 0;
            ifs.read(reinterpret_cast<char*>(&rec_len), 8);
            if (!ifs || bpt != static_cast<uint64_t>(kv_bytes_per_token()) || rec_len != static_cast<uint64_t>(recurrent_state_bytes())) {
                throw std::runtime_error("Mismatched hybrid KV or recurrent byte size in .otkv v2 snapshot");
            }
            std::vector<int32_t> toks(static_cast<size_t>(u_ntok), 0);
            if (u_ntok > 0) {
                ifs.read(reinterpret_cast<char*>(toks.data()), static_cast<std::streamsize>(toks.size() * sizeof(int32_t)));
            }
            std::vector<uint8_t> blob(static_cast<size_t>(kv_len), 0);
            if (kv_len > 0) {
                ifs.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
            }
            std::vector<uint8_t> rec_blob(static_cast<size_t>(rec_len), 0);
            if (rec_len > 0) {
                ifs.read(reinterpret_cast<char*>(rec_blob.data()), static_cast<std::streamsize>(rec_blob.size()));
            }
            if (!ifs) throw std::runtime_error("Truncated .otkv v2 payload in: " + path);
            if (kv_bytes_per_token() > 0 && u_ntok > 0) {
                import_kv_prefix(static_cast<int>(u_ntok), std::span<const uint8_t>(blob));
            } else {
                reset_state();
                set_state_seq_len(static_cast<int>(u_ntok));
            }
            if (rec_len > 0 && !import_recurrent_state(std::span<const uint8_t>(rec_blob))) {
                throw std::runtime_error("Failed to import recurrent state from .otkv v2 snapshot");
            }
            return toks;
        }
        if (!ifs || std::memcmp(magic, "OTKV01\0\0", 8) != 0 || ver != 1) {
            throw std::runtime_error("Invalid .otkv header in: " + path);
        }
        if (bpt != static_cast<uint64_t>(kv_bytes_per_token())) {
            throw std::runtime_error("Mismatched kv_bytes_per_token in .otkv snapshot");
        }
        std::vector<int32_t> toks(static_cast<size_t>(u_ntok), 0);
        if (u_ntok > 0) {
            ifs.read(reinterpret_cast<char*>(toks.data()), static_cast<std::streamsize>(toks.size() * sizeof(int32_t)));
        }
        std::vector<uint8_t> blob(static_cast<size_t>(kv_len), 0);
        if (kv_len > 0) {
            ifs.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }
        if (!ifs) throw std::runtime_error("Truncated .otkv payload in: " + path);
        import_kv_prefix(static_cast<int>(u_ntok), std::span<const uint8_t>(blob));
        return toks;
    }

    bool uma_zero_copy_enabled() const {
        return (m_api_holder && m_api_holder->get_uma) ? (m_api_holder->get_uma() != 0) : false;
    }

    void set_uma_zero_copy(bool enable) {
        if (m_api_holder && m_api_holder->set_uma) m_api_holder->set_uma(enable ? 1 : 0);
    }

    size_t uma_zero_copy_hits() const {
        return (m_api_holder && m_api_holder->uma_hits) ? m_api_holder->uma_hits() : 0;
    }

    void* alloc_uma_buffer(size_t nbytes) const {
        return (m_api_holder && m_api_holder->uma_alloc) ? m_api_holder->uma_alloc(nbytes) : nullptr;
    }

    void free_uma_buffer(void* ptr) const {
        if (ptr && m_api_holder && m_api_holder->uma_free) m_api_holder->uma_free(ptr);
    }

    template <ContiguousTensorElement T>
    std::span<T> alloc_uma_span(size_t elem_count) const {
        if (elem_count == 0) return {};
        void* raw = alloc_uma_buffer(elem_count * sizeof(T));
        if (!raw) return {};
        return std::span<T>(static_cast<T*>(raw), elem_count);
    }

    template <ContiguousTensorElement T>
    void free_uma_span(std::span<T> buf) const {
        if (!buf.empty()) free_uma_buffer(buf.data());
    }

    void reset_state() {
        if (api().reset_state && !api().reset_state(m_handle)) {
            throw std::runtime_error("otplan_reset_state failed");
        }
    }

    TensorInfo input_info(int index) const {
        int dt = 0, ndim = 0, shp[8] = {0};
        size_t nb = 0;
        if (!api().input_meta(m_handle, index, &dt, &ndim, shp, &nb)) {
            throw std::out_of_range("Invalid input index");
        }
        const char* nm = api().input_name(m_handle, index);
        return TensorInfo{nm ? nm : "", dt, std::vector<int>(shp, shp + ndim), nb};
    }

    TensorInfo output_info(int index) const {
        int dt = 0, ndim = 0, shp[8] = {0};
        size_t nb = 0;
        if (!api().output_meta(m_handle, index, &dt, &ndim, shp, &nb)) {
            throw std::out_of_range("Invalid output index");
        }
        const char* nm = api().output_name(m_handle, index);
        return TensorInfo{nm ? nm : "", dt, std::vector<int>(shp, shp + ndim), nb};
    }

    void run(std::span<const void* const> inputs, std::span<void* const> outputs) {
        if (static_cast<int>(inputs.size()) != num_inputs() || static_cast<int>(outputs.size()) != num_outputs()) {
            throw std::invalid_argument("Input or output buffer count mismatch");
        }
        const void* const* in_ptr = inputs.empty() ? nullptr : inputs.data();
        void* const* out_ptr = outputs.empty() ? nullptr : outputs.data();
        if (!api().execute(m_handle, in_ptr, out_ptr)) {
            throw std::runtime_error("otplan_execute failed");
        }
    }

    void run(const std::vector<const void*>& inputs, const std::vector<void*>& outputs) {
        run(std::span<const void* const>(inputs), std::span<void* const>(const_cast<void**>(outputs.data()), outputs.size()));
    }

    std::vector<std::vector<uint8_t>> run_allocated(std::span<const void* const> inputs) {
        int n_out = num_outputs();
        std::vector<std::vector<uint8_t>> buffers(static_cast<size_t>(n_out));
        std::vector<void*> ptrs(static_cast<size_t>(n_out), nullptr);
        for (int i = 0; i < n_out; ++i) {
            TensorInfo info = output_info(i);
            buffers[static_cast<size_t>(i)].resize(info.nbytes > 0 ? info.nbytes : 1, 0);
            ptrs[static_cast<size_t>(i)] = buffers[static_cast<size_t>(i)].data();
        }
        run(inputs, std::span<void* const>(ptrs));
        return buffers;
    }

    std::vector<std::vector<uint8_t>> run_allocated(const std::vector<const void*>& inputs) {
        return run_allocated(std::span<const void* const>(inputs));
    }

    void run_dynamic_preallocated(
        const void* const* input_buffers,
        const int* input_ndims,
        const int* const* input_shapes,
        void* const* output_buffers,
        int* output_ndims = nullptr,
        int* const* output_shapes = nullptr,
        size_t* output_nbytes = nullptr
    ) {
        if (!api().execute_dynamic) {
            throw std::runtime_error("Backend does not export otplan_execute_dynamic");
        }
        if (!api().execute_dynamic(
                m_handle,
                input_buffers,
                input_ndims,
                input_shapes,
                output_buffers,
                output_ndims,
                output_shapes,
                output_nbytes)) {
            throw std::runtime_error("otplan_execute_dynamic failed");
        }
    }

    std::vector<DynamicOutput> run_dynamic_allocated(
        const std::vector<const void*>& inputs,
        const std::vector<std::vector<int>>& input_shapes
    ) {
        if (!api().execute_dynamic) {
            throw std::runtime_error("Backend does not export otplan_execute_dynamic");
        }
        int n_in = num_inputs();
        int n_out = num_outputs();
        if (static_cast<int>(inputs.size()) != n_in || static_cast<int>(input_shapes.size()) != n_in) {
            throw std::invalid_argument("Dynamic input count mismatch");
        }
        std::vector<int> in_ndims(static_cast<size_t>(n_in), 0);
        std::vector<const int*> in_shp_ptrs(static_cast<size_t>(n_in), nullptr);
        for (int i = 0; i < n_in; ++i) {
            in_ndims[static_cast<size_t>(i)] = static_cast<int>(input_shapes[static_cast<size_t>(i)].size());
            in_shp_ptrs[static_cast<size_t>(i)] = input_shapes[static_cast<size_t>(i)].empty() ? nullptr : input_shapes[static_cast<size_t>(i)].data();
        }
        std::vector<int> out_ndims(static_cast<size_t>(n_out), 0);
        std::vector<int> out_shapes_flat(static_cast<size_t>(n_out) * 8U, 0);
        std::vector<int*> out_shp_ptrs(static_cast<size_t>(n_out), nullptr);
        std::vector<size_t> out_nbytes(static_cast<size_t>(n_out), 0);
        for (int o = 0; o < n_out; ++o) {
            out_shp_ptrs[static_cast<size_t>(o)] = out_shapes_flat.data() + static_cast<size_t>(o) * 8U;
        }
        const void* const* in_ptr = inputs.empty() ? nullptr : inputs.data();
        if (!api().execute_dynamic(
                m_handle,
                in_ptr,
                in_ndims.empty() ? nullptr : in_ndims.data(),
                in_shp_ptrs.empty() ? nullptr : in_shp_ptrs.data(),
                nullptr,
                out_ndims.empty() ? nullptr : out_ndims.data(),
                out_shp_ptrs.empty() ? nullptr : out_shp_ptrs.data(),
                out_nbytes.empty() ? nullptr : out_nbytes.data())) {
            throw std::runtime_error("otplan_execute_dynamic shape query failed");
        }
        std::vector<DynamicOutput> results(static_cast<size_t>(n_out));
        std::vector<void*> out_ptrs(static_cast<size_t>(n_out), nullptr);
        for (int o = 0; o < n_out; ++o) {
            int nd = out_ndims[static_cast<size_t>(o)];
            const int* sp = out_shp_ptrs[static_cast<size_t>(o)];
            results[static_cast<size_t>(o)].shape.assign(sp, sp + nd);
            size_t nb = out_nbytes[static_cast<size_t>(o)];
            results[static_cast<size_t>(o)].data.resize(nb > 0 ? nb : 1, 0);
            out_ptrs[static_cast<size_t>(o)] = results[static_cast<size_t>(o)].data.data();
        }
        if (!api().execute_dynamic(
                m_handle,
                in_ptr,
                in_ndims.empty() ? nullptr : in_ndims.data(),
                in_shp_ptrs.empty() ? nullptr : in_shp_ptrs.data(),
                out_ptrs.empty() ? nullptr : const_cast<void* const*>(out_ptrs.data()),
                out_ndims.empty() ? nullptr : out_ndims.data(),
                out_shp_ptrs.empty() ? nullptr : out_shp_ptrs.data(),
                out_nbytes.empty() ? nullptr : out_nbytes.data())) {
            throw std::runtime_error("otplan_execute_dynamic execution failed");
        }
        return results;
    }

    void reset_gdn_wy_stats() const noexcept {
        if (api().gdn_wy_reset_stats) api().gdn_wy_reset_stats();
    }

    bool set_gdn_wy_policy(int tc_mode, int chunk_size = 64, int min_wy_seq_len = 16) const noexcept {
        if (!api().gdn_wy_set_default_policy) return false;
        api().gdn_wy_set_default_policy(tc_mode, chunk_size, min_wy_seq_len);
        return true;
    }

    GdnWyTelemetryStats gdn_wy_stats() const noexcept {
        GdnWyTelemetryStats st{};
        if (!api().gdn_wy_get_stats) return st;
        uint64_t cnt[10] = {0};
        int prm[2] = {0};
        api().gdn_wy_get_stats(cnt, prm);
        st.available = true;
        st.total_calls = cnt[0];
        st.wy_fp16_tc_calls = cnt[1];
        st.wy_bf16_tc_calls = cnt[2];
        st.wy_fp32_calls = cnt[3];
        st.scalar_seq_calls = cnt[4];
        st.total_chunks = cnt[5];
        st.total_tokens = cnt[6];
        st.mma_16x16x16_tiles = cnt[7];
        st.block_ut16_inversions = cnt[8];
        st.state_io_bytes_saved = cnt[9];
        st.last_chunk_size = prm[0];
        st.last_effective_tc_mode = prm[1];
        return st;
    }


    void reset_nsa_stats() const noexcept {
        if (api().nsa_reset_stats) api().nsa_reset_stats();
    }

    bool set_nsa_policy(int tc_mode, int block_size = 64, int top_k_blocks = 4, int window_tokens = -1) const noexcept {
        if (!api().nsa_set_default_policy) return false;
        api().nsa_set_default_policy(tc_mode, block_size, top_k_blocks, window_tokens);
        return true;
    }

    NsaTelemetryStats nsa_stats() const noexcept {
        NsaTelemetryStats st{};
        if (!api().nsa_get_stats) return st;
        uint64_t cnt[12] = {0};
        int prm[4] = {0};
        api().nsa_get_stats(cnt, prm);
        st.available = true;
        st.prefill_calls = cnt[0];
        st.paged_decode_calls = cnt[1];
        st.fp16_tc_calls = cnt[2];
        st.bf16_tc_calls = cnt[3];
        st.fp32_calls = cnt[4];
        st.total_candidate_blocks = cnt[5];
        st.selected_active_blocks = cnt[6];
        st.skipped_kv_blocks = cnt[7];
        st.mma_16x16x16_tiles = cnt[8];
        st.kv_bytes_actual_read = cnt[9];
        st.kv_bytes_dense_baseline = cnt[10];
        st.kv_bytes_saved = cnt[11];
        st.last_block_size = prm[0];
        st.last_top_k_blocks = prm[1];
        st.last_window_tokens = prm[2];
        st.last_effective_tc_mode = prm[3];
        return st;
    }

    void reset_nsa_int4_stats() const noexcept {
        if (api().nsa_int4_reset_stats) api().nsa_int4_reset_stats();
    }

    NsaInt4TelemetryStats nsa_int4_stats() const noexcept {
        NsaInt4TelemetryStats st{};
        if (!api().nsa_int4_get_stats) return st;
        uint64_t cnt[8] = {0};
        int prm[4] = {0};
        api().nsa_int4_get_stats(cnt, prm);
        st.available = true;
        st.int4_paged_decode_calls = cnt[0];
        st.hadamard_rotations = cnt[1];
        st.int4_kv_bytes_actual_read = cnt[2];
        st.fp16_nsa_kv_bytes_equiv = cnt[3];
        st.dense_fp16_kv_bytes_baseline = cnt[4];
        st.pool_resident_int4_bytes = cnt[5];
        st.pool_resident_fp16_bytes = cnt[6];
        st.int4_unpacked_vectors = cnt[7];
        st.last_use_hadamard = prm[0];
        st.last_key_group_size = prm[1];
        st.last_hadamard_block_dim = prm[2];
        st.last_effective_tc_mode = prm[3];
        return st;
    }

    void reset_vision_tc_stats() const noexcept {
        if (api().vision_tc_reset_stats) api().vision_tc_reset_stats();
    }

    bool set_vision_tc_policy(int tc_mode, bool enable_patch_tc = true) const noexcept {
        if (!api().vision_tc_set_default_policy) return false;
        api().vision_tc_set_default_policy(tc_mode, enable_patch_tc ? 1 : 0);
        return true;
    }

    VisionTcTelemetryStats vision_tc_stats() const noexcept {
        VisionTcTelemetryStats st{};
        if (!api().vision_tc_get_stats) return st;
        uint64_t cnt[12] = {0};
        int prm[4] = {0};
        api().vision_tc_get_stats(cnt, prm);
        st.available = true;
        st.linear_tc_calls = cnt[0];
        st.patch_tc_calls = cnt[1];
        st.fp16_tc_calls = cnt[2];
        st.bf16_tc_calls = cnt[3];
        st.fp32_calls = cnt[4];
        st.int4_linear_calls = cnt[5];
        st.awq_scaled_calls = cnt[6];
        st.hadamard_rotated_rows = cnt[7];
        st.fused_activation_calls = cnt[8];
        st.mma_16x16x16_tiles = cnt[9];
        st.weight_bytes_actual_read = cnt[10];
        st.weight_bytes_fp32_baseline = cnt[11];
        st.last_group_size = prm[0];
        st.last_hadamard_block = prm[1];
        st.last_act_mode = prm[2];
        st.last_effective_tc_mode = prm[3];
        return st;
    }

    void reset_uma_peak() const noexcept {
        if (api().uma_reset_peak) api().uma_reset_peak();
    }

    bool set_profiler_enabled(bool enable) const noexcept {
        if (!api().profiler_set_enabled) return false;
        api().profiler_set_enabled(enable ? 1 : 0);
        return true;
    }

    bool profiler_enabled() const noexcept {
        return api().profiler_is_enabled ? (api().profiler_is_enabled() != 0) : false;
    }

    void reset_profiler() const noexcept {
        if (api().profiler_reset) api().profiler_reset();
    }

    std::string opcode_name(int opcode) const {
        const char* s = api().opcode_name ? api().opcode_name(opcode) : nullptr;
        return s ? std::string(s) : std::string("UnknownOp");
    }

private:
    struct ApiHolder {
        OTPlanBackend api{};
        bool owns_dl = false;
        void (*set_uma)(int) = nullptr;
        int (*get_uma)(void) = nullptr;
        size_t (*uma_hits)(void) = nullptr;
        void* (*uma_alloc)(size_t) = nullptr;
        void (*uma_free)(void*) = nullptr;

        ApiHolder(OTPlanBackend backend_api, bool own_dl) noexcept
            : api(backend_api), owns_dl(own_dl) {}

        ApiHolder(const ApiHolder&) = delete;
        ApiHolder& operator=(const ApiHolder&) = delete;

        void resolve_uma_symbols() noexcept {
            if (!api.dl_handle) return;
            *(void**)(&set_uma) = dlsym(api.dl_handle, "cuda_backend_set_uma_zero_copy");
            *(void**)(&get_uma) = dlsym(api.dl_handle, "cuda_backend_get_uma_zero_copy");
            *(void**)(&uma_hits) = dlsym(api.dl_handle, "cuda_backend_uma_zero_copy_hits");
            *(void**)(&uma_alloc) = dlsym(api.dl_handle, "cuda_uma_alloc");
            *(void**)(&uma_free) = dlsym(api.dl_handle, "cuda_uma_free");
        }

        ~ApiHolder() {
            if (owns_dl) {
                otplan_backend_close(&api);
            }
        }
    };

    static std::shared_ptr<ApiHolder> make_api_holder(OTPlanBackend backend_api, bool owns_dl) {
        try {
            return std::make_shared<ApiHolder>(backend_api, owns_dl);
        } catch (...) {
            if (owns_dl) {
                otplan_backend_close(&backend_api);
            }
            throw;
        }
    }

    Session(std::shared_ptr<ApiHolder> api_holder, void* cloned_handle) noexcept
        : m_api_holder(std::move(api_holder)),
          m_handle(cloned_handle) {}

    const OTPlanBackend& api() const noexcept {
        static const OTPlanBackend k_empty_api{};
        return m_api_holder ? m_api_holder->api : k_empty_api;
    }

    void release_session() noexcept {
        if (m_handle && m_api_holder && m_api_holder->api.destroy) {
            m_api_holder->api.destroy(m_handle);
        }
        m_handle = nullptr;
        m_api_holder.reset();
    }

    void init_backend(
        const std::string& backend_so_path,
        bool enable_uma,
        const std::string& trt_shim_path,
        const std::string& trt_plugin_path
    ) {
        OTPlanBackend opened{};
        if (!otplan_backend_open(&opened, backend_so_path.c_str())) {
            throw std::runtime_error("Failed to load backend library: " + backend_so_path);
        }
        m_api_holder = make_api_holder(opened, true);
        m_api_holder->resolve_uma_symbols();
        if (enable_uma && m_api_holder->set_uma) {
            m_api_holder->set_uma(1);
        }
        if ((!trt_shim_path.empty() || !trt_plugin_path.empty()) && m_api_holder->api.set_trt_shim_path) {
            m_api_holder->api.set_trt_shim_path(
                trt_shim_path.empty() ? nullptr : trt_shim_path.c_str(),
                trt_plugin_path.empty() ? nullptr : trt_plugin_path.c_str()
            );
        }
    }

    std::shared_ptr<ApiHolder> m_api_holder;
    void* m_handle = nullptr;
};

}

#endif
