#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_MODEL_POOL_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_MODEL_POOL_HPP

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "otplan_dinov3_sam2.hpp"
#include "otplan_paged_engine.hpp"
#include "otplan_vlm.hpp"
#include "otplan_qwen_vl_hybrid_mtp.hpp"

namespace ot {

enum class WorkloadKind {
    RawSession = 0,
    ChatLLM = 1,
    QwenVL = 2,
    DinoV3 = 3,
    Sam2 = 4,
    QwenVLHybridMTP = 5
};

enum class WorkloadResidency {
    Unloaded = 0,
    ParkedMmap = 1,
    Active = 2
};

enum class EvictionMode {
    ParkMmap = 0,
    ColdUnmap = 1
};

inline const char* workload_kind_name(WorkloadKind k) noexcept {
    switch (k) {
        case WorkloadKind::RawSession: return "raw_session";
        case WorkloadKind::ChatLLM: return "chat_llm";
        case WorkloadKind::QwenVL: return "qwen_vl";
        case WorkloadKind::DinoV3: return "dinov3";
        case WorkloadKind::Sam2: return "sam2";
        case WorkloadKind::QwenVLHybridMTP: return "qwen_vl_hybrid_mtp";
    }
    return "unknown";
}

inline const char* residency_name(WorkloadResidency r) noexcept {
    switch (r) {
        case WorkloadResidency::Unloaded: return "unloaded";
        case WorkloadResidency::ParkedMmap: return "parked_mmap";
        case WorkloadResidency::Active: return "active";
    }
    return "unknown";
}

inline const char* eviction_mode_name(EvictionMode m) noexcept {
    switch (m) {
        case EvictionMode::ParkMmap: return "park_mmap";
        case EvictionMode::ColdUnmap: return "cold_unmap";
    }
    return "unknown";
}

struct QwenVLBundle {
    QwenVLEngine engine;
    BPETokenizer tokenizer;
    QwenVLConfig cfg;

    QwenVLBundle(
        const std::string& llm_plan,
        const std::string& vision_plan,
        const std::string& embed_bin,
        const std::string& tok_path,
        const std::string& backend_so,
        const QwenVLConfig& in_cfg
    )
        : engine(llm_plan, vision_plan, embed_bin, backend_so, in_cfg),
          tokenizer(tok_path, backend_so),
          cfg(in_cfg) {}

    bool is_hibernated() const noexcept { return engine.is_hibernated(); }
    size_t footprint_bytes() const { return engine.footprint_bytes(); }
    size_t active_resident_bytes() const { return engine.active_resident_bytes(); }
    void hibernate() { engine.hibernate(); }
    void wake(bool prefetch = true) { engine.wake(prefetch); }
};

struct ModelPoolConfig {
    size_t uma_budget_bytes = 0;
    bool strict_exclusive = true;
    EvictionMode eviction_mode = EvictionMode::ParkMmap;
    bool prefetch_on_wake = true;
};

struct WorkloadStatus {
    std::string id;
    WorkloadKind kind = WorkloadKind::RawSession;
    WorkloadResidency residency = WorkloadResidency::Unloaded;
    int active_leases = 0;
    bool exclusive_held = false;
    size_t footprint_bytes = 0;
    size_t resident_bytes = 0;
    uint64_t load_count = 0;
    uint64_t wake_count = 0;
    uint64_t park_count = 0;
    uint64_t unload_count = 0;
    double last_wake_ms = 0.0;
};

struct PoolSnapshot {
    size_t uma_budget_bytes = 0;
    bool strict_exclusive = true;
    EvictionMode eviction_mode = EvictionMode::ParkMmap;
    size_t active_resident_bytes = 0;
    size_t peak_resident_bytes = 0;
    uint64_t hot_swap_count = 0;
    uint64_t park_evictions = 0;
    uint64_t cold_evictions = 0;
    double last_swap_ms = 0.0;
    std::string active_workload_id;
    std::vector<WorkloadStatus> workloads;
};

class ModelPool;

template <typename EngineT>
class ExclusiveLease {
public:
    ExclusiveLease() noexcept = default;
    ExclusiveLease(ModelPool* pool, std::string id, EngineT* ptr, double swap_ms, bool swapped) noexcept
        : m_pool(pool), m_id(std::move(id)), m_ptr(ptr), m_swap_ms(swap_ms), m_swapped(swapped) {}

    ExclusiveLease(const ExclusiveLease&) = delete;
    ExclusiveLease& operator=(const ExclusiveLease&) = delete;

    ExclusiveLease(ExclusiveLease&& o) noexcept
        : m_pool(o.m_pool), m_id(std::move(o.m_id)), m_ptr(o.m_ptr), m_swap_ms(o.m_swap_ms), m_swapped(o.m_swapped) {
        o.m_pool = nullptr;
        o.m_ptr = nullptr;
    }

    ExclusiveLease& operator=(ExclusiveLease&& o) noexcept {
        if (this != &o) {
            release();
            m_pool = o.m_pool;
            m_id = std::move(o.m_id);
            m_ptr = o.m_ptr;
            m_swap_ms = o.m_swap_ms;
            m_swapped = o.m_swapped;
            o.m_pool = nullptr;
            o.m_ptr = nullptr;
        }
        return *this;
    }

    ~ExclusiveLease() { release(); }

    void release() noexcept;

    EngineT* get() const noexcept { return m_ptr; }
    EngineT* operator->() const noexcept { return m_ptr; }
    EngineT& operator*() const noexcept { return *m_ptr; }
    explicit operator bool() const noexcept { return m_ptr != nullptr; }
    const std::string& workload_id() const noexcept { return m_id; }
    double swap_latency_ms() const noexcept { return m_swap_ms; }
    bool was_hot_swapped() const noexcept { return m_swapped; }

private:
    ModelPool* m_pool = nullptr;
    std::string m_id;
    EngineT* m_ptr = nullptr;
    double m_swap_ms = 0.0;
    bool m_swapped = false;
};

template <typename EngineT>
class SharedLease {
public:
    SharedLease() noexcept = default;
    SharedLease(ModelPool* pool, std::string id, EngineT* ptr, double swap_ms, bool swapped) noexcept
        : m_pool(pool), m_id(std::move(id)), m_ptr(ptr), m_swap_ms(swap_ms), m_swapped(swapped) {}

    SharedLease(const SharedLease&) = delete;
    SharedLease& operator=(const SharedLease&) = delete;

    SharedLease(SharedLease&& o) noexcept
        : m_pool(o.m_pool), m_id(std::move(o.m_id)), m_ptr(o.m_ptr), m_swap_ms(o.m_swap_ms), m_swapped(o.m_swapped) {
        o.m_pool = nullptr;
        o.m_ptr = nullptr;
    }

    SharedLease& operator=(SharedLease&& o) noexcept {
        if (this != &o) {
            release();
            m_pool = o.m_pool;
            m_id = std::move(o.m_id);
            m_ptr = o.m_ptr;
            m_swap_ms = o.m_swap_ms;
            m_swapped = o.m_swapped;
            o.m_pool = nullptr;
            o.m_ptr = nullptr;
        }
        return *this;
    }

    ~SharedLease() { release(); }

    void release() noexcept;

    EngineT* get() const noexcept { return m_ptr; }
    EngineT* operator->() const noexcept { return m_ptr; }
    EngineT& operator*() const noexcept { return *m_ptr; }
    explicit operator bool() const noexcept { return m_ptr != nullptr; }
    const std::string& workload_id() const noexcept { return m_id; }
    double swap_latency_ms() const noexcept { return m_swap_ms; }
    bool was_hot_swapped() const noexcept { return m_swapped; }

private:
    ModelPool* m_pool = nullptr;
    std::string m_id;
    EngineT* m_ptr = nullptr;
    double m_swap_ms = 0.0;
    bool m_swapped = false;
};

class ModelPool {
public:
    explicit ModelPool(const ModelPoolConfig& cfg = {}) : m_cfg(cfg) {}

    ModelPool(const ModelPool&) = delete;
    ModelPool& operator=(const ModelPool&) = delete;

    ~ModelPool() {
        std::lock_guard<std::mutex> lk(m_mtx);
        for (auto& kv : m_entries) {
            kv.second->holder.reset();
        }
    }

    size_t uma_budget_bytes() const noexcept { return m_cfg.uma_budget_bytes; }
    bool strict_exclusive() const noexcept { return m_cfg.strict_exclusive; }

    void set_uma_budget_bytes(size_t new_budget) {
        std::lock_guard<std::mutex> lk(m_mtx);
        m_cfg.uma_budget_bytes = new_budget;
    }

    void register_session(
        const std::string& id,
        const std::string& plan_path,
        const std::string& backend_so_path,
        bool enable_uma = false
    ) {
        add_entry(
            id,
            WorkloadKind::RawSession,
            [=]() -> std::unique_ptr<HolderBase> {
                return std::make_unique<TypedHolder<Session>>(
                    std::make_unique<Session>(plan_path, backend_so_path, enable_uma)
                );
            }
        );
    }

    void register_chat_llm(
        const std::string& id,
        const std::string& model_path,
        const std::string& tokenizer_path,
        const std::string& backend_so_path,
        ChatTemplateKind tmpl = ChatTemplateKind::Auto,
        int max_batch_size = 8,
        int page_tokens = 4,
        int max_paged_blocks = 256,
        int prefill_chunk_size = 256,
        bool enable_uma = false,
        uint64_t seed = 20261216ULL,
        const std::vector<std::pair<std::string, std::string>>& loras = {},
        const std::string& mtp_model_path = "",
        int mtp_spec_k = 1
    ) {
        add_entry(
            id,
            WorkloadKind::ChatLLM,
            [=]() -> std::unique_ptr<HolderBase> {
                auto eng = std::make_unique<ContinuousBatchServerEngine>(
                    model_path, tokenizer_path, backend_so_path, tmpl,
                    max_batch_size, page_tokens, max_paged_blocks, prefill_chunk_size, enable_uma, seed,
                    mtp_model_path, mtp_spec_k
                );
                for (const auto& ls : loras) eng->register_lora(ls.first, ls.second);
                return std::make_unique<TypedHolder<ContinuousBatchServerEngine>>(std::move(eng));
            }
        );
    }

    void register_qwen_vl(
        const std::string& id,
        const std::string& llm_plan_path,
        const std::string& vision_plan_path,
        const std::string& embed_bin_path,
        const std::string& tokenizer_path,
        const std::string& backend_so_path,
        const QwenVLConfig& cfg = {}
    ) {
        add_entry(
            id,
            WorkloadKind::QwenVL,
            [=]() -> std::unique_ptr<HolderBase> {
                return std::make_unique<TypedHolder<QwenVLBundle>>(
                    std::make_unique<QwenVLBundle>(
                        llm_plan_path, vision_plan_path, embed_bin_path, tokenizer_path, backend_so_path, cfg
                    )
                );
            }
        );
    }


    void register_qwen_vl_hybrid_mtp(
        const std::string& id,
        const std::string& backbone_plan_path,
        const std::string& vision_plan_path,
        const std::string& embed_bin_path,
        const std::string& mtp_plan_path,
        const std::string& backend_so_path,
        const QwenVLHybridMTPConfig& cfg = {},
        uint64_t seed = 20261218ULL
    ) {
        add_entry(
            id,
            WorkloadKind::QwenVLHybridMTP,
            [=]() -> std::unique_ptr<HolderBase> {
                return std::make_unique<TypedHolder<QwenVLHybridMTPEngine>>(
                    std::make_unique<QwenVLHybridMTPEngine>(
                        backbone_plan_path, vision_plan_path, embed_bin_path, mtp_plan_path, backend_so_path, cfg, seed
                    )
                );
            }
        );
    }

    void register_dinov3(
        const std::string& id,
        const std::string& plan_path,
        const std::string& backend_so_path,
        const DinoV3Config& cfg = {}
    ) {
        add_entry(
            id,
            WorkloadKind::DinoV3,
            [=]() -> std::unique_ptr<HolderBase> {
                return std::make_unique<TypedHolder<DinoV3Engine>>(
                    std::make_unique<DinoV3Engine>(plan_path, backend_so_path, cfg)
                );
            }
        );
    }

    void register_sam2(
        const std::string& id,
        const std::string& bundle_dir,
        const std::string& backend_so_path,
        bool enable_uma = false,
        int override_max_recent_frames = -1
    ) {
        add_entry(
            id,
            WorkloadKind::Sam2,
            [=]() -> std::unique_ptr<HolderBase> {
                return std::make_unique<TypedHolder<Sam2VideoEngine>>(
                    std::make_unique<Sam2VideoEngine>(bundle_dir, backend_so_path, enable_uma, override_max_recent_frames)
                );
            }
        );
    }

    bool has_workload(const std::string& id) const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_entries.contains(id);
    }

    WorkloadKind workload_kind(const std::string& id) const {
        std::lock_guard<std::mutex> lk(m_mtx);
        auto it = m_entries.find(id);
        if (it == m_entries.end()) throw std::invalid_argument("Unknown workload in ModelPool: " + id);
        return it->second->kind;
    }

    std::vector<std::string> registered_ids() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_order;
    }

    template <typename EngineT, typename Fn>
    bool inspect_if_active(const std::string& id, Fn&& fn) const {
        std::lock_guard<std::mutex> lk(m_mtx);
        auto it = m_entries.find(id);
        if (it == m_entries.end()) return false;
        const Entry& e = *it->second;
        if (!e.matches_type<EngineT>() || e.residency != WorkloadResidency::Active || !e.holder) {
            return false;
        }
        const auto* typed = static_cast<const TypedHolder<EngineT>*>(e.holder.get());
        fn(*typed->ptr);
        return true;
    }

    template <typename EngineT>
    ExclusiveLease<EngineT> acquire_exclusive(const std::string& id) {
        std::unique_lock<std::mutex> lk(m_mtx);
        Entry& e = get_entry_locked(id);
        if (!e.matches_type<EngineT>()) {
            throw std::invalid_argument("Workload type mismatch for exclusive lease on: " + id);
        }

        struct WaitGuard {
            int& cnt;
            std::condition_variable& cv;
            ~WaitGuard() {
                cnt--;
                cv.notify_all();
            }
        } wg{m_waiting_exclusive, m_cv};
        m_waiting_exclusive++;

        double swap_ms = 0.0;
        bool swapped = false;
        activate_entry_locked(lk, e, true, swap_ms, swapped);

        e.exclusive_held = true;
        e.active_leases = 1;
        e.last_used_tick = ++m_clock;
        auto* typed = static_cast<TypedHolder<EngineT>*>(e.holder.get());
        return ExclusiveLease<EngineT>(this, id, typed->ptr.get(), swap_ms, swapped);
    }

    template <typename EngineT>
    SharedLease<EngineT> acquire_shared(const std::string& id) {
        std::unique_lock<std::mutex> lk(m_mtx);
        Entry& e = get_entry_locked(id);
        if (!e.matches_type<EngineT>()) {
            throw std::invalid_argument("Workload type mismatch for shared lease on: " + id);
        }

        m_cv.wait(lk, [&]() {
            if (e.exclusive_held) return false;
            if (e.residency == WorkloadResidency::Active && m_waiting_exclusive == 0) return true;
            if (m_waiting_exclusive > 0) return false;
            if (m_cfg.strict_exclusive && any_other_leased_locked(id)) return false;
            return true;
        });

        double swap_ms = 0.0;
        bool swapped = false;
        if (e.residency != WorkloadResidency::Active) {
            activate_entry_locked(lk, e, false, swap_ms, swapped);
        }

        e.active_leases++;
        e.last_used_tick = ++m_clock;
        auto* typed = static_cast<TypedHolder<EngineT>*>(e.holder.get());
        return SharedLease<EngineT>(this, id, typed->ptr.get(), swap_ms, swapped);
    }

    double activate_idle(const std::string& id) {
        std::unique_lock<std::mutex> lk(m_mtx);
        Entry& e = get_entry_locked(id);
        double swap_ms = 0.0;
        bool swapped = false;
        activate_entry_locked(lk, e, true, swap_ms, swapped);
        e.last_used_tick = ++m_clock;
        return swap_ms;
    }

    void park(const std::string& id) {
        std::unique_lock<std::mutex> lk(m_mtx);
        Entry& e = get_entry_locked(id);
        m_cv.wait(lk, [&]() { return e.active_leases == 0 && !e.exclusive_held; });
        if (e.residency == WorkloadResidency::Active && e.holder) {
            e.holder->hibernate();
            e.residency = WorkloadResidency::ParkedMmap;
            e.park_count++;
            if (m_last_active_id == id) m_last_active_id.clear();
        }
    }

    void park_all_idle() {
        std::lock_guard<std::mutex> lk(m_mtx);
        for (const auto& id : m_order) {
            Entry& e = *m_entries[id];
            if (e.active_leases == 0 && !e.exclusive_held && e.residency == WorkloadResidency::Active && e.holder) {
                e.holder->hibernate();
                e.residency = WorkloadResidency::ParkedMmap;
                e.park_count++;
                if (m_last_active_id == id) m_last_active_id.clear();
            }
        }
    }

    void unmap(const std::string& id) {
        std::unique_lock<std::mutex> lk(m_mtx);
        Entry& e = get_entry_locked(id);
        m_cv.wait(lk, [&]() { return e.active_leases == 0 && !e.exclusive_held; });
        if (e.holder) {
            e.holder.reset();
            e.residency = WorkloadResidency::Unloaded;
            e.unload_count++;
            if (m_last_active_id == id) m_last_active_id.clear();
        }
    }

    size_t active_resident_bytes() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return current_active_bytes_locked();
    }

    size_t peak_resident_bytes() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_peak_resident_bytes;
    }

    uint64_t hot_swap_count() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_hot_swap_count;
    }

    PoolSnapshot snapshot() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        PoolSnapshot snap;
        snap.uma_budget_bytes = m_cfg.uma_budget_bytes;
        snap.strict_exclusive = m_cfg.strict_exclusive;
        snap.eviction_mode = m_cfg.eviction_mode;
        snap.active_resident_bytes = current_active_bytes_locked();
        snap.peak_resident_bytes = m_peak_resident_bytes;
        snap.hot_swap_count = m_hot_swap_count;
        snap.park_evictions = m_park_evictions;
        snap.cold_evictions = m_cold_evictions;
        snap.last_swap_ms = m_last_swap_ms;
        snap.active_workload_id = m_last_active_id;
        for (const auto& id : m_order) {
            const Entry& e = *m_entries.at(id);
            WorkloadStatus ws;
            ws.id = e.id;
            ws.kind = e.kind;
            ws.residency = e.residency;
            ws.active_leases = e.active_leases;
            ws.exclusive_held = e.exclusive_held;
            ws.footprint_bytes = e.holder ? e.holder->footprint_bytes() : e.known_footprint;
            ws.resident_bytes = (e.residency == WorkloadResidency::Active && e.holder) ? e.holder->active_resident_bytes() : 0ULL;
            ws.load_count = e.load_count;
            ws.wake_count = e.wake_count;
            ws.park_count = e.park_count;
            ws.unload_count = e.unload_count;
            ws.last_wake_ms = e.last_wake_ms;
            snap.workloads.push_back(std::move(ws));
        }
        return snap;
    }

private:
    template <typename T>
    friend class ExclusiveLease;

    template <typename T>
    friend class SharedLease;

    struct HolderBase {
        virtual ~HolderBase() = default;
        virtual void hibernate() = 0;
        virtual void wake(bool prefetch) = 0;
        virtual size_t footprint_bytes() const = 0;
        virtual size_t active_resident_bytes() const = 0;
        virtual const void* type_tag() const noexcept = 0;
    };

    template <typename T>
    static const void* static_type_tag() noexcept {
        static const int kTag = 0;
        return &kTag;
    }

    template <typename T>
    struct TypedHolder final : HolderBase {
        std::unique_ptr<T> ptr;
        explicit TypedHolder(std::unique_ptr<T> p) : ptr(std::move(p)) {}
        void hibernate() override { ptr->hibernate(); }
        void wake(bool prefetch) override { ptr->wake(prefetch); }
        size_t footprint_bytes() const override { return ptr->footprint_bytes(); }
        size_t active_resident_bytes() const override { return ptr->active_resident_bytes(); }
        const void* type_tag() const noexcept override { return static_type_tag<T>(); }
    };

    struct Entry {
        std::string id;
        WorkloadKind kind = WorkloadKind::RawSession;
        std::function<std::unique_ptr<HolderBase>()> factory;
        const void* expected_tag = nullptr;
        std::unique_ptr<HolderBase> holder;
        WorkloadResidency residency = WorkloadResidency::Unloaded;
        int active_leases = 0;
        bool exclusive_held = false;
        size_t known_footprint = 0;
        uint64_t last_used_tick = 0;
        uint64_t load_count = 0;
        uint64_t wake_count = 0;
        uint64_t park_count = 0;
        uint64_t unload_count = 0;
        double last_wake_ms = 0.0;

        template <typename EngineT>
        bool matches_type() const noexcept {
            return expected_tag == static_type_tag<EngineT>();
        }
    };

    void add_entry(
        const std::string& id,
        WorkloadKind kind,
        std::function<std::unique_ptr<HolderBase>()> factory
    ) {
        if (id.empty()) throw std::invalid_argument("Workload id cannot be empty");
        std::lock_guard<std::mutex> lk(m_mtx);
        if (m_entries.contains(id)) throw std::invalid_argument("Duplicate workload id in ModelPool: " + id);
        auto e = std::make_unique<Entry>();
        e->id = id;
        e->kind = kind;
        e->factory = std::move(factory);
        switch (kind) {
            case WorkloadKind::RawSession: e->expected_tag = static_type_tag<Session>(); break;
            case WorkloadKind::ChatLLM: e->expected_tag = static_type_tag<ContinuousBatchServerEngine>(); break;
            case WorkloadKind::QwenVL: e->expected_tag = static_type_tag<QwenVLBundle>(); break;
            case WorkloadKind::DinoV3: e->expected_tag = static_type_tag<DinoV3Engine>(); break;
            case WorkloadKind::Sam2: e->expected_tag = static_type_tag<Sam2VideoEngine>(); break;
            case WorkloadKind::QwenVLHybridMTP: e->expected_tag = static_type_tag<QwenVLHybridMTPEngine>(); break;
        }
        m_order.push_back(id);
        m_entries.emplace(id, std::move(e));
    }

    Entry& get_entry_locked(const std::string& id) {
        auto it = m_entries.find(id);
        if (it == m_entries.end()) throw std::invalid_argument("Unknown workload in ModelPool: " + id);
        return *it->second;
    }

    bool any_other_leased_locked(const std::string& exclude_id) const noexcept {
        for (const auto& kv : m_entries) {
            if (kv.first == exclude_id) continue;
            if (kv.second->active_leases > 0 || kv.second->exclusive_held) return true;
        }
        return false;
    }

    size_t current_active_bytes_locked() const {
        size_t sum = 0;
        for (const auto& kv : m_entries) {
            const Entry& e = *kv.second;
            if (e.residency == WorkloadResidency::Active && e.holder) {
                sum += e.holder->active_resident_bytes();
            }
        }
        return sum;
    }

    size_t leased_other_bytes_locked(const std::string& exclude_id) const {
        size_t sum = 0;
        for (const auto& kv : m_entries) {
            if (kv.first == exclude_id) continue;
            const Entry& e = *kv.second;
            if ((e.active_leases > 0 || e.exclusive_held) && e.residency == WorkloadResidency::Active && e.holder) {
                sum += e.holder->active_resident_bytes();
            }
        }
        return sum;
    }

    void evict_idle_for_target_locked(const std::string& target_id, size_t target_need) {
        std::vector<Entry*> candidates;
        for (const auto& kv : m_entries) {
            if (kv.first == target_id) continue;
            Entry& o = *kv.second;
            if (o.residency == WorkloadResidency::Active && o.active_leases == 0 && !o.exclusive_held) {
                candidates.push_back(&o);
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const Entry* a, const Entry* b) {
            return a->last_used_tick < b->last_used_tick;
        });

        for (Entry* victim : candidates) {
            bool need_evict = m_cfg.strict_exclusive ||
                (m_cfg.uma_budget_bytes > 0 && (current_active_bytes_locked() + target_need > m_cfg.uma_budget_bytes));
            if (!need_evict) break;
            if (m_cfg.eviction_mode == EvictionMode::ColdUnmap) {
                victim->holder.reset();
                victim->residency = WorkloadResidency::Unloaded;
                victim->unload_count++;
                m_cold_evictions++;
            } else {
                victim->holder->hibernate();
                victim->residency = WorkloadResidency::ParkedMmap;
                victim->park_count++;
                m_park_evictions++;
            }
        }
    }

    void activate_entry_locked(
        std::unique_lock<std::mutex>& lk,
        Entry& e,
        bool require_self_unleased,
        double& out_swap_ms,
        bool& out_swapped
    ) {
        while (true) {
            if (m_cfg.uma_budget_bytes > 0 && e.known_footprint > m_cfg.uma_budget_bytes) {
                throw std::runtime_error(
                    "Workload '" + e.id + "' footprint (" + std::to_string(e.known_footprint) +
                    " B) exceeds configured Orin UMA budget (" + std::to_string(m_cfg.uma_budget_bytes) + " B)"
                );
            }
            m_cv.wait(lk, [&]() {
                if (e.exclusive_held) return false;
                if (require_self_unleased && e.active_leases > 0) return false;
                if (m_cfg.strict_exclusive && any_other_leased_locked(e.id)) return false;
                if (m_cfg.uma_budget_bytes > 0 && e.known_footprint > 0 && e.residency != WorkloadResidency::Active) {
                    size_t other_b = leased_other_bytes_locked(e.id);
                    if (other_b > 0 && other_b + e.known_footprint > m_cfg.uma_budget_bytes) return false;
                }
                return true;
            });

            if (e.residency == WorkloadResidency::Active) {
                if (m_cfg.strict_exclusive) {
                    evict_idle_for_target_locked(e.id, 0);
                }
                out_swapped = (!m_last_active_id.empty() && m_last_active_id != e.id);
                out_swap_ms = 0.0;
                m_last_active_id = e.id;
                m_peak_resident_bytes = std::max(m_peak_resident_bytes, current_active_bytes_locked());
                return;
            }

            auto t0 = std::chrono::steady_clock::now();
            if (e.residency == WorkloadResidency::Unloaded) {
                if (m_cfg.strict_exclusive) {
                    evict_idle_for_target_locked(e.id, e.known_footprint);
                } else if (m_cfg.uma_budget_bytes > 0 && e.known_footprint > 0) {
                    evict_idle_for_target_locked(e.id, e.known_footprint);
                }
                e.holder = e.factory();
                e.known_footprint = e.holder->footprint_bytes();
                if (m_cfg.uma_budget_bytes > 0 && e.known_footprint > m_cfg.uma_budget_bytes) {
                    e.holder.reset();
                    e.residency = WorkloadResidency::Unloaded;
                    throw std::runtime_error(
                        "Workload '" + e.id + "' footprint (" + std::to_string(e.known_footprint) +
                        " B) exceeds configured Orin UMA budget (" + std::to_string(m_cfg.uma_budget_bytes) + " B)"
                    );
                }
                evict_idle_for_target_locked(e.id, e.known_footprint);
                if (m_cfg.uma_budget_bytes > 0 && current_active_bytes_locked() + e.known_footprint > m_cfg.uma_budget_bytes) {
                    e.holder->hibernate();
                    e.residency = WorkloadResidency::ParkedMmap;
                    continue;
                }
                e.residency = WorkloadResidency::Active;
                e.load_count++;
            } else if (e.residency == WorkloadResidency::ParkedMmap) {
                size_t need = e.holder->footprint_bytes();
                e.known_footprint = need;
                if (m_cfg.uma_budget_bytes > 0 && need > m_cfg.uma_budget_bytes) {
                    throw std::runtime_error(
                        "Workload '" + e.id + "' footprint (" + std::to_string(need) +
                        " B) exceeds configured Orin UMA budget (" + std::to_string(m_cfg.uma_budget_bytes) + " B)"
                    );
                }
                evict_idle_for_target_locked(e.id, need);
                if (m_cfg.uma_budget_bytes > 0 && current_active_bytes_locked() + need > m_cfg.uma_budget_bytes) {
                    continue;
                }
                e.holder->wake(m_cfg.prefetch_on_wake);
                e.residency = WorkloadResidency::Active;
                e.wake_count++;
            }

            auto t1 = std::chrono::steady_clock::now();
            out_swap_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out_swapped = true;
            e.last_wake_ms = out_swap_ms;
            m_hot_swap_count++;
            m_last_swap_ms = out_swap_ms;
            m_last_active_id = e.id;
            m_peak_resident_bytes = std::max(m_peak_resident_bytes, current_active_bytes_locked());
            return;
        }
    }

    void release_exclusive(const std::string& id) noexcept {
        std::lock_guard<std::mutex> lk(m_mtx);
        auto it = m_entries.find(id);
        if (it != m_entries.end()) {
            it->second->exclusive_held = false;
            if (it->second->active_leases > 0) it->second->active_leases--;
        }
        m_cv.notify_all();
    }

    void release_shared(const std::string& id) noexcept {
        std::lock_guard<std::mutex> lk(m_mtx);
        auto it = m_entries.find(id);
        if (it != m_entries.end() && it->second->active_leases > 0) {
            it->second->active_leases--;
        }
        m_cv.notify_all();
    }

    ModelPoolConfig m_cfg;
    mutable std::mutex m_mtx;
    std::condition_variable m_cv;
    std::vector<std::string> m_order;
    std::unordered_map<std::string, std::unique_ptr<Entry>> m_entries;
    int m_waiting_exclusive = 0;
    uint64_t m_clock = 0;
    size_t m_peak_resident_bytes = 0;
    uint64_t m_hot_swap_count = 0;
    uint64_t m_park_evictions = 0;
    uint64_t m_cold_evictions = 0;
    double m_last_swap_ms = 0.0;
    std::string m_last_active_id;
};

template <typename EngineT>
inline void ExclusiveLease<EngineT>::release() noexcept {
    if (m_pool && m_ptr) {
        m_pool->release_exclusive(m_id);
        m_pool = nullptr;
        m_ptr = nullptr;
    }
}

template <typename EngineT>
inline void SharedLease<EngineT>::release() noexcept {
    if (m_pool && m_ptr) {
        m_pool->release_shared(m_id);
        m_pool = nullptr;
        m_ptr = nullptr;
    }
}

}

#endif
