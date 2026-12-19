#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_ORIN_PROFILER_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_ORIN_PROFILER_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../include/orinflow/orinflow.h"
#include "otplan_cpp.hpp"

namespace ot {

enum class UmaPressureLevel {
    Nominal = OF_UMA_PRESSURE_NOMINAL,
    Elevated = OF_UMA_PRESSURE_ELEVATED,
    High = OF_UMA_PRESSURE_HIGH,
    Critical = OF_UMA_PRESSURE_CRITICAL
};

inline const char* uma_pressure_name(UmaPressureLevel lvl) noexcept {
    switch (lvl) {
        case UmaPressureLevel::Nominal: return "nominal";
        case UmaPressureLevel::Elevated: return "elevated";
        case UmaPressureLevel::High: return "high";
        case UmaPressureLevel::Critical: return "critical";
    }
    return "unknown";
}

struct UmaWatermarkSnapshot {
    uint64_t sys_mem_total_bytes = 0;
    uint64_t sys_mem_available_bytes = 0;
    uint64_t sys_page_cache_bytes = 0;
    uint64_t sys_cma_free_bytes = 0;
    uint64_t proc_rss_bytes = 0;
    uint64_t proc_hwm_bytes = 0;
    uint64_t proc_rss_anon_bytes = 0;
    uint64_t proc_rss_file_bytes = 0;
    uint64_t runtime_active_resident_bytes = 0;
    uint64_t runtime_peak_resident_bytes = 0;
    uint64_t runtime_parked_mmap_bytes = 0;
    uint64_t device_alloc_current_bytes = 0;
    uint64_t device_alloc_peak_bytes = 0;
    uint64_t uma_mapped_current_bytes = 0;
    uint64_t uma_mapped_peak_bytes = 0;
    uint64_t uma_zero_copy_hits = 0;
    bool is_tegra_orin = false;
    bool is_integrated_uma = false;
    int l4t_major = 0;
    int l4t_rev_x10 = 0;
    int active_sessions = 0;
    int hibernated_sessions = 0;
    int gpu_freq_mhz = 0;
    int soc_temp_mc = 0;
    int vdd_in_power_mw = 0;
    int h2d_fallback_transfers = 0;
    UmaPressureLevel pressure = UmaPressureLevel::Nominal;
    double budget_utilization = 0.0;

    static UmaWatermarkSnapshot from_c(const of_uma_watermark_t& c, uint64_t budget_bytes = 0) noexcept {
        UmaWatermarkSnapshot s{};
        s.sys_mem_total_bytes = c.sys_mem_total_bytes;
        s.sys_mem_available_bytes = c.sys_mem_available_bytes;
        s.sys_page_cache_bytes = c.sys_page_cache_bytes;
        s.sys_cma_free_bytes = c.sys_cma_free_bytes;
        s.proc_rss_bytes = c.proc_rss_bytes;
        s.proc_hwm_bytes = c.proc_hwm_bytes;
        s.proc_rss_anon_bytes = c.proc_rss_anon_bytes;
        s.proc_rss_file_bytes = c.proc_rss_file_bytes;
        s.runtime_active_resident_bytes = c.runtime_active_resident_bytes;
        s.runtime_peak_resident_bytes = c.runtime_peak_resident_bytes;
        s.runtime_parked_mmap_bytes = c.runtime_parked_mmap_bytes;
        s.device_alloc_current_bytes = c.device_alloc_current_bytes;
        s.device_alloc_peak_bytes = c.device_alloc_peak_bytes;
        s.uma_mapped_current_bytes = c.uma_mapped_current_bytes;
        s.uma_mapped_peak_bytes = c.uma_mapped_peak_bytes;
        s.uma_zero_copy_hits = c.uma_zero_copy_hits;
        s.is_tegra_orin = (c.is_tegra_orin != 0);
        s.is_integrated_uma = (c.is_integrated_uma != 0);
        s.l4t_major = c.l4t_major;
        s.l4t_rev_x10 = c.l4t_rev_x10;
        s.active_sessions = c.active_sessions;
        s.hibernated_sessions = c.hibernated_sessions;
        s.gpu_freq_mhz = c.gpu_freq_mhz;
        s.soc_temp_mc = c.soc_temp_mc;
        s.vdd_in_power_mw = c.vdd_in_power_mw;
        s.h2d_fallback_transfers = c.h2d_fallback_transfers;
        int pl = of_uma_classify_pressure(&c, budget_bytes);
        s.pressure = static_cast<UmaPressureLevel>(pl);
        uint64_t eff_used = c.runtime_active_resident_bytes + c.device_alloc_current_bytes;
        if (budget_bytes == 0 && c.proc_rss_bytes > eff_used) eff_used = c.proc_rss_bytes;
        uint64_t eff_cap = budget_bytes > 0 ? budget_bytes : c.sys_mem_total_bytes;
        s.budget_utilization = (eff_cap > 0) ? (static_cast<double>(eff_used) / static_cast<double>(eff_cap)) : 0.0;
        return s;
    }

    double soc_temp_celsius() const noexcept { return static_cast<double>(soc_temp_mc) / 1000.0; }
    double vdd_in_power_watts() const noexcept { return static_cast<double>(vdd_in_power_mw) / 1000.0; }
};

struct UmaTimelinePoint {
    double timestamp_us = 0.0;
    std::string phase_tag;
    UmaWatermarkSnapshot snap;
};

class UmaWatermarkMonitor {
public:
    explicit UmaWatermarkMonitor(
        const std::string& backend_so_path,
        uint64_t uma_budget_bytes = 0,
        int sample_interval_ms = 5
    )
        : m_budget_bytes(uma_budget_bytes),
          m_interval_ms(sample_interval_ms > 0 ? sample_interval_ms : 5),
          m_phase("init"),
          m_t0(std::chrono::steady_clock::now()) {
        if (of_runtime_open(&m_rt, backend_so_path.c_str()) != OF_OK) {
            throw std::runtime_error("UmaWatermarkMonitor failed to open backend: " + backend_so_path);
        }
        m_rt_open = true;
    }

    UmaWatermarkMonitor(const UmaWatermarkMonitor&) = delete;
    UmaWatermarkMonitor& operator=(const UmaWatermarkMonitor&) = delete;

    ~UmaWatermarkMonitor() {
        stop();
        if (m_rt_open) {
            of_runtime_close(&m_rt);
            m_rt_open = false;
        }
    }

    void reset_peaks() {
        std::lock_guard<std::mutex> lk(m_mtx);
        of_runtime_uma_reset_peak(&m_rt);
        m_points.clear();
        m_peak = UmaWatermarkSnapshot{};
        m_alert_count = 0;
        m_t0 = std::chrono::steady_clock::now();
    }

    UmaWatermarkSnapshot sample_now(const std::string& explicit_tag = "") {
        of_uma_watermark_t raw{};
        of_runtime_uma_sample_watermark(&m_rt, &raw);
        UmaWatermarkSnapshot s = UmaWatermarkSnapshot::from_c(raw, m_budget_bytes);
        double tus = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - m_t0).count();
        std::lock_guard<std::mutex> lk(m_mtx);
        if (!explicit_tag.empty()) m_phase = explicit_tag;
        update_peak_locked(s);
        if (static_cast<int>(s.pressure) >= static_cast<int>(UmaPressureLevel::High)) {
            m_alert_count++;
        }
        m_points.push_back(UmaTimelinePoint{tus, m_phase, s});
        return s;
    }

    void mark_phase(const std::string& phase_tag) {
        sample_now(phase_tag);
    }

    void start_background() {
        if (m_worker.joinable()) return;
        sample_now();
        m_worker = std::jthread([this](std::stop_token st) {
            while (!st.stop_requested()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(m_interval_ms));
                if (st.stop_requested()) break;
                sample_now();
            }
        });
    }

    void stop() {
        if (m_worker.joinable()) {
            m_worker.request_stop();
            m_worker.join();
        }
    }

    UmaWatermarkSnapshot peak_snapshot() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_peak;
    }

    uint64_t pressure_alert_count() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_alert_count;
    }

    uint64_t budget_bytes() const noexcept { return m_budget_bytes; }

    std::vector<UmaTimelinePoint> timeline() const {
        std::lock_guard<std::mutex> lk(m_mtx);
        return m_points;
    }

private:
    void update_peak_locked(const UmaWatermarkSnapshot& s) {
        if (m_points.empty()) {
            m_peak = s;
            return;
        }
        m_peak.sys_mem_total_bytes = std::max(m_peak.sys_mem_total_bytes, s.sys_mem_total_bytes);
        if (m_peak.sys_mem_available_bytes == 0 || (s.sys_mem_available_bytes > 0 && s.sys_mem_available_bytes < m_peak.sys_mem_available_bytes)) {
            m_peak.sys_mem_available_bytes = s.sys_mem_available_bytes;
        }
        m_peak.proc_rss_bytes = std::max(m_peak.proc_rss_bytes, s.proc_rss_bytes);
        m_peak.proc_hwm_bytes = std::max(m_peak.proc_hwm_bytes, s.proc_hwm_bytes);
        m_peak.proc_rss_anon_bytes = std::max(m_peak.proc_rss_anon_bytes, s.proc_rss_anon_bytes);
        m_peak.proc_rss_file_bytes = std::max(m_peak.proc_rss_file_bytes, s.proc_rss_file_bytes);
        m_peak.runtime_active_resident_bytes = std::max(m_peak.runtime_active_resident_bytes, s.runtime_active_resident_bytes);
        m_peak.runtime_peak_resident_bytes = std::max(m_peak.runtime_peak_resident_bytes, s.runtime_peak_resident_bytes);
        m_peak.runtime_parked_mmap_bytes = std::max(m_peak.runtime_parked_mmap_bytes, s.runtime_parked_mmap_bytes);
        m_peak.device_alloc_current_bytes = std::max(m_peak.device_alloc_current_bytes, s.device_alloc_current_bytes);
        m_peak.device_alloc_peak_bytes = std::max(m_peak.device_alloc_peak_bytes, s.device_alloc_peak_bytes);
        m_peak.uma_mapped_current_bytes = std::max(m_peak.uma_mapped_current_bytes, s.uma_mapped_current_bytes);
        m_peak.uma_mapped_peak_bytes = std::max(m_peak.uma_mapped_peak_bytes, s.uma_mapped_peak_bytes);
        m_peak.uma_zero_copy_hits = std::max(m_peak.uma_zero_copy_hits, s.uma_zero_copy_hits);
        m_peak.gpu_freq_mhz = std::max(m_peak.gpu_freq_mhz, s.gpu_freq_mhz);
        m_peak.soc_temp_mc = std::max(m_peak.soc_temp_mc, s.soc_temp_mc);
        m_peak.vdd_in_power_mw = std::max(m_peak.vdd_in_power_mw, s.vdd_in_power_mw);
        m_peak.h2d_fallback_transfers = std::max(m_peak.h2d_fallback_transfers, s.h2d_fallback_transfers);
        m_peak.is_tegra_orin = m_peak.is_tegra_orin || s.is_tegra_orin;
        m_peak.is_integrated_uma = m_peak.is_integrated_uma || s.is_integrated_uma;
        if (s.l4t_major > 0) {
            m_peak.l4t_major = s.l4t_major;
            m_peak.l4t_rev_x10 = s.l4t_rev_x10;
        }
        if (static_cast<int>(s.pressure) > static_cast<int>(m_peak.pressure)) m_peak.pressure = s.pressure;
        m_peak.budget_utilization = std::max(m_peak.budget_utilization, s.budget_utilization);
    }

    of_runtime_t m_rt{};
    bool m_rt_open = false;
    uint64_t m_budget_bytes = 0;
    int m_interval_ms = 5;
    mutable std::mutex m_mtx;
    std::string m_phase;
    std::chrono::steady_clock::time_point m_t0;
    std::vector<UmaTimelinePoint> m_points;
    UmaWatermarkSnapshot m_peak{};
    uint64_t m_alert_count = 0;
    std::jthread m_worker;
};

struct OpHotspotEntry {
    int opcode = 0;
    std::string name;
    uint64_t calls = 0;
    double total_ms = 0.0;
    double avg_us = 0.0;
    double max_us = 0.0;
    double pct_of_ops = 0.0;
};

struct ProfileStageSpan {
    std::string name;
    std::string category;
    double start_us = 0.0;
    double duration_us = 0.0;
    uint64_t resident_bytes_after = 0;
};

class MultimodalChainProfiler {
public:
    explicit MultimodalChainProfiler(const std::string& backend_so_path, uint64_t uma_budget_bytes = 0, int sample_interval_ms = 5)
        : m_backend_path(backend_so_path),
          m_uma(backend_so_path, uma_budget_bytes, sample_interval_ms),
          m_t0(std::chrono::steady_clock::now()) {
        if (of_runtime_open(&m_rt, backend_so_path.c_str()) != OF_OK) {
            throw std::runtime_error("MultimodalChainProfiler failed to open backend: " + backend_so_path);
        }
        m_rt_open = true;
    }

    ~MultimodalChainProfiler() {
        stop_session();
        if (m_rt_open) {
            of_runtime_profiler_set_enabled(&m_rt, 0);
            of_runtime_close(&m_rt);
            m_rt_open = false;
        }
    }

    void start_session(bool background_uma = true) {
        m_spans.clear();
        m_t0 = std::chrono::steady_clock::now();
        of_runtime_gdn_wy_reset_stats(&m_rt);
        of_runtime_nsa_reset_stats(&m_rt);
        of_runtime_nsa_int4_reset_stats(&m_rt);
        of_runtime_vision_tc_reset_stats(&m_rt);
        of_runtime_profiler_reset(&m_rt);
        of_runtime_profiler_set_enabled(&m_rt, 1);
        m_uma.reset_peaks();
        m_uma.mark_phase("session_start");
        if (background_uma) m_uma.start_background();
    }

    void stop_session() {
        m_uma.stop();
        if (m_rt_open) {
            of_runtime_profiler_set_enabled(&m_rt, 0);
        }
    }

    template <typename Fn>
    auto run_stage(const std::string& stage_name, const std::string& category, Fn&& fn) -> decltype(fn()) {
        double s_us = now_us();
        m_uma.mark_phase(stage_name + ":enter");
        if constexpr (std::is_void_v<decltype(fn())>) {
            fn();
            double e_us = now_us();
            auto snap = m_uma.sample_now(stage_name + ":exit");
            m_spans.push_back(ProfileStageSpan{stage_name, category, s_us, e_us - s_us, snap.runtime_active_resident_bytes});
            return;
        } else {
            auto res = fn();
            double e_us = now_us();
            auto snap = m_uma.sample_now(stage_name + ":exit");
            m_spans.push_back(ProfileStageSpan{stage_name, category, s_us, e_us - s_us, snap.runtime_active_resident_bytes});
            return res;
        }
    }

    std::vector<OpHotspotEntry> collect_op_hotspots() const {
        of_op_profile_stat_t raw[OTPLAN_MAX_PROFILE_OPCODES]{};
        int n = of_runtime_profiler_collect(&m_rt, raw, OTPLAN_MAX_PROFILE_OPCODES);
        uint64_t grand_ns = 0;
        for (int i = 0; i < n; ++i) grand_ns += raw[i].total_ns;
        std::vector<OpHotspotEntry> out;
        for (int i = 0; i < n; ++i) {
            if (raw[i].calls == 0) continue;
            OpHotspotEntry e{};
            e.opcode = raw[i].opcode;
            e.name = raw[i].op_name ? raw[i].op_name : "UnknownOp";
            e.calls = raw[i].calls;
            e.total_ms = static_cast<double>(raw[i].total_ns) / 1e6;
            e.avg_us = static_cast<double>(raw[i].total_ns) / (1e3 * static_cast<double>(raw[i].calls));
            e.max_us = static_cast<double>(raw[i].max_ns) / 1e3;
            e.pct_of_ops = grand_ns > 0 ? (100.0 * static_cast<double>(raw[i].total_ns) / static_cast<double>(grand_ns)) : 0.0;
            out.push_back(std::move(e));
        }
        std::sort(out.begin(), out.end(), [](const OpHotspotEntry& a, const OpHotspotEntry& b) {
            return a.total_ms > b.total_ms;
        });
        return out;
    }

    UmaWatermarkMonitor& uma_monitor() noexcept { return m_uma; }
    const UmaWatermarkMonitor& uma_monitor() const noexcept { return m_uma; }
    const std::vector<ProfileStageSpan>& stage_spans() const noexcept { return m_spans; }

    void write_chrome_trace_json(const std::string& out_path) const {
        std::ofstream ofs(out_path, std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open Chrome trace output: " + out_path);
        ofs << "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[";
        bool first = true;
        auto emit_comma = [&]() {
            if (!first) ofs << ",";
            first = false;
        };
        emit_comma();
        ofs << "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"tid\":1,\"args\":{\"name\":\"OrinFlow 1.0 Multimodal Engine\"}}";
        emit_comma();
        ofs << "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":1,\"args\":{\"name\":\"Pipeline Stages\"}}";
        emit_comma();
        ofs << "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":2,\"args\":{\"name\":\"UMA Watermark Counters\"}}";

        for (const auto& sp : m_spans) {
            emit_comma();
            ofs << "{\"name\":\"" << escape_json(sp.name) << "\",\"cat\":\"" << escape_json(sp.category)
                << "\",\"ph\":\"X\",\"pid\":1,\"tid\":1,\"ts\":" << sp.start_us
                << ",\"dur\":" << sp.duration_us
                << ",\"args\":{\"resident_bytes_after\":" << sp.resident_bytes_after << "}}";
        }
        auto pts = m_uma.timeline();
        for (const auto& pt : pts) {
            emit_comma();
            double act_mb = static_cast<double>(pt.snap.runtime_active_resident_bytes) / (1024.0 * 1024.0);
            double park_mb = static_cast<double>(pt.snap.runtime_parked_mmap_bytes) / (1024.0 * 1024.0);
            double dev_mb = static_cast<double>(pt.snap.device_alloc_current_bytes) / (1024.0 * 1024.0);
            double rss_mb = static_cast<double>(pt.snap.proc_rss_bytes) / (1024.0 * 1024.0);
            ofs << "{\"name\":\"UMA Memory (MB)\",\"cat\":\"uma\",\"ph\":\"C\",\"pid\":1,\"tid\":2,\"ts\":" << pt.timestamp_us
                << ",\"args\":{\"active_resident_mb\":" << act_mb
                << ",\"parked_mmap_mb\":" << park_mb
                << ",\"device_alloc_mb\":" << dev_mb
                << ",\"proc_rss_mb\":" << rss_mb << "}}";
        }
        ofs << "]}\n";
    }

private:
    double now_us() const noexcept {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - m_t0).count();
    }

    static std::string escape_json(const std::string& s) {
        std::string o;
        o.reserve(s.size() + 4);
        for (char c : s) {
            if (c == '"' || c == '\\') o.push_back('\\');
            if (c >= 0x20) o.push_back(c);
        }
        return o;
    }

    std::string m_backend_path;
    of_runtime_t m_rt{};
    bool m_rt_open = false;
    UmaWatermarkMonitor m_uma;
    std::chrono::steady_clock::time_point m_t0;
    std::vector<ProfileStageSpan> m_spans;
};

}

#endif
