#include <atomic>
#include <ctype.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unordered_map>
#include <unordered_set>
#include "cuda_runtime_internal.cuh"

namespace {

constexpr int kMaxProfOpcodes = 128;

std::mutex g_crt_prof_mtx;
std::unordered_set<const void*> g_crt_sessions;
uint64_t g_crt_peak_session_res_bytes = 0;

std::unordered_map<void*, size_t> g_crt_dev_alloc_map;
uint64_t g_crt_dev_alloc_cur = 0;
uint64_t g_crt_dev_alloc_peak = 0;

std::atomic<int> g_crt_prof_enabled{0};
std::atomic<uint64_t> g_crt_op_calls[kMaxProfOpcodes];
std::atomic<uint64_t> g_crt_op_ns[kMaxProfOpcodes];
std::atomic<uint64_t> g_crt_op_max_ns[kMaxProfOpcodes];

void crt_update_session_peak_locked() {
    uint64_t sum = 0;
    for (const void* h : g_crt_sessions) {
        if (h) sum += (uint64_t)otplan_active_resident_bytes(h);
    }
    if (sum > g_crt_peak_session_res_bytes) {
        g_crt_peak_session_res_bytes = sum;
    }
}

FILE* crt_p24_open_path(const char* rel_path, int allow_host_fallback) {
    const char* root = getenv("ORINFLOW_SYSFS_ROOT");
    if (root && root[0] != '\0') {
        char full[1024];
        int nw = snprintf(full, sizeof(full), "%s%s", root, rel_path);
        if (nw > 0 && (size_t)nw < sizeof(full)) {
            FILE* fp = fopen(full, "rb");
            if (fp) return fp;
        }
        if (!allow_host_fallback) return nullptr;
    }
    return fopen(rel_path, "rb");
}

int crt_p24_read_i64(const char* rel_path, long long* out_val) {
    FILE* fp = crt_p24_open_path(rel_path, 0);
    if (!fp) return 0;
    char buf[128];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    if (nr == 0) return 0;
    buf[nr] = '\0';
    char* endp = nullptr;
    long long v = strtoll(buf, &endp, 10);
    if (endp == buf) return 0;
    *out_val = v;
    return 1;
}

void crt_p24_parse_kv_kb(const char* rel_path, int fallback, const char* const* keys, uint64_t** outs, int nkeys) {
    FILE* fp = crt_p24_open_path(rel_path, fallback);
    if (!fp) return;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        for (int i = 0; i < nkeys; ++i) {
            size_t klen = strlen(keys[i]);
            if (strncmp(line, keys[i], klen) == 0) {
                const char* p = line + klen;
                while (*p && !isdigit((unsigned char)*p)) ++p;
                if (*p) *outs[i] = strtoull(p, nullptr, 10) * 1024ULL;
                break;
            }
        }
    }
    fclose(fp);
}

void crt_p24_probe_tegra(int* is_orin, int* l4t_maj, int* l4t_rev10, int* gpu_mhz, int* temp_mc, int* pwr_mw) {
    *is_orin = 0; *l4t_maj = 0; *l4t_rev10 = 0; *gpu_mhz = 0; *temp_mc = 0; *pwr_mw = 0;
    FILE* dt = crt_p24_open_path("/proc/device-tree/compatible", 0);
    if (dt) {
        char buf[512];
        size_t nr = fread(buf, 1, sizeof(buf) - 1, dt);
        fclose(dt);
        for (size_t i = 0; i < nr; ++i) if (buf[i] == '\0') buf[i] = ' ';
        buf[nr] = '\0';
        if (strstr(buf, "tegra234") &&
            (strstr(buf, "p3701-") || strstr(buf, "p3737-") || strstr(buf, "p3767-") || strstr(buf, "p3768-"))) {
            *is_orin = 1;
        }
    }
    FILE* rel = crt_p24_open_path("/etc/nv_tegra_release", 0);
    if (rel) {
        char line[256];
        if (fgets(line, sizeof(line), rel)) {
            const char* rp = strchr(line, 'R');
            if (rp && isdigit((unsigned char)rp[1])) *l4t_maj = atoi(rp + 1);
            const char* vp = strstr(line, "REVISION:");
            if (vp) {
                vp += 9;
                while (*vp == ' ') ++vp;
                int mn = atoi(vp), pt = 0;
                const char* dot = strchr(vp, '.');
                if (dot && isdigit((unsigned char)dot[1])) pt = dot[1] - '0';
                *l4t_rev10 = mn * 10 + pt;
            }
        }
        fclose(rel);
    }
    long long fval = 0;
    if (crt_p24_read_i64("/sys/devices/platform/17000000.ga10b/devfreq/17000000.ga10b/cur_freq", &fval) ||
        crt_p24_read_i64("/sys/class/devfreq/17000000.ga10b/cur_freq", &fval)) {
        *gpu_mhz = (int)(fval >= 10000000LL ? (fval / 1000000LL) : (fval / 1000LL));
    }
    for (int z = 0; z < 8; ++z) {
        char tpath[96];
        snprintf(tpath, sizeof(tpath), "/sys/devices/virtual/thermal/thermal_zone%d/temp", z);
        long long tv = 0;
        if (crt_p24_read_i64(tpath, &tv) && tv > *temp_mc && tv < 200000LL) *temp_mc = (int)tv;
    }
    long long uw = 0, mv = 0, ma = 0;
    if (crt_p24_read_i64("/sys/class/hwmon/hwmon0/power1_input", &uw) && uw > 0) {
        *pwr_mw = (int)(uw / 1000LL);
    } else if (crt_p24_read_i64("/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0/in1_input", &mv) &&
               crt_p24_read_i64("/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0/curr1_input", &ma)) {
        *pwr_mw = (int)((mv * ma) / 1000LL);
    } else if (crt_p24_read_i64("/sys/class/hwmon/hwmon0/in1_input", &mv) &&
               crt_p24_read_i64("/sys/class/hwmon/hwmon0/curr1_input", &ma)) {
        *pwr_mw = (int)((mv * ma) / 1000LL);
    }
}

static const char* const g_crt_op_names[98] = {
    "NoOp", "Relu", "Sigmoid", "Tanh", "Exp", "Log", "Sqrt", "Abs", "Neg", "Reciprocal",
    "Ceil", "Floor", "Cos", "Sin", "Erf", "Gelu", "GeluMode", "Swish", "HardSwish", "HardSigmoid",
    "Softplus", "Mish", "Elu", "Selu", "LeakyRelu", "Clip", "Cast", "Identity", "Add", "Sub",
    "Mul", "Div", "Pow", "Max", "Min", "Where", "SwiGLU", "MatMul", "SplitCols", "Gemm",
    "GemmRelu", "Conv2D", "Conv2DRelu", "Softmax", "LogSoftmax", "LayerNorm", "LayerNormStash", "RMSNorm", "AddLayerNorm", "AddRMSNorm",
    "BatchNorm", "GlobalAvgPool", "GlobalMaxPool", "MaxPool", "AvgPool", "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "Transpose",
    "Gather", "Concat", "Slice", "AttentionExt", "ResizeExt", "RotaryEmbedding", "CausalConvState", "LinearAttention", "FlashAttention", "MambaSSM",
    "MatMulNBits", "PagedAttention", "MoEFFN", "GeGLU", "QkvRopeSplit", "LLMSample", "VisionPatchEmbed", "MultimodalRoPE", "VisionTokenMerge", "QuantKVAttention",
    "LogMelFilterbank", "GatherBlockQuant", "MatMulTransB", "FlashAttnKVQuant", "TrtEngine", "SliceTailTokens", "FlashAttnKVInt4", "QwenPatchEmbed3D", "DartVisualPrune", "DinoV3PatchEmbed",
    "DinoV3AxialRoPE", "Sam2DecodeMasks", "GatedDeltaNet", "NSABlockSparseAttn", "PagedNSAAttn", "PagedNSAKVInt4", "PagedKVInt4Append", "VisionLinearTC"
};

}

void crt_prof_note_dev_alloc(void* ptr, size_t nbytes) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lk(g_crt_prof_mtx);
    g_crt_dev_alloc_map[ptr] = nbytes;
    g_crt_dev_alloc_cur += (uint64_t)nbytes;
    if (g_crt_dev_alloc_cur > g_crt_dev_alloc_peak) {
        g_crt_dev_alloc_peak = g_crt_dev_alloc_cur;
    }
}

void crt_prof_note_dev_free(void* ptr) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lk(g_crt_prof_mtx);
    auto it = g_crt_dev_alloc_map.find(ptr);
    if (it != g_crt_dev_alloc_map.end()) {
        uint64_t sz = (uint64_t)it->second;
        g_crt_dev_alloc_cur = (g_crt_dev_alloc_cur >= sz) ? (g_crt_dev_alloc_cur - sz) : 0;
        g_crt_dev_alloc_map.erase(it);
    }
}

void crt_prof_track_cuda_session(const void* handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(g_crt_prof_mtx);
    g_crt_sessions.insert(handle);
    crt_update_session_peak_locked();
}

void crt_prof_untrack_cuda_session(const void* handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(g_crt_prof_mtx);
    g_crt_sessions.erase(handle);
}

void crt_prof_refresh_cuda_session_peak(void) {
    std::lock_guard<std::mutex> lk(g_crt_prof_mtx);
    crt_update_session_peak_locked();
}

int crt_profiler_is_enabled(void) {
    return g_crt_prof_enabled.load(std::memory_order_relaxed);
}

uint64_t crt_prof_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void crt_prof_record_op(int opcode, uint64_t dur_ns) {
    if (opcode < 0 || opcode >= kMaxProfOpcodes) return;
    g_crt_op_calls[opcode].fetch_add(1ULL, std::memory_order_relaxed);
    g_crt_op_ns[opcode].fetch_add(dur_ns, std::memory_order_relaxed);
    uint64_t prev = g_crt_op_max_ns[opcode].load(std::memory_order_relaxed);
    while (dur_ns > prev && !g_crt_op_max_ns[opcode].compare_exchange_weak(prev, dur_ns, std::memory_order_relaxed)) {
    }
}

extern "C" {

void otplan_uma_reset_peak(void) {
    CrtWorkspace& ws = crt_workspace();
    {
        std::lock_guard<std::mutex> wlk(ws.mtx);
        uint64_t cur_uma = 0;
        for (const auto& r : ws.uma_ranges) cur_uma += (uint64_t)r.nbytes;
        ws.uma_mapped_peak_bytes = (size_t)cur_uma;
    }
    {
        std::lock_guard<std::mutex> plk(g_crt_prof_mtx);
        g_crt_dev_alloc_peak = g_crt_dev_alloc_cur;
        g_crt_peak_session_res_bytes = 0;
        crt_update_session_peak_locked();
    }
}

void otplan_uma_sample_watermark(uint64_t* out_u64_16, int* out_i32_10) {
    if (!out_u64_16 || !out_i32_10) return;
    memset(out_u64_16, 0, 16 * sizeof(uint64_t));
    memset(out_i32_10, 0, 10 * sizeof(int));

    const char* mkeys[4] = {"MemTotal:", "MemAvailable:", "Cached:", "CmaFree:"};
    uint64_t* mouts[4] = {&out_u64_16[0], &out_u64_16[1], &out_u64_16[2], &out_u64_16[3]};
    crt_p24_parse_kv_kb("/proc/meminfo", 1, mkeys, mouts, 4);
    const char* skeys[4] = {"VmRSS:", "VmHWM:", "RssAnon:", "RssFile:"};
    uint64_t* souts[4] = {&out_u64_16[4], &out_u64_16[5], &out_u64_16[6], &out_u64_16[7]};
    crt_p24_parse_kv_kb("/proc/self/status", 1, skeys, souts, 4);

#if defined(__CUDACC__)
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        if (out_u64_16[0] == 0) out_u64_16[0] = (uint64_t)total_b;
        if (out_u64_16[1] == 0 || (uint64_t)free_b < out_u64_16[1]) out_u64_16[1] = (uint64_t)free_b;
    }
#endif

    uint64_t act_res = 0, pk_res = 0, parked = 0, dev_cur = 0, dev_pk = 0;
    int n_act = 0, n_hib = 0;
    {
        std::lock_guard<std::mutex> plk(g_crt_prof_mtx);
        crt_update_session_peak_locked();
        for (const void* h : g_crt_sessions) {
            if (!h) continue;
            if (otplan_is_hibernated(h)) {
                n_hib++;
                parked += (uint64_t)otplan_footprint_bytes(h);
            } else {
                n_act++;
                act_res += (uint64_t)otplan_active_resident_bytes(h);
            }
        }
        pk_res = g_crt_peak_session_res_bytes;
        dev_cur = g_crt_dev_alloc_cur;
        dev_pk = g_crt_dev_alloc_peak;
    }

    uint64_t uma_cur = 0, uma_pk = 0, zc_hits = 0;
    int is_uma = 0, h2d_cnt = 0;
    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> wlk(ws.mtx);
        for (const auto& r : ws.uma_ranges) uma_cur += (uint64_t)r.nbytes;
        if (uma_cur > (uint64_t)ws.uma_mapped_peak_bytes) ws.uma_mapped_peak_bytes = (size_t)uma_cur;
        uma_pk = (uint64_t)ws.uma_mapped_peak_bytes;
        zc_hits = (uint64_t)ws.uma_zero_copy_hits;
        is_uma = ws.is_integrated_uma;
        h2d_cnt = (int)(ws.h2d_transfers > 2147483647ULL ? 2147483647ULL : ws.h2d_transfers);
    }

    out_u64_16[8] = act_res;
    out_u64_16[9] = pk_res;
    out_u64_16[10] = parked;
    out_u64_16[11] = dev_cur;
    out_u64_16[12] = dev_pk;
    out_u64_16[13] = uma_cur;
    out_u64_16[14] = uma_pk;
    out_u64_16[15] = zc_hits;

    int is_orin = 0, lmaj = 0, lrev = 0, gmhz = 0, tmc = 0, pmw = 0;
    crt_p24_probe_tegra(&is_orin, &lmaj, &lrev, &gmhz, &tmc, &pmw);
    out_i32_10[0] = is_orin;
    out_i32_10[1] = (is_uma || is_orin) ? 1 : 0;
    out_i32_10[2] = lmaj;
    out_i32_10[3] = lrev;
    out_i32_10[4] = n_act;
    out_i32_10[5] = n_hib;
    out_i32_10[6] = gmhz;
    out_i32_10[7] = tmc;
    out_i32_10[8] = pmw;
    out_i32_10[9] = h2d_cnt;
}

void otplan_profiler_set_enabled(int enable) {
    g_crt_prof_enabled.store(enable ? 1 : 0, std::memory_order_release);
}

int otplan_profiler_is_enabled(void) {
    return g_crt_prof_enabled.load(std::memory_order_relaxed);
}

void otplan_profiler_reset(void) {
    for (int i = 0; i < kMaxProfOpcodes; ++i) {
        g_crt_op_calls[i].store(0ULL, std::memory_order_relaxed);
        g_crt_op_ns[i].store(0ULL, std::memory_order_relaxed);
        g_crt_op_max_ns[i].store(0ULL, std::memory_order_relaxed);
    }
}

int otplan_profiler_get_op_stats(uint64_t* out_calls, uint64_t* out_total_ns, uint64_t* out_max_ns, int max_opcodes) {
    if (max_opcodes <= 0) return 0;
    int n = max_opcodes < kMaxProfOpcodes ? max_opcodes : kMaxProfOpcodes;
    for (int i = 0; i < n; ++i) {
        if (out_calls) out_calls[i] = g_crt_op_calls[i].load(std::memory_order_relaxed);
        if (out_total_ns) out_total_ns[i] = g_crt_op_ns[i].load(std::memory_order_relaxed);
        if (out_max_ns) out_max_ns[i] = g_crt_op_max_ns[i].load(std::memory_order_relaxed);
    }
    return n;
}

const char* otplan_opcode_name(int opcode) {
    if (opcode >= 0 && opcode < 98) return g_crt_op_names[opcode];
    return "UnknownOp";
}

}
