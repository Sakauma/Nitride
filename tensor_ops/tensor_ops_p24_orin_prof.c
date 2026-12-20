#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "internal/otplan_ctx.h"

#define P24_MAX_OPCODES 128
#define P24_MAX_TRACKED_SESSIONS 1024

static pthread_mutex_t g_p24_sess_mtx = PTHREAD_MUTEX_INITIALIZER;
static const OTPlanContext* g_p24_sessions[P24_MAX_TRACKED_SESSIONS];
static int g_p24_num_sessions = 0;
static uint64_t g_p24_peak_resident_bytes = 0;

static int g_p24_prof_enabled = 0;
static uint64_t g_p24_op_calls[P24_MAX_OPCODES];
static uint64_t g_p24_op_ns[P24_MAX_OPCODES];
static uint64_t g_p24_op_max_ns[P24_MAX_OPCODES];

static void p24_update_peak_locked(void) {
    uint64_t active_sum = 0;
    for (int i = 0; i < g_p24_num_sessions; ++i) {
        if (g_p24_sessions[i]) {
            active_sum += (uint64_t)otplan_active_resident_bytes(g_p24_sessions[i]);
        }
    }
    if (active_sum > g_p24_peak_resident_bytes) {
        g_p24_peak_resident_bytes = active_sum;
    }
}

void otplan_prof_track_session(const OTPlanContext* ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&g_p24_sess_mtx);
    int exists = 0;
    for (int i = 0; i < g_p24_num_sessions; ++i) {
        if (g_p24_sessions[i] == ctx) { exists = 1; break; }
    }
    if (!exists && g_p24_num_sessions < P24_MAX_TRACKED_SESSIONS) {
        g_p24_sessions[g_p24_num_sessions++] = ctx;
    }
    p24_update_peak_locked();
    pthread_mutex_unlock(&g_p24_sess_mtx);
}

void otplan_prof_untrack_session(const OTPlanContext* ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&g_p24_sess_mtx);
    for (int i = 0; i < g_p24_num_sessions; ++i) {
        if (g_p24_sessions[i] == ctx) {
            g_p24_sessions[i] = g_p24_sessions[g_p24_num_sessions - 1];
            g_p24_sessions[g_p24_num_sessions - 1] = NULL;
            g_p24_num_sessions--;
            break;
        }
    }
    pthread_mutex_unlock(&g_p24_sess_mtx);
}

void otplan_prof_refresh_session_peak(void) {
    pthread_mutex_lock(&g_p24_sess_mtx);
    p24_update_peak_locked();
    pthread_mutex_unlock(&g_p24_sess_mtx);
}

uint64_t otplan_prof_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void otplan_prof_record_op(int opcode, uint64_t dur_ns) {
    if (opcode < 0 || opcode >= P24_MAX_OPCODES) return;
    __atomic_fetch_add(&g_p24_op_calls[opcode], 1ULL, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_p24_op_ns[opcode], dur_ns, __ATOMIC_RELAXED);
    uint64_t prev = __atomic_load_n(&g_p24_op_max_ns[opcode], __ATOMIC_RELAXED);
    while (dur_ns > prev &&
           !__atomic_compare_exchange_n(&g_p24_op_max_ns[opcode], &prev, dur_ns, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
}

void otplan_profiler_set_enabled(int enable) {
    __atomic_store_n(&g_p24_prof_enabled, enable ? 1 : 0, __ATOMIC_RELEASE);
}

int otplan_profiler_is_enabled(void) {
    return __atomic_load_n(&g_p24_prof_enabled, __ATOMIC_RELAXED);
}

void otplan_profiler_reset(void) {
    for (int i = 0; i < P24_MAX_OPCODES; ++i) {
        __atomic_store_n(&g_p24_op_calls[i], 0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&g_p24_op_ns[i], 0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&g_p24_op_max_ns[i], 0ULL, __ATOMIC_RELAXED);
    }
}

int otplan_profiler_get_op_stats(uint64_t* out_calls, uint64_t* out_total_ns, uint64_t* out_max_ns, int max_opcodes) {
    if (max_opcodes <= 0) return 0;
    int n = max_opcodes < P24_MAX_OPCODES ? max_opcodes : P24_MAX_OPCODES;
    for (int i = 0; i < n; ++i) {
        if (out_calls) out_calls[i] = __atomic_load_n(&g_p24_op_calls[i], __ATOMIC_RELAXED);
        if (out_total_ns) out_total_ns[i] = __atomic_load_n(&g_p24_op_ns[i], __ATOMIC_RELAXED);
        if (out_max_ns) out_max_ns[i] = __atomic_load_n(&g_p24_op_max_ns[i], __ATOMIC_RELAXED);
    }
    return n;
}

static FILE* p24_open_path(const char* rel_path, int allow_host_fallback) {
    const char* root = getenv("ORINFLOW_SYSFS_ROOT");
    if (root && root[0] != '\0') {
        char full[1024];
        int nw = snprintf(full, sizeof(full), "%s%s", root, rel_path);
        if (nw > 0 && (size_t)nw < sizeof(full)) {
            FILE* fp = fopen(full, "rb");
            if (fp) return fp;
        }
        if (!allow_host_fallback) return NULL;
    }
    return fopen(rel_path, "rb");
}

static int p24_read_i64_file(const char* rel_path, long long* out_val) {
    FILE* fp = p24_open_path(rel_path, 0);
    if (!fp) return 0;
    char buf[128];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    if (nr == 0) return 0;
    buf[nr] = '\0';
    char* endp = NULL;
    long long v = strtoll(buf, &endp, 10);
    if (endp == buf) return 0;
    *out_val = v;
    return 1;
}

static void p24_parse_kv_kb(const char* rel_path, int fallback, const char* const* keys, uint64_t** outs, int nkeys) {
    FILE* fp = p24_open_path(rel_path, fallback);
    if (!fp) return;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        for (int i = 0; i < nkeys; ++i) {
            size_t klen = strlen(keys[i]);
            if (strncmp(line, keys[i], klen) == 0) {
                const char* p = line + klen;
                while (*p && !isdigit((unsigned char)*p)) ++p;
                if (*p) *outs[i] = strtoull(p, NULL, 10) * 1024ULL;
                break;
            }
        }
    }
    fclose(fp);
}

static void p24_probe_tegra_sysfs(int* is_orin, int* l4t_maj, int* l4t_rev10, int* gpu_mhz, int* temp_mc, int* pwr_mw) {
    *is_orin = 0; *l4t_maj = 0; *l4t_rev10 = 0; *gpu_mhz = 0; *temp_mc = 0; *pwr_mw = 0;
    FILE* dt = p24_open_path("/proc/device-tree/compatible", 0);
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
    FILE* rel = p24_open_path("/etc/nv_tegra_release", 0);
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
    if (p24_read_i64_file("/sys/devices/platform/17000000.ga10b/devfreq/17000000.ga10b/cur_freq", &fval) ||
        p24_read_i64_file("/sys/class/devfreq/17000000.ga10b/cur_freq", &fval)) {
        *gpu_mhz = (int)(fval >= 10000000LL ? (fval / 1000000LL) : (fval / 1000LL));
    }
    for (int z = 0; z < 8; ++z) {
        char tpath[96];
        snprintf(tpath, sizeof(tpath), "/sys/devices/virtual/thermal/thermal_zone%d/temp", z);
        long long tv = 0;
        if (p24_read_i64_file(tpath, &tv) && tv > *temp_mc && tv < 200000LL) *temp_mc = (int)tv;
    }
    long long uw = 0, mv = 0, ma = 0;
    if (p24_read_i64_file("/sys/class/hwmon/hwmon0/power1_input", &uw) && uw > 0) {
        *pwr_mw = (int)(uw / 1000LL);
    } else if (p24_read_i64_file("/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0/in1_input", &mv) &&
               p24_read_i64_file("/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0/curr1_input", &ma)) {
        *pwr_mw = (int)((mv * ma) / 1000LL);
    } else if (p24_read_i64_file("/sys/class/hwmon/hwmon0/in1_input", &mv) &&
               p24_read_i64_file("/sys/class/hwmon/hwmon0/curr1_input", &ma)) {
        *pwr_mw = (int)((mv * ma) / 1000LL);
    }
}

void otplan_uma_reset_peak(void) {
    pthread_mutex_lock(&g_p24_sess_mtx);
    g_p24_peak_resident_bytes = 0;
    p24_update_peak_locked();
    pthread_mutex_unlock(&g_p24_sess_mtx);
}

void otplan_uma_sample_watermark(uint64_t* out_u64_16, int* out_i32_10) {
    if (!out_u64_16 || !out_i32_10) return;
    memset(out_u64_16, 0, 16 * sizeof(uint64_t));
    memset(out_i32_10, 0, 10 * sizeof(int));
    const char* mkeys[4] = {"MemTotal:", "MemAvailable:", "Cached:", "CmaFree:"};
    uint64_t* mouts[4] = {&out_u64_16[0], &out_u64_16[1], &out_u64_16[2], &out_u64_16[3]};
    p24_parse_kv_kb("/proc/meminfo", 1, mkeys, mouts, 4);
    const char* skeys[4] = {"VmRSS:", "VmHWM:", "RssAnon:", "RssFile:"};
    uint64_t* souts[4] = {&out_u64_16[4], &out_u64_16[5], &out_u64_16[6], &out_u64_16[7]};
    p24_parse_kv_kb("/proc/self/status", 1, skeys, souts, 4);

    uint64_t act_res = 0, pk_res = 0, parked = 0;
    int n_act = 0, n_hib = 0;
    pthread_mutex_lock(&g_p24_sess_mtx);
    p24_update_peak_locked();
    for (int i = 0; i < g_p24_num_sessions; ++i) {
        const OTPlanContext* c = g_p24_sessions[i];
        if (!c) continue;
        if (c->is_hibernated) {
            n_hib++;
            parked += (uint64_t)otplan_footprint_bytes(c);
        } else {
            n_act++;
            act_res += (uint64_t)otplan_active_resident_bytes(c);
        }
    }
    pk_res = g_p24_peak_resident_bytes;
    pthread_mutex_unlock(&g_p24_sess_mtx);
    out_u64_16[8] = act_res;
    out_u64_16[9] = pk_res;
    out_u64_16[10] = parked;

    int is_orin = 0, lmaj = 0, lrev = 0, gmhz = 0, tmc = 0, pmw = 0;
    p24_probe_tegra_sysfs(&is_orin, &lmaj, &lrev, &gmhz, &tmc, &pmw);
    out_i32_10[0] = is_orin;
    out_i32_10[1] = is_orin;
    out_i32_10[2] = lmaj;
    out_i32_10[3] = lrev;
    out_i32_10[4] = n_act;
    out_i32_10[5] = n_hib;
    out_i32_10[6] = gmhz;
    out_i32_10[7] = tmc;
    out_i32_10[8] = pmw;
}

static const char* const g_p24_op_names[98] = {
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

const char* otplan_opcode_name(int opcode) {
    if (opcode >= 0 && opcode < 98) return g_p24_op_names[opcode];
    return "UnknownOp";
}
