#include <stdio.h>
#include <unistd.h>
#include "cuda_runtime_internal.cuh"

CrtWorkspace& crt_workspace() {
    static CrtWorkspace ws;
    return ws;
}

#if defined(__CUDACC__)
static cudaStream_t crt_get_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

static void crt_ensure_uma_probed(CrtWorkspace& ws) {
    if (ws.uma_checked) return;
    ws.uma_checked = true;
    int integrated = 0;
#if defined(__CUDACC__)
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, ws.current_device) == cudaSuccess) {
        if (prop.integrated) integrated = 1;
    }
#endif
    if (!integrated) {
        FILE* fp = fopen("/proc/device-tree/compatible", "rb");
        if (fp) {
            char buf[512];
            size_t nr = fread(buf, 1, sizeof(buf) - 1, fp);
            fclose(fp);
            for (size_t i = 0; i < nr; ++i) {
                if (buf[i] == '\0') buf[i] = ' ';
            }
            buf[nr] = '\0';
            if (strstr(buf, "tegra234") || strstr(buf, "tegra") || strstr(buf, "orin")) {
                integrated = 1;
            }
        }
    }
    const char* force_env = getenv("ONNX_CUDA_FORCE_UMA");
    if (force_env && force_env[0] == '1') {
        integrated = 1;
    }
    ws.is_integrated_uma = integrated;
    if (integrated) {
        ws.uma_zero_copy = true;
    }
}

void* crt_resolve_uma_dev_ptr(CrtWorkspace& ws, const void* host_ptr, size_t nbytes, bool count_hit) {
    if (!host_ptr) return nullptr;
    crt_ensure_uma_probed(ws);
    uintptr_t hp = (uintptr_t)host_ptr;
    for (const auto& r : ws.uma_ranges) {
        uintptr_t base = (uintptr_t)r.host_ptr;
        if (hp >= base && hp < base + r.nbytes) {
            size_t off = (size_t)(hp - base);
            if (off + nbytes <= r.nbytes) {
                if (count_hit) ws.uma_zero_copy_hits += 1;
                return (void*)((uint8_t*)r.dev_ptr + off);
            }
        }
    }
    return nullptr;
}

static int crt_uma_register_ex_locked(CrtWorkspace& ws, const void* host_ptr, size_t nbytes, int is_readonly) {
    if (!host_ptr || nbytes == 0) return 0;
    crt_ensure_uma_probed(ws);
    if (crt_resolve_uma_dev_ptr(ws, host_ptr, nbytes, false) != nullptr) return 1;
    if (is_readonly) {
        const char* sim_fail = getenv("ONNX_CUDA_SIMULATE_RO_MMAP_FAIL");
        if (sim_fail && sim_fail[0] == '1') return 0;
    }
    long pgsz_l = sysconf(_SC_PAGESIZE);
    size_t pgsz = (pgsz_l > 0) ? (size_t)pgsz_l : 4096U;
    uintptr_t raw_addr = (uintptr_t)host_ptr;
    uintptr_t aligned_addr = raw_addr & ~(uintptr_t)(pgsz - 1U);
    size_t aligned_bytes = ((raw_addr + nbytes - aligned_addr) + (pgsz - 1U)) & ~(pgsz - 1U);
    void* aligned_ptr = (void*)aligned_addr;
#if defined(__CUDACC__)
    void* dptr = nullptr;
    unsigned int flags = cudaHostRegisterMapped | cudaHostRegisterPortable;
    cudaError_t err = cudaErrorNotSupported;
    if (is_readonly) {
        err = cudaHostRegister(aligned_ptr, aligned_bytes, flags | cudaHostRegisterReadOnly);
        if (err != cudaSuccess) cudaGetLastError();
    }
    if (err != cudaSuccess) {
        err = cudaHostRegister(aligned_ptr, aligned_bytes, flags);
        if (err != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
    }
    if (cudaHostGetDevicePointer(&dptr, aligned_ptr, 0) != cudaSuccess || !dptr) {
        cudaGetLastError();
        cudaHostUnregister(aligned_ptr);
        return 0;
    }
    ws.uma_ranges.push_back(CrtUmaRange{aligned_ptr, dptr, aligned_bytes, false, true});
    size_t uma_sum = 0;
    for (const auto& r : ws.uma_ranges) uma_sum += r.nbytes;
    if (uma_sum > ws.uma_mapped_peak_bytes) ws.uma_mapped_peak_bytes = uma_sum;
    return 1;
#else
    ws.live_sim_ptrs.insert(aligned_ptr);
    ws.uma_ranges.push_back(CrtUmaRange{aligned_ptr, aligned_ptr, aligned_bytes, false, false});
    size_t uma_sum = 0;
    for (const auto& r : ws.uma_ranges) uma_sum += r.nbytes;
    if (uma_sum > ws.uma_mapped_peak_bytes) ws.uma_mapped_peak_bytes = uma_sum;
    return 1;
#endif
}

int crt_uma_register_locked(CrtWorkspace& ws, const void* host_ptr, size_t nbytes) {
    return crt_uma_register_ex_locked(ws, host_ptr, nbytes, 0);
}

int crt_uma_register_readonly_locked(CrtWorkspace& ws, const void* host_ptr, size_t nbytes) {
    return crt_uma_register_ex_locked(ws, host_ptr, nbytes, 1);
}

void crt_uma_unregister_locked(CrtWorkspace& ws, const void* host_ptr) {
    if (!host_ptr) return;
    uintptr_t hp = (uintptr_t)host_ptr;
    for (size_t i = 0; i < ws.uma_ranges.size(); ++i) {
        uintptr_t base = (uintptr_t)ws.uma_ranges[i].host_ptr;
        if (!ws.uma_ranges[i].owned && hp >= base && hp < base + ws.uma_ranges[i].nbytes) {
#if defined(__CUDACC__)
            if (ws.uma_ranges[i].registered_cuda) {
                cudaHostUnregister(ws.uma_ranges[i].host_ptr);
            }
#else
            ws.live_sim_ptrs.erase(ws.uma_ranges[i].dev_ptr);
#endif
            ws.uma_ranges.erase(ws.uma_ranges.begin() + (ptrdiff_t)i);
            return;
        }
    }
}

void crt_uma_free_locked(CrtWorkspace& ws, void* host_ptr) {
    if (!host_ptr) return;
    for (size_t i = 0; i < ws.uma_ranges.size(); ++i) {
        if (ws.uma_ranges[i].host_ptr == host_ptr && ws.uma_ranges[i].owned) {
#if defined(__CUDACC__)
            if (ws.uma_ranges[i].registered_cuda) cudaFreeHost(host_ptr);
            else cudaFree(host_ptr);
#else
            ws.live_sim_ptrs.erase(ws.uma_ranges[i].dev_ptr);
            free(host_ptr);
#endif
            ws.uma_ranges.erase(ws.uma_ranges.begin() + (ptrdiff_t)i);
            return;
        }
    }
}

static void crt_clear_unprotected_static_cache_locked(CrtWorkspace& ws) {
    for (auto it = ws.static_cache.begin(); it != ws.static_cache.end(); ) {
        if (it->second.protected_refs > 0) {
            ++it;
            continue;
        }
        if (it->second.is_uma_alias) {
            if (it->second.owns_uma_reg) crt_uma_unregister_locked(ws, it->first);
        } else {
            crt_raw_device_free(it->second.dev_ptr);
        }
        it = ws.static_cache.erase(it);
    }
}

int crt_pin_static_tensor_locked(CrtWorkspace& ws, const void* host_ptr, size_t nbytes, bool add_protected_ref) {
    if (!host_ptr) return 0;
    crt_ensure_uma_probed(ws);
    auto it = ws.static_cache.find(host_ptr);
    if (it != ws.static_cache.end() && it->second.nbytes >= nbytes) {
        if (add_protected_ref) it->second.protected_refs += 1;
        return 1;
    }
    if (it != ws.static_cache.end()) {
        if (it->second.protected_refs > 0) return 0;
        if (it->second.is_uma_alias) {
            if (it->second.owns_uma_reg) crt_uma_unregister_locked(ws, host_ptr);
        } else {
            crt_raw_device_free(it->second.dev_ptr);
        }
        ws.static_cache.erase(it);
    }
    if (ws.uma_zero_copy && nbytes > 0) {
        bool owns_reg = false;
        void* uma_dp = crt_resolve_uma_dev_ptr(ws, host_ptr, nbytes, false);
        if (!uma_dp && crt_uma_register_locked(ws, host_ptr, nbytes)) {
            uma_dp = crt_resolve_uma_dev_ptr(ws, host_ptr, nbytes, false);
            if (uma_dp) owns_reg = true;
        }
        if (uma_dp) {
            ws.static_cache[host_ptr] = CrtStaticEntry{uma_dp, nbytes, true, owns_reg, add_protected_ref ? 1U : 0U};
            ws.uma_zero_copy_hits += 1;
            return 1;
        }
    }
    void* dev = crt_raw_device_alloc(nbytes);
    if (!dev) return 0;
    if (!crt_raw_h2d(dev, host_ptr, nbytes)) {
        crt_raw_device_free(dev);
        return 0;
    }
#if defined(__CUDACC__)
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
    ws.static_cache[host_ptr] = CrtStaticEntry{dev, nbytes, false, false, add_protected_ref ? 1U : 0U};
    return 1;
}

void crt_unpin_static_tensor_locked(CrtWorkspace& ws, const void* host_ptr, bool release_protected_ref) {
    if (!host_ptr) return;
    auto it = ws.static_cache.find(host_ptr);
    if (it == ws.static_cache.end()) return;
    if (release_protected_ref && it->second.protected_refs > 0) {
        it->second.protected_refs -= 1;
    }
    if (it->second.protected_refs > 0) return;
    if (it->second.is_uma_alias) {
        if (it->second.owns_uma_reg) crt_uma_unregister_locked(ws, host_ptr);
    } else {
        crt_raw_device_free(it->second.dev_ptr);
    }
    ws.static_cache.erase(it);
}

void* crt_raw_device_alloc(size_t nbytes) {
    size_t actual = nbytes > 0 ? nbytes : 16;
#if defined(__CUDACC__)
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, actual) != cudaSuccess) return nullptr;
    crt_prof_note_dev_alloc(ptr, actual);
    return ptr;
#else
    void* ptr = malloc(actual);
    if (ptr) {
        crt_workspace().live_sim_ptrs.insert(ptr);
        crt_prof_note_dev_alloc(ptr, actual);
    }
    return ptr;
#endif
}

void crt_raw_device_free(void* dev_ptr) {
    if (!dev_ptr) return;
    crt_prof_note_dev_free(dev_ptr);
#if defined(__CUDACC__)
    cudaFree(dev_ptr);
#else
    crt_workspace().live_sim_ptrs.erase(dev_ptr);
    free(dev_ptr);
#endif
}

int crt_raw_h2d(void* dst_dev, const void* src_host, size_t nbytes) {
    if (nbytes == 0) return 1;
    if (!dst_dev || !src_host) return 0;
    CrtWorkspace& ws = crt_workspace();
    if (dst_dev == src_host) return 1;
#if defined(__CUDACC__)
    cudaStream_t st = crt_get_stream(ws);
    if (cudaMemcpyAsync(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice, st) != cudaSuccess) return 0;
#else
    if (ws.live_sim_ptrs.find(dst_dev) == ws.live_sim_ptrs.end()) return 0;
    memcpy(dst_dev, src_host, nbytes);
#endif
    ws.h2d_transfers += 1;
    ws.h2d_bytes += nbytes;
    return 1;
}

int crt_raw_d2h(void* dst_host, const void* src_dev, size_t nbytes) {
    if (nbytes == 0) return 1;
    if (!dst_host || !src_dev) return 0;
    CrtWorkspace& ws = crt_workspace();
    if (dst_host == src_dev) {
#if defined(__CUDACC__)
        if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
        return 1;
    }
#if defined(__CUDACC__)
    cudaStream_t st = crt_get_stream(ws);
    if (cudaMemcpyAsync(dst_host, src_dev, nbytes, cudaMemcpyDeviceToHost, st) != cudaSuccess) return 0;
    if (cudaStreamSynchronize(st) != cudaSuccess) return 0;
#else
    if (ws.live_sim_ptrs.find(const_cast<void*>(src_dev)) == ws.live_sim_ptrs.end()) return 0;
    memcpy(dst_host, src_dev, nbytes);
#endif
    ws.d2h_transfers += 1;
    ws.d2h_bytes += nbytes;
    return 1;
}

void* crt_acquire_scratch(int slot, size_t nbytes) {
    if (slot < 0 || slot >= CUDA_RT_SCRATCH_SLOTS) return nullptr;
    CrtWorkspace& ws = crt_workspace();
    size_t req = nbytes > 0 ? nbytes : 16;
    if (ws.scratch_ptrs[slot] && ws.scratch_caps[slot] >= req) {
        return ws.scratch_ptrs[slot];
    }
    if (ws.scratch_ptrs[slot]) {
        crt_raw_device_free(ws.scratch_ptrs[slot]);
        ws.scratch_ptrs[slot] = nullptr;
        ws.scratch_caps[slot] = 0;
        ws.pool_epoch += 1;
    }
    size_t alloc_sz = (req + 255ULL) & ~255ULL;
    void* ptr = crt_raw_device_alloc(alloc_sz);
    if (!ptr) return nullptr;
    ws.scratch_ptrs[slot] = ptr;
    ws.scratch_caps[slot] = alloc_sz;
    return ptr;
}

void* crt_acquire_arena_slot(size_t arena_idx, size_t nbytes) {
    CrtWorkspace& ws = crt_workspace();
    if (ws.arena_ptrs.size() <= arena_idx) {
        ws.arena_ptrs.resize(arena_idx + 1, nullptr);
        ws.arena_caps.resize(arena_idx + 1, 0);
    }
    size_t req = nbytes > 0 ? nbytes : 16;
    if (ws.arena_ptrs[arena_idx] && ws.arena_caps[arena_idx] >= req) {
        return ws.arena_ptrs[arena_idx];
    }
    if (ws.arena_ptrs[arena_idx]) {
        crt_raw_device_free(ws.arena_ptrs[arena_idx]);
        ws.arena_ptrs[arena_idx] = nullptr;
        ws.arena_caps[arena_idx] = 0;
    }
    size_t alloc_sz = (req + 255ULL) & ~255ULL;
    void* ptr = crt_raw_device_alloc(alloc_sz);
    if (!ptr) return nullptr;
    ws.arena_ptrs[arena_idx] = ptr;
    ws.arena_caps[arena_idx] = alloc_sz;
    return ptr;
}

const void* crt_upload_input(int slot, const Tensor* t) {
    if (!t || !t->data) return nullptr;
    CrtWorkspace& ws = crt_workspace();
    if (ws.resident_dev_ptrs.find(t->data) != ws.resident_dev_ptrs.end()) {
        return t->data;
    }
    size_t nbytes = t->size * crt_dtype_bytes(t->dtype);
    if (void* uma_dp = crt_resolve_uma_dev_ptr(ws, t->data, nbytes, true)) {
        return uma_dp;
    }
    auto it = ws.static_cache.find(t->data);
    if (it != ws.static_cache.end() && it->second.nbytes >= nbytes) {
        if (it->second.is_uma_alias) ws.uma_zero_copy_hits += 1;
        return it->second.dev_ptr;
    }
    void* dst = crt_acquire_scratch(slot, nbytes);
    if (!dst) return nullptr;
    if (!crt_raw_h2d(dst, t->data, nbytes)) return nullptr;
    return dst;
}

void* crt_prepare_output(int slot, Tensor* t) {
    if (!t || !t->data) return nullptr;
    CrtWorkspace& ws = crt_workspace();
    if (ws.resident_dev_ptrs.find(t->data) != ws.resident_dev_ptrs.end()) {
        return t->data;
    }
    size_t nbytes = t->size * crt_dtype_bytes(t->dtype);
    if (void* uma_dp = crt_resolve_uma_dev_ptr(ws, t->data, nbytes, true)) {
        return uma_dp;
    }
    return crt_acquire_scratch(slot, nbytes);
}

void crt_download_output(Tensor* t, const void* dev_ptr) {
    if (!t || !t->data || !dev_ptr || t->size == 0) return;
    CrtWorkspace& ws = crt_workspace();
    if (t->data == dev_ptr || ws.resident_dev_ptrs.find(t->data) != ws.resident_dev_ptrs.end()) {
#if defined(__CUDACC__)
        if (t->data == dev_ptr && ws.stream_ready) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            cudaError_t cap_err = cudaStreamIsCapturing(ws.stream, &cap_status);
            if (cap_err != cudaSuccess) {
                (void)cudaGetLastError();
            } else if (cap_status == cudaStreamCaptureStatusNone) {
                cudaStreamSynchronize(ws.stream);
            }
        }
#endif
        return;
    }
    size_t nbytes = t->size * crt_dtype_bytes(t->dtype);
    if (void* uma_dp = crt_resolve_uma_dev_ptr(ws, t->data, nbytes, false)) {
        if (uma_dp == dev_ptr) {
#if defined(__CUDACC__)
            if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
            return;
        }
    }
    crt_raw_d2h(t->data, dev_ptr, nbytes);
}

extern "C" {

int cuda_backend_device_count(void) {
#if defined(__CUDACC__)
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) return 0;
    return count;
#else
    return 1;
#endif
}

int cuda_backend_is_available(void) {
    return cuda_backend_device_count() > 0 ? 1 : 0;
}

int cuda_backend_is_simulated(void) {
#if defined(__CUDACC__)
    return 0;
#else
    return 1;
#endif
}

int cuda_backend_is_integrated_uma(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    crt_ensure_uma_probed(ws);
    return ws.is_integrated_uma;
}

void cuda_backend_set_uma_zero_copy(int enable) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    crt_ensure_uma_probed(ws);
    ws.uma_zero_copy = (enable != 0);
}

int cuda_backend_get_uma_zero_copy(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    crt_ensure_uma_probed(ws);
    return ws.uma_zero_copy ? 1 : 0;
}

size_t cuda_backend_uma_zero_copy_hits(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return ws.uma_zero_copy_hits;
}

void* cuda_uma_alloc(size_t nbytes) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    crt_ensure_uma_probed(ws);
    size_t actual = (nbytes > 0) ? ((nbytes + 63ULL) & ~63ULL) : 64ULL;
#if defined(__CUDACC__)
    void* hptr = nullptr;
    void* dptr = nullptr;
    if (cudaHostAlloc(&hptr, actual, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostGetDevicePointer(&dptr, hptr, 0) == cudaSuccess && hptr && dptr) {
        memset(hptr, 0, actual);
        ws.uma_ranges.push_back(CrtUmaRange{hptr, dptr, actual, true, true});
        return hptr;
    }
    if (hptr) cudaFreeHost(hptr);
    if (cudaMallocManaged(&hptr, actual, cudaMemAttachGlobal) == cudaSuccess && hptr) {
        memset(hptr, 0, actual);
        ws.uma_ranges.push_back(CrtUmaRange{hptr, hptr, actual, true, false});
        return hptr;
    }
    return nullptr;
#else
    void* hptr = nullptr;
    if (posix_memalign(&hptr, 64, actual) != 0) hptr = malloc(actual);
    if (!hptr) return nullptr;
    memset(hptr, 0, actual);
    ws.live_sim_ptrs.insert(hptr);
    ws.uma_ranges.push_back(CrtUmaRange{hptr, hptr, actual, true, false});
    size_t uma_sum = 0;
    for (const auto& r : ws.uma_ranges) uma_sum += r.nbytes;
    if (uma_sum > ws.uma_mapped_peak_bytes) ws.uma_mapped_peak_bytes = uma_sum;
    return hptr;
#endif
}

void cuda_uma_free(void* host_ptr) {
    if (!host_ptr) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    crt_uma_free_locked(ws, host_ptr);
}

int cuda_uma_register_host(const void* host_ptr, size_t nbytes) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return crt_uma_register_locked(ws, host_ptr, nbytes);
}

int cuda_uma_register_readonly_host(const void* host_ptr, size_t nbytes) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return crt_uma_register_readonly_locked(ws, host_ptr, nbytes);
}

void cuda_uma_unregister_host(const void* host_ptr) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    crt_uma_unregister_locked(ws, host_ptr);
}

int cuda_backend_set_device(int device_id) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    int cnt = cuda_backend_device_count();
    if (device_id < 0 || device_id >= cnt) return 0;
#if defined(__CUDACC__)
    if (cudaSetDevice(device_id) != cudaSuccess) return 0;
#endif
    ws.current_device = device_id;
    ws.uma_checked = false;
    crt_ensure_uma_probed(ws);
    return 1;
}

int cuda_backend_get_device(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return ws.current_device;
}

void cuda_backend_synchronize(void) {
#if defined(__CUDACC__)
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
    else cudaDeviceSynchronize();
#endif
}

void cuda_clear_static_cache(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    crt_clear_unprotected_static_cache_locked(ws);
}

void cuda_backend_reset_pool(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
    if (ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
    for (int i = 0; i < CUDA_RT_SCRATCH_SLOTS; ++i) {
        if (ws.scratch_ptrs[i]) {
            crt_raw_device_free(ws.scratch_ptrs[i]);
            ws.scratch_ptrs[i] = nullptr;
            ws.scratch_caps[i] = 0;
        }
    }
    for (size_t i = 0; i < ws.arena_ptrs.size(); ++i) {
        if (ws.arena_ptrs[i]) {
            crt_raw_device_free(ws.arena_ptrs[i]);
        }
    }
    ws.arena_ptrs.clear();
    ws.arena_caps.clear();
    ws.resident_dev_ptrs.clear();
    ws.pool_epoch += 1;
    crt_clear_unprotected_static_cache_locked(ws);
}

int cuda_pin_static_tensor(const void* host_ptr, size_t nbytes) {
    if (!host_ptr) return 0;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return crt_pin_static_tensor_locked(ws, host_ptr, nbytes, false);
}

void cuda_unpin_static_tensor(const void* host_ptr) {
    if (!host_ptr) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    crt_unpin_static_tensor_locked(ws, host_ptr, false);
}

size_t cuda_backend_cached_weight_count(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return ws.static_cache.size();
}

size_t cuda_backend_cached_weight_bytes(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    size_t total = 0;
    for (const auto& kv : ws.static_cache) total += kv.second.nbytes;
    return total;
}

size_t cuda_backend_h2d_transfers(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return ws.h2d_transfers;
}

size_t cuda_backend_d2h_transfers(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return ws.d2h_transfers;
}

size_t cuda_backend_h2d_bytes(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return ws.h2d_bytes;
}

size_t cuda_backend_d2h_bytes(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    return ws.d2h_bytes;
}

void cuda_backend_reset_stats(void) {
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    ws.h2d_transfers = 0;
    ws.d2h_transfers = 0;
    ws.h2d_bytes = 0;
    ws.d2h_bytes = 0;
    ws.uma_zero_copy_hits = 0;
}

Tensor* create_tensor(int* shape, int ndim, DataType dtype) {
    if (ndim < 0 || (ndim > 0 && !shape)) return nullptr;
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    if (!t) return nullptr;
    t->ndim = ndim;
    t->dtype = dtype;
    t->shape = ndim > 0 ? (int*)malloc((size_t)ndim * sizeof(int)) : nullptr;
    if (ndim > 0 && !t->shape) { free(t); return nullptr; }
    size_t sz = 1;
    for (int i = 0; i < ndim; ++i) {
        if (shape[i] < 0) { free(t->shape); free(t); return nullptr; }
        t->shape[i] = shape[i];
        sz *= (size_t)shape[i];
    }
    t->size = sz;
    size_t nbytes = sz * crt_dtype_bytes(dtype);
    t->data = calloc(nbytes > 0 ? nbytes : 1, 1);
    if (!t->data) { free(t->shape); free(t); return nullptr; }
    return t;
}

void free_tensor(Tensor* tensor) {
    if (!tensor) return;
    free(tensor->data);
    free(tensor->shape);
    free(tensor);
}

void init_cos_lut(void) {}

}

enum CrtUnaryOp {
    CRT_UN_RELU = 0, CRT_UN_ABS, CRT_UN_NEG, CRT_UN_EXP, CRT_UN_LOG, CRT_UN_SQRT,
    CRT_UN_RECIP, CRT_UN_SIGMOID, CRT_UN_TANH, CRT_UN_SIN, CRT_UN_COS, CRT_UN_TAN,
    CRT_UN_ATAN, CRT_UN_CEIL, CRT_UN_FLOOR, CRT_UN_ROUND, CRT_UN_ERF, CRT_UN_SIGN,
    CRT_UN_GELU, CRT_UN_GELU_TANH, CRT_UN_LEAKY_RELU, CRT_UN_ELU, CRT_UN_HARD_SWISH,
    CRT_UN_SWISH, CRT_UN_SOFTPLUS, CRT_UN_MISH, CRT_UN_IDENTITY, CRT_UN_HARD_SIGMOID,
    CRT_UN_SELU
};

CRT_HOST_DEVICE static inline double crt_eval_unary(int op, double x, double p0, double p1 = 0.0) {
    switch (op) {
        case CRT_UN_RELU: return isnan(x) ? x : (x > 0.0 ? x : 0.0);
        case CRT_UN_ABS: return fabs(x);
        case CRT_UN_NEG: return -x;
        case CRT_UN_EXP: return exp(x);
        case CRT_UN_LOG: return log(x);
        case CRT_UN_SQRT: return sqrt(x);
        case CRT_UN_RECIP: return 1.0 / x;
        case CRT_UN_SIGMOID: return 1.0 / (1.0 + exp(-x));
        case CRT_UN_TANH: return tanh(x);
        case CRT_UN_SIN: return sin(x);
        case CRT_UN_COS: return cos(x);
        case CRT_UN_TAN: return tan(x);
        case CRT_UN_ATAN: return atan(x);
        case CRT_UN_CEIL: return ceil(x);
        case CRT_UN_FLOOR: return floor(x);
        case CRT_UN_ROUND: return rint(x);
        case CRT_UN_ERF: return erf(x);
        case CRT_UN_SIGN: return isnan(x) ? x : (x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0));
        case CRT_UN_GELU: return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440));
        case CRT_UN_GELU_TANH: {
            double c = 0.79788456080286535588 * (x + 0.044715 * x * x * x);
            return 0.5 * x * (1.0 + tanh(c));
        }
        case CRT_UN_LEAKY_RELU: return isnan(x) ? x : (x >= 0.0 ? x : p0 * x);
        case CRT_UN_ELU: return isnan(x) ? x : (x >= 0.0 ? x : p0 * (exp(x) - 1.0));
        case CRT_UN_HARD_SWISH: {
            double r = x + 3.0;
            double cl = r < 0.0 ? 0.0 : (r > 6.0 ? 6.0 : r);
            return x * cl / 6.0;
        }
        case CRT_UN_HARD_SIGMOID: {
            if (isnan(x)) return x;
            double u = p0 * x + p1;
            return u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
        }
        case CRT_UN_SELU:
            return isnan(x) ? x : (p1 * (x > 0.0 ? x : p0 * (exp(x) - 1.0)));
        case CRT_UN_SWISH: return x / (1.0 + exp(-p0 * x));
        case CRT_UN_SOFTPLUS: return x > 20.0 ? x : log1p(exp(x));
        case CRT_UN_MISH: {
            double sp = x > 20.0 ? x : log1p(exp(x));
            return x * tanh(sp);
        }
        default: return x;
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_unary_kernel(
    const void* in_d, int in_dt, void* out_d, int out_dt, size_t n, int op, double p0, double p1
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    double v = crt_read_as_double(in_d, in_dt, idx);
    crt_write_from_double(out_d, out_dt, idx, crt_eval_unary(op, v, p0, p1));
}
#endif

static void crt_launch_unary(const Tensor* in_t, Tensor* out_t, int op, double p0, double p1 = 0.0) {
    if (!in_t || !out_t || !in_t->data || !out_t->data || out_t->size == 0) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* d_in = crt_upload_input(0, in_t);
    void* d_out = crt_prepare_output(1, out_t);
    if (!d_in || !d_out) return;
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((out_t->size + (size_t)threads - 1) / (size_t)threads);
    crt_unary_kernel<<<blocks, threads, 0, crt_get_stream(ws)>>>(
        d_in, (int)in_t->dtype, d_out, (int)out_t->dtype, out_t->size, op, p0, p1
    );
#else
    for (size_t i = 0; i < out_t->size; ++i) {
        double v = crt_read_as_double(d_in, (int)in_t->dtype, i);
        crt_write_from_double(d_out, (int)out_t->dtype, i, crt_eval_unary(op, v, p0, p1));
    }
#endif
    crt_download_output(out_t, d_out);
}

enum CrtBinaryOp {
    CRT_BIN_ADD = 0, CRT_BIN_SUB, CRT_BIN_MUL, CRT_BIN_DIV, CRT_BIN_POW,
    CRT_BIN_MAX, CRT_BIN_MIN, CRT_BIN_EQ, CRT_BIN_GT, CRT_BIN_LT, CRT_BIN_GE, CRT_BIN_LE,
    CRT_BIN_SWIGLU
};

CRT_HOST_DEVICE static inline double crt_eval_binary(int op, double a, double b, double alpha) {
    switch (op) {
        case CRT_BIN_ADD: return a + b;
        case CRT_BIN_SUB: return a - b;
        case CRT_BIN_MUL: return a * b;
        case CRT_BIN_DIV: return a / b;
        case CRT_BIN_POW: return pow(a, b);
        case CRT_BIN_MAX: return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
        case CRT_BIN_MIN: return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);
        case CRT_BIN_EQ: return (a == b) ? 1.0 : 0.0;
        case CRT_BIN_GT: return (a > b) ? 1.0 : 0.0;
        case CRT_BIN_LT: return (a < b) ? 1.0 : 0.0;
        case CRT_BIN_GE: return (a >= b) ? 1.0 : 0.0;
        case CRT_BIN_LE: return (a <= b) ? 1.0 : 0.0;
        case CRT_BIN_SWIGLU: return (a / (1.0 + exp(-alpha * a))) * b;
        default: return a;
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_binary_kernel(
    const void* da, int dta, CrtShapeArr sa,
    const void* db, int dtb, CrtShapeArr sb,
    void* dout, int dto, CrtShapeArr so,
    size_t n, int op, int same_shape, double alpha
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    size_t ia = same_shape ? idx : crt_bcast_offset(idx, so, sa);
    size_t ib = same_shape ? idx : crt_bcast_offset(idx, so, sb);
    double va = crt_read_as_double(da, dta, ia);
    double vb = crt_read_as_double(db, dtb, ib);
    double res = crt_eval_binary(op, va, vb, alpha);
    if ((dto == DTYPE_INT32 || dto == DTYPE_INT64 || dto == DTYPE_INT16 || dto == DTYPE_INT8) && op == CRT_BIN_DIV && vb != 0.0) {
        res = trunc(va / vb);
    }
    crt_write_from_double(dout, dto, idx, res);
}
#endif

static void crt_launch_binary(const Tensor* A, const Tensor* B, Tensor* O, int op, double alpha = 1.0) {
    if (!A || !B || !O || !A->data || !B->data || !O->data || O->size == 0) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const void* db = crt_upload_input(1, B);
    void* dout = crt_prepare_output(2, O);
    if (!da || !db || !dout) return;

    CrtShapeArr sa = crt_make_shape(A), sb = crt_make_shape(B), so = crt_make_shape(O);
    int same = (A->size == O->size && B->size == O->size && A->ndim == O->ndim && B->ndim == O->ndim) ? 1 : 0;
    if (same) {
        for (int d = 0; d < O->ndim; ++d) {
            if (A->shape[d] != O->shape[d] || B->shape[d] != O->shape[d]) { same = 0; break; }
        }
    }
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((O->size + (size_t)threads - 1) / (size_t)threads);
    crt_binary_kernel<<<blocks, threads, 0, crt_get_stream(ws)>>>(
        da, (int)A->dtype, sa, db, (int)B->dtype, sb, dout, (int)O->dtype, so, O->size, op, same, alpha
    );
#else
    for (size_t idx = 0; idx < O->size; ++idx) {
        size_t ia = same ? idx : crt_bcast_offset(idx, so, sa);
        size_t ib = same ? idx : crt_bcast_offset(idx, so, sb);
        double va = crt_read_as_double(da, (int)A->dtype, ia);
        double vb = crt_read_as_double(db, (int)B->dtype, ib);
        double res = crt_eval_binary(op, va, vb, alpha);
        if ((O->dtype == DTYPE_INT32 || O->dtype == DTYPE_INT64 || O->dtype == DTYPE_INT16 || O->dtype == DTYPE_INT8) && op == CRT_BIN_DIV && vb != 0.0) {
            res = trunc(va / vb);
        }
        crt_write_from_double(dout, (int)O->dtype, idx, res);
    }
#endif
    crt_download_output(O, dout);
}

extern "C" {

void relu_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_RELU, 0.0); }
void abs_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_ABS, 0.0); }
void neg_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_NEG, 0.0); }
void exp_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_EXP, 0.0); }
void log_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_LOG, 0.0); }
void sqrt_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_SQRT, 0.0); }
void reciprocal_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_RECIP, 0.0); }
void sigmoid_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_SIGMOID, 0.0); }
void tanh_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_TANH, 0.0); }
void sin_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_SIN, 0.0); }
void cos_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_COS, 0.0); }
void tan_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_TAN, 0.0); }
void atan_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_ATAN, 0.0); }
void ceil_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_CEIL, 0.0); }
void floor_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_FLOOR, 0.0); }
void round_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_ROUND, 0.0); }
void erf_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_ERF, 0.0); }
void sign_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_SIGN, 0.0); }
void gelu_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_GELU, 0.0); }
void gelu_forward_mode(const Tensor* in_t, Tensor* out_t, int mode) { crt_launch_unary(in_t, out_t, mode == 1 ? CRT_UN_GELU_TANH : CRT_UN_GELU, 0.0); }
void leaky_relu_forward(const Tensor* in_t, Tensor* out_t, float alpha) { crt_launch_unary(in_t, out_t, CRT_UN_LEAKY_RELU, (double)alpha); }
void elu_forward(const Tensor* in_t, Tensor* out_t, float alpha) { crt_launch_unary(in_t, out_t, CRT_UN_ELU, (double)alpha); }
void hard_swish_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_HARD_SWISH, 0.0); }
void hard_sigmoid_forward(const Tensor* in_t, Tensor* out_t, float alpha, float beta) { crt_launch_unary(in_t, out_t, CRT_UN_HARD_SIGMOID, (double)alpha, (double)beta); }
void selu_forward(const Tensor* in_t, Tensor* out_t, float alpha, float gamma) { crt_launch_unary(in_t, out_t, CRT_UN_SELU, (double)alpha, (double)gamma); }
void swish_forward(const Tensor* in_t, Tensor* out_t, float alpha) { crt_launch_unary(in_t, out_t, CRT_UN_SWISH, (double)alpha); }
void softplus_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_SOFTPLUS, 0.0); }
void mish_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_MISH, 0.0); }
void identity_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_IDENTITY, 0.0); }
void cast_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_IDENTITY, 0.0); }
void cast_with_options_forward(const Tensor* in_t, Tensor* out_t, int saturate, int round_mode) { (void)saturate; (void)round_mode; crt_launch_unary(in_t, out_t, CRT_UN_IDENTITY, 0.0); }
void flatten_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_IDENTITY, 0.0); }
void reshape_forward(const Tensor* in_t, Tensor* out_t) { crt_launch_unary(in_t, out_t, CRT_UN_IDENTITY, 0.0); }

void add_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_ADD); }
void sub_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_SUB); }
void mul_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_MUL); }
void div_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_DIV); }
void pow_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_POW); }
void max_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_MAX); }
void min_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_MIN); }
void equal_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_EQ); }
void greater_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_GT); }
void less_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_LT); }
void greater_or_equal_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_GE); }
void less_or_equal_forward(const Tensor* A, const Tensor* B, Tensor* O) { crt_launch_binary(A, B, O, CRT_BIN_LE); }
void swiglu_forward(const Tensor* A, const Tensor* B, Tensor* Y, float alpha) { crt_launch_binary(A, B, Y, CRT_BIN_SWIGLU, (double)alpha); }

void where_forward(const Tensor* Cond, const Tensor* X, const Tensor* Y, Tensor* O) {
    if (!Cond || !X || !Y || !O || !Cond->data || !X->data || !Y->data || !O->data || O->size == 0) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dc = crt_upload_input(0, Cond);
    const void* dx = crt_upload_input(1, X);
    const void* dy = crt_upload_input(2, Y);
    void* dout = crt_prepare_output(3, O);
    if (!dc || !dx || !dy || !dout) return;
    CrtShapeArr sc = crt_make_shape(Cond), sx = crt_make_shape(X), sy = crt_make_shape(Y), so = crt_make_shape(O);
#if defined(__CUDACC__)
    cudaStreamSynchronize(crt_get_stream(ws));
    std::vector<uint8_t> hc(Cond->size * crt_dtype_bytes(Cond->dtype));
    std::vector<uint8_t> hx(X->size * crt_dtype_bytes(X->dtype));
    std::vector<uint8_t> hy(Y->size * crt_dtype_bytes(Y->dtype));
    std::vector<uint8_t> ho(O->size * crt_dtype_bytes(O->dtype));
    crt_raw_d2h(hc.data(), dc, hc.size());
    crt_raw_d2h(hx.data(), dx, hx.size());
    crt_raw_d2h(hy.data(), dy, hy.size());
    const void* pc = hc.data(); const void* px = hx.data(); const void* py = hy.data(); void* po = ho.data();
#else
    const void* pc = dc; const void* px = dx; const void* py = dy; void* po = dout;
#endif
    for (size_t idx = 0; idx < O->size; ++idx) {
        size_t ic = crt_bcast_offset(idx, so, sc);
        size_t ix = crt_bcast_offset(idx, so, sx);
        size_t iy = crt_bcast_offset(idx, so, sy);
        double cval = crt_read_as_double(pc, (int)Cond->dtype, ic);
        double res = (cval != 0.0) ? crt_read_as_double(px, (int)X->dtype, ix) : crt_read_as_double(py, (int)Y->dtype, iy);
        crt_write_from_double(po, (int)O->dtype, idx, res);
    }
#if defined(__CUDACC__)
    crt_raw_h2d(dout, ho.data(), ho.size());
#endif
    crt_download_output(O, dout);
}

void clip_forward(const Tensor* input, Tensor* output, const Tensor* min_t, const Tensor* max_t) {
    if (!input || !output || !input->data || !output->data || output->size == 0) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    int has_min = (min_t && min_t->data && min_t->size > 0) ? 1 : 0;
    int has_max = (max_t && max_t->data && max_t->size > 0) ? 1 : 0;
    const void* dmin = has_min ? crt_upload_input(2, min_t) : nullptr;
    const void* dmax = has_max ? crt_upload_input(3, max_t) : nullptr;
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;
#if defined(__CUDACC__)
    std::vector<uint8_t> hin(input->size * crt_dtype_bytes(input->dtype));
    std::vector<uint8_t> hout(output->size * crt_dtype_bytes(output->dtype));
    crt_raw_d2h(hin.data(), din, hin.size());
    double lo = -INFINITY, hi = INFINITY;
    if (has_min && dmin) {
        std::vector<uint8_t> hmin(crt_dtype_bytes(min_t->dtype));
        crt_raw_d2h(hmin.data(), dmin, hmin.size());
        lo = crt_read_as_double(hmin.data(), (int)min_t->dtype, 0);
    }
    if (has_max && dmax) {
        std::vector<uint8_t> hmax(crt_dtype_bytes(max_t->dtype));
        crt_raw_d2h(hmax.data(), dmax, hmax.size());
        hi = crt_read_as_double(hmax.data(), (int)max_t->dtype, 0);
    }
    for (size_t i = 0; i < output->size; ++i) {
        double v = crt_read_as_double(hin.data(), (int)input->dtype, i);
        if (!isnan(v)) { if (v < lo) v = lo; if (v > hi) v = hi; }
        crt_write_from_double(hout.data(), (int)output->dtype, i, v);
    }
    crt_raw_h2d(dout, hout.data(), hout.size());
#else
    double lo = (has_min && dmin) ? crt_read_as_double(dmin, (int)min_t->dtype, 0) : -INFINITY;
    double hi = (has_max && dmax) ? crt_read_as_double(dmax, (int)max_t->dtype, 0) : INFINITY;
    for (size_t i = 0; i < output->size; ++i) {
        double v = crt_read_as_double(din, (int)input->dtype, i);
        if (!isnan(v)) { if (v < lo) v = lo; if (v > hi) v = hi; }
        crt_write_from_double(dout, (int)output->dtype, i, v);
    }
#endif
    crt_download_output(output, dout);
}

void concat_forward(const Tensor** inputs, int num_inputs, Tensor* output, int axis) {
    if (!inputs || num_inputs <= 0 || !output || !output->data || output->size == 0) return;
    int ax = axis < 0 ? (axis + output->ndim) : axis;
    if (ax < 0 || ax >= output->ndim) return;
    size_t outer = 1, inner = 1;
    for (int i = 0; i < ax; ++i) outer *= (size_t)output->shape[i];
    for (int i = ax + 1; i < output->ndim; ++i) inner *= (size_t)output->shape[i];
    size_t out_ax_dim = (size_t)output->shape[ax];
    size_t eb = crt_dtype_bytes(output->dtype);

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    void* dout = crt_prepare_output(0, output);
    if (!dout) return;
    size_t ax_off = 0;
    for (int k = 0; k < num_inputs; ++k) {
        const Tensor* in_k = inputs[k];
        if (!in_k || !in_k->data || in_k->size == 0) continue;
        size_t in_ax_dim = (size_t)in_k->shape[ax];
        const void* din = crt_upload_input(1 + (k % (CUDA_RT_SCRATCH_SLOTS - 1)), in_k);
        if (!din) return;
        size_t chunk_bytes = in_ax_dim * inner * eb;
        size_t dst_stride = out_ax_dim * inner * eb;
        size_t dst_off = ax_off * inner * eb;
#if defined(__CUDACC__)
        cudaStream_t st = crt_get_stream(ws);
        for (size_t o = 0; o < outer; ++o) {
            cudaMemcpyAsync((uint8_t*)dout + o * dst_stride + dst_off, (const uint8_t*)din + o * chunk_bytes, chunk_bytes, cudaMemcpyDeviceToDevice, st);
        }
#else
        for (size_t o = 0; o < outer; ++o) {
            memcpy((uint8_t*)dout + o * dst_stride + dst_off, (const uint8_t*)din + o * chunk_bytes, chunk_bytes);
        }
#endif
        ax_off += in_ax_dim;
    }
    crt_download_output(output, dout);
}

void slice_forward(const Tensor* input, Tensor* output, int* starts, int* steps) {
    if (!input || !output || !starts || !steps || !input->data || !output->data || output->size == 0) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;
    CrtShapeArr sin = crt_make_shape(input), sout = crt_make_shape(output);
    size_t eb = crt_dtype_bytes(output->dtype);
#if defined(__CUDACC__)
    std::vector<uint8_t> hin(input->size * crt_dtype_bytes(input->dtype));
    std::vector<uint8_t> hout(output->size * eb);
    crt_raw_d2h(hin.data(), din, hin.size());
    const void* pin = hin.data(); void* pout = hout.data();
#else
    const void* pin = din; void* pout = dout;
#endif
    for (size_t idx = 0; idx < output->size; ++idx) {
        size_t rem = idx, in_flat = 0;
        for (int d = sout.ndim - 1; d >= 0; --d) {
            int oc = (int)(rem % (size_t)sout.dims[d]);
            rem /= (size_t)sout.dims[d];
            int ic = starts[d] + oc * steps[d];
            in_flat += (size_t)ic * (size_t)sin.strides[d];
        }
        if (input->dtype == output->dtype) {
            memcpy((uint8_t*)pout + idx * eb, (const uint8_t*)pin + in_flat * eb, eb);
        } else {
            crt_write_from_double(pout, (int)output->dtype, idx, crt_read_as_double(pin, (int)input->dtype, in_flat));
        }
    }
#if defined(__CUDACC__)
    crt_raw_h2d(dout, hout.data(), hout.size());
#endif
    crt_download_output(output, dout);
}

}
