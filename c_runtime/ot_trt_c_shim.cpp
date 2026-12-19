#if defined(__has_include)
#if __has_include(<NvInferVersion.h>)
#include <NvInferVersion.h>
#endif
#endif
#if defined(__GNUC__) && defined(NV_TENSORRT_MAJOR) && NV_TENSORRT_MAJOR >= 10
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "ot_trt_c_shim.h"

namespace {

class OtTrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR && msg) {
            std::fprintf(stderr, "[ot_trt_shim] %s\n", msg);
        }
    }
};

static size_t ot_dtype_bytes(int dt) {
    switch (dt) {
        case 5: case 11: case 14: return 8;
        case 4: case 10: case 13: return 4;
        case 2: case 3: case 9: case 12: return 2;
        default: return 1;
    }
}

static void* resolve_direct_device_ptr(const void* ptr) {
#if defined(CUDART_VERSION)
    if (!ptr) return nullptr;
    cudaPointerAttributes attr{};
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
#if CUDART_VERSION >= 10000
    if (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) {
        return attr.devicePointer ? attr.devicePointer : const_cast<void*>(ptr);
    }
    if (attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr) {
        return attr.devicePointer;
    }
#else
    if (attr.devicePointer != nullptr) return attr.devicePointer;
#endif
    return nullptr;
#else
    (void)ptr;
    return nullptr;
#endif
}

struct OtTrtSessionImpl {
    OtTrtLogger logger;
    void* plugin_dl = nullptr;
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    cudaStream_t own_stream = nullptr;
    int active_profile = 0;
    std::vector<void*> dev_bufs;
    std::vector<size_t> dev_caps;

    ~OtTrtSessionImpl() {
        for (void* p : dev_bufs) {
            if (p) cudaFree(p);
        }
        if (own_stream) cudaStreamDestroy(own_stream);
#if defined(NV_TENSORRT_MAJOR) && NV_TENSORRT_MAJOR < 10
        if (context) delete context;
        if (engine) delete engine;
        if (runtime) delete runtime;
#else
        delete context;
        delete engine;
        delete runtime;
#endif
        if (plugin_dl) dlclose(plugin_dl);
    }
};

static int select_matching_profile(
    OtTrtSessionImpl* sess,
    int num_inputs,
    const int* in_ndims,
    const int* const* in_shapes
) {
#if defined(NV_TENSORRT_MAJOR)
    int nb_prof = sess->engine->getNbOptimizationProfiles();
    if (nb_prof <= 1) return 0;
    int nb_io = sess->engine->getNbIOTensors();
    auto fits_profile = [&](int p) -> bool {
        int cur_in = 0;
        for (int b = 0; b < nb_io; ++b) {
            const char* tname = sess->engine->getIOTensorName(b);
            if (sess->engine->getTensorIOMode(tname) != nvinfer1::TensorIOMode::kINPUT) continue;
            if (cur_in >= num_inputs) return false;
            nvinfer1::Dims dmin = sess->engine->getProfileShape(tname, p, nvinfer1::OptProfileSelector::kMIN);
            nvinfer1::Dims dmax = sess->engine->getProfileShape(tname, p, nvinfer1::OptProfileSelector::kMAX);
            if (dmin.nbDims == in_ndims[cur_in] && dmax.nbDims == in_ndims[cur_in]) {
                for (int d = 0; d < in_ndims[cur_in]; ++d) {
                    int v = in_shapes[cur_in][d];
                    if (v < dmin.d[d] || v > dmax.d[d]) return false;
                }
            }
            cur_in++;
        }
        return true;
    };
    if (fits_profile(sess->active_profile)) return sess->active_profile;
    for (int p = 0; p < nb_prof; ++p) {
        if (fits_profile(p)) return p;
    }
    return sess->active_profile;
#else
    (void)sess;
    (void)num_inputs;
    (void)in_ndims;
    (void)in_shapes;
    return 0;
#endif
}

}

extern "C" void* ot_trt_create_session(const void* engine_bytes, size_t engine_size, const char* plugin_so_path) {
    if (!engine_bytes || engine_size == 0) return nullptr;
    auto sess = std::make_unique<OtTrtSessionImpl>();
    if (plugin_so_path && plugin_so_path[0]) {
        sess->plugin_dl = dlopen(plugin_so_path, RTLD_NOW | RTLD_GLOBAL);
        if (sess->plugin_dl) {
            using init_fn = bool (*)(void*, const char*);
            auto fn = (init_fn)dlsym(sess->plugin_dl, "initLibOtTrtPlugins");
            if (fn) fn(&sess->logger, "");
        }
    }
    sess->runtime = nvinfer1::createInferRuntime(sess->logger);
    if (!sess->runtime) return nullptr;
    sess->engine = sess->runtime->deserializeCudaEngine(engine_bytes, engine_size);
    if (!sess->engine) return nullptr;
    sess->context = sess->engine->createExecutionContext();
    if (!sess->context) return nullptr;
    if (cudaStreamCreateWithFlags(&sess->own_stream, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    int nb_io = sess->engine->getNbIOTensors();
    sess->dev_bufs.assign((size_t)nb_io, nullptr);
    sess->dev_caps.assign((size_t)nb_io, 0);
    return sess.release();
}

extern "C" int ot_trt_execute_on_stream(
    void* raw_session,
    int num_inputs,
    const void* const* inputs,
    const int* in_ndims,
    const int* const* in_shapes,
    const int* in_dtypes,
    int num_outputs,
    void* const* outputs,
    const int* out_ndims,
    const int* const* out_shapes,
    const int* out_dtypes,
    void* ext_cuda_stream,
    int sync_stream
) {
    auto* sess = static_cast<OtTrtSessionImpl*>(raw_session);
    if (!sess || !sess->engine || !sess->context) return 0;
    cudaStream_t run_stream = ext_cuda_stream ? static_cast<cudaStream_t>(ext_cuda_stream) : sess->own_stream;

    int target_prof = select_matching_profile(sess, num_inputs, in_ndims, in_shapes);
#if defined(NV_TENSORRT_MAJOR)
    if (target_prof != sess->active_profile) {
        if (!sess->context->setOptimizationProfileAsync(target_prof, run_stream)) return 0;
        sess->active_profile = target_prof;
    }
#else
    (void)target_prof;
#endif

    int nb_io = sess->engine->getNbIOTensors();
    int in_idx = 0, out_idx = 0;
    struct HostCopyItem { int out_i; int io_b; size_t nbytes; };
    std::vector<HostCopyItem> pending_d2h;

    for (int b = 0; b < nb_io; ++b) {
        const char* tname = sess->engine->getIOTensorName(b);
        auto mode = sess->engine->getTensorIOMode(tname);
        bool is_in = (mode == nvinfer1::TensorIOMode::kINPUT);
        int cur = is_in ? in_idx++ : out_idx++;
        if (is_in && cur >= num_inputs) return 0;
        if (!is_in && cur >= num_outputs) return 0;

        int nd = is_in ? in_ndims[cur] : out_ndims[cur];
        const int* shp = is_in ? in_shapes[cur] : out_shapes[cur];
        int dt = is_in ? in_dtypes[cur] : out_dtypes[cur];
        size_t elems = 1;
        nvinfer1::Dims dims{};
        dims.nbDims = nd;
        for (int d = 0; d < nd; ++d) {
            dims.d[d] = shp[d];
            elems *= (size_t)shp[d];
        }
        if (is_in && !sess->context->setInputShape(tname, dims)) return 0;

        size_t nbytes = elems * ot_dtype_bytes(dt);
        const void* user_ptr = is_in ? inputs[cur] : outputs[cur];
        void* direct_dev = resolve_direct_device_ptr(user_ptr);
        if (direct_dev != nullptr) {
            if (!sess->context->setTensorAddress(tname, direct_dev)) return 0;
        } else {
            if (nbytes > sess->dev_caps[(size_t)b] || !sess->dev_bufs[(size_t)b]) {
                if (sess->dev_bufs[(size_t)b]) cudaFree(sess->dev_bufs[(size_t)b]);
                sess->dev_bufs[(size_t)b] = nullptr;
                size_t alloc_sz = nbytes > 0 ? nbytes : 16;
                if (cudaMalloc(&sess->dev_bufs[(size_t)b], alloc_sz) != cudaSuccess) return 0;
                sess->dev_caps[(size_t)b] = alloc_sz;
            }
            if (is_in && nbytes > 0) {
                if (cudaMemcpyAsync(sess->dev_bufs[(size_t)b], user_ptr, nbytes, cudaMemcpyHostToDevice, run_stream) != cudaSuccess) return 0;
            } else if (!is_in && nbytes > 0) {
                pending_d2h.push_back(HostCopyItem{cur, b, nbytes});
            }
            if (!sess->context->setTensorAddress(tname, sess->dev_bufs[(size_t)b])) return 0;
        }
    }

#if defined(NV_TENSORRT_MAJOR)
    if (!sess->context->allInputDimensionsSpecified()) return 0;
#endif
    if (!sess->context->enqueueV3(run_stream)) return 0;

    for (const auto& item : pending_d2h) {
        if (cudaMemcpyAsync(outputs[item.out_i], sess->dev_bufs[(size_t)item.io_b], item.nbytes, cudaMemcpyDeviceToHost, run_stream) != cudaSuccess) {
            return 0;
        }
    }
    if (sync_stream || !pending_d2h.empty() || !ext_cuda_stream) {
        return cudaStreamSynchronize(run_stream) == cudaSuccess ? 1 : 0;
    }
    return 1;
}

extern "C" int ot_trt_execute(
    void* raw_session,
    int num_inputs,
    const void* const* inputs,
    const int* in_ndims,
    const int* const* in_shapes,
    const int* in_dtypes,
    int num_outputs,
    void* const* outputs,
    const int* out_ndims,
    const int* const* out_shapes,
    const int* out_dtypes
) {
    return ot_trt_execute_on_stream(
        raw_session, num_inputs, inputs, in_ndims, in_shapes, in_dtypes,
        num_outputs, outputs, out_ndims, out_shapes, out_dtypes,
        nullptr, 1
    );
}

extern "C" void ot_trt_destroy_session(void* raw_session) {
    delete static_cast<OtTrtSessionImpl*>(raw_session);
}
