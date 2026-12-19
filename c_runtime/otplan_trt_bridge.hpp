#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_TRT_BRIDGE_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_TRT_BRIDGE_HPP

#include <dlfcn.h>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "ot_trt_c_shim.h"

namespace ot {

class TrtEngineSession {
public:
    TrtEngineSession(
        const std::string& engine_file_path,
        const std::string& shim_so_path = "libot_trt_c_shim.so",
        const std::string& plugin_so_path = ""
    ) {
        std::ifstream fp(engine_file_path, std::ios::binary | std::ios::ate);
        if (!fp) throw std::runtime_error("Cannot open TRT engine file: " + engine_file_path);
        std::streamsize sz = fp.tellg();
        if (sz <= 0) throw std::runtime_error("Empty TRT engine file: " + engine_file_path);
        fp.seekg(0, std::ios::beg);
        std::vector<uint8_t> blob((size_t)sz);
        if (!fp.read(reinterpret_cast<char*>(blob.data()), sz)) {
            throw std::runtime_error("Failed reading TRT engine file: " + engine_file_path);
        }
        init_from_bytes(blob.data(), blob.size(), shim_so_path, plugin_so_path);
    }

    TrtEngineSession(
        const void* engine_bytes,
        size_t engine_size,
        const std::string& shim_so_path = "libot_trt_c_shim.so",
        const std::string& plugin_so_path = ""
    ) {
        init_from_bytes(engine_bytes, engine_size, shim_so_path, plugin_so_path);
    }

    TrtEngineSession(const TrtEngineSession&) = delete;
    TrtEngineSession& operator=(const TrtEngineSession&) = delete;

    ~TrtEngineSession() {
        if (m_sess && m_destroy) m_destroy(m_sess);
        if (m_dl) dlclose(m_dl);
    }

    void run(
        const std::vector<const void*>& inputs,
        const std::vector<std::vector<int>>& in_shapes,
        const std::vector<int>& in_dtypes,
        const std::vector<void*>& outputs,
        const std::vector<std::vector<int>>& out_shapes,
        const std::vector<int>& out_dtypes
    ) {
        int nin = (int)inputs.size();
        int nout = (int)outputs.size();
        std::vector<int> in_nd((size_t)nin), out_nd((size_t)nout);
        std::vector<const int*> in_sp((size_t)nin), out_sp((size_t)nout);
        for (int i = 0; i < nin; ++i) {
            in_nd[(size_t)i] = (int)in_shapes[(size_t)i].size();
            in_sp[(size_t)i] = in_shapes[(size_t)i].data();
        }
        for (int o = 0; o < nout; ++o) {
            out_nd[(size_t)o] = (int)out_shapes[(size_t)o].size();
            out_sp[(size_t)o] = out_shapes[(size_t)o].data();
        }
        if (!m_exec(
                m_sess,
                nin,
                inputs.data(),
                in_nd.data(),
                in_sp.data(),
                in_dtypes.data(),
                nout,
                const_cast<void* const*>(outputs.data()),
                out_nd.data(),
                out_sp.data(),
                out_dtypes.data())) {
            throw std::runtime_error("ot_trt_execute failed");
        }
    }

private:
    void init_from_bytes(const void* data, size_t sz, const std::string& shim_so, const std::string& plug_so) {
        m_dl = dlopen(shim_so.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!m_dl) throw std::runtime_error("Failed to dlopen TRT C shim: " + shim_so);
        *(void**)(&m_create) = dlsym(m_dl, "ot_trt_create_session");
        *(void**)(&m_exec) = dlsym(m_dl, "ot_trt_execute");
        *(void**)(&m_destroy) = dlsym(m_dl, "ot_trt_destroy_session");
        if (!m_create || !m_exec || !m_destroy) {
            dlclose(m_dl);
            m_dl = nullptr;
            throw std::runtime_error("Invalid TRT C shim symbols in: " + shim_so);
        }
        m_sess = m_create(data, sz, plug_so.empty() ? nullptr : plug_so.c_str());
        if (!m_sess) {
            dlclose(m_dl);
            m_dl = nullptr;
            throw std::runtime_error("ot_trt_create_session failed");
        }
    }

    void* m_dl = nullptr;
    void* m_sess = nullptr;
    ot_trt_create_fn m_create = nullptr;
    ot_trt_execute_fn m_exec = nullptr;
    ot_trt_destroy_fn m_destroy = nullptr;
};

}

#endif
