#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_TOKENIZER_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_TOKENIZER_HPP

#include <cstdint>
#include <dlfcn.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ot {

class BPETokenizer {
public:
    BPETokenizer(const std::string& otbpe_path, const std::string& backend_so_path) {
#ifdef RTLD_NODELETE
        int flags = RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE;
#else
        int flags = RTLD_NOW | RTLD_LOCAL;
#endif
        m_dl = dlopen(backend_so_path.c_str(), flags);
        if (!m_dl) throw std::runtime_error("Failed to open backend library: " + backend_so_path);

        *(void**)(&m_load_file) = dlsym(m_dl, "otbpe_load_file");
        *(void**)(&m_destroy) = dlsym(m_dl, "otbpe_destroy");
        *(void**)(&m_vocab_size) = dlsym(m_dl, "otbpe_vocab_size");
        *(void**)(&m_bos_id) = dlsym(m_dl, "otbpe_bos_id");
        *(void**)(&m_eos_id) = dlsym(m_dl, "otbpe_eos_id");
        *(void**)(&m_encode) = dlsym(m_dl, "otbpe_encode");
        *(void**)(&m_decode) = dlsym(m_dl, "otbpe_decode");
        *(void**)(&m_token_bytes) = dlsym(m_dl, "otbpe_token_bytes");

        if (!m_load_file || !m_destroy || !m_vocab_size || !m_bos_id || !m_eos_id || !m_encode || !m_decode) {
            dlclose(m_dl);
            m_dl = nullptr;
            throw std::runtime_error("Missing otbpe_* symbols in backend library");
        }
        m_handle = m_load_file(otbpe_path.c_str());
        if (!m_handle) {
            dlclose(m_dl);
            m_dl = nullptr;
            throw std::runtime_error("Failed to load .otbpe tokenizer: " + otbpe_path);
        }
    }

    BPETokenizer(const BPETokenizer&) = delete;
    BPETokenizer& operator=(const BPETokenizer&) = delete;

    ~BPETokenizer() {
        if (m_handle && m_destroy) m_destroy(m_handle);
        if (m_dl) dlclose(m_dl);
    }

    int vocab_size() const { return m_vocab_size(m_handle); }
    int bos_id() const { return m_bos_id(m_handle); }
    int eos_id() const { return m_eos_id(m_handle); }

    std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool add_eos = false) const {
        int needed = m_encode(m_handle, text.data(), text.size(), add_bos ? 1 : 0, add_eos ? 1 : 0, nullptr, 0);
        if (needed <= 0) return {};
        std::vector<int32_t> ids(static_cast<size_t>(needed));
        m_encode(m_handle, text.data(), text.size(), add_bos ? 1 : 0, add_eos ? 1 : 0, ids.data(), needed);
        return ids;
    }

    std::string decode(std::span<const int32_t> ids, bool skip_special = false) const {
        if (ids.empty()) return {};
        size_t needed = m_decode(m_handle, ids.data(), static_cast<int>(ids.size()), skip_special ? 1 : 0, nullptr, 0);
        if (needed == 0) return {};
        std::string out(needed + 1, '\0');
        m_decode(m_handle, ids.data(), static_cast<int>(ids.size()), skip_special ? 1 : 0, out.data(), out.size());
        out.resize(needed);
        return out;
    }

    std::string token_raw_bytes(int32_t id, bool* out_is_special = nullptr) const {
        if (m_token_bytes) {
            const char* ptr = nullptr;
            int is_sp = 0;
            int len = m_token_bytes(m_handle, id, &ptr, &is_sp);
            if (out_is_special) *out_is_special = (is_sp != 0);
            if (len <= 0 || !ptr) return {};
            return std::string(ptr, static_cast<size_t>(len));
        }
        std::span<const int32_t> one(&id, 1);
        std::string all = decode(one, false);
        std::string non_sp = decode(one, true);
        if (out_is_special) *out_is_special = (!all.empty() && non_sp.empty());
        return non_sp;
    }

private:
    void* m_dl = nullptr;
    void* m_handle = nullptr;
    void* (*m_load_file)(const char*) = nullptr;
    void (*m_destroy)(void*) = nullptr;
    int (*m_vocab_size)(const void*) = nullptr;
    int (*m_bos_id)(const void*) = nullptr;
    int (*m_eos_id)(const void*) = nullptr;
    int (*m_encode)(const void*, const char*, size_t, int, int, int32_t*, int) = nullptr;
    size_t (*m_decode)(const void*, const int32_t*, int, int, char*, size_t) = nullptr;
    int (*m_token_bytes)(const void*, int32_t, const char**, int*) = nullptr;
};

}

#endif
