#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_DINOV3_SAM2_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_DINOV3_SAM2_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "otplan_cpp.hpp"

namespace ot {

namespace detail_ds {

inline constexpr std::array<float, 3> kImageNetMean = {0.485f, 0.456f, 0.406f};
inline constexpr std::array<float, 3> kImageNetStd = {0.229f, 0.224f, 0.225f};

inline void bilinear_resize_chw_imagenet(
    const float* src, int C, int in_h, int in_w,
    float* dst, int out_h, int out_w, bool normalize
) {
    for (int c = 0; c < C; ++c) {
        const float* sp = src + static_cast<size_t>(c) * static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
        float* dp = dst + static_cast<size_t>(c) * static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
        float m = (c < 3) ? kImageNetMean[static_cast<size_t>(c)] : 0.0f;
        float s = (c < 3) ? kImageNetStd[static_cast<size_t>(c)] : 1.0f;
        for (int oy = 0; oy < out_h; ++oy) {
            float fy = (out_h > 1) ? (static_cast<float>(oy) * static_cast<float>(in_h - 1) / static_cast<float>(out_h - 1)) : 0.0f;
            int y0 = static_cast<int>(std::floor(fy));
            int y1 = std::min(y0 + 1, in_h - 1);
            float wy = fy - static_cast<float>(y0);
            for (int ox = 0; ox < out_w; ++ox) {
                float fx = (out_w > 1) ? (static_cast<float>(ox) * static_cast<float>(in_w - 1) / static_cast<float>(out_w - 1)) : 0.0f;
                int x0 = static_cast<int>(std::floor(fx));
                int x1 = std::min(x0 + 1, in_w - 1);
                float wx = fx - static_cast<float>(x0);
                float v00 = sp[static_cast<size_t>(y0) * static_cast<size_t>(in_w) + static_cast<size_t>(x0)];
                float v01 = sp[static_cast<size_t>(y0) * static_cast<size_t>(in_w) + static_cast<size_t>(x1)];
                float v10 = sp[static_cast<size_t>(y1) * static_cast<size_t>(in_w) + static_cast<size_t>(x0)];
                float v11 = sp[static_cast<size_t>(y1) * static_cast<size_t>(in_w) + static_cast<size_t>(x1)];
                float val = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
                if (normalize) val = (val - m) / s;
                dp[static_cast<size_t>(oy) * static_cast<size_t>(out_w) + static_cast<size_t>(ox)] = val;
            }
        }
    }
}

inline int extract_json_int(const std::string& json_text, const std::string& key, int fallback = 0) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json_text.find(needle);
    if (pos == std::string::npos) return fallback;
    size_t col = json_text.find(':', pos + needle.size());
    if (col == std::string::npos) return fallback;
    size_t p = col + 1;
    while (p < json_text.size() && (json_text[p] == ' ' || json_text[p] == '\t' || json_text[p] == '\n' || json_text[p] == '\r')) ++p;
    return std::atoi(json_text.c_str() + p);
}

}

struct DinoV3Config {
    int patch_size = 16;
    int num_register_tokens = 4;
    int max_side = 1024;
    bool enable_uma = false;
};

struct DinoV3Features {
    int grid_h = 0;
    int grid_w = 0;
    int hidden_size = 0;
    int num_register_tokens = 0;
    std::vector<float> cls_token;
    std::vector<float> register_tokens;
    std::vector<float> patch_tokens;
};

class DinoV3Engine {
public:
    DinoV3Engine(
        const std::string& otplan_path,
        const std::string& backend_so_path,
        const DinoV3Config& cfg = {}
    )
        : m_sess(otplan_path, backend_so_path, cfg.enable_uma),
          m_cfg(cfg) {
        if (m_sess.num_inputs() != 1 || m_sess.num_outputs() != 1) {
            throw std::runtime_error("DinoV3Engine expects 1 input [B, 3, H, W] and 1 output [B, S, D]");
        }
        auto oi = m_sess.output_info(0);
        if (oi.shape.size() != 3) {
            throw std::runtime_error("DinoV3Engine expects 3D output tokens [B, S, D]");
        }
        m_hidden = oi.shape[2];
    }

    int hidden_size() const noexcept { return m_hidden; }
    int patch_size() const noexcept { return m_cfg.patch_size; }
    int num_register_tokens() const noexcept { return m_cfg.num_register_tokens; }
    bool is_hibernated() const { return m_sess.is_hibernated(); }
    size_t footprint_bytes() const { return m_sess.footprint_bytes(); }
    size_t active_resident_bytes() const { return m_sess.active_resident_bytes(); }
    void hibernate() { m_sess.hibernate(); }
    void wake(bool prefetch = true) { m_sess.wake(prefetch); }


    DinoV3Features extract(
        std::span<const float> image_chw,
        int in_h,
        int in_w,
        bool normalize = true,
        int target_h = 0,
        int target_w = 0
    ) {
        if (in_h <= 0 || in_w <= 0) throw std::invalid_argument("Invalid DINOv3 image dimensions");
        size_t need = 3ULL * static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
        if (image_chw.size() < need) throw std::invalid_argument("DINOv3 image span smaller than 3*H*W");
        int ps = m_cfg.patch_size;
        int out_h = target_h;
        int out_w = target_w;
        if (out_h <= 0 || out_w <= 0) {
            double sc = std::min(1.0, static_cast<double>(m_cfg.max_side) / static_cast<double>(std::max(in_h, in_w)));
            out_h = std::max(ps, static_cast<int>(std::llround((in_h * sc) / ps)) * ps);
            out_w = std::max(ps, static_cast<int>(std::llround((in_w * sc) / ps)) * ps);
        }
        if ((out_h % ps) != 0 || (out_w % ps) != 0) {
            throw std::invalid_argument("DINOv3 target dimensions must be divisible by patch_size");
        }

        std::vector<float> pv(3ULL * static_cast<size_t>(out_h) * static_cast<size_t>(out_w), 0.0f);
        detail_ds::bilinear_resize_chw_imagenet(image_chw.data(), 3, in_h, in_w, pv.data(), out_h, out_w, normalize);

        auto outs = m_sess.run_dynamic_allocated({pv.data()}, {{1, 3, out_h, out_w}});
        auto tok_span = outs[0].view_as<float>();
        int gh = out_h / ps;
        int gw = out_w / ps;
        int r = std::max(0, m_cfg.num_register_tokens);
        int npatches = gh * gw;
        size_t d = static_cast<size_t>(m_hidden);
        if (tok_span.size() < static_cast<size_t>(1 + r + npatches) * d) {
            throw std::runtime_error("DinoV3Engine output token count mismatch");
        }

        DinoV3Features feat;
        feat.grid_h = gh;
        feat.grid_w = gw;
        feat.hidden_size = m_hidden;
        feat.num_register_tokens = r;
        feat.cls_token.assign(tok_span.begin(), tok_span.begin() + static_cast<std::ptrdiff_t>(d));
        feat.register_tokens.assign(
            tok_span.begin() + static_cast<std::ptrdiff_t>(d),
            tok_span.begin() + static_cast<std::ptrdiff_t>((1 + r) * d)
        );
        feat.patch_tokens.assign(
            tok_span.begin() + static_cast<std::ptrdiff_t>((1 + r) * d),
            tok_span.begin() + static_cast<std::ptrdiff_t>((1 + r + npatches) * d)
        );
        return feat;
    }

    static std::vector<float> patch_cosine_similarity_map(
        std::span<const float> patch_tokens,
        int grid_h,
        int grid_w,
        int hidden_size,
        int query_y,
        int query_x
    ) {
        int npatches = grid_h * grid_w;
        if (npatches <= 0 || hidden_size <= 0 || query_y < 0 || query_y >= grid_h || query_x < 0 || query_x >= grid_w) {
            throw std::invalid_argument("Invalid DINOv3 similarity query parameters");
        }
        if (patch_tokens.size() < static_cast<size_t>(npatches) * static_cast<size_t>(hidden_size)) {
            throw std::invalid_argument("patch_tokens span too small");
        }
        auto l2_norm = [&](int idx) -> float {
            const float* p = patch_tokens.data() + static_cast<size_t>(idx) * static_cast<size_t>(hidden_size);
            double sq = 0.0;
            for (int d = 0; d < hidden_size; ++d) sq += static_cast<double>(p[d]) * static_cast<double>(p[d]);
            return static_cast<float>(std::sqrt(sq)) + 1e-8f;
        };
        int q_idx = query_y * grid_w + query_x;
        float q_norm = l2_norm(q_idx);
        const float* qp = patch_tokens.data() + static_cast<size_t>(q_idx) * static_cast<size_t>(hidden_size);
        std::vector<float> sim(static_cast<size_t>(npatches), 0.0f);
        for (int i = 0; i < npatches; ++i) {
            const float* ip = patch_tokens.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden_size);
            double dot = 0.0;
            for (int d = 0; d < hidden_size; ++d) dot += static_cast<double>(ip[d]) * static_cast<double>(qp[d]);
            sim[static_cast<size_t>(i)] = static_cast<float>(dot / (static_cast<double>(l2_norm(i)) * static_cast<double>(q_norm)));
        }
        return sim;
    }

private:
    Session m_sess;
    DinoV3Config m_cfg;
    int m_hidden = 0;
};

struct Sam2PointPrompt {
    float x = 0.0f;
    float y = 0.0f;
    int label = 1;
};

struct Sam2BoxPrompt {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
};

struct Sam2FrameResult {
    int frame_idx = 0;
    int selected_mask_idx = 0;
    float best_iou = 0.0f;
    float obj_score_logit = 0.0f;
    bool is_occluded = false;
    int memory_kv_tokens = 0;
    int stored_frames = 0;
    int stored_obj_ptrs = 0;
    std::vector<float> iou_scores;
    std::vector<float> mask_logits;
    std::vector<uint8_t> binary_mask;
};

class Sam2VideoEngine {
public:
    Sam2VideoEngine(
        const std::string& bundle_dir,
        const std::string& backend_so_path,
        bool enable_uma = false,
        int override_max_recent_frames = -1
    )
        : m_vision((std::filesystem::path(bundle_dir) / "vision_encoder.otplan").string(), backend_so_path, enable_uma),
          m_mem_attn((std::filesystem::path(bundle_dir) / "memory_attention.otplan").string(), backend_so_path, enable_uma),
          m_decoder((std::filesystem::path(bundle_dir) / "mask_decoder.otplan").string(), backend_so_path, enable_uma),
          m_mem_enc((std::filesystem::path(bundle_dir) / "memory_encoder.otplan").string(), backend_so_path, enable_uma) {
        namespace fs = std::filesystem;
        fs::path bdir(bundle_dir);
        std::ifstream cifs(bdir / "sam2_config.json");
        if (!cifs) throw std::runtime_error("Missing sam2_config.json in " + bundle_dir);
        std::string cfg_txt((std::istreambuf_iterator<char>(cifs)), std::istreambuf_iterator<char>());

        m_image_size = detail_ds::extract_json_int(cfg_txt, "image_size", 64);
        m_s_feat = detail_ds::extract_json_int(cfg_txt, "s_feat", 64);
        m_hidden = detail_ds::extract_json_int(cfg_txt, "hidden_dim", 64);
        m_num_masks = detail_ds::extract_json_int(cfg_txt, "num_masks", 3);
        m_mask_h = detail_ds::extract_json_int(cfg_txt, "mask_h", 32);
        m_mask_w = detail_ds::extract_json_int(cfg_txt, "mask_w", 32);
        m_max_tpos = detail_ds::extract_json_int(cfg_txt, "max_tpos", 8);
        m_max_prompted = detail_ds::extract_json_int(cfg_txt, "max_prompted_frames", 2);
        m_max_recent = (override_max_recent_frames >= 0)
            ? override_max_recent_frames
            : detail_ds::extract_json_int(cfg_txt, "max_recent_frames", 4);
        m_max_ptrs = detail_ds::extract_json_int(cfg_txt, "max_obj_ptrs", 6);

        std::ifstream aifs(bdir / "sam2_aux_weights.bin", std::ios::binary | std::ios::ate);
        if (!aifs) throw std::runtime_error("Missing sam2_aux_weights.bin in " + bundle_dir);
        size_t nfloats = static_cast<size_t>(aifs.tellg()) / sizeof(float);
        aifs.seekg(0);
        std::vector<float> raw(nfloats, 0.0f);
        aifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nfloats * sizeof(float)));

        size_t c = static_cast<size_t>(m_hidden);
        size_t o1 = c;
        size_t o2 = o1 + static_cast<size_t>(m_max_tpos) * c;
        size_t o3 = o2 + 2ULL * (c / 2ULL);
        size_t o4 = o3 + 5ULL * c;
        if (raw.size() < o4) throw std::runtime_error("sam2_aux_weights.bin truncated");

        m_no_mem.assign(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(o1));
        m_tpos.assign(raw.begin() + static_cast<std::ptrdiff_t>(o1), raw.begin() + static_cast<std::ptrdiff_t>(o2));
        m_pe_mat.assign(raw.begin() + static_cast<std::ptrdiff_t>(o2), raw.begin() + static_cast<std::ptrdiff_t>(o3));
        m_pt_lbl.assign(raw.begin() + static_cast<std::ptrdiff_t>(o3), raw.begin() + static_cast<std::ptrdiff_t>(o4));
    }

    void reset_tracking() noexcept {
        m_prompted_mem.clear();
        m_recent_mem.clear();
        m_obj_ptrs.clear();
        m_frame_cursor = 0;
    }

    int stored_frames() const noexcept {
        return static_cast<int>(m_prompted_mem.size() + m_recent_mem.size());
    }

    int stored_obj_ptrs() const noexcept {
        return static_cast<int>(m_obj_ptrs.size());
    }

    bool is_hibernated() const { return m_hibernated; }

    size_t footprint_bytes() const {
        size_t max_frames = static_cast<size_t>(std::max(0, m_max_prompted) + std::max(0, m_max_recent));
        size_t max_ptrs = static_cast<size_t>(std::max(0, m_max_ptrs));
        size_t mem_bank_cap = (max_frames * static_cast<size_t>(m_s_feat) + max_ptrs) *
                              static_cast<size_t>(m_hidden) * sizeof(float);
        return m_vision.footprint_bytes() + m_mem_attn.footprint_bytes() +
               m_decoder.footprint_bytes() + m_mem_enc.footprint_bytes() + mem_bank_cap;
    }

    size_t active_resident_bytes() const {
        if (m_hibernated) return 0ULL;
        size_t mem_b = 0;
        for (const auto& e : m_prompted_mem) mem_b += e.data.capacity() * sizeof(float);
        for (const auto& e : m_recent_mem) mem_b += e.data.capacity() * sizeof(float);
        for (const auto& e : m_obj_ptrs) mem_b += e.data.capacity() * sizeof(float);
        return m_vision.active_resident_bytes() + m_mem_attn.active_resident_bytes() +
               m_decoder.active_resident_bytes() + m_mem_enc.active_resident_bytes() + mem_b;
    }

    void hibernate() {
        if (m_hibernated) return;
        reset_tracking();
        m_vision.hibernate();
        m_mem_attn.hibernate();
        m_decoder.hibernate();
        m_mem_enc.hibernate();
        m_hibernated = true;
    }

    void wake(bool prefetch = true) {
        if (!m_hibernated) return;
        m_vision.wake(prefetch);
        m_mem_attn.wake(prefetch);
        m_decoder.wake(prefetch);
        m_mem_enc.wake(prefetch);
        m_hibernated = false;
    }


    Sam2FrameResult step_frame(
        std::span<const float> frame_chw,
        int in_h,
        int in_w,
        std::span<const Sam2PointPrompt> points = {},
        std::span<const Sam2BoxPrompt> boxes = {},
        bool normalize = true,
        int mask_index = -1,
        bool update_memory = true
    ) {
        if (in_h <= 0 || in_w <= 0) throw std::invalid_argument("Invalid SAM 2 frame dimensions");
        if (frame_chw.size() < 3ULL * static_cast<size_t>(in_h) * static_cast<size_t>(in_w)) {
            throw std::invalid_argument("SAM 2 frame span smaller than 3*H*W");
        }
        int f_idx = m_frame_cursor++;

        std::vector<float> img_in(3ULL * static_cast<size_t>(m_image_size) * static_cast<size_t>(m_image_size), 0.0f);
        detail_ds::bilinear_resize_chw_imagenet(frame_chw.data(), 3, in_h, in_w, img_in.data(), m_image_size, m_image_size, normalize);

        std::vector<float> pix_feat(static_cast<size_t>(m_s_feat) * static_cast<size_t>(m_hidden), 0.0f);
        m_vision.run({img_in.data()}, {pix_feat.data()});

        std::vector<float> mem_kv = build_memory_kv(f_idx);
        int s_mem = static_cast<int>(mem_kv.size() / static_cast<size_t>(m_hidden));
        auto cond_outs = m_mem_attn.run_dynamic_allocated(
            {pix_feat.data(), mem_kv.data()},
            {{1, m_s_feat, m_hidden}, {1, s_mem, m_hidden}}
        );
        auto cond_span = cond_outs[0].view_as<float>();

        bool has_prompt = !points.empty() || !boxes.empty();
        std::vector<float> sparse_prompts = encode_sparse_prompts(in_h, in_w, points, boxes);
        int n_prompts = static_cast<int>(sparse_prompts.size() / static_cast<size_t>(m_hidden));

        auto dec_outs = m_decoder.run_dynamic_allocated(
            {cond_span.data(), sparse_prompts.data()},
            {{1, m_s_feat, m_hidden}, {1, n_prompts, m_hidden}}
        );
        auto low_masks = dec_outs[0].view_as<float>();
        auto iou_span = dec_outs[1].view_as<float>();
        auto obj_logit_span = dec_outs[2].view_as<float>();
        auto ptr_span = dec_outs[3].view_as<float>();

        int best_m = 0;
        if (mask_index >= 0 && mask_index < m_num_masks) {
            best_m = mask_index;
        } else {
            for (int m = 1; m < m_num_masks; ++m) {
                if (iou_span[static_cast<size_t>(m)] > iou_span[static_cast<size_t>(best_m)]) best_m = m;
            }
        }

        size_t mask_area = static_cast<size_t>(m_mask_h) * static_cast<size_t>(m_mask_w);
        const float* sel_low = low_masks.data() + static_cast<size_t>(best_m) * mask_area;

        if (update_memory) {
            std::vector<float> prob_low(mask_area, 0.0f);
            for (size_t i = 0; i < mask_area; ++i) {
                float c_val = std::clamp(sel_low[i], -40.0f, 40.0f);
                prob_low[i] = 1.0f / (1.0f + std::exp(-c_val));
            }
            std::vector<float> maskmem(static_cast<size_t>(m_s_feat) * static_cast<size_t>(m_hidden), 0.0f);
            m_mem_enc.run({pix_feat.data(), prob_low.data()}, {maskmem.data()});
            std::vector<float> sel_ptr(
                ptr_span.begin() + static_cast<std::ptrdiff_t>(best_m * m_hidden),
                ptr_span.begin() + static_cast<std::ptrdiff_t>((best_m + 1) * m_hidden)
            );
            commit_memory(f_idx, std::move(maskmem), std::move(sel_ptr), has_prompt);
        }

        Sam2FrameResult res;
        res.frame_idx = f_idx;
        res.selected_mask_idx = best_m;
        res.iou_scores.assign(iou_span.begin(), iou_span.begin() + m_num_masks);
        res.best_iou = res.iou_scores[static_cast<size_t>(best_m)];
        res.obj_score_logit = obj_logit_span[0];
        res.is_occluded = (res.obj_score_logit < 0.0f);
        res.memory_kv_tokens = s_mem;
        res.stored_frames = stored_frames();
        res.stored_obj_ptrs = stored_obj_ptrs();

        size_t out_area = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
        res.mask_logits.assign(out_area, 0.0f);
        detail_ds::bilinear_resize_chw_imagenet(sel_low, 1, m_mask_h, m_mask_w, res.mask_logits.data(), in_h, in_w, false);
        res.binary_mask.resize(out_area, 0);
        for (size_t i = 0; i < out_area; ++i) {
            res.binary_mask[i] = (res.mask_logits[i] > 0.0f) ? 1U : 0U;
        }
        return res;
    }

private:
    struct MemEntry {
        int frame_idx = 0;
        std::vector<float> data;
    };

    std::vector<float> build_memory_kv(int cur_frame) const {
        if (m_prompted_mem.empty() && m_recent_mem.empty() && m_obj_ptrs.empty()) {
            return m_no_mem;
        }
        std::vector<float> out;
        size_t c = static_cast<size_t>(m_hidden);
        auto append_with_tpos = [&](const std::vector<float>& vec, int lag) {
            int clamped = std::clamp(lag, 0, m_max_tpos - 1);
            const float* tp = m_tpos.data() + static_cast<size_t>(clamped) * c;
            size_t n_tok = vec.size() / c;
            for (size_t t = 0; t < n_tok; ++t) {
                const float* row = vec.data() + t * c;
                for (size_t d = 0; d < c; ++d) out.push_back(row[d] + tp[d]);
            }
        };
        for (const auto& e : m_prompted_mem) append_with_tpos(e.data, 0);
        for (const auto& e : m_recent_mem) {
            int lag = std::max(1, cur_frame - e.frame_idx);
            append_with_tpos(e.data, lag);
        }
        for (const auto& p : m_obj_ptrs) {
            bool is_p = false;
            for (const auto& pm : m_prompted_mem) {
                if (pm.frame_idx == p.frame_idx) { is_p = true; break; }
            }
            int lag = is_p ? 0 : std::max(1, cur_frame - p.frame_idx);
            append_with_tpos(p.data, lag);
        }
        return out;
    }

    void commit_memory(int frame_idx, std::vector<float>&& maskmem, std::vector<float>&& ptr, bool is_prompted) {
        auto erase_frame = [](std::vector<MemEntry>& vec, int fi) {
            vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const MemEntry& e) { return e.frame_idx == fi; }), vec.end());
        };
        if (is_prompted) {
            erase_frame(m_prompted_mem, frame_idx);
            m_prompted_mem.push_back({frame_idx, std::move(maskmem)});
            if (static_cast<int>(m_prompted_mem.size()) > m_max_prompted) {
                m_prompted_mem.erase(m_prompted_mem.begin());
            }
        } else if (m_max_recent > 0) {
            erase_frame(m_recent_mem, frame_idx);
            m_recent_mem.push_back({frame_idx, std::move(maskmem)});
            if (static_cast<int>(m_recent_mem.size()) > m_max_recent) {
                m_recent_mem.erase(m_recent_mem.begin());
            }
        }
        if (m_max_ptrs > 0) {
            erase_frame(m_obj_ptrs, frame_idx);
            m_obj_ptrs.push_back({frame_idx, std::move(ptr)});
            if (static_cast<int>(m_obj_ptrs.size()) > m_max_ptrs) {
                m_obj_ptrs.erase(m_obj_ptrs.begin());
            }
        }
    }

    std::vector<float> encode_sparse_prompts(
        int img_h,
        int img_w,
        std::span<const Sam2PointPrompt> points,
        std::span<const Sam2BoxPrompt> boxes
    ) const {
        std::vector<Sam2PointPrompt> all;
        for (const auto& pt : points) all.push_back(pt);
        for (const auto& bx : boxes) {
            all.push_back({bx.x0, bx.y0, 2});
            all.push_back({bx.x1, bx.y1, 3});
        }
        all.push_back({0.0f, 0.0f, -1});

        size_t c = static_cast<size_t>(m_hidden);
        size_t half_c = c / 2ULL;
        std::vector<float> out(all.size() * c, 0.0f);
        constexpr float kTwoPi = 6.28318530717958647692f;

        for (size_t idx = 0; idx < all.size(); ++idx) {
            float* dst = out.data() + idx * c;
            const auto& p = all[idx];
            if (p.label < 0) {
                const float* pad_row = m_pt_lbl.data() + 4ULL * c;
                std::copy(pad_row, pad_row + c, dst);
            } else {
                float nx = (p.x + 0.5f) / std::max(1.0f, static_cast<float>(img_w));
                float ny = (p.y + 0.5f) / std::max(1.0f, static_cast<float>(img_h));
                float cx = 2.0f * nx - 1.0f;
                float cy = 2.0f * ny - 1.0f;
                int lbl_i = std::clamp(p.label, 0, 3);
                const float* lbl_row = m_pt_lbl.data() + static_cast<size_t>(lbl_i) * c;
                for (size_t k = 0; k < half_c; ++k) {
                    float ang = kTwoPi * (cx * m_pe_mat[k] + cy * m_pe_mat[half_c + k]);
                    dst[k] = std::sin(ang) + lbl_row[k];
                    dst[half_c + k] = std::cos(ang) + lbl_row[half_c + k];
                }
            }
        }
        return out;
    }

    Session m_vision;
    Session m_mem_attn;
    Session m_decoder;
    Session m_mem_enc;
    int m_image_size = 64;
    int m_s_feat = 64;
    int m_hidden = 64;
    int m_num_masks = 3;
    int m_mask_h = 32;
    int m_mask_w = 32;
    int m_max_tpos = 8;
    int m_max_prompted = 2;
    int m_max_recent = 4;
    int m_max_ptrs = 6;
    int m_frame_cursor = 0;
    bool m_hibernated = false;
    std::vector<float> m_no_mem;
    std::vector<float> m_tpos;
    std::vector<float> m_pe_mat;
    std::vector<float> m_pt_lbl;
    std::vector<MemEntry> m_prompted_mem;
    std::vector<MemEntry> m_recent_mem;
    std::vector<MemEntry> m_obj_ptrs;
};

}

#endif
