#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_VLM_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_VLM_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "otplan_llm.hpp"

namespace ot {

class MultimodalEngine {
public:
    MultimodalEngine(
        const std::string& llm_embeds_plan_path,
        const std::string& embed_bin_path,
        const std::string& vision_plan_path,
        const std::string& backend_so_path,
        int32_t image_token_id = 100
    )
        : m_llm(llm_embeds_plan_path, backend_so_path, false),
          m_vision(vision_plan_path, backend_so_path, false),
          m_sampler(backend_so_path),
          m_image_token_id(image_token_id) {
        if (m_llm.num_inputs() != 1 || m_llm.num_outputs() != 1) {
            throw std::runtime_error("MultimodalEngine expects inputs_embeds [1, S, H] -> logits [1, out_S, V] LLM .otplan");
        }
        TensorInfo li = m_llm.input_info(0);
        TensorInfo lo = m_llm.output_info(0);
        if (li.shape.size() != 3 || lo.shape.size() != 3) {
            throw std::runtime_error("Expected 3D inputs_embeds and 3D logits");
        }
        m_max_seq = li.shape[1];
        m_hidden = li.shape[2];
        m_max_out_seq = lo.shape[1] > 0 ? lo.shape[1] : 1;
        m_vocab = lo.shape[2];

        TensorInfo vo = m_vision.output_info(0);
        if (vo.shape.size() != 3 || vo.shape[2] != m_hidden) {
            throw std::runtime_error("Vision encoder output hidden_size mismatch with LLM inputs_embeds");
        }
        m_vis_tokens = vo.shape[1];

        std::ifstream ifs(embed_bin_path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Failed to open raw float32 embed table: " + embed_bin_path);
        std::streamsize sz = ifs.tellg();
        size_t expected = static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden) * sizeof(float);
        if (static_cast<size_t>(sz) != expected) {
            throw std::runtime_error("Embed table byte size mismatch");
        }
        ifs.seekg(0, std::ios::beg);
        m_embed_table.resize(static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden));
        ifs.read(reinterpret_cast<char*>(m_embed_table.data()), sz);
        m_out_buf.resize(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab), 0.0f);
    }

    std::vector<int32_t> generate_with_image(
        const std::vector<int32_t>& prompt_ids,
        const std::vector<float>& pixel_values,
        int max_new_tokens,
        const SamplingParams& sp = SamplingParams{1, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f}
    ) {
        m_llm.reset_state();
        TensorInfo vi = m_vision.input_info(0);
        size_t expect_px = vi.nbytes / sizeof(float);
        if (pixel_values.size() != expect_px) {
            throw std::invalid_argument("pixel_values float count mismatch with vision .otplan input");
        }
        std::vector<float> vis_out(static_cast<size_t>(m_vis_tokens) * static_cast<size_t>(m_hidden), 0.0f);
        m_vision.run({pixel_values.data()}, {vis_out.data()});

        std::vector<float> mm_emb;
        bool vis_inserted = false;
        int total_toks = 0;
        for (int32_t tid : prompt_ids) {
            if (tid == m_image_token_id && !vis_inserted) {
                mm_emb.insert(mm_emb.end(), vis_out.begin(), vis_out.end());
                total_toks += m_vis_tokens;
                vis_inserted = true;
            } else {
                int safe_id = static_cast<int>(tid % m_vocab);
                if (safe_id < 0) safe_id = 0;
                const float* row = m_embed_table.data() + static_cast<size_t>(safe_id) * static_cast<size_t>(m_hidden);
                mm_emb.insert(mm_emb.end(), row, row + m_hidden);
                total_toks += 1;
            }
        }
        if (total_toks <= 0 || total_toks >= m_max_seq) {
            throw std::runtime_error("Spliced multimodal token length exceeds LLM max_seq_len");
        }

        int out_s = run_llm_embeds(mm_emb.data(), total_toks);
        const float* last_row = m_out_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_vocab);
        std::vector<int64_t> hist;
        int64_t next_tok = m_sampler.sample_f32(last_row, m_vocab, hist, sp, 0.0f);

        std::vector<int32_t> gen;
        for (int step = 0; step < max_new_tokens; ++step) {
            gen.push_back(static_cast<int32_t>(next_tok));
            hist.push_back(next_tok);
            if (static_cast<int>(gen.size()) >= max_new_tokens) break;
            int safe_id = static_cast<int>(next_tok % m_vocab);
            const float* step_emb = m_embed_table.data() + static_cast<size_t>(safe_id) * static_cast<size_t>(m_hidden);
            int ds = run_llm_embeds(step_emb, 1);
            const float* d_row = m_out_buf.data() + static_cast<size_t>(ds - 1) * static_cast<size_t>(m_vocab);
            next_tok = m_sampler.sample_f32(d_row, m_vocab, hist, sp, 0.0f);
        }
        return gen;
    }

    int vision_token_count() const { return m_vis_tokens; }
    int llm_kv_seq_len() const { return m_llm.state_seq_len(); }

private:
    int run_llm_embeds(const float* emb_ptr, int seq_len) {
        const void* in_bufs[1] = {emb_ptr};
        int in_ndims[1] = {3};
        int shp0[3] = {1, seq_len, m_hidden};
        const int* in_shapes[1] = {shp0};
        void* out_bufs[1] = {m_out_buf.data()};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nbytes[1] = {0};
        m_llm.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    Session m_llm;
    Session m_vision;
    LLMSampler m_sampler;
    int32_t m_image_token_id;
    int m_max_seq = 0;
    int m_hidden = 0;
    int m_max_out_seq = 1;
    int m_vocab = 0;
    int m_vis_tokens = 0;
    std::vector<float> m_embed_table;
    std::vector<float> m_out_buf;
};

struct QwenVLConfig {
    int patch_size = 16;
    int temporal_patch_size = 2;
    int spatial_merge_size = 2;
    int min_pixels = 1024;
    int max_pixels = 1048576;
    int32_t image_token_id = 248056;
    int32_t video_token_id = 248057;
    float visual_keep_ratio = 1.0f;
    int dart_num_pivots = 4;
    bool enable_uma = false;
};

struct QwenVLMediaInput {
    std::span<const float> frames_tchw{};
    int T = 1;
    int C = 3;
    int H = 0;
    int W = 0;
    bool is_video = false;
    bool normalize = false;
    int target_h = 0;
    int target_w = 0;
};

struct QwenVLStats {
    int raw_vision_tokens = 0;
    int kept_vision_tokens = 0;
    int pruned_vision_tokens = 0;
    int prefill_tokens = 0;
    int generated_tokens = 0;
    int mrope_next_pos = 0;
    int final_kv_seq_len = 0;
};

class QwenVLEngine {
public:
    QwenVLEngine(
        const std::string& llm_plan_path,
        const std::string& vision_plan_path,
        const std::string& embed_bin_path,
        const std::string& backend_so_path,
        const QwenVLConfig& cfg = {}
    )
        : m_llm(llm_plan_path, backend_so_path, cfg.enable_uma),
          m_vision(vision_plan_path, backend_so_path, cfg.enable_uma),
          m_sampler(backend_so_path),
          m_embed_bin_path(embed_bin_path),
          m_cfg(cfg) {
        if ((m_llm.num_inputs() != 1 && m_llm.num_inputs() != 2) || m_llm.num_outputs() != 1) {
            throw std::runtime_error("QwenVLEngine expects 1 or 2 LLM inputs (inputs_embeds [, position_ids]) and 1 output");
        }
        m_has_mrope_input = (m_llm.num_inputs() == 2);
        TensorInfo li = m_llm.input_info(0);
        TensorInfo lo = m_llm.output_info(0);
        if (li.shape.size() != 3 || lo.shape.size() != 3) {
            throw std::runtime_error("Expected 3D inputs_embeds and 3D logits in QwenVLEngine");
        }
        m_max_seq = li.shape[1];
        m_hidden = li.shape[2];
        m_max_out_seq = lo.shape[1] > 0 ? lo.shape[1] : 1;
        m_vocab = lo.shape[2];

        TensorInfo vo = m_vision.output_info(0);
        if (vo.shape.size() != 3 || vo.shape[2] != m_hidden) {
            throw std::runtime_error("QwenVLEngine vision out_hidden_size mismatch with LLM hidden_size");
        }

        std::ifstream ifs(embed_bin_path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Failed to open raw float32 embed table: " + embed_bin_path);
        std::streamsize sz = ifs.tellg();
        size_t expected = static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden) * sizeof(float);
        if (static_cast<size_t>(sz) != expected) {
            throw std::runtime_error("QwenVLEngine embed table byte size mismatch");
        }
        ifs.seekg(0, std::ios::beg);
        m_embed_table.resize(static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden));
        ifs.read(reinterpret_cast<char*>(m_embed_table.data()), sz);
        m_out_buf.resize(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab), 0.0f);

        *(void**)(&m_dart_fn) = dlsym(m_vision.raw_api().dl_handle, "dart_visual_prune_forward");
    }

    static std::pair<int, int> smart_resize_hw(int height, int width, int factor, int min_pixels, int max_pixels) {
        if (height <= 0 || width <= 0 || factor <= 0) {
            throw std::invalid_argument("Invalid dimensions for smart_resize_hw");
        }
        int h_bar = std::max(factor, static_cast<int>(std::llround(static_cast<double>(height) / factor)) * factor);
        int w_bar = std::max(factor, static_cast<int>(std::llround(static_cast<double>(width) / factor)) * factor);
        if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
            double beta = std::sqrt((static_cast<double>(height) * width) / static_cast<double>(max_pixels));
            h_bar = std::max(factor, static_cast<int>(std::floor((height / beta) / factor)) * factor);
            w_bar = std::max(factor, static_cast<int>(std::floor((width / beta) / factor)) * factor);
        } else if (static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
            double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
            h_bar = std::max(factor, static_cast<int>(std::ceil((height * beta) / factor)) * factor);
            w_bar = std::max(factor, static_cast<int>(std::ceil((width * beta) / factor)) * factor);
        }
        return {h_bar, w_bar};
    }

    void reset_state() {
        m_llm.reset_state();
        m_cur_mrope_pos = 0;
    }

    void set_visual_keep_ratio(float r) noexcept { m_cfg.visual_keep_ratio = r; }
    int llm_kv_seq_len() const { return m_llm.state_seq_len(); }
    int cur_mrope_pos() const noexcept { return m_cur_mrope_pos; }

    bool is_hibernated() const noexcept { return m_hibernated; }

    size_t footprint_bytes() const {
        size_t emb_b = static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden) * sizeof(float);
        size_t out_b = static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab) * sizeof(float);
        return m_llm.footprint_bytes() + m_vision.footprint_bytes() + emb_b + out_b;
    }

    size_t active_resident_bytes() const {
        if (m_hibernated) return 0ULL;
        return m_llm.active_resident_bytes() + m_vision.active_resident_bytes() +
               (m_embed_table.capacity() + m_out_buf.capacity()) * sizeof(float);
    }

    void hibernate() {
        if (m_hibernated) return;
        m_llm.hibernate();
        m_vision.hibernate();
        std::vector<float>().swap(m_embed_table);
        std::vector<float>().swap(m_out_buf);
        m_cur_mrope_pos = 0;
        m_hibernated = true;
    }

    void wake(bool prefetch = true) {
        if (!m_hibernated) return;
        m_llm.wake(prefetch);
        m_vision.wake(prefetch);
        std::ifstream ifs(m_embed_bin_path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("QwenVLEngine wake failed to reopen embed_table: " + m_embed_bin_path);
        std::streamsize sz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        m_embed_table.resize(static_cast<size_t>(m_vocab) * static_cast<size_t>(m_hidden));
        ifs.read(reinterpret_cast<char*>(m_embed_table.data()), sz);
        m_out_buf.assign(static_cast<size_t>(m_max_out_seq) * static_cast<size_t>(m_vocab), 0.0f);
        m_cur_mrope_pos = 0;
        m_hibernated = false;
    }


    std::vector<int32_t> generate(
        std::span<const int32_t> prompt_ids,
        std::span<const QwenVLMediaInput> media_inputs,
        int max_new_tokens,
        const SamplingParams& sp = SamplingParams{.top_k = 1, .temperature = 0.0f, .top_p = 1.0f},
        QwenVLStats* out_stats = nullptr,
        const std::unordered_set<int32_t>& stop_ids = {},
        JsonConstraint* grammar = nullptr,
        bool reset_kv = true
    ) {
        if (m_hibernated) wake(true);
        if (reset_kv) reset_state();
        if (grammar) grammar->reset();

        std::vector<EncodedMedia> enc_imgs;
        std::vector<EncodedMedia> enc_vids;
        for (const auto& mi : media_inputs) {
            if (mi.is_video) enc_vids.push_back(encode_one_media(mi));
            else enc_imgs.push_back(encode_one_media(mi));
        }

        std::vector<int32_t> expanded_ids;
        std::vector<float> mm_emb;
        std::vector<const EncodedMedia*> ordered_specs;
        size_t img_i = 0, vid_i = 0, i = 0;
        while (i < prompt_ids.size()) {
            int32_t tid = prompt_ids[i];
            if (tid == m_cfg.image_token_id && img_i < enc_imgs.size()) {
                while (i < prompt_ids.size() && prompt_ids[i] == m_cfg.image_token_id) i++;
                const auto& item = enc_imgs[img_i++];
                ordered_specs.push_back(&item);
                for (int r = 0; r < item.kept_tokens; ++r) expanded_ids.push_back(m_cfg.image_token_id);
                mm_emb.insert(mm_emb.end(), item.embeds.begin(), item.embeds.end());
                continue;
            }
            if (tid == m_cfg.video_token_id && vid_i < enc_vids.size()) {
                while (i < prompt_ids.size() && prompt_ids[i] == m_cfg.video_token_id) i++;
                const auto& item = enc_vids[vid_i++];
                ordered_specs.push_back(&item);
                for (int r = 0; r < item.kept_tokens; ++r) expanded_ids.push_back(m_cfg.video_token_id);
                mm_emb.insert(mm_emb.end(), item.embeds.begin(), item.embeds.end());
                continue;
            }
            expanded_ids.push_back(tid);
            int safe_id = static_cast<int>(tid % m_vocab);
            if (safe_id < 0) safe_id += m_vocab;
            const float* row = m_embed_table.data() + static_cast<size_t>(safe_id) * static_cast<size_t>(m_hidden);
            mm_emb.insert(mm_emb.end(), row, row + m_hidden);
            i++;
        }

        int total_toks = static_cast<int>(expanded_ids.size());
        if (total_toks <= 0 || total_toks >= m_max_seq) {
            throw std::runtime_error("QwenVLEngine prefill length exceeds LLM max_seq_len");
        }

        std::vector<int64_t> pos_3d(static_cast<size_t>(3 * total_toks), 0);
        int cur_pos = m_cur_mrope_pos;
        size_t p_cur = 0, spec_i = 0;
        while (p_cur < expanded_ids.size()) {
            int32_t tid = expanded_ids[p_cur];
            if ((tid == m_cfg.image_token_id || tid == m_cfg.video_token_id) && spec_i < ordered_specs.size()) {
                size_t run_end = p_cur;
                while (run_end < expanded_ids.size() && expanded_ids[run_end] == tid) run_end++;
                const EncodedMedia* sp_item = ordered_specs[spec_i++];
                int sp_area = sp_item->mh * sp_item->mw;
                size_t count = std::min(run_end - p_cur, sp_item->kept_indices.size());
                for (size_t k = 0; k < count; ++k) {
                    int64_t flat = sp_item->kept_indices[k];
                    int tt = static_cast<int>(flat / sp_area);
                    int rem = static_cast<int>(flat % sp_area);
                    int hh = rem / sp_item->mw;
                    int ww = rem % sp_item->mw;
                    size_t dst = p_cur + k;
                    pos_3d[0 * static_cast<size_t>(total_toks) + dst] = cur_pos + tt;
                    pos_3d[1 * static_cast<size_t>(total_toks) + dst] = cur_pos + hh;
                    pos_3d[2 * static_cast<size_t>(total_toks) + dst] = cur_pos + ww;
                }
                cur_pos += std::max({sp_item->gt, sp_item->mh, sp_item->mw});
                p_cur = run_end;
            } else {
                pos_3d[0 * static_cast<size_t>(total_toks) + p_cur] = cur_pos;
                pos_3d[1 * static_cast<size_t>(total_toks) + p_cur] = cur_pos;
                pos_3d[2 * static_cast<size_t>(total_toks) + p_cur] = cur_pos;
                cur_pos++;
                p_cur++;
            }
        }

        int out_s = run_llm_step(mm_emb.data(), pos_3d.data(), total_toks);
        m_cur_mrope_pos = cur_pos;

        const float* last_row = m_out_buf.data() + static_cast<size_t>(out_s - 1) * static_cast<size_t>(m_vocab);
        std::vector<int64_t> hist;
        int64_t next_tok = sample_next(last_row, hist, sp, grammar);

        std::vector<int32_t> gen;
        for (int step = 0; step < max_new_tokens; ++step) {
            int32_t tok32 = static_cast<int32_t>(next_tok);
            if (stop_ids.contains(tok32) && (!grammar || grammar->is_complete())) break;
            if (grammar && !grammar->commit_token(tok32)) break;
            gen.push_back(tok32);
            hist.push_back(next_tok);
            if (grammar && grammar->is_complete()) break;
            if (static_cast<int>(gen.size()) >= max_new_tokens) break;
            if (m_llm.state_seq_len() >= m_max_seq) break;

            int safe_id = static_cast<int>(next_tok % m_vocab);
            if (safe_id < 0) safe_id += m_vocab;
            const float* step_emb = m_embed_table.data() + static_cast<size_t>(safe_id) * static_cast<size_t>(m_hidden);
            int64_t step_pos[3] = {m_cur_mrope_pos, m_cur_mrope_pos, m_cur_mrope_pos};
            int ds = run_llm_step(step_emb, step_pos, 1);
            m_cur_mrope_pos++;
            const float* d_row = m_out_buf.data() + static_cast<size_t>(ds - 1) * static_cast<size_t>(m_vocab);
            next_tok = sample_next(d_row, hist, sp, grammar);
        }

        if (out_stats) {
            int raw_v = 0, kept_v = 0;
            for (const auto* it : ordered_specs) {
                raw_v += it->raw_tokens;
                kept_v += it->kept_tokens;
            }
            *out_stats = QwenVLStats{
                .raw_vision_tokens = raw_v,
                .kept_vision_tokens = kept_v,
                .pruned_vision_tokens = raw_v - kept_v,
                .prefill_tokens = total_toks,
                .generated_tokens = static_cast<int>(gen.size()),
                .mrope_next_pos = m_cur_mrope_pos,
                .final_kv_seq_len = m_llm.state_seq_len()
            };
        }
        return gen;
    }

private:
    struct RawCTensor {
        void* data;
        int* shape;
        int ndim;
        size_t size;
        int dtype;
    };

    using DartPruneFn = void (*)(const RawCTensor*, RawCTensor*, RawCTensor*, int, int);

    struct EncodedMedia {
        int gt = 1;
        int mh = 1;
        int mw = 1;
        int raw_tokens = 0;
        int kept_tokens = 0;
        std::vector<float> embeds;
        std::vector<int64_t> kept_indices;
    };

    static void bilinear_resize_chw(
        const float* src, int C, int in_h, int in_w,
        float* dst, int out_h, int out_w, bool normalize
    ) {
        for (int c = 0; c < C; ++c) {
            const float* sp = src + static_cast<size_t>(c) * in_h * in_w;
            float* dp = dst + static_cast<size_t>(c) * out_h * out_w;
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
                    float v00 = sp[static_cast<size_t>(y0) * in_w + x0];
                    float v01 = sp[static_cast<size_t>(y0) * in_w + x1];
                    float v10 = sp[static_cast<size_t>(y1) * in_w + x0];
                    float v11 = sp[static_cast<size_t>(y1) * in_w + x1];
                    float val = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
                    if (normalize) val = (val - 0.5f) / 0.5f;
                    dp[static_cast<size_t>(oy) * out_w + ox] = val;
                }
            }
        }
    }

    EncodedMedia encode_one_media(const QwenVLMediaInput& mi) {
        if (mi.T <= 0 || mi.C <= 0 || mi.H <= 0 || mi.W <= 0) {
            throw std::invalid_argument("Invalid QwenVLMediaInput dimensions");
        }
        size_t need_elems = static_cast<size_t>(mi.T) * mi.C * mi.H * mi.W;
        if (mi.frames_tchw.size() < need_elems) {
            throw std::invalid_argument("QwenVLMediaInput span smaller than T*C*H*W");
        }
        int factor = m_cfg.patch_size * m_cfg.spatial_merge_size;
        int out_h = mi.target_h;
        int out_w = mi.target_w;
        if (out_h <= 0 || out_w <= 0) {
            auto hw = smart_resize_hw(mi.H, mi.W, factor, std::max(factor * factor, m_cfg.min_pixels), m_cfg.max_pixels);
            out_h = hw.first;
            out_w = hw.second;
        }
        int pt = m_cfg.temporal_patch_size;
        int eff_t = mi.is_video ? (((mi.T + pt - 1) / pt) * pt) : 1;
        size_t in_frame_sz = static_cast<size_t>(mi.C) * mi.H * mi.W;
        size_t out_frame_sz = static_cast<size_t>(mi.C) * out_h * out_w;
        std::vector<float> proc_frames(static_cast<size_t>(eff_t) * out_frame_sz, 0.0f);
        for (int t = 0; t < eff_t; ++t) {
            int src_t = std::min(t, mi.T - 1);
            bilinear_resize_chw(
                mi.frames_tchw.data() + static_cast<size_t>(src_t) * in_frame_sz,
                mi.C, mi.H, mi.W,
                proc_frames.data() + static_cast<size_t>(t) * out_frame_sz,
                out_h, out_w, mi.normalize
            );
        }

        int gt = (eff_t == 1) ? 1 : (eff_t / pt);
        int gh = out_h / m_cfg.patch_size;
        int gw = out_w / m_cfg.patch_size;
        int ms = m_cfg.spatial_merge_size;
        int npatches = gt * gh * gw;
        std::vector<int64_t> vit_pos(static_cast<size_t>(3 * npatches), 0);
        int hb = gh / ms, wb = gw / ms;
        size_t idx = 0;
        for (int tt = 0; tt < gt; ++tt) {
            for (int bh = 0; bh < hb; ++bh) {
                for (int bw = 0; bw < wb; ++bw) {
                    for (int mh = 0; mh < ms; ++mh) {
                        for (int mw = 0; mw < ms; ++mw) {
                            vit_pos[0 * static_cast<size_t>(npatches) + idx] = tt;
                            vit_pos[1 * static_cast<size_t>(npatches) + idx] = bh * ms + mh;
                            vit_pos[2 * static_cast<size_t>(npatches) + idx] = bw * ms + mw;
                            idx++;
                        }
                    }
                }
            }
        }

        std::vector<DynamicOutput> v_outs;
        if (m_vision.num_inputs() >= 2) {
            v_outs = m_vision.run_dynamic_allocated(
                {proc_frames.data(), vit_pos.data()},
                {{eff_t, mi.C, out_h, out_w}, {3, 1, npatches}}
            );
        } else {
            v_outs = m_vision.run_dynamic_allocated(
                {proc_frames.data()},
                {{eff_t, mi.C, out_h, out_w}}
            );
        }
        auto raw_span = v_outs[0].view_as<float>();
        int raw_tokens = static_cast<int>(raw_span.size() / static_cast<size_t>(m_hidden));

        EncodedMedia res{
            .gt = gt,
            .mh = hb,
            .mw = wb,
            .raw_tokens = raw_tokens,
            .kept_tokens = raw_tokens,
            .embeds = {},
            .kept_indices = {}
        };

        if (m_cfg.visual_keep_ratio < 1.0f && raw_tokens > 1 && m_dart_fn != nullptr) {
            int k = std::max(1, std::min(raw_tokens, static_cast<int>(std::floor(raw_tokens * std::max(0.0f, m_cfg.visual_keep_ratio) + 0.5f))));
            res.kept_tokens = k;
            res.embeds.assign(static_cast<size_t>(k) * m_hidden, 0.0f);
            res.kept_indices.assign(static_cast<size_t>(k), 0);
            int in_shp[3] = {1, raw_tokens, m_hidden};
            int out_shp[3] = {1, k, m_hidden};
            int idx_shp[2] = {1, k};
            RawCTensor t_in{const_cast<float*>(raw_span.data()), in_shp, 3, raw_span.size(), 4};
            RawCTensor t_out{res.embeds.data(), out_shp, 3, res.embeds.size(), 4};
            RawCTensor t_idx{res.kept_indices.data(), idx_shp, 2, res.kept_indices.size(), 11};
            m_dart_fn(&t_in, &t_out, &t_idx, k, m_cfg.dart_num_pivots);
        } else {
            res.embeds.assign(raw_span.begin(), raw_span.end());
            res.kept_indices.resize(static_cast<size_t>(raw_tokens));
            for (int r = 0; r < raw_tokens; ++r) res.kept_indices[static_cast<size_t>(r)] = r;
        }
        return res;
    }

    int64_t sample_next(
        const float* logits,
        const std::vector<int64_t>& hist,
        const SamplingParams& sp,
        JsonConstraint* grammar
    ) {
        if (grammar) {
            const auto& bm = grammar->compute_bitmask();
            return m_sampler.sample_f32_masked(logits, m_vocab, bm, hist, sp, 0.0f);
        }
        return m_sampler.sample_f32(logits, m_vocab, hist, sp, 0.0f);
    }

    int run_llm_step(const float* emb_ptr, const int64_t* pos_3d_ptr, int seq_len) {
        void* out_bufs[1] = {m_out_buf.data()};
        int out_ndims[1] = {0};
        int oshp0[8] = {0};
        int* out_shapes[1] = {oshp0};
        size_t out_nbytes[1] = {0};
        if (m_has_mrope_input) {
            const void* in_bufs[2] = {emb_ptr, pos_3d_ptr};
            int in_ndims[2] = {3, 3};
            int shp0[3] = {1, seq_len, m_hidden};
            int shp1[3] = {3, 1, seq_len};
            const int* in_shapes[2] = {shp0, shp1};
            m_llm.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        } else {
            const void* in_bufs[1] = {emb_ptr};
            int in_ndims[1] = {3};
            int shp0[3] = {1, seq_len, m_hidden};
            const int* in_shapes[1] = {shp0};
            m_llm.run_dynamic_preallocated(in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nbytes);
        }
        return (out_ndims[0] >= 2 && oshp0[1] > 0) ? oshp0[1] : 1;
    }

    Session m_llm;
    Session m_vision;
    LLMSampler m_sampler;
    std::string m_embed_bin_path;
    QwenVLConfig m_cfg;
    bool m_hibernated = false;
    bool m_has_mrope_input = false;
    int m_max_seq = 0;
    int m_hidden = 0;
    int m_max_out_seq = 1;
    int m_vocab = 0;
    int m_cur_mrope_pos = 0;
    DartPruneFn m_dart_fn = nullptr;
    std::vector<float> m_embed_table;
    std::vector<float> m_out_buf;
};

}

#endif
