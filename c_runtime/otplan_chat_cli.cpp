#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "otplan_llm.hpp"
#include "otplan_trt_bridge.hpp"
#include "otplan_vlm.hpp"

namespace fs = std::filesystem;

static ot::ChatTemplateKind parse_template_kind(const std::string& name) {
    if (name == "auto") return ot::ChatTemplateKind::Auto;
    if (name == "chatml" || name == "qwen2") return ot::ChatTemplateKind::ChatML;
    if (name == "llama3") return ot::ChatTemplateKind::Llama3;
    if (name == "raw") return ot::ChatTemplateKind::Raw;
    throw std::invalid_argument("Unsupported --template value: " + name);
}

static const char* template_kind_name(ot::ChatTemplateKind kind) {
    switch (kind) {
        case ot::ChatTemplateKind::ChatML: return "chatml";
        case ot::ChatTemplateKind::Llama3: return "llama3";
        case ot::ChatTemplateKind::Raw: return "raw";
        default: return "auto";
    }
}

static void print_stats_json(const ot::GenerationStats& st, ot::ChatTemplateKind tmpl, bool trt_enabled) {
    std::fprintf(
        stderr,
        "{\"template\":\"%s\",\"backend\":\"%s\",\"mmapped\":%s,\"kv_inplace\":%s,\"uma_zero_copy\":%s,"
        "\"uma_session_pool\":%s,\"uma_ro_fallback\":%s,\"uma_hits\":%zu,\"trt_bridge\":%s,"
        "\"prefill_tokens\":%d,\"cached_tokens\":%d,\"prefill_chunks\":%d,\"generated_tokens\":%d,\"forward_passes\":%d,"
        "\"draft_model\":%s,\"mtp_model\":%s,\"spec_drafted\":%d,\"spec_accepted\":%d,\"spec_rollbacks\":%d,"
        "\"kv_evictions\":%d,\"cuda_graph_launches\":%d,"
        "\"grammar_constrained\":%s,\"kv_seq_len\":%d,\"ttft_ms\":%.3f,\"decode_tok_per_sec\":%.2f,\"stop_reason\":\"%s\"}\n",
        template_kind_name(tmpl),
        st.is_cuda ? "cuda" : "cpu",
        st.is_mmapped ? "true" : "false",
        st.kv_inplace ? "true" : "false",
        st.uma_zero_copy ? "true" : "false",
        st.uma_session_pool ? "true" : "false",
        st.uma_ro_fallback ? "true" : "false",
        st.uma_zero_copy_hits,
        trt_enabled ? "true" : "false",
        st.prefill_tokens,
        st.prefix_cache_hit_tokens,
        st.prefill_chunks,
        st.generated_tokens,
        st.forward_passes,
        st.draft_model_enabled ? "true" : "false",
        st.mtp_enabled ? "true" : "false",
        st.spec_drafted_tokens,
        st.spec_accepted_tokens,
        st.spec_rollbacks,
        st.kv_evictions,
        st.cuda_graph_launches,
        st.grammar_constrained ? "true" : "false",
        st.active_kv_seq_len,
        st.ttft_ms,
        st.decode_tok_per_sec,
        st.stop_reason.c_str()
    );
}

int orinflow_chat_main(int argc, char** argv) {
    std::string bundle_dir;
    std::string model_path;
    std::string tokenizer_path;
    std::string backend_path = "./tensor_ops.so";
    std::string draft_model_path;
    std::string draft_backend_path;
    std::string mtp_model_path;
    std::string mtp_backend_path;
    bool enable_mtp_flag = false;
    bool disable_mtp_flag = false;
    std::string vision_model_path;
    std::string embed_table_path;
    std::string image_f32_path;
    std::string video_f32_path;
    std::string media_thw_str;
    bool qwen_vl_mode = false;
    float visual_keep_ratio = 1.0f;
    int qwen_patch_size = 16;
    int qwen_temporal_patch = 2;
    int qwen_merge_size = 2;
    int32_t image_token_id = 100;
    int32_t video_token_id = 248057;
    bool image_token_explicit = false;
    std::string save_kv_path;
    std::string load_kv_path;
    std::string lora_path;
    float lora_scale = 1.0f;
    std::string trt_shim_path;
    std::string trt_plugin_path;
    std::string system_prompt = "You are a helpful assistant.";
    std::string template_str = "auto";
    std::vector<std::string> prompts;
    ot::SamplingParams sampling{};
    sampling.temperature = 0.0f;
    sampling.top_k = 1;
    sampling.top_p = 0.9f;
    sampling.min_p = 0.0f;
    sampling.repetition_penalty = 1.05f;
    int max_new_tokens = 64;
    int prefill_chunk = 256;
    int prefix_cache_block = 0;
    int spec_k = 0;
    bool spec_k_explicit = false;
    int sink_tokens = 4;
    int sliding_keep = 0;
    uint64_t seed = 20261211ULL;
    bool enable_uma = false;
    bool interactive = false;
    bool json_stats = false;
    bool quiet_banner = false;
    bool json_mode = false;
    std::string json_schema_str;
    std::string json_schema_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value after " + arg);
            }
            return argv[++i];
        };
        if (arg == "--bundle-dir") bundle_dir = next_val();
        else if (arg == "--model") model_path = next_val();
        else if (arg == "--tokenizer") tokenizer_path = next_val();
        else if (arg == "--backend") backend_path = next_val();
        else if (arg == "--draft-model") draft_model_path = next_val();
        else if (arg == "--draft-backend") draft_backend_path = next_val();
        else if (arg == "--mtp-model") mtp_model_path = next_val();
        else if (arg == "--mtp-backend") mtp_backend_path = next_val();
        else if (arg == "--mtp") enable_mtp_flag = true;
        else if (arg == "--no-mtp") disable_mtp_flag = true;
        else if (arg == "--vision-model") vision_model_path = next_val();
        else if (arg == "--embed-table") embed_table_path = next_val();
        else if (arg == "--image-f32") image_f32_path = next_val();
        else if (arg == "--image-token-id") { image_token_id = static_cast<int32_t>(std::stoi(next_val())); image_token_explicit = true; }
        else if (arg == "--video-token-id") video_token_id = static_cast<int32_t>(std::stoi(next_val()));
        else if (arg == "--video-f32") { video_f32_path = next_val(); qwen_vl_mode = true; }
        else if (arg == "--media-thw") media_thw_str = next_val();
        else if (arg == "--qwen-vl") qwen_vl_mode = true;
        else if (arg == "--visual-keep-ratio") visual_keep_ratio = std::stof(next_val());
        else if (arg == "--patch-size") qwen_patch_size = std::stoi(next_val());
        else if (arg == "--temporal-patch-size") qwen_temporal_patch = std::stoi(next_val());
        else if (arg == "--merge-size") qwen_merge_size = std::stoi(next_val());
        else if (arg == "--prefix-cache-block") prefix_cache_block = std::stoi(next_val());
        else if (arg == "--save-kv") save_kv_path = next_val();
        else if (arg == "--load-kv") load_kv_path = next_val();
        else if (arg == "--lora") lora_path = next_val();
        else if (arg == "--lora-scale") lora_scale = std::stof(next_val());
        else if (arg == "--trt-shim") trt_shim_path = next_val();
        else if (arg == "--trt-plugin") trt_plugin_path = next_val();
        else if (arg == "--system") system_prompt = next_val();
        else if (arg == "--template") template_str = next_val();
        else if (arg == "--prompt") prompts.push_back(next_val());
        else if (arg == "--max-new-tokens" || arg == "--max-tokens") max_new_tokens = std::stoi(next_val());
        else if (arg == "--prefill-chunk") prefill_chunk = std::stoi(next_val());
        else if (arg == "--spec-k") { spec_k = std::stoi(next_val()); spec_k_explicit = true; }
        else if (arg == "--sink-tokens") sink_tokens = std::stoi(next_val());
        else if (arg == "--sliding-keep") sliding_keep = std::stoi(next_val());
        else if (arg == "--temp") sampling.temperature = std::stof(next_val());
        else if (arg == "--top-k") sampling.top_k = std::stoi(next_val());
        else if (arg == "--top-p") sampling.top_p = std::stof(next_val());
        else if (arg == "--min-p") sampling.min_p = std::stof(next_val());
        else if (arg == "--rep-penalty") sampling.repetition_penalty = std::stof(next_val());
        else if (arg == "--seed") seed = static_cast<uint64_t>(std::stoull(next_val()));
        else if (arg == "--uma") enable_uma = true;
        else if (arg == "--interactive") interactive = true;
        else if (arg == "--json-mode") json_mode = true;
        else if (arg == "--json-schema") json_schema_str = next_val();
        else if (arg == "--json-schema-file") json_schema_file = next_val();
        else if (arg == "--json-stats") json_stats = true;
        else if (arg == "--quiet") quiet_banner = true;
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (!bundle_dir.empty()) {
        fs::path bd(bundle_dir);
        if (model_path.empty()) model_path = (bd / "model.otplan").string();
        if (tokenizer_path.empty()) tokenizer_path = (bd / "tokenizer.otbpe").string();
        fs::path cand_mtp = bd / "mtp.otplan";
        if (mtp_model_path.empty() && draft_model_path.empty() && !disable_mtp_flag &&
            !(spec_k_explicit && spec_k <= 0) && fs::exists(cand_mtp) &&
            (enable_mtp_flag || !spec_k_explicit || spec_k > 0)) {
            mtp_model_path = cand_mtp.string();
        }
    }

    if (model_path.empty() || tokenizer_path.empty()) {
        std::fprintf(
            stderr,
            "Usage: otplan_chat (--bundle-dir DIR | --model FILE.otplan --tokenizer FILE.otbpe) "
            "[--backend LIB.so] [--mtp-model FILE.otplan] [--mtp-backend LIB.so] [--mtp] [--no-mtp] "
            "[--draft-model FILE.otplan] [--draft-backend LIB.so] "
            "[--vision-model FILE.otplan --embed-table FILE.bin --image-f32 FILE.bin] "
            "[--prefix-cache-block N] [--save-kv FILE.otkv] [--load-kv FILE.otkv] "
            "[--uma] [--trt-shim LIB.so] [--trt-plugin LIB.so] "
            "[--prefill-chunk N] [--spec-k K] [--sink-tokens S] [--sliding-keep W] [--json-mode] [--json-schema JSON] [--json-schema-file FILE] "
            "[--template auto|chatml|llama3|raw] [--system TEXT] "
            "[--prompt TEXT ...] [--interactive] [--max-new-tokens N] [--temp F] [--top-k K] [--top-p P] [--json-stats]\n"
        );
        return 2;
    }

    try {
        if (!vision_model_path.empty()) {
            bool is_vid = !video_f32_path.empty();
            std::string media_path = is_vid ? video_f32_path : image_f32_path;
            if (embed_table_path.empty() || media_path.empty()) {
                throw std::invalid_argument("--vision-model requires --embed-table and (--image-f32 or --video-f32)");
            }
            ot::BPETokenizer tok(tokenizer_path, backend_path);
            std::ifstream pifs(media_path, std::ios::binary | std::ios::ate);
            if (!pifs) throw std::runtime_error("Failed to open media f32 file: " + media_path);
            std::streamsize psz = pifs.tellg();
            pifs.seekg(0, std::ios::beg);
            std::vector<float> px(static_cast<size_t>(psz) / sizeof(float), 0.0f);
            pifs.read(reinterpret_cast<char*>(px.data()), psz);

            ot::Session probe_vis(vision_model_path, backend_path, false);
            bool use_qwen_vl = qwen_vl_mode || (probe_vis.num_inputs() >= 2);
            if (!use_qwen_vl) {
                ot::MultimodalEngine vlm(model_path, embed_table_path, vision_model_path, backend_path, image_token_id);
                std::string p_text = prompts.empty() ? "describe" : prompts[0];
                std::vector<int32_t> pids = tok.encode(p_text, false, false);
                pids.insert(pids.begin(), image_token_id);
                auto gen_ids = vlm.generate_with_image(pids, px, max_new_tokens, sampling);
                std::string out_s = tok.decode(gen_ids, true);
                std::printf("%s\n", out_s.c_str());
                if (json_stats) {
                    std::fprintf(stderr, "{\"vision_tokens\":%d,\"generated_tokens\":%zu,\"kv_seq_len\":%d}\n",
                                 vlm.vision_token_count(), gen_ids.size(), vlm.llm_kv_seq_len());
                }
                return 0;
            }

            int m_t = 1, m_c = 3, m_h = 0, m_w = 0;
            if (!media_thw_str.empty()) {
                size_t c1 = media_thw_str.find(',');
                size_t c2 = (c1 == std::string::npos) ? std::string::npos : media_thw_str.find(',', c1 + 1);
                if (c1 == std::string::npos) {
                    throw std::invalid_argument("--media-thw expects H,W or T,H,W");
                }
                if (c2 == std::string::npos) {
                    m_t = 1;
                    m_h = std::stoi(media_thw_str.substr(0, c1));
                    m_w = std::stoi(media_thw_str.substr(c1 + 1));
                } else {
                    m_t = std::stoi(media_thw_str.substr(0, c1));
                    m_h = std::stoi(media_thw_str.substr(c1 + 1, c2 - c1 - 1));
                    m_w = std::stoi(media_thw_str.substr(c2 + 1));
                }
            } else {
                auto vi0 = probe_vis.input_info(0);
                if (vi0.shape.size() == 4) {
                    m_c = vi0.shape[1];
                    m_h = vi0.shape[2];
                    m_w = vi0.shape[3];
                    m_t = static_cast<int>(px.size() / (static_cast<size_t>(m_c) * m_h * m_w));
                }
            }
            int32_t eff_img_id = image_token_explicit ? image_token_id : 100;
            int32_t eff_vid_id = video_token_id < tok.vocab_size() ? video_token_id : (eff_img_id + 1);
            ot::QwenVLConfig qcfg{
                .patch_size = qwen_patch_size,
                .temporal_patch_size = qwen_temporal_patch,
                .spatial_merge_size = qwen_merge_size,
                .min_pixels = qwen_patch_size * qwen_merge_size * qwen_patch_size * qwen_merge_size,
                .max_pixels = 1048576,
                .image_token_id = eff_img_id,
                .video_token_id = eff_vid_id,
                .visual_keep_ratio = visual_keep_ratio,
                .dart_num_pivots = 4,
                .enable_uma = enable_uma
            };
            ot::QwenVLEngine qvlm(model_path, vision_model_path, embed_table_path, backend_path, qcfg);
            ot::QwenVLMediaInput mi{
                .frames_tchw = std::span<const float>(px),
                .T = m_t,
                .C = m_c,
                .H = m_h,
                .W = m_w,
                .is_video = is_vid,
                .normalize = false,
                .target_h = 0,
                .target_w = 0
            };
            std::string p_text = prompts.empty() ? "describe" : prompts[0];
            std::vector<int32_t> pids = tok.encode(p_text, false, false);
            pids.insert(pids.begin(), is_vid ? eff_vid_id : eff_img_id);
            ot::QwenVLStats qst{};
            auto gen_ids = qvlm.generate(pids, std::span<const ot::QwenVLMediaInput>(&mi, 1), max_new_tokens, sampling, &qst);
            std::string out_s = tok.decode(gen_ids, true);
            std::printf("%s\n", out_s.c_str());
            if (json_stats) {
                std::fprintf(
                    stderr,
                    "{\"raw_vision_tokens\":%d,\"kept_vision_tokens\":%d,\"pruned_vision_tokens\":%d,"
                    "\"prefill_tokens\":%d,\"generated_tokens\":%d,\"mrope_next_pos\":%d,\"kv_seq_len\":%d}\n",
                    qst.raw_vision_tokens, qst.kept_vision_tokens, qst.pruned_vision_tokens,
                    qst.prefill_tokens, qst.generated_tokens, qst.mrope_next_pos, qst.final_kv_seq_len
                );
            }
            return 0;
        }

        ot::ChatTemplateKind tmpl = parse_template_kind(template_str);
        bool trt_cfg = !trt_shim_path.empty() || (std::getenv("OT_TRT_SHIM_LIB") != nullptr);
        ot::StreamingChatEngine engine(
            model_path,
            tokenizer_path,
            backend_path,
            tmpl,
            enable_uma,
            seed,
            trt_shim_path,
            trt_plugin_path
        );
        if (!system_prompt.empty()) {
            engine.set_system_prompt(system_prompt);
        }
        engine.set_prefill_chunk_size(prefill_chunk);
        if (prefix_cache_block > 0) {
            engine.enable_prefix_cache(prefix_cache_block);
        }
        if (!mtp_model_path.empty() && !disable_mtp_flag) {
            engine.enable_mtp_model(mtp_model_path, mtp_backend_path, spec_k > 0 ? spec_k : 1);
        } else if (!draft_model_path.empty()) {
            engine.enable_draft_model(draft_model_path, draft_backend_path, spec_k > 0 ? spec_k : 4);
        } else if (spec_k > 0) {
            engine.set_speculative_ngram(spec_k);
        }
        if (sliding_keep > 0) {
            engine.set_sliding_kv_window(sink_tokens, sliding_keep);
        }
        if (!lora_path.empty()) {
            engine.attach_lora_file(lora_path, lora_scale);
        }
        if (!load_kv_path.empty()) {
            engine.load_kv_snapshot(load_kv_path);
        }
        if (!json_schema_file.empty()) {
            std::ifstream ifs(json_schema_file);
            if (!ifs) throw std::runtime_error("Failed to open --json-schema-file: " + json_schema_file);
            json_schema_str.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        }
        if (!json_schema_str.empty()) {
            engine.set_json_schema(json_schema_str);
        } else if (json_mode) {
            engine.set_json_mode(true);
        }

        if (!quiet_banner && interactive) {
            std::fprintf(
                stderr,
                "[otplan_chat] model=%s | backend=%s | mmap=%d | uma=%d | trt=%d | mtp=%d | template=%s | max_seq=%d | out_seq=%d | vocab=%d\n",
                model_path.c_str(),
                engine.session().is_cuda() ? "cuda" : "cpu",
                engine.session().is_mmapped() ? 1 : 0,
                engine.session().uma_zero_copy_enabled() ? 1 : 0,
                trt_cfg ? 1 : 0,
                engine.has_mtp_model() ? 1 : 0,
                template_kind_name(engine.active_template()),
                engine.max_seq_len(),
                engine.max_out_seq(),
                engine.model_vocab_size()
            );
        }

        auto stream_printer = [](const std::string& chunk) {
            std::fwrite(chunk.data(), 1, chunk.size(), stdout);
            std::fflush(stdout);
        };

        for (size_t idx = 0; idx < prompts.size(); ++idx) {
            if (prompts.size() > 1 && !quiet_banner) {
                std::printf(">>> %s\n", prompts[idx].c_str());
            }
            ot::GenerationStats st{};
            engine.chat_stream(prompts[idx], max_new_tokens, sampling, stream_printer, &st);
            std::printf("\n");
            std::fflush(stdout);
            if (json_stats) {
                print_stats_json(st, engine.active_template(), trt_cfg);
            }
        }

        if (!save_kv_path.empty()) {
            engine.save_kv_snapshot(save_kv_path);
        }

        if (interactive || (prompts.empty() && save_kv_path.empty())) {
            std::string line;
            while (true) {
                if (!quiet_banner) {
                    std::fprintf(stderr, "User> ");
                    std::fflush(stderr);
                }
                if (!std::getline(std::cin, line)) break;
                if (line == "/exit" || line == "/quit") break;
                if (line == "/reset") {
                    engine.reset();
                    if (!quiet_banner) std::fprintf(stderr, "[KV-Cache reset: seq_len=0]\n");
                    continue;
                }
                if (line.empty()) continue;
                ot::GenerationStats st{};
                engine.chat_stream(line, max_new_tokens, sampling, stream_printer, &st);
                std::printf("\n");
                std::fflush(stdout);
                if (json_stats) {
                    print_stats_json(st, engine.active_template(), trt_cfg);
                }
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 1;
    }
    return 0;
}

#ifndef ORINFLOW_EMBEDDED_CLI
int main(int argc, char** argv) {
    return orinflow_chat_main(argc, argv);
}
#endif
