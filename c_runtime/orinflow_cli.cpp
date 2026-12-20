#define ORINFLOW_EMBEDDED_CLI
#include "../include/orinflow/orinflow.hpp"
#include "otplan_chat_cli.cpp"
#include "otplan_serve_cli.cpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace {

// Indexed by DataType in tensor_ops/tensor_ops.h (0..24, matching nn.DTYPE_MAP); do not renumber.
static constexpr const char* kDtypeLabels[] = {
    "float8_e4m3",
    "float8_e5m2",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "int4",
    "int8",
    "uint8",
    "int16",
    "int32",
    "int64",
    "uint16",
    "uint32",
    "uint64",
    "bool",
    "complex64",
    "complex128",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "uint4",
    "int2",
    "uint2",
    "float4_e2m1",
    "float8_e8m0",
};
static_assert(sizeof(kDtypeLabels) / sizeof(kDtypeLabels[0]) == 25, "kDtypeLabels must cover DataType 0..24");

static std::string dtype_label(int dt) {
    constexpr int kNumDtypes = static_cast<int>(sizeof(kDtypeLabels) / sizeof(kDtypeLabels[0]));
    if (dt >= 0 && dt < kNumDtypes) {
        return kDtypeLabels[dt];
    }
    return "unknown(" + std::to_string(dt) + ")";
}

static int cmd_version(int argc, char** argv) {
    bool as_json = false;
    std::string backend = "./tensor_ops.so";
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") as_json = true;
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    }
    bool backend_ok = false;
    bool is_cuda = false;
    of_runtime_t rt{};
    if (of_runtime_open(&rt, backend.c_str()) == OF_OK) {
        backend_ok = true;
        is_cuda = (rt.api.is_cuda != 0);
        of_runtime_close(&rt);
    }
    if (as_json) {
        std::printf(
            "{\"framework\":\"%s\",\"version\":\"%s\",\"abi_version\":%d,\"cpp_standard\":%d,\"backend_loaded\":%s,\"device\":\"%s\"}\n",
            ORINFLOW_NAME, ORINFLOW_VERSION_STR, ORINFLOW_ABI_VERSION, orinflow::cpp_standard(),
            backend_ok ? "true" : "false", is_cuda ? "cuda" : "cpu"
        );
    } else {
        std::printf(
            "%s %s (ABI v%d, C++%d, backend=%s)\n",
            ORINFLOW_NAME, ORINFLOW_VERSION_STR, ORINFLOW_ABI_VERSION, orinflow::cpp_standard(),
            backend_ok ? (is_cuda ? "cuda" : "cpu") : "unloaded"
        );
    }
    return 0;
}

static int cmd_inspect(int argc, char** argv) {
    std::string plan_path;
    std::string backend = "./tensor_ops.so";
    bool as_json = false;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") as_json = true;
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if ((a == "--model" || a == "-m") && i + 1 < argc) plan_path = argv[++i];
        else if (plan_path.empty() && !a.empty() && a[0] != '-') plan_path = a;
    }
    if (plan_path.empty()) {
        std::fprintf(stderr, "Usage: orinflow inspect <model.otplan> [--backend path] [--json]\n");
        return 2;
    }
    orinflow::Session sess(plan_path, backend);
    size_t kv_tok = sess.raw_api().kv_bytes_per_token ? sess.raw_api().kv_bytes_per_token(sess.raw_handle()) : 0;
    if (as_json) {
        std::printf(
            "{\"framework\":\"%s\",\"model\":\"%s\",\"num_inputs\":%d,\"num_outputs\":%d,\"num_steps\":%d,"
            "\"arena_bytes\":%zu,\"unpooled_bytes\":%zu,\"kv_bytes_per_token\":%zu,\"mmapped\":%s,\"kv_inplace\":%s}\n",
            ORINFLOW_NAME, plan_path.c_str(), sess.num_inputs(), sess.num_outputs(), sess.num_steps(),
            sess.arena_bytes(), sess.unpooled_bytes(), kv_tok,
            sess.is_mmapped() ? "true" : "false", sess.kv_inplace_active() ? "true" : "false"
        );
        return 0;
    }
    std::printf("Model: %s\nSteps: %d | Arena: %zu B | KV/token: %zu B | mmap: %s\n",
                plan_path.c_str(), sess.num_steps(), sess.arena_bytes(), kv_tok, sess.is_mmapped() ? "yes" : "no");
    for (int i = 0; i < sess.num_inputs(); ++i) {
        auto ti = sess.input_info(i);
        std::printf("  Input[%d] %s (%s, %zu B)\n", i, ti.name.c_str(), dtype_label(ti.dtype).c_str(), ti.nbytes);
    }
    for (int o = 0; o < sess.num_outputs(); ++o) {
        auto ti = sess.output_info(o);
        std::printf("  Output[%d] %s (%s, %zu B)\n", o, ti.name.c_str(), dtype_label(ti.dtype).c_str(), ti.nbytes);
    }
    return 0;
}

static int cmd_run(int argc, char** argv) {
    std::string plan_path;
    std::string backend = "./tensor_ops.so";
    int warmup = 1;
    int repeat = 5;
    bool as_json = false;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") as_json = true;
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if ((a == "--model" || a == "-m") && i + 1 < argc) plan_path = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if ((a == "--repeat" || a == "--iters") && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if (plan_path.empty() && !a.empty() && a[0] != '-') plan_path = a;
    }
    if (plan_path.empty()) {
        std::fprintf(stderr, "Usage: orinflow run <model.otplan> [--backend path] [--warmup W] [--repeat R] [--json]\n");
        return 2;
    }
    orinflow::Session sess(plan_path, backend);
    int nin = sess.num_inputs();
    int nout = sess.num_outputs();
    std::vector<std::vector<uint8_t>> in_storage(static_cast<size_t>(nin));
    std::vector<std::vector<uint8_t>> out_storage(static_cast<size_t>(nout));
    std::vector<const void*> in_ptrs(static_cast<size_t>(nin), nullptr);
    std::vector<void*> out_ptrs(static_cast<size_t>(nout), nullptr);
    for (int i = 0; i < nin; ++i) {
        auto ti = sess.input_info(i);
        in_storage[static_cast<size_t>(i)].assign(ti.nbytes > 0 ? ti.nbytes : 8U, 0);
        in_ptrs[static_cast<size_t>(i)] = in_storage[static_cast<size_t>(i)].data();
    }
    for (int o = 0; o < nout; ++o) {
        auto ti = sess.output_info(o);
        out_storage[static_cast<size_t>(o)].assign(ti.nbytes > 0 ? ti.nbytes : 8U, 0);
        out_ptrs[static_cast<size_t>(o)] = out_storage[static_cast<size_t>(o)].data();
    }
    for (int w = 0; w < warmup; ++w) {
        sess.reset_state();
        sess.run(std::span<const void* const>(in_ptrs), std::span<void* const>(out_ptrs));
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
        sess.reset_state();
        sess.run(std::span<const void* const>(in_ptrs), std::span<void* const>(out_ptrs));
    }
    auto t1 = std::chrono::steady_clock::now();
    double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (repeat > 0 ? repeat : 1);
    if (as_json) {
        std::printf("{\"model\":\"%s\",\"repeat\":%d,\"avg_latency_ms\":%.4f,\"arena_bytes\":%zu}\n",
                    plan_path.c_str(), repeat, avg_ms, sess.arena_bytes());
    } else {
        std::printf("Executed %s (%d runs): avg %.4f ms\n", plan_path.c_str(), repeat, avg_ms);
    }
    return 0;
}

static int cmd_bench(int argc, char** argv) {
    std::string plan_path;
    std::string backend = "./tensor_ops.so";
    int prefill_len = 8;
    int decode_len = 8;
    int warmup = 1;
    int repeat = 3;
    bool as_json = false;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") as_json = true;
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if ((a == "--model" || a == "-m") && i + 1 < argc) plan_path = argv[++i];
        else if (a == "--prefill-len" && i + 1 < argc) prefill_len = std::atoi(argv[++i]);
        else if (a == "--decode-len" && i + 1 < argc) decode_len = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if (plan_path.empty() && !a.empty() && a[0] != '-') plan_path = a;
    }
    if (plan_path.empty()) {
        std::fprintf(stderr, "Usage: orinflow bench <llm.otplan> [--prefill-len P] [--decode-len D] [--json]\n");
        return 2;
    }
    orinflow::Session sess(plan_path, backend);
    auto in0 = sess.input_info(0);
    if (in0.dtype != 11) {
        return cmd_run(argc, argv);
    }
    std::vector<int64_t> pre_ids(static_cast<size_t>(prefill_len), 1);
    for (int i = 0; i < prefill_len; ++i) pre_ids[static_cast<size_t>(i)] = (i % 31) + 1;
    int64_t dec_tok = 2;

    auto run_once = [&](double& ttft_ms, double& dec_ms) {
        sess.reset_state();
        auto t0 = std::chrono::steady_clock::now();
        sess.run_dynamic_allocated({pre_ids.data()}, {{1, prefill_len}});
        auto t1 = std::chrono::steady_clock::now();
        for (int d = 0; d < decode_len; ++d) {
            sess.run_dynamic_allocated({&dec_tok}, {{1, 1}});
        }
        auto t2 = std::chrono::steady_clock::now();
        ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    };

    double dummy1 = 0.0, dummy2 = 0.0;
    for (int w = 0; w < warmup; ++w) run_once(dummy1, dummy2);

    double sum_ttft = 0.0, sum_dec = 0.0;
    for (int r = 0; r < repeat; ++r) {
        double t_p = 0.0, t_d = 0.0;
        run_once(t_p, t_d);
        sum_ttft += t_p;
        sum_dec += t_d;
    }
    double avg_ttft = sum_ttft / (repeat > 0 ? repeat : 1);
    double avg_dec = sum_dec / (repeat > 0 ? repeat : 1);
    double tok_s = (avg_dec > 0.0 && decode_len > 0) ? (decode_len * 1000.0 / avg_dec) : 0.0;
    size_t kv_tok = sess.raw_api().kv_bytes_per_token ? sess.raw_api().kv_bytes_per_token(sess.raw_handle()) : 0;
    if (as_json) {
        std::printf(
            "{\"framework\":\"%s\",\"model\":\"%s\",\"prefill_len\":%d,\"decode_len\":%d,"
            "\"ttft_ms\":%.4f,\"decode_tok_per_sec\":%.2f,\"arena_bytes\":%zu,\"kv_bytes_per_token\":%zu}\n",
            ORINFLOW_NAME, plan_path.c_str(), prefill_len, decode_len, avg_ttft, tok_s, sess.arena_bytes(), kv_tok
        );
    } else {
        std::printf("OrinFlow Bench | TTFT: %.3f ms | Decode: %.2f tok/s | Arena: %zu B | KV/tok: %zu B\n",
                    avg_ttft, tok_s, sess.arena_bytes(), kv_tok);
    }
    return 0;
}

static std::vector<float> read_f32_blob(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open f32 file: " + path);
    size_t nb = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<float> buf(nb / sizeof(float), 0.0f);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
    return buf;
}

static int cmd_vision(int argc, char** argv) {
    if (argc < 1) {
        std::fprintf(stderr, "Usage: orinflow vision <dinov3|sam2> [options]\n");
        return 2;
    }
    std::string mode = argv[0];
    if (mode == "dinov3") {
        std::string model_path, img_path, hw_str, out_patch_path;
        std::string backend = "./tensor_ops.so";
        int patch_size = 16, num_regs = 4;
        bool normalize = true, enable_uma = false, as_json = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value after " + a);
                return argv[++i];
            };
            if (a == "--model" || a == "-m") model_path = nxt();
            else if (a == "--backend") backend = nxt();
            else if (a == "--image-f32") img_path = nxt();
            else if (a == "--image-hw") hw_str = nxt();
            else if (a == "--patch-size") patch_size = std::stoi(nxt());
            else if (a == "--num-registers") num_regs = std::stoi(nxt());
            else if (a == "--raw-normalized") normalize = false;
            else if (a == "--uma") enable_uma = true;
            else if (a == "--out-patch-f32") out_patch_path = nxt();
            else if (a == "--json") as_json = true;
            else throw std::invalid_argument("Unknown dinov3 argument: " + a);
        }
        if (model_path.empty() || img_path.empty() || hw_str.empty()) {
            std::fprintf(stderr, "Usage: orinflow vision dinov3 --model FILE.otplan --image-f32 IMG.f32 --image-hw H,W [--json]\n");
            return 2;
        }
        size_t cm = hw_str.find(',');
        if (cm == std::string::npos) throw std::invalid_argument("--image-hw expects H,W");
        int in_h = std::stoi(hw_str.substr(0, cm));
        int in_w = std::stoi(hw_str.substr(cm + 1));
        auto img = read_f32_blob(img_path);
        orinflow::DinoV3Engine eng(model_path, backend, orinflow::DinoV3Config{patch_size, num_regs, 1024, enable_uma});
        auto feat = eng.extract(std::span<const float>(img), in_h, in_w, normalize);
        if (!out_patch_path.empty()) {
            std::ofstream ofs(out_patch_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(feat.patch_tokens.data()),
                      static_cast<std::streamsize>(feat.patch_tokens.size() * sizeof(float)));
        }
        double cls_l2 = 0.0;
        for (float v : feat.cls_token) cls_l2 += static_cast<double>(v) * static_cast<double>(v);
        cls_l2 = std::sqrt(cls_l2);
        if (as_json) {
            std::printf(
                "{\"task\":\"dinov3\",\"grid_h\":%d,\"grid_w\":%d,\"hidden_size\":%d,"
                "\"num_register_tokens\":%d,\"num_patch_tokens\":%d,\"cls_l2\":%.6f}\n",
                feat.grid_h, feat.grid_w, feat.hidden_size, feat.num_register_tokens,
                feat.grid_h * feat.grid_w, cls_l2
            );
        } else {
            std::printf("DINOv3 | grid=%dx%d | regs=%d | hidden=%d | cls_l2=%.4f\n",
                        feat.grid_h, feat.grid_w, feat.num_register_tokens, feat.hidden_size, cls_l2);
        }
        return 0;
    }
    if (mode == "sam2") {
        std::string bundle_dir, vid_path, thw_str, out_masks_path;
        std::string backend = "./tensor_ops.so";
        std::vector<orinflow::Sam2PointPrompt> pts;
        std::vector<orinflow::Sam2BoxPrompt> boxes;
        int max_recent = -1;
        bool normalize = true, enable_uma = false, as_json = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value after " + a);
                return argv[++i];
            };
            if (a == "--bundle-dir") bundle_dir = nxt();
            else if (a == "--backend") backend = nxt();
            else if (a == "--video-f32") vid_path = nxt();
            else if (a == "--frames") thw_str = nxt();
            else if (a == "--max-recent-mem") max_recent = std::stoi(nxt());
            else if (a == "--raw-normalized") normalize = false;
            else if (a == "--uma") enable_uma = true;
            else if (a == "--out-masks-u8") out_masks_path = nxt();
            else if (a == "--json") as_json = true;
            else if (a == "--point") {
                std::string s = nxt();
                size_t c1 = s.find(','), c2 = (c1 == std::string::npos) ? std::string::npos : s.find(',', c1 + 1);
                if (c2 == std::string::npos) throw std::invalid_argument("--point expects X,Y,LABEL");
                pts.push_back({std::stof(s.substr(0, c1)), std::stof(s.substr(c1 + 1, c2 - c1 - 1)), std::stoi(s.substr(c2 + 1))});
            } else if (a == "--box") {
                std::string s = nxt();
                size_t c1 = s.find(','), c2 = (c1 == std::string::npos) ? std::string::npos : s.find(',', c1 + 1);
                size_t c3 = (c2 == std::string::npos) ? std::string::npos : s.find(',', c2 + 1);
                if (c3 == std::string::npos) throw std::invalid_argument("--box expects X0,Y0,X1,Y1");
                boxes.push_back({
                    std::stof(s.substr(0, c1)),
                    std::stof(s.substr(c1 + 1, c2 - c1 - 1)),
                    std::stof(s.substr(c2 + 1, c3 - c2 - 1)),
                    std::stof(s.substr(c3 + 1))
                });
            } else {
                throw std::invalid_argument("Unknown sam2 argument: " + a);
            }
        }
        if (bundle_dir.empty() || vid_path.empty() || thw_str.empty()) {
            std::fprintf(stderr, "Usage: orinflow vision sam2 --bundle-dir DIR --video-f32 VID.f32 --frames T,H,W [--point X,Y,L] [--json]\n");
            return 2;
        }
        size_t c1 = thw_str.find(','), c2 = (c1 == std::string::npos) ? std::string::npos : thw_str.find(',', c1 + 1);
        if (c2 == std::string::npos) throw std::invalid_argument("--frames expects T,H,W");
        int T = std::stoi(thw_str.substr(0, c1));
        int H = std::stoi(thw_str.substr(c1 + 1, c2 - c1 - 1));
        int W = std::stoi(thw_str.substr(c2 + 1));
        auto vid = read_f32_blob(vid_path);
        size_t fsz = 3ULL * static_cast<size_t>(H) * static_cast<size_t>(W);
        if (T <= 0 || vid.size() < static_cast<size_t>(T) * fsz) {
            throw std::invalid_argument("Video f32 buffer smaller than T*3*H*W");
        }
        orinflow::Sam2VideoEngine eng(bundle_dir, backend, enable_uma, max_recent);
        std::ofstream mofs;
        if (!out_masks_path.empty()) mofs.open(out_masks_path, std::ios::binary);
        orinflow::Sam2FrameResult last_res{};
        size_t total_fg = 0;
        for (int t = 0; t < T; ++t) {
            std::span<const float> fspan(vid.data() + static_cast<size_t>(t) * fsz, fsz);
            if (t == 0) {
                last_res = eng.step_frame(fspan, H, W, std::span<const orinflow::Sam2PointPrompt>(pts),
                                          std::span<const orinflow::Sam2BoxPrompt>(boxes), normalize);
            } else {
                last_res = eng.step_frame(fspan, H, W, {}, {}, normalize);
            }
            for (uint8_t b : last_res.binary_mask) total_fg += b;
            if (mofs.is_open()) {
                mofs.write(reinterpret_cast<const char*>(last_res.binary_mask.data()),
                           static_cast<std::streamsize>(last_res.binary_mask.size()));
            }
        }
        if (as_json) {
            std::printf(
                "{\"task\":\"sam2\",\"frames\":%d,\"stored_frames\":%d,\"stored_obj_ptrs\":%d,"
                "\"last_mem_kv_tokens\":%d,\"last_best_iou\":%.6f,\"total_fg_pixels\":%zu}\n",
                T, last_res.stored_frames, last_res.stored_obj_ptrs,
                last_res.memory_kv_tokens, last_res.best_iou, total_fg
            );
        } else {
            std::printf("SAM2 | frames=%d | stored_mem=%d | last_iou=%.4f | fg_px=%zu\n",
                        T, last_res.stored_frames, last_res.best_iou, total_fg);
        }
        return 0;
    }
    throw std::invalid_argument("Unsupported vision task: " + mode);
}


static int cmd_uma(int argc, char** argv) {
    std::string backend = "./tensor_ops.so";
    double budget_mb = 0.0;
    int duration_ms = 0;
    int interval_ms = 5;
    bool as_json = false;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") as_json = true;
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--budget-mb" && i + 1 < argc) budget_mb = std::stod(argv[++i]);
        else if (a == "--duration-ms" && i + 1 < argc) duration_ms = std::stoi(argv[++i]);
        else if (a == "--interval-ms" && i + 1 < argc) interval_ms = std::stoi(argv[++i]);
    }
    uint64_t budget_b = budget_mb > 0.0 ? static_cast<uint64_t>(budget_mb * 1024.0 * 1024.0) : 0ULL;
    orinflow::UmaWatermarkMonitor mon(backend, budget_b, interval_ms);
    if (duration_ms > 0) {
        mon.start_background();
        std::this_thread::sleep_for(std::chrono::milliseconds(duration_ms));
        mon.stop();
    } else {
        mon.sample_now("snapshot");
    }
    auto pk = mon.peak_snapshot();
    if (as_json) {
        std::printf(
            "{\"framework\":\"%s\",\"is_tegra_orin\":%s,\"is_integrated_uma\":%s,\"l4t_major\":%d,\"l4t_rev_x10\":%d,"
            "\"sys_mem_total_bytes\":%llu,\"sys_mem_available_bytes\":%llu,\"sys_cma_free_bytes\":%llu,"
            "\"proc_rss_bytes\":%llu,\"proc_rss_anon_bytes\":%llu,\"proc_rss_file_bytes\":%llu,"
            "\"runtime_active_resident_bytes\":%llu,\"runtime_peak_resident_bytes\":%llu,\"runtime_parked_mmap_bytes\":%llu,"
            "\"device_alloc_peak_bytes\":%llu,\"uma_mapped_peak_bytes\":%llu,\"uma_zero_copy_hits\":%llu,"
            "\"gpu_freq_mhz\":%d,\"soc_temp_celsius\":%.2f,\"vdd_in_power_watts\":%.3f,"
            "\"pressure\":\"%s\",\"budget_utilization\":%.6f,\"samples\":%zu}\n",
            ORINFLOW_NAME,
            pk.is_tegra_orin ? "true" : "false",
            pk.is_integrated_uma ? "true" : "false",
            pk.l4t_major,
            pk.l4t_rev_x10,
            static_cast<unsigned long long>(pk.sys_mem_total_bytes),
            static_cast<unsigned long long>(pk.sys_mem_available_bytes),
            static_cast<unsigned long long>(pk.sys_cma_free_bytes),
            static_cast<unsigned long long>(pk.proc_rss_bytes),
            static_cast<unsigned long long>(pk.proc_rss_anon_bytes),
            static_cast<unsigned long long>(pk.proc_rss_file_bytes),
            static_cast<unsigned long long>(pk.runtime_active_resident_bytes),
            static_cast<unsigned long long>(pk.runtime_peak_resident_bytes),
            static_cast<unsigned long long>(pk.runtime_parked_mmap_bytes),
            static_cast<unsigned long long>(pk.device_alloc_peak_bytes),
            static_cast<unsigned long long>(pk.uma_mapped_peak_bytes),
            static_cast<unsigned long long>(pk.uma_zero_copy_hits),
            pk.gpu_freq_mhz,
            pk.soc_temp_celsius(),
            pk.vdd_in_power_watts(),
            ot::uma_pressure_name(pk.pressure),
            pk.budget_utilization,
            mon.timeline().size()
        );
    } else {
        std::printf(
            "OrinFlow UMA | tegra=%s | L4T=R%d.%d | RSS=%.2f MB (anon=%.2f MB, mmap=%.2f MB) | "
            "RuntimePeak=%.2f MB | Parked=%.2f MB | GPU=%d MHz | Temp=%.1f C | Power=%.2f W | Pressure=%s\n",
            pk.is_tegra_orin ? "yes" : "no",
            pk.l4t_major, pk.l4t_rev_x10,
            static_cast<double>(pk.proc_rss_bytes) / (1024.0 * 1024.0),
            static_cast<double>(pk.proc_rss_anon_bytes) / (1024.0 * 1024.0),
            static_cast<double>(pk.proc_rss_file_bytes) / (1024.0 * 1024.0),
            static_cast<double>(pk.runtime_peak_resident_bytes) / (1024.0 * 1024.0),
            static_cast<double>(pk.runtime_parked_mmap_bytes) / (1024.0 * 1024.0),
            pk.gpu_freq_mhz,
            pk.soc_temp_celsius(),
            pk.vdd_in_power_watts(),
            ot::uma_pressure_name(pk.pressure)
        );
    }
    return 0;
}

static int cmd_profile(int argc, char** argv) {
    std::string backend = "./tensor_ops.so";
    std::string single_plan, qvl_bundle, dino_plan, sam2_bundle, trace_out;
    double budget_mb = 0.0;
    float keep_ratio = 0.5f;
    int max_new_tokens = 6;
    int spec_k = 2;
    int img_h = 64, img_w = 64;
    int warmup = 1, repeat = 3;
    bool verify_lossless = false;
    bool as_json = false;

    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value after " + a);
            return argv[++i];
        };
        if (a == "--json") as_json = true;
        else if (a == "--verify-lossless") verify_lossless = true;
        else if (a == "--backend") backend = nxt();
        else if (a == "--model" || a == "-m") single_plan = nxt();
        else if (a == "--qwen-vl-bundle") qvl_bundle = nxt();
        else if (a == "--dinov3-plan") dino_plan = nxt();
        else if (a == "--sam2-bundle") sam2_bundle = nxt();
        else if (a == "--chrome-trace") trace_out = nxt();
        else if (a == "--uma-budget-mb") budget_mb = std::stod(nxt());
        else if (a == "--visual-keep-ratio") keep_ratio = std::stof(nxt());
        else if (a == "--max-new-tokens") max_new_tokens = std::stoi(nxt());
        else if (a == "--spec-k") spec_k = std::stoi(nxt());
        else if (a == "--warmup") warmup = std::stoi(nxt());
        else if (a == "--repeat") repeat = std::stoi(nxt());
        else if (a == "--image-hw") {
            std::string s = nxt();
            size_t cm = s.find(',');
            if (cm == std::string::npos) throw std::invalid_argument("--image-hw expects H,W");
            img_h = std::stoi(s.substr(0, cm));
            img_w = std::stoi(s.substr(cm + 1));
        } else if (single_plan.empty() && qvl_bundle.empty() && !a.empty() && a[0] != '-') {
            single_plan = a;
        }
    }

    uint64_t budget_b = budget_mb > 0.0 ? static_cast<uint64_t>(budget_mb * 1024.0 * 1024.0) : 0ULL;
    orinflow::MultimodalChainProfiler prof(backend, budget_b, 5);

    if (!qvl_bundle.empty()) {
        prof.start_session(true);
        orinflow::QwenVLHybridMTPConfig qcfg{};
        qcfg.visual_keep_ratio = keep_ratio;
        qcfg.spec_k = spec_k;
        qcfg.auto_hibernate_vision = true;

        orinflow::ModelPool pool(orinflow::ModelPoolConfig{
            .uma_budget_bytes = static_cast<size_t>(budget_b),
            .strict_exclusive = true,
            .eviction_mode = orinflow::EvictionMode::ParkMmap
        });
        pool.register_qwen_vl_hybrid_mtp(
            "qwen_vl_hybrid",
            qvl_bundle + "/model.otplan",
            qvl_bundle + "/vision.otplan",
            qvl_bundle + "/embed_tokens.bin",
            qvl_bundle + "/mtp.otplan",
            backend,
            qcfg
        );
        if (!dino_plan.empty()) {
            pool.register_dinov3("dinov3", dino_plan, backend, orinflow::DinoV3Config{.patch_size = 16, .num_register_tokens = 4});
        }
        if (!sam2_bundle.empty()) {
            pool.register_sam2("sam2", sam2_bundle, backend, false, 4);
        }

        std::vector<float> img_chw(static_cast<size_t>(3 * img_h * img_w), 0.35f);
        for (size_t k = 0; k < img_chw.size(); ++k) img_chw[k] = static_cast<float>((k * 17U) % 251U) / 255.0f;
        std::vector<int32_t> prompt = {10, 248053, 248056, 248054, 12, 13};
        orinflow::QwenVLMediaInput mi{std::span<const float>(img_chw), 1, 3, img_h, img_w, false, true, img_h, img_w};
        std::vector<orinflow::QwenVLMediaInput> medias = {mi};

        orinflow::QwenVLHybridMTPStats qstats{};
        std::vector<int32_t> mtp_ids;
        bool lossless_ok = true;

        prof.run_stage("qwen_vl_hybrid_mtp_e2e", "multimodal", [&]() {
            auto lease = pool.acquire_exclusive<orinflow::QwenVLHybridMTPEngine>("qwen_vl_hybrid");
            mtp_ids = lease->generate(
                prompt, medias, max_new_tokens,
                orinflow::SamplingParams{.top_k = 1, .temperature = 0.0f},
                &qstats, true
            );
            if (verify_lossless) {
                orinflow::QwenVLHybridMTPStats ar_st{};
                auto ar_ids = lease->generate(
                    prompt, medias, max_new_tokens,
                    orinflow::SamplingParams{.top_k = 1, .temperature = 0.0f},
                    &ar_st, false
                );
                lossless_ok = (mtp_ids == ar_ids);
            }
        });

        if (!dino_plan.empty()) {
            prof.run_stage("hotswap_dinov3", "vision_tc", [&]() {
                auto dlease = pool.acquire_exclusive<orinflow::DinoV3Engine>("dinov3");
                (void)dlease->extract(std::span<const float>(img_chw), img_h, img_w, true, img_h, img_w);
            });
        }
        if (!sam2_bundle.empty()) {
            prof.run_stage("hotswap_sam2_streaming", "vision_tc", [&]() {
                auto slease = pool.acquire_exclusive<orinflow::Sam2VideoEngine>("sam2");
                std::vector<orinflow::Sam2PointPrompt> pts = {{static_cast<float>(img_w / 2), static_cast<float>(img_h / 2), 1}};
                (void)slease->step_frame(std::span<const float>(img_chw), img_h, img_w, std::span<const orinflow::Sam2PointPrompt>(pts), {}, true);
            });
        }

        prof.stop_session();
        if (!trace_out.empty()) prof.write_chrome_trace_json(trace_out);
        auto hotspots = prof.collect_op_hotspots();
        auto pk = prof.uma_monitor().peak_snapshot();
        auto psnap = pool.snapshot();

        if (as_json) {
            std::printf(
                "{\"framework\":\"%s\",\"mode\":\"multimodal_chain\",\"prefill_ms\":%.4f,\"decode_ms\":%.4f,"
                "\"generated_tokens\":%d,\"vision_hibernated\":%s,\"vision_resident_bytes_decode\":%zu,"
                "\"lossless_mtp_verified\":%s,\"pool_hot_swaps\":%llu,\"pool_peak_resident_bytes\":%zu,"
                "\"uma_peak_resident_bytes\":%llu,\"uma_pressure\":\"%s\",\"op_hotspot_count\":%zu}\n",
                ORINFLOW_NAME, qstats.prefill_ms, qstats.decode_ms, qstats.generated_tokens,
                qstats.vision_hibernated ? "true" : "false", qstats.vision_resident_bytes_decode,
                lossless_ok ? "true" : "false",
                static_cast<unsigned long long>(psnap.hot_swap_count), psnap.peak_resident_bytes,
                static_cast<unsigned long long>(pk.runtime_peak_resident_bytes),
                ot::uma_pressure_name(pk.pressure), hotspots.size()
            );
        } else {
            std::printf(
                "OrinFlow Multimodal Profile | Prefill=%.2f ms | Decode=%.2f ms | Tokens=%d | HotSwaps=%llu | OpKinds=%zu | Lossless=%s\n",
                qstats.prefill_ms, qstats.decode_ms, qstats.generated_tokens,
                static_cast<unsigned long long>(psnap.hot_swap_count), hotspots.size(),
                lossless_ok ? "yes" : "no"
            );
        }
        return lossless_ok ? 0 : 1;
    }

    if (single_plan.empty()) {
        std::fprintf(stderr, "Usage: orinflow profile (<model.otplan> | --qwen-vl-bundle DIR [--dinov3-plan FILE] [--sam2-bundle DIR]) [--chrome-trace OUT.json] [--json]\n");
        return 2;
    }

    orinflow::Session sess(single_plan, backend);
    int nin = sess.num_inputs(), nout = sess.num_outputs();
    std::vector<std::vector<uint8_t>> ins(static_cast<size_t>(nin)), outs(static_cast<size_t>(nout));
    std::vector<const void*> in_p(static_cast<size_t>(nin), nullptr);
    std::vector<void*> out_p(static_cast<size_t>(nout), nullptr);
    for (int i = 0; i < nin; ++i) {
        auto ti = sess.input_info(i);
        ins[static_cast<size_t>(i)].assign(ti.nbytes > 0 ? ti.nbytes : 8U, 0);
        in_p[static_cast<size_t>(i)] = ins[static_cast<size_t>(i)].data();
    }
    for (int o = 0; o < nout; ++o) {
        auto ti = sess.output_info(o);
        outs[static_cast<size_t>(o)].assign(ti.nbytes > 0 ? ti.nbytes : 8U, 0);
        out_p[static_cast<size_t>(o)] = outs[static_cast<size_t>(o)].data();
    }
    for (int w = 0; w < warmup; ++w) {
        sess.reset_state();
        sess.run(std::span<const void* const>(in_p), std::span<void* const>(out_p));
    }
    prof.start_session(true);
    prof.run_stage("single_plan_exec", "otplan", [&]() {
        for (int r = 0; r < repeat; ++r) {
            sess.reset_state();
            sess.run(std::span<const void* const>(in_p), std::span<void* const>(out_p));
        }
    });
    prof.stop_session();
    if (!trace_out.empty()) prof.write_chrome_trace_json(trace_out);
    auto hotspots = prof.collect_op_hotspots();
    auto pk = prof.uma_monitor().peak_snapshot();
    double total_ms = prof.stage_spans().empty() ? 0.0 : (prof.stage_spans()[0].duration_us / 1000.0);
    if (as_json) {
        std::printf(
            "{\"framework\":\"%s\",\"mode\":\"single_plan\",\"model\":\"%s\",\"repeat\":%d,\"avg_latency_ms\":%.4f,"
            "\"op_hotspot_count\":%zu,\"top_op\":\"%s\",\"uma_peak_resident_bytes\":%llu}\n",
            ORINFLOW_NAME, single_plan.c_str(), repeat, total_ms / (repeat > 0 ? repeat : 1),
            hotspots.size(), hotspots.empty() ? "none" : hotspots[0].name.c_str(),
            static_cast<unsigned long long>(pk.runtime_peak_resident_bytes)
        );
    } else {
        std::printf("OrinFlow Profile (%s): avg %.3f ms, %zu active op kinds\n",
                    single_plan.c_str(), total_ms / (repeat > 0 ? repeat : 1), hotspots.size());
    }
    return 0;
}

}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: orinflow <version|inspect|run|bench|chat|serve|vision|uma|profile> [options]\n");
        return 2;
    }
    std::string sub = argv[1];
    try {
        if (sub == "version" || sub == "--version" || sub == "-V") {
            return cmd_version(argc - 2, argv + 2);
        }
        if (sub == "inspect") {
            return cmd_inspect(argc - 2, argv + 2);
        }
        if (sub == "run") {
            return cmd_run(argc - 2, argv + 2);
        }
        if (sub == "bench") {
            return cmd_bench(argc - 2, argv + 2);
        }
        if (sub == "vision") {
            return cmd_vision(argc - 2, argv + 2);
        }
        if (sub == "uma") {
            return cmd_uma(argc - 2, argv + 2);
        }
        if (sub == "profile") {
            return cmd_profile(argc - 2, argv + 2);
        }
        if (sub == "chat") {
            std::vector<char*> sub_argv;
            sub_argv.push_back(argv[0]);
            for (int i = 2; i < argc; ++i) sub_argv.push_back(argv[i]);
            return orinflow_chat_main(static_cast<int>(sub_argv.size()), sub_argv.data());
        }
        if (sub == "serve") {
            std::vector<char*> sub_argv;
            sub_argv.push_back(argv[0]);
            for (int i = 2; i < argc; ++i) sub_argv.push_back(argv[i]);
            return orinflow_serve_main(static_cast<int>(sub_argv.size()), sub_argv.data());
        }
        std::fprintf(stderr, "Unknown subcommand: %s\n", sub.c_str());
        return 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 1;
    }
}
