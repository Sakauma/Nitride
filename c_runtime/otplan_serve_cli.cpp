#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <semaphore>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "otplan_model_pool.hpp"

namespace ot_serve_detail {

namespace fs = std::filesystem;

static ot::ChatTemplateKind parse_serve_template(std::string_view name) {
    if (name == "auto") return ot::ChatTemplateKind::Auto;
    if (name == "chatml" || name == "qwen2") return ot::ChatTemplateKind::ChatML;
    if (name == "llama3") return ot::ChatTemplateKind::Llama3;
    if (name == "raw") return ot::ChatTemplateKind::Raw;
    throw std::invalid_argument("Unsupported --template value: " + std::string(name));
}

static std::string to_lower_ascii(std::string_view sv) {
    std::string s(sv);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

static std::string trim_ascii(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return std::string(s.substr(a, b - a));
}

static std::vector<std::string> split_csv(std::string_view sv) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= sv.size()) {
        size_t comma = sv.find(',', start);
        if (comma == std::string_view::npos) {
            parts.push_back(trim_ascii(sv.substr(start)));
            break;
        }
        parts.push_back(trim_ascii(sv.substr(start, comma - start)));
        start = comma + 1;
    }
    return parts;
}

static std::pair<std::string, std::vector<std::string>> parse_id_spec(const std::string& raw, const char* flag_name) {
    size_t eq = raw.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= raw.size()) {
        throw std::invalid_argument(std::string(flag_name) + " expects id=fields...");
    }
    std::string id = trim_ascii(std::string_view(raw).substr(0, eq));
    auto fields = split_csv(std::string_view(raw).substr(eq + 1));
    return {id, fields};
}

static std::vector<float> load_f32_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::invalid_argument("Failed to open float32 file: " + path);
    std::streamsize nb = ifs.tellg();
    if (nb <= 0 || (static_cast<size_t>(nb) % sizeof(float)) != 0) {
        throw std::invalid_argument("Invalid float32 binary file byte length: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<float> out(static_cast<size_t>(nb) / sizeof(float), 0.0f);
    ifs.read(reinterpret_cast<char*>(out.data()), nb);
    return out;
}

static std::vector<float> extract_float_array(const ot::JsonConstraint::JVal& arr_v, const char* field_name) {
    using JVal = ot::JsonConstraint::JVal;
    if (arr_v.type != JVal::Arr || arr_v.arr.empty()) {
        throw std::invalid_argument(std::string(field_name) + " must be a non-empty float array");
    }
    std::vector<float> out;
    out.reserve(arr_v.arr.size());
    for (const auto& el : arr_v.arr) {
        if (el.type != JVal::Num) {
            throw std::invalid_argument(std::string(field_name) + " elements must be numeric");
        }
        out.push_back(static_cast<float>(el.n_val));
    }
    return out;
}

static bool send_all_bytes(int fd, std::span<const char> buf) {
    size_t off = 0;
    while (off < buf.size()) {
        ssize_t n = ::send(fd, buf.data() + off, buf.size() - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

static bool send_str(int fd, std::string_view s) {
    return send_all_bytes(fd, std::span<const char>(s.data(), s.size()));
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool valid = false;
};

static HttpRequest read_http_request(int fd) {
    HttpRequest req;
    std::string raw;
    char tmp[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return req;
        raw.append(tmp, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > (64U << 20)) return req;
    }

    std::string hdr_block = raw.substr(0, header_end);
    size_t body_start = header_end + 4;
    std::istringstream iss(hdr_block);
    std::string req_line;
    if (!std::getline(iss, req_line)) return req;
    req_line = trim_ascii(req_line);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return req;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return req;
    req.method = req_line.substr(0, sp1);
    req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);

    size_t content_len = 0;
    std::string line;
    while (std::getline(iss, line)) {
        line = trim_ascii(line);
        if (line.empty()) continue;
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = to_lower_ascii(trim_ascii(std::string_view(line).substr(0, colon)));
        std::string val = trim_ascii(std::string_view(line).substr(colon + 1));
        if (key == "content-length") {
            content_len = static_cast<size_t>(std::stoull(val));
        }
    }

    while (raw.size() - body_start < content_len) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        raw.append(tmp, static_cast<size_t>(n));
    }
    if (raw.size() - body_start < content_len) return req;
    req.body = raw.substr(body_start, content_len);
    req.valid = true;
    return req;
}

static void send_json_response(int fd, int status_code, const char* status_text, std::string_view json_body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n"
        << "Content-Length: " << json_body.size() << "\r\n\r\n"
        << json_body;
    send_str(fd, oss.str());
}

static std::string serialize_pool_snapshot(const ot::PoolSnapshot& snap) {
    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\"uma_budget_bytes\":" << snap.uma_budget_bytes
       << ",\"strict_exclusive\":" << (snap.strict_exclusive ? "true" : "false")
       << ",\"eviction_mode\":\"" << ot::eviction_mode_name(snap.eviction_mode) << "\""
       << ",\"active_resident_bytes\":" << snap.active_resident_bytes
       << ",\"peak_resident_bytes\":" << snap.peak_resident_bytes
       << ",\"hot_swap_count\":" << snap.hot_swap_count
       << ",\"park_evictions\":" << snap.park_evictions
       << ",\"cold_evictions\":" << snap.cold_evictions
       << ",\"last_swap_ms\":" << snap.last_swap_ms
       << ",\"active_workload\":" << ot::JsonConstraint::encode_json_string_literal(snap.active_workload_id)
       << ",\"workloads\":[";
    for (size_t i = 0; i < snap.workloads.size(); ++i) {
        const auto& w = snap.workloads[i];
        if (i > 0) js << ",";
        js << "{\"id\":" << ot::JsonConstraint::encode_json_string_literal(w.id)
           << ",\"kind\":\"" << ot::workload_kind_name(w.kind) << "\""
           << ",\"residency\":\"" << ot::residency_name(w.residency) << "\""
           << ",\"active_leases\":" << w.active_leases
           << ",\"exclusive_held\":" << (w.exclusive_held ? "true" : "false")
           << ",\"footprint_bytes\":" << w.footprint_bytes
           << ",\"resident_bytes\":" << w.resident_bytes
           << ",\"load_count\":" << w.load_count
           << ",\"wake_count\":" << w.wake_count
           << ",\"park_count\":" << w.park_count
           << ",\"unload_count\":" << w.unload_count
           << ",\"last_wake_ms\":" << w.last_wake_ms << "}";
    }
    js << "]}";
    return js.str();
}

static std::string map_finish_reason(std::string_view r, bool has_tools) {
    if (has_tools && (r == "stop_token" || r == "grammar_complete")) return "tool_calls";
    if (r == "stop_token" || r == "grammar_complete") return "stop";
    return "length";
}

struct ParsedMediaBlob {
    std::vector<float> data;
    int T = 1;
    int C = 3;
    int H = 0;
    int W = 0;
    bool is_video = false;
    bool normalize = false;
    int target_h = 0;
    int target_w = 0;
};

static std::string extract_content_and_media(
    const ot::JsonConstraint::JVal& content_v,
    std::vector<ParsedMediaBlob>& out_media
) {
    using JVal = ot::JsonConstraint::JVal;
    if (content_v.type == JVal::Str) return content_v.s_val;
    if (content_v.type == JVal::Arr) {
        std::string joined;
        for (const auto& part : content_v.arr) {
            if (part.type == JVal::Obj) {
                const JVal* ptype = part.find("type");
                std::string tstr = (ptype && ptype->type == JVal::Str) ? ptype->s_val : "";
                if (tstr == "image_f32" || tstr == "video_f32") {
                    ParsedMediaBlob mb;
                    mb.is_video = (tstr == "video_f32");
                    if (const JVal* pv = part.find("path")) {
                        if (pv->type == JVal::Str && !pv->s_val.empty()) mb.data = load_f32_file(pv->s_val);
                    } else if (const JVal* pxv = part.find("pixels")) {
                        mb.data = extract_float_array(*pxv, "pixels");
                    }
                    if (const JVal* fv = part.find("frames")) {
                        if (fv->type == JVal::Num) mb.T = static_cast<int>(fv->n_val);
                    }
                    if (const JVal* hv = part.find("height")) {
                        if (hv->type == JVal::Num) mb.H = static_cast<int>(hv->n_val);
                    }
                    if (const JVal* wv = part.find("width")) {
                        if (wv->type == JVal::Num) mb.W = static_cast<int>(wv->n_val);
                    }
                    if (const JVal* nv = part.find("normalize")) {
                        if (nv->type == JVal::Bool) mb.normalize = nv->b_val;
                    }
                    out_media.push_back(std::move(mb));
                } else {
                    const JVal* tv = part.find("text");
                    if (tv && tv->type == JVal::Str) joined += tv->s_val;
                }
            } else if (part.type == JVal::Str) {
                joined += part.s_val;
            }
        }
        return joined;
    }
    return "";
}

static std::string build_openai_tools_schema_str(
    const ot::JsonConstraint::JVal& tools_arr,
    const ot::JsonConstraint::JVal* tool_choice
) {
    using JVal = ot::JsonConstraint::JVal;
    if (tools_arr.type != JVal::Arr || tools_arr.arr.empty()) {
        throw std::invalid_argument("tools must be a non-empty array");
    }
    std::string forced_name;
    if (tool_choice && tool_choice->type == JVal::Obj) {
        if (const JVal* fn = tool_choice->find("function")) {
            if (fn->type == JVal::Obj) {
                if (const JVal* nv = fn->find("name")) {
                    if (nv->type == JVal::Str) forced_name = nv->s_val;
                }
            }
        }
    }
    std::vector<std::string> names;
    const JVal* selected_params = nullptr;
    for (const auto& t : tools_arr.arr) {
        if (t.type != JVal::Obj) continue;
        const JVal* fn = t.find("function");
        if (!fn || fn->type != JVal::Obj) continue;
        const JVal* nv = fn->find("name");
        if (!nv || nv->type != JVal::Str || nv->s_val.empty()) continue;
        if (!forced_name.empty() && nv->s_val != forced_name) continue;
        names.push_back(nv->s_val);
        if (!selected_params) selected_params = fn->find("parameters");
    }
    if (names.empty()) throw std::invalid_argument("No valid function in tools");
    std::string name_schema;
    if (names.size() == 1) {
        name_schema = "{\"const\":" + ot::JsonConstraint::encode_json_string_literal(names[0]) + "}";
    } else {
        name_schema = "{\"enum\":[";
        for (size_t i = 0; i < names.size(); ++i) {
            if (i > 0) name_schema.push_back(',');
            name_schema += ot::JsonConstraint::encode_json_string_literal(names[i]);
        }
        name_schema += "]}";
        selected_params = nullptr;
    }
    std::string arg_schema = (selected_params && selected_params->type == JVal::Obj)
        ? ot::JsonConstraint::dump_json_value(*selected_params)
        : "{\"type\":\"object\"}";
    return "{\"type\":\"object\",\"properties\":{\"name\":" + name_schema +
           ",\"arguments\":" + arg_schema +
           "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}";
}

static std::string format_qwen_vl_prompt(const std::vector<ot::ChatMessage>& msgs) {
    if (msgs.size() == 1 && msgs[0].role == "user") {
        return msgs[0].content;
    }
    std::string out;
    for (const auto& m : msgs) {
        if (!out.empty()) out.push_back('\n');
        out += m.role + ": " + m.content;
    }
    return out;
}

static bool probe_backend_is_cuda(const std::string& backend_path) {
    OTPlanBackend api{};
    if (otplan_backend_open(&api, backend_path.c_str()) != 0) {
        bool is_cu = (api.is_cuda != 0);
        otplan_backend_close(&api);
        return is_cu;
    }
    return false;
}

}

int orinflow_serve_main(int argc, char** argv) {
    using namespace ot_serve_detail;
    std::signal(SIGPIPE, SIG_IGN);

    std::string bundle_dir;
    std::string model_path;
    std::string tokenizer_path;
    std::string backend_path = "./tensor_ops.so";
    std::string model_id = "orinflow-edge-llm";
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string port_file;
    std::string template_str = "auto";
    std::string draft_model_path;
    std::string draft_backend_path;
    std::string mtp_model_path;
    bool enable_mtp_flag = false;
    bool disable_mtp_flag = false;
    int draft_k = 1;
    bool spec_k_explicit = false;
    int prefill_chunk = 256;
    int prefix_cache_block = 4;
    int prefix_cache_entries = 256;
    int max_batch = 8;
    int max_requests = 0;
    uint64_t seed = 20261216ULL;
    bool enable_uma = false;
    bool quiet = false;
    bool lazy_load = false;
    ot::ModelPoolConfig pool_cfg{};

    std::vector<std::pair<std::string, std::string>> lora_specs;
    std::vector<std::string> qwen_vl_specs;
    std::vector<std::string> dinov3_specs;
    std::vector<std::string> sam2_specs;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value after " + arg);
            return argv[++i];
        };
        if (arg == "--bundle-dir") bundle_dir = next_val();
        else if (arg == "--model") model_path = next_val();
        else if (arg == "--tokenizer") tokenizer_path = next_val();
        else if (arg == "--backend") backend_path = next_val();
        else if (arg == "--model-id") model_id = next_val();
        else if (arg == "--host") host = next_val();
        else if (arg == "--port") port = std::stoi(next_val());
        else if (arg == "--port-file") port_file = next_val();
        else if (arg == "--template") template_str = next_val();
        else if (arg == "--draft-model") draft_model_path = next_val();
        else if (arg == "--draft-backend") draft_backend_path = next_val();
        else if (arg == "--mtp-model") mtp_model_path = next_val();
        else if (arg == "--mtp") enable_mtp_flag = true;
        else if (arg == "--no-mtp") disable_mtp_flag = true;
        else if (arg == "--spec-k") { draft_k = std::stoi(next_val()); spec_k_explicit = true; }
        else if (arg == "--prefill-chunk") prefill_chunk = std::stoi(next_val());
        else if (arg == "--prefix-cache-block" || arg == "--page-size") prefix_cache_block = std::stoi(next_val());
        else if (arg == "--prefix-cache-entries" || arg == "--paged-blocks") prefix_cache_entries = std::stoi(next_val());
        else if (arg == "--max-batch") max_batch = std::stoi(next_val());
        else if (arg == "--lora") {
            std::string spec = next_val();
            size_t eq = spec.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
                throw std::invalid_argument("--lora expects alias=path.otlora");
            }
            lora_specs.emplace_back(spec.substr(0, eq), spec.substr(eq + 1));
        }
        else if (arg == "--uma-budget-bytes") pool_cfg.uma_budget_bytes = static_cast<size_t>(std::stoull(next_val()));
        else if (arg == "--uma-budget-mb") {
            double mb = std::stod(next_val());
            pool_cfg.uma_budget_bytes = static_cast<size_t>(mb * 1024.0 * 1024.0);
        }
        else if (arg == "--shared-budget") pool_cfg.strict_exclusive = false;
        else if (arg == "--cold-evict") pool_cfg.eviction_mode = ot::EvictionMode::ColdUnmap;
        else if (arg == "--no-prefetch") pool_cfg.prefetch_on_wake = false;
        else if (arg == "--lazy-load") lazy_load = true;
        else if (arg == "--qwen-vl-spec") qwen_vl_specs.push_back(next_val());
        else if (arg == "--dinov3-spec") dinov3_specs.push_back(next_val());
        else if (arg == "--sam2-spec") sam2_specs.push_back(next_val());
        else if (arg == "--max-requests") max_requests = std::stoi(next_val());
        else if (arg == "--seed") seed = static_cast<uint64_t>(std::stoull(next_val()));
        else if (arg == "--uma") enable_uma = true;
        else if (arg == "--quiet") quiet = true;
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }
    (void)draft_k;
    (void)draft_backend_path;

    if (!bundle_dir.empty()) {
        fs::path bd(bundle_dir);
        if (model_path.empty()) model_path = (bd / "model.otplan").string();
        if (tokenizer_path.empty()) tokenizer_path = (bd / "tokenizer.otbpe").string();
        fs::path cand_mtp = bd / "mtp.otplan";
        if (mtp_model_path.empty() && !disable_mtp_flag && !(spec_k_explicit && draft_k <= 0) && fs::exists(cand_mtp) && (enable_mtp_flag || !spec_k_explicit || draft_k > 0)) {
            mtp_model_path = cand_mtp.string();
        }
    }
    if (disable_mtp_flag || (spec_k_explicit && draft_k <= 0)) mtp_model_path.clear();

    bool has_primary_chat = (!model_path.empty() && !tokenizer_path.empty());
    if (!model_path.empty() != !tokenizer_path.empty()) {
        std::fprintf(stderr, "ERROR: --model and --tokenizer must be supplied together for ChatLLM\n");
        return 2;
    }
    if (!has_primary_chat && qwen_vl_specs.empty() && dinov3_specs.empty() && sam2_specs.empty()) {
        std::fprintf(
            stderr,
            "Usage: orinflow serve [--bundle-dir DIR | --model FILE.otplan --tokenizer FILE.otbpe] "
            "[--qwen-vl-spec id=llm.otplan,vis.otplan,embed.bin,tok.otbpe[,patch,tpatch,merge,keep_ratio,img_id,vid_id]] "
            "[--dinov3-spec id=dino.otplan[,patch_size,num_regs,max_side]] "
            "[--sam2-spec id=sam2_bundle_dir[,max_recent]] "
            "[--uma-budget-bytes N | --uma-budget-mb M] [--shared-budget] [--cold-evict] [--lazy-load] "
            "[--backend LIB.so] [--host 127.0.0.1] [--port 8080] [--port-file FILE]\n"
        );
        return 2;
    }

    try {
        ot::ModelPool pool(pool_cfg);
        ot::ChatTemplateKind tmpl = parse_serve_template(template_str);
        int eff_page = prefix_cache_block > 0 ? prefix_cache_block : 4;
        int eff_blocks = prefix_cache_entries > 4 ? prefix_cache_entries : 128;

        std::string default_chat_id;
        std::string default_qwen_vl_id;
        std::string default_dinov3_id;
        std::string default_sam2_id;
        std::unordered_map<std::string, std::string> lora_to_chat_id;

        if (has_primary_chat) {
            pool.register_chat_llm(
                model_id, model_path, tokenizer_path, backend_path, tmpl,
                max_batch, eff_page, eff_blocks, prefill_chunk, enable_uma, seed, lora_specs,
                mtp_model_path, draft_k > 0 ? draft_k : 1
            );
            default_chat_id = model_id;
            for (const auto& ls : lora_specs) {
                lora_to_chat_id[ls.first] = model_id;
            }
        }

        for (const auto& raw_spec : qwen_vl_specs) {
            auto [id, f] = parse_id_spec(raw_spec, "--qwen-vl-spec");
            if (f.size() < 4) {
                throw std::invalid_argument("--qwen-vl-spec requires at least id=llm.otplan,vis.otplan,embed.bin,tok.otbpe");
            }
            ot::QwenVLConfig qcfg{};
            qcfg.enable_uma = enable_uma;
            if (f.size() >= 5 && !f[4].empty()) qcfg.patch_size = std::stoi(f[4]);
            if (f.size() >= 6 && !f[5].empty()) qcfg.temporal_patch_size = std::stoi(f[5]);
            if (f.size() >= 7 && !f[6].empty()) qcfg.spatial_merge_size = std::stoi(f[6]);
            if (f.size() >= 8 && !f[7].empty()) qcfg.visual_keep_ratio = std::stof(f[7]);
            if (f.size() >= 9 && !f[8].empty()) qcfg.image_token_id = static_cast<int32_t>(std::stoi(f[8]));
            if (f.size() >= 10 && !f[9].empty()) qcfg.video_token_id = static_cast<int32_t>(std::stoi(f[9]));
            pool.register_qwen_vl(id, f[0], f[1], f[2], f[3], backend_path, qcfg);
            if (default_qwen_vl_id.empty()) default_qwen_vl_id = id;
        }

        for (const auto& raw_spec : dinov3_specs) {
            auto [id, f] = parse_id_spec(raw_spec, "--dinov3-spec");
            if (f.empty() || f[0].empty()) {
                throw std::invalid_argument("--dinov3-spec requires id=dino.otplan[,patch_size,num_regs,max_side]");
            }
            ot::DinoV3Config dcfg{};
            dcfg.enable_uma = enable_uma;
            if (f.size() >= 2 && !f[1].empty()) dcfg.patch_size = std::stoi(f[1]);
            if (f.size() >= 3 && !f[2].empty()) dcfg.num_register_tokens = std::stoi(f[2]);
            if (f.size() >= 4 && !f[3].empty()) dcfg.max_side = std::stoi(f[3]);
            pool.register_dinov3(id, f[0], backend_path, dcfg);
            if (default_dinov3_id.empty()) default_dinov3_id = id;
        }

        for (const auto& raw_spec : sam2_specs) {
            auto [id, f] = parse_id_spec(raw_spec, "--sam2-spec");
            if (f.empty() || f[0].empty()) {
                throw std::invalid_argument("--sam2-spec requires id=sam2_bundle_dir[,max_recent]");
            }
            int override_recent = -1;
            if (f.size() >= 2 && !f[1].empty()) override_recent = std::stoi(f[1]);
            pool.register_sam2(id, f[0], backend_path, enable_uma, override_recent);
            if (default_sam2_id.empty()) default_sam2_id = id;
        }

        bool is_cuda_backend = probe_backend_is_cuda(backend_path);
        std::string primary_display_id = !default_chat_id.empty()
            ? default_chat_id
            : (!default_qwen_vl_id.empty() ? default_qwen_vl_id
               : (!default_dinov3_id.empty() ? default_dinov3_id : default_sam2_id));

        if (!lazy_load && !primary_display_id.empty()) {
            pool.activate_idle(primary_display_id);
        }

        struct CachedChatTelemetry {
            bool kv_inplace = true;
            int max_batch_size = 8;
            int peak_concurrent_batch = 0;
            int radix_cached_blocks = 0;
            int radix_free_blocks = 0;
            uint64_t cow_forks = 0;
            uint64_t jump_forward_tokens = 0;
            uint64_t spec_accepted_tokens = 0;
            uint64_t spec_drafted_tokens = 0;
            uint64_t cancelled_requests = 0;
        };
        std::mutex telem_mtx;
        CachedChatTelemetry chat_telem{};
        chat_telem.max_batch_size = max_batch;
        chat_telem.radix_free_blocks = eff_blocks;

        auto refresh_chat_telemetry = [&]() -> int {
            int active_reqs = 0;
            if (!default_chat_id.empty()) {
                pool.inspect_if_active<ot::ContinuousBatchServerEngine>(
                    default_chat_id,
                    [&](const ot::ContinuousBatchServerEngine& eng) {
                        std::lock_guard<std::mutex> tlk(telem_mtx);
                        chat_telem.kv_inplace = eng.base_session().kv_inplace_active();
                        chat_telem.max_batch_size = eng.max_batch_size();
                        chat_telem.peak_concurrent_batch = std::max(chat_telem.peak_concurrent_batch, eng.peak_concurrent_batch());
                        chat_telem.radix_cached_blocks = eng.radix_manager().cached_radix_blocks();
                        chat_telem.radix_free_blocks = eng.radix_manager().free_block_count();
                        chat_telem.cow_forks = std::max(chat_telem.cow_forks, eng.radix_manager().cow_forks());
                        chat_telem.jump_forward_tokens = std::max(chat_telem.jump_forward_tokens, eng.total_jump_forward_tokens());
                        chat_telem.spec_accepted_tokens = std::max(chat_telem.spec_accepted_tokens, eng.total_spec_accepted_tokens());
                        chat_telem.spec_drafted_tokens = std::max(chat_telem.spec_drafted_tokens, eng.total_spec_drafted_tokens());
                        chat_telem.cancelled_requests = std::max(chat_telem.cancelled_requests, eng.total_cancelled_requests());
                        active_reqs = eng.active_requests_count();
                    }
                );
            }
            return active_reqs;
        };
        refresh_chat_telemetry();

        int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv_fd < 0) throw std::runtime_error("socket() failed");
        int reuse = 1;
        ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(srv_fd);
            throw std::runtime_error("Invalid IPv4 --host: " + host);
        }
        if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(srv_fd);
            throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
        }
        if (::listen(srv_fd, 64) != 0) {
            ::close(srv_fd);
            throw std::runtime_error("listen() failed");
        }

        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        ::getsockname(srv_fd, reinterpret_cast<sockaddr*>(&bound), &blen);
        int actual_port = static_cast<int>(ntohs(bound.sin_port));

        if (!port_file.empty()) {
            std::ofstream pfs(port_file);
            pfs << actual_port << "\n";
        }
        if (!quiet) {
            std::fprintf(
                stderr,
                "[OrinFlow Serve C++20] listening on http://%s:%d | primary=%s | workloads=%zu | backend=%s | uma_budget=%zu B\n",
                host.c_str(),
                actual_port,
                primary_display_id.c_str(),
                pool.registered_ids().size(),
                is_cuda_backend ? "cuda" : "cpu",
                pool.uma_budget_bytes()
            );
            std::fflush(stderr);
        }

        std::atomic<uint64_t> req_seq{1};
        constexpr ptrdiff_t kMaxHttpConcurrency = 64;
        std::counting_semaphore<kMaxHttpConcurrency> conn_sem(kMaxHttpConcurrency);
        std::mutex wg_mtx;
        std::condition_variable wg_cv;
        int inflight_conns = 0;

        auto handle_client = [&](int cfd) {
            struct ConnGuard {
                int fd;
                std::counting_semaphore<kMaxHttpConcurrency>& sem;
                std::mutex& m;
                std::condition_variable& cv;
                int& cnt;
                ~ConnGuard() {
                    ::close(fd);
                    sem.release();
                    std::lock_guard<std::mutex> lk(m);
                    cnt--;
                    cv.notify_all();
                }
            } guard{cfd, conn_sem, wg_mtx, wg_cv, inflight_conns};

            HttpRequest req = read_http_request(cfd);
            if (!req.valid) return;

            if (req.method == "OPTIONS") {
                send_json_response(cfd, 200, "OK", "{}");
                return;
            }

            if (req.method == "GET" && req.path == "/v1/pool/status") {
                send_json_response(cfd, 200, "OK", serialize_pool_snapshot(pool.snapshot()));
                return;
            }

            if (req.method == "POST" && req.path == "/v1/pool/activate") {
                try {
                    using JVal = ot::JsonConstraint::JVal;
                    JVal doc = ot::JsonConstraint::parse_json_document(req.body);
                    const JVal* mv = (doc.type == JVal::Obj) ? doc.find("model") : nullptr;
                    if (!mv || mv->type != JVal::Str || mv->s_val.empty()) {
                        throw std::invalid_argument("POST /v1/pool/activate requires {\"model\":\"<id>\"}");
                    }
                    double ms = pool.activate_idle(mv->s_val);
                    std::ostringstream js;
                    js << std::fixed << std::setprecision(4)
                       << "{\"status\":\"activated\",\"model\":"
                       << ot::JsonConstraint::encode_json_string_literal(mv->s_val)
                       << ",\"swap_ms\":" << ms
                       << ",\"pool\":" << serialize_pool_snapshot(pool.snapshot()) << "}";
                    send_json_response(cfd, 200, "OK", js.str());
                } catch (const std::exception& ex) {
                    std::string err_js = "{\"error\":{\"message\":" + ot::JsonConstraint::encode_json_string_literal(ex.what()) + ",\"type\":\"pool_error\"}}";
                    send_json_response(cfd, 400, "Bad Request", err_js);
                }
                return;
            }

            if (req.method == "POST" && req.path == "/v1/pool/park") {
                try {
                    using JVal = ot::JsonConstraint::JVal;
                    std::string target;
                    bool do_unmap = false;
                    if (!trim_ascii(req.body).empty()) {
                        JVal doc = ot::JsonConstraint::parse_json_document(req.body);
                        if (doc.type == JVal::Obj) {
                            if (const JVal* mv = doc.find("model")) {
                                if (mv->type == JVal::Str) target = mv->s_val;
                            }
                            if (const JVal* uv = doc.find("unmap")) {
                                if (uv->type == JVal::Bool) do_unmap = uv->b_val;
                            }
                        }
                    }
                    if (target.empty() || target == "*") {
                        pool.park_all_idle();
                    } else if (do_unmap) {
                        pool.unmap(target);
                    } else {
                        pool.park(target);
                    }
                    std::ostringstream js;
                    js << "{\"status\":\"" << (do_unmap ? "unmapped" : "parked")
                       << "\",\"pool\":" << serialize_pool_snapshot(pool.snapshot()) << "}";
                    send_json_response(cfd, 200, "OK", js.str());
                } catch (const std::exception& ex) {
                    std::string err_js = "{\"error\":{\"message\":" + ot::JsonConstraint::encode_json_string_literal(ex.what()) + ",\"type\":\"pool_error\"}}";
                    send_json_response(cfd, 400, "Bad Request", err_js);
                }
                return;
            }

            if (req.method == "GET" && (req.path == "/health" || req.path == "/metrics")) {
                int active_reqs = refresh_chat_telemetry();
                CachedChatTelemetry snap_t;
                {
                    std::lock_guard<std::mutex> tlk(telem_mtx);
                    snap_t = chat_telem;
                }
                auto pool_snap = pool.snapshot();
                std::string cur_model = !pool_snap.active_workload_id.empty() ? pool_snap.active_workload_id : primary_display_id;
                std::ostringstream js;
                js << "{\"status\":\"ok\",\"framework\":\"OrinFlow\""
                   << ",\"cpp_standard\":20"
                   << ",\"model\":" << ot::JsonConstraint::encode_json_string_literal(cur_model)
                   << ",\"backend\":\"" << (is_cuda_backend ? "cuda" : "cpu") << "\""
                   << ",\"kv_inplace\":" << (snap_t.kv_inplace ? "true" : "false")
                   << ",\"prefix_cache\":true,\"continuous_batching\":true"
                   << ",\"max_batch_size\":" << snap_t.max_batch_size
                   << ",\"active_requests\":" << active_reqs
                   << ",\"peak_concurrent_batch\":" << snap_t.peak_concurrent_batch
                   << ",\"radix_cached_blocks\":" << snap_t.radix_cached_blocks
                   << ",\"radix_free_blocks\":" << snap_t.radix_free_blocks
                   << ",\"cow_forks\":" << snap_t.cow_forks
                   << ",\"jump_forward_tokens\":" << snap_t.jump_forward_tokens
                   << ",\"spec_accepted_tokens\":" << snap_t.spec_accepted_tokens
                   << ",\"spec_drafted_tokens\":" << snap_t.spec_drafted_tokens
                   << ",\"cancelled_requests\":" << snap_t.cancelled_requests
                   << ",\"loaded_loras\":" << lora_specs.size()
                   << ",\"draft_model\":" << ((!draft_model_path.empty() || !mtp_model_path.empty()) ? "true" : "false")
                   << ",\"mtp_model\":" << (!mtp_model_path.empty() ? "true" : "false")
                   << ",\"pool\":" << serialize_pool_snapshot(pool_snap) << "}";
                send_json_response(cfd, 200, "OK", js.str());
                return;
            }

            if (req.method == "GET" && req.path == "/v1/models") {
                long now_s = static_cast<long>(std::time(nullptr));
                auto snap = pool.snapshot();
                std::ostringstream js;
                js << "{\"object\":\"list\",\"data\":[";
                bool first = true;
                for (const auto& ws : snap.workloads) {
                    if (!first) js << ",";
                    first = false;
                    js << "{\"id\":" << ot::JsonConstraint::encode_json_string_literal(ws.id)
                       << ",\"object\":\"model\",\"created\":" << now_s
                       << ",\"owned_by\":\"OrinFlow\""
                       << ",\"workload_kind\":\"" << ot::workload_kind_name(ws.kind) << "\""
                       << ",\"residency\":\"" << ot::residency_name(ws.residency) << "\"}";
                }
                for (const auto& ls : lora_specs) {
                    if (!first) js << ",";
                    first = false;
                    js << "{\"id\":" << ot::JsonConstraint::encode_json_string_literal(ls.first)
                       << ",\"object\":\"model\",\"created\":" << now_s
                       << ",\"owned_by\":\"OrinFlow\",\"parent\":"
                       << ot::JsonConstraint::encode_json_string_literal(default_chat_id) << "}";
                }
                js << "]}";
                send_json_response(cfd, 200, "OK", js.str());
                return;
            }

            if (req.method == "POST" && req.path == "/v1/vision/dinov3") {
                try {
                    using JVal = ot::JsonConstraint::JVal;
                    JVal doc = ot::JsonConstraint::parse_json_document(req.body);
                    if (doc.type != JVal::Obj) throw std::invalid_argument("Request body must be a JSON object");

                    std::string target_id = default_dinov3_id;
                    if (const JVal* mv = doc.find("model")) {
                        if (mv->type == JVal::Str && !mv->s_val.empty()) target_id = mv->s_val;
                    }
                    if (target_id.empty() || !pool.has_workload(target_id) ||
                        pool.workload_kind(target_id) != ot::WorkloadKind::DinoV3) {
                        throw std::invalid_argument("No matching DinoV3 workload registered for model: " + target_id);
                    }

                    const JVal* hv = doc.find("height");
                    const JVal* wv = doc.find("width");
                    if (!hv || hv->type != JVal::Num || !wv || wv->type != JVal::Num) {
                        throw std::invalid_argument("/v1/vision/dinov3 requires numeric height and width");
                    }
                    int in_h = static_cast<int>(hv->n_val);
                    int in_w = static_cast<int>(wv->n_val);
                    bool normalize = true;
                    if (const JVal* nv = doc.find("normalize")) {
                        if (nv->type == JVal::Bool) normalize = nv->b_val;
                    }
                    int target_h = 0, target_w = 0;
                    if (const JVal* thv = doc.find("target_height")) {
                        if (thv->type == JVal::Num) target_h = static_cast<int>(thv->n_val);
                    }
                    if (const JVal* twv = doc.find("target_width")) {
                        if (twv->type == JVal::Num) target_w = static_cast<int>(twv->n_val);
                    }

                    std::vector<float> img;
                    if (const JVal* pth = doc.find("image_f32_path")) {
                        if (pth->type != JVal::Str || pth->s_val.empty()) {
                            throw std::invalid_argument("image_f32_path must be a non-empty string");
                        }
                        img = load_f32_file(pth->s_val);
                    } else if (const JVal* pxv = doc.find("pixels")) {
                        img = extract_float_array(*pxv, "pixels");
                    } else {
                        throw std::invalid_argument("/v1/vision/dinov3 requires image_f32_path or pixels");
                    }

                    auto lease = pool.acquire_exclusive<ot::DinoV3Engine>(target_id);
                    auto feat = lease->extract(std::span<const float>(img), in_h, in_w, normalize, target_h, target_w);
                    size_t active_bytes = pool.active_resident_bytes();
                    double swap_ms = lease.swap_latency_ms();
                    bool swapped = lease.was_hot_swapped();
                    lease.release();

                    if (const JVal* outp = doc.find("out_patch_f32_path")) {
                        if (outp->type == JVal::Str && !outp->s_val.empty()) {
                            std::ofstream ofs(outp->s_val, std::ios::binary);
                            ofs.write(reinterpret_cast<const char*>(feat.patch_tokens.data()),
                                      static_cast<std::streamsize>(feat.patch_tokens.size() * sizeof(float)));
                        }
                    }

                    std::vector<float> sim_map;
                    if (const JVal* qv = doc.find("query_yx")) {
                        if (qv->type == JVal::Arr && qv->arr.size() == 2 &&
                            qv->arr[0].type == JVal::Num && qv->arr[1].type == JVal::Num) {
                            sim_map = ot::DinoV3Engine::patch_cosine_similarity_map(
                                std::span<const float>(feat.patch_tokens),
                                feat.grid_h,
                                feat.grid_w,
                                feat.hidden_size,
                                static_cast<int>(qv->arr[0].n_val),
                                static_cast<int>(qv->arr[1].n_val)
                            );
                        }
                    }

                    double cls_l2 = 0.0;
                    for (float v : feat.cls_token) cls_l2 += static_cast<double>(v) * static_cast<double>(v);
                    cls_l2 = std::sqrt(cls_l2);

                    std::ostringstream js;
                    js << std::fixed << std::setprecision(6)
                       << "{\"object\":\"vision.dinov3\",\"model\":"
                       << ot::JsonConstraint::encode_json_string_literal(target_id)
                       << ",\"grid_h\":" << feat.grid_h
                       << ",\"grid_w\":" << feat.grid_w
                       << ",\"hidden_size\":" << feat.hidden_size
                       << ",\"num_register_tokens\":" << feat.num_register_tokens
                       << ",\"num_patch_tokens\":" << (feat.grid_h * feat.grid_w)
                       << ",\"cls_l2\":" << cls_l2
                       << ",\"cls_token\":[";
                    for (size_t i = 0; i < feat.cls_token.size(); ++i) {
                        if (i > 0) js << ",";
                        js << feat.cls_token[i];
                    }
                    js << "],\"register_tokens\":[";
                    for (size_t i = 0; i < feat.register_tokens.size(); ++i) {
                        if (i > 0) js << ",";
                        js << feat.register_tokens[i];
                    }
                    js << "]";
                    if (!sim_map.empty()) {
                        js << ",\"similarity_map\":[";
                        for (size_t i = 0; i < sim_map.size(); ++i) {
                            if (i > 0) js << ",";
                            js << sim_map[i];
                        }
                        js << "]";
                    }
                    js << ",\"pool_swap_ms\":" << swap_ms
                       << ",\"was_hot_swapped\":" << (swapped ? "true" : "false")
                       << ",\"active_resident_bytes\":" << active_bytes << "}";
                    send_json_response(cfd, 200, "OK", js.str());
                } catch (const std::exception& ex) {
                    std::string err_js = "{\"error\":{\"message\":" + ot::JsonConstraint::encode_json_string_literal(ex.what()) + ",\"type\":\"vision_dinov3_error\"}}";
                    send_json_response(cfd, 400, "Bad Request", err_js);
                }
                return;
            }

            if (req.method == "POST" && req.path == "/v1/vision/sam2") {
                try {
                    using JVal = ot::JsonConstraint::JVal;
                    JVal doc = ot::JsonConstraint::parse_json_document(req.body);
                    if (doc.type != JVal::Obj) throw std::invalid_argument("Request body must be a JSON object");

                    std::string target_id = default_sam2_id;
                    if (const JVal* mv = doc.find("model")) {
                        if (mv->type == JVal::Str && !mv->s_val.empty()) target_id = mv->s_val;
                    }
                    if (target_id.empty() || !pool.has_workload(target_id) ||
                        pool.workload_kind(target_id) != ot::WorkloadKind::Sam2) {
                        throw std::invalid_argument("No matching Sam2 workload registered for model: " + target_id);
                    }

                    const JVal* hv = doc.find("height");
                    const JVal* wv = doc.find("width");
                    if (!hv || hv->type != JVal::Num || !wv || wv->type != JVal::Num) {
                        throw std::invalid_argument("/v1/vision/sam2 requires numeric height and width");
                    }
                    int H = static_cast<int>(hv->n_val);
                    int W = static_cast<int>(wv->n_val);
                    int T = 1;
                    if (const JVal* tv = doc.find("num_frames")) {
                        if (tv->type == JVal::Num && tv->n_val >= 1.0) T = static_cast<int>(tv->n_val);
                    }
                    bool normalize = true;
                    if (const JVal* nv = doc.find("normalize")) {
                        if (nv->type == JVal::Bool) normalize = nv->b_val;
                    }
                    bool reset_tracking = false;
                    if (const JVal* rv = doc.find("reset_tracking")) {
                        if (rv->type == JVal::Bool) reset_tracking = rv->b_val;
                    }
                    bool update_memory = true;
                    if (const JVal* umv = doc.find("update_memory")) {
                        if (umv->type == JVal::Bool) update_memory = umv->b_val;
                    }
                    int mask_index = -1;
                    if (const JVal* miv = doc.find("mask_index")) {
                        if (miv->type == JVal::Num) mask_index = static_cast<int>(miv->n_val);
                    }

                    std::vector<float> vid;
                    if (const JVal* vp = doc.find("video_f32_path")) {
                        if (vp->type != JVal::Str || vp->s_val.empty()) throw std::invalid_argument("video_f32_path invalid");
                        vid = load_f32_file(vp->s_val);
                    } else if (const JVal* fp = doc.find("frame_f32_path")) {
                        if (fp->type != JVal::Str || fp->s_val.empty()) throw std::invalid_argument("frame_f32_path invalid");
                        vid = load_f32_file(fp->s_val);
                    } else if (const JVal* pxv = doc.find("pixels")) {
                        vid = extract_float_array(*pxv, "pixels");
                    } else {
                        throw std::invalid_argument("/v1/vision/sam2 requires video_f32_path, frame_f32_path, or pixels");
                    }

                    size_t frame_elems = 3ULL * static_cast<size_t>(H) * static_cast<size_t>(W);
                    if (H <= 0 || W <= 0 || vid.size() < static_cast<size_t>(T) * frame_elems) {
                        throw std::invalid_argument("SAM 2 float32 buffer smaller than num_frames * 3 * H * W");
                    }

                    std::vector<ot::Sam2PointPrompt> pts;
                    if (const JVal* pv = doc.find("points")) {
                        if (pv->type == JVal::Arr) {
                            for (const auto& el : pv->arr) {
                                if (el.type == JVal::Obj) {
                                    const JVal* xv = el.find("x");
                                    const JVal* yv = el.find("y");
                                    const JVal* lv = el.find("label");
                                    if (xv && xv->type == JVal::Num && yv && yv->type == JVal::Num) {
                                        pts.push_back({
                                            static_cast<float>(xv->n_val),
                                            static_cast<float>(yv->n_val),
                                            (lv && lv->type == JVal::Num) ? static_cast<int>(lv->n_val) : 1
                                        });
                                    }
                                } else if (el.type == JVal::Arr && el.arr.size() >= 2 &&
                                           el.arr[0].type == JVal::Num && el.arr[1].type == JVal::Num) {
                                    int lbl = (el.arr.size() >= 3 && el.arr[2].type == JVal::Num)
                                        ? static_cast<int>(el.arr[2].n_val)
                                        : 1;
                                    pts.push_back({
                                        static_cast<float>(el.arr[0].n_val),
                                        static_cast<float>(el.arr[1].n_val),
                                        lbl
                                    });
                                }
                            }
                        }
                    }

                    std::vector<ot::Sam2BoxPrompt> boxes;
                    if (const JVal* bv = doc.find("boxes")) {
                        if (bv->type == JVal::Arr) {
                            for (const auto& el : bv->arr) {
                                if (el.type == JVal::Obj) {
                                    const JVal* x0 = el.find("x0");
                                    const JVal* y0 = el.find("y0");
                                    const JVal* x1 = el.find("x1");
                                    const JVal* y1 = el.find("y1");
                                    if (x0 && y0 && x1 && y1 &&
                                        x0->type == JVal::Num && y0->type == JVal::Num &&
                                        x1->type == JVal::Num && y1->type == JVal::Num) {
                                        boxes.push_back({
                                            static_cast<float>(x0->n_val),
                                            static_cast<float>(y0->n_val),
                                            static_cast<float>(x1->n_val),
                                            static_cast<float>(y1->n_val)
                                        });
                                    }
                                } else if (el.type == JVal::Arr && el.arr.size() >= 4) {
                                    boxes.push_back({
                                        static_cast<float>(el.arr[0].n_val),
                                        static_cast<float>(el.arr[1].n_val),
                                        static_cast<float>(el.arr[2].n_val),
                                        static_cast<float>(el.arr[3].n_val)
                                    });
                                }
                            }
                        }
                    }

                    std::ofstream mofs;
                    if (const JVal* op = doc.find("out_masks_u8_path")) {
                        if (op->type == JVal::Str && !op->s_val.empty()) {
                            mofs.open(op->s_val, std::ios::binary);
                        }
                    }

                    auto lease = pool.acquire_exclusive<ot::Sam2VideoEngine>(target_id);
                    if (reset_tracking) lease->reset_tracking();
                    std::vector<ot::Sam2FrameResult> results;
                    results.reserve(static_cast<size_t>(T));
                    size_t total_fg = 0;
                    for (int t = 0; t < T; ++t) {
                        std::span<const float> fspan(vid.data() + static_cast<size_t>(t) * frame_elems, frame_elems);
                        ot::Sam2FrameResult fr = (t == 0)
                            ? lease->step_frame(
                                fspan, H, W,
                                std::span<const ot::Sam2PointPrompt>(pts),
                                std::span<const ot::Sam2BoxPrompt>(boxes),
                                normalize, mask_index, update_memory
                            )
                            : lease->step_frame(fspan, H, W, {}, {}, normalize, mask_index, update_memory);
                        for (uint8_t b : fr.binary_mask) total_fg += b;
                        if (mofs.is_open()) {
                            mofs.write(reinterpret_cast<const char*>(fr.binary_mask.data()),
                                       static_cast<std::streamsize>(fr.binary_mask.size()));
                        }
                        results.push_back(std::move(fr));
                    }
                    size_t active_bytes = pool.active_resident_bytes();
                    double swap_ms = lease.swap_latency_ms();
                    bool swapped = lease.was_hot_swapped();
                    lease.release();

                    const auto& last_r = results.back();
                    std::ostringstream js;
                    js << std::fixed << std::setprecision(6)
                       << "{\"object\":\"vision.sam2\",\"model\":"
                       << ot::JsonConstraint::encode_json_string_literal(target_id)
                       << ",\"num_frames\":" << T
                       << ",\"height\":" << H
                       << ",\"width\":" << W
                       << ",\"stored_frames\":" << last_r.stored_frames
                       << ",\"stored_obj_ptrs\":" << last_r.stored_obj_ptrs
                       << ",\"last_memory_kv_tokens\":" << last_r.memory_kv_tokens
                       << ",\"last_best_iou\":" << last_r.best_iou
                       << ",\"total_fg_pixels\":" << total_fg
                       << ",\"frames\":[";
                    for (size_t i = 0; i < results.size(); ++i) {
                        const auto& fr = results[i];
                        size_t fg = 0;
                        for (uint8_t b : fr.binary_mask) fg += b;
                        if (i > 0) js << ",";
                        js << "{\"frame_idx\":" << fr.frame_idx
                           << ",\"selected_mask_idx\":" << fr.selected_mask_idx
                           << ",\"best_iou\":" << fr.best_iou
                           << ",\"obj_score_logit\":" << fr.obj_score_logit
                           << ",\"is_occluded\":" << (fr.is_occluded ? "true" : "false")
                           << ",\"memory_kv_tokens\":" << fr.memory_kv_tokens
                           << ",\"fg_pixels\":" << fg << "}";
                    }
                    js << "],\"pool_swap_ms\":" << swap_ms
                       << ",\"was_hot_swapped\":" << (swapped ? "true" : "false")
                       << ",\"active_resident_bytes\":" << active_bytes << "}";
                    send_json_response(cfd, 200, "OK", js.str());
                } catch (const std::exception& ex) {
                    std::string err_js = "{\"error\":{\"message\":" + ot::JsonConstraint::encode_json_string_literal(ex.what()) + ",\"type\":\"vision_sam2_error\"}}";
                    send_json_response(cfd, 400, "Bad Request", err_js);
                }
                return;
            }

            if (req.method == "POST" && req.path == "/v1/chat/completions") {
                try {
                    using JVal = ot::JsonConstraint::JVal;
                    JVal doc = ot::JsonConstraint::parse_json_document(req.body);
                    if (doc.type != JVal::Obj) throw std::invalid_argument("Request body must be a JSON object");

                    const JVal* msgs_v = doc.find("messages");
                    if (!msgs_v || msgs_v->type != JVal::Arr || msgs_v->arr.empty()) {
                        throw std::invalid_argument("messages must be a non-empty array");
                    }

                    std::vector<ot::ChatMessage> parsed_msgs;
                    std::vector<ParsedMediaBlob> media_blobs;
                    for (const auto& m : msgs_v->arr) {
                        if (m.type != JVal::Obj) continue;
                        const JVal* rv = m.find("role");
                        const JVal* cv = m.find("content");
                        parsed_msgs.push_back(ot::ChatMessage{
                            .role = (rv && rv->type == JVal::Str) ? rv->s_val : "user",
                            .content = cv ? extract_content_and_media(*cv, media_blobs) : ""
                        });
                    }
                    if (parsed_msgs.empty()) throw std::invalid_argument("No valid message entries in messages");

                    const JVal* top_img = doc.find("image_f32_path");
                    const JVal* top_vid = doc.find("video_f32_path");
                    const JVal* top_px = doc.find("pixels");
                    if ((top_img && top_img->type == JVal::Str && !top_img->s_val.empty()) ||
                        (top_vid && top_vid->type == JVal::Str && !top_vid->s_val.empty()) ||
                        (top_px && top_px->type == JVal::Arr && !top_px->arr.empty())) {
                        ParsedMediaBlob mb;
                        if (top_vid && top_vid->type == JVal::Str && !top_vid->s_val.empty()) {
                            mb.is_video = true;
                            mb.data = load_f32_file(top_vid->s_val);
                        } else if (top_img && top_img->type == JVal::Str && !top_img->s_val.empty()) {
                            mb.is_video = false;
                            mb.data = load_f32_file(top_img->s_val);
                        } else {
                            mb.data = extract_float_array(*top_px, "pixels");
                            if (const JVal* iv = doc.find("is_video")) {
                                if (iv->type == JVal::Bool) mb.is_video = iv->b_val;
                            }
                        }
                        if (const JVal* thw = doc.find("media_thw")) {
                            if (thw->type == JVal::Arr && thw->arr.size() == 2 &&
                                thw->arr[0].type == JVal::Num && thw->arr[1].type == JVal::Num) {
                                mb.T = 1;
                                mb.H = static_cast<int>(thw->arr[0].n_val);
                                mb.W = static_cast<int>(thw->arr[1].n_val);
                            } else if (thw->type == JVal::Arr && thw->arr.size() >= 3 &&
                                       thw->arr[0].type == JVal::Num && thw->arr[1].type == JVal::Num &&
                                       thw->arr[2].type == JVal::Num) {
                                mb.T = static_cast<int>(thw->arr[0].n_val);
                                mb.H = static_cast<int>(thw->arr[1].n_val);
                                mb.W = static_cast<int>(thw->arr[2].n_val);
                            }
                        }
                        if (const JVal* hv = doc.find("height")) {
                            if (hv->type == JVal::Num) mb.H = static_cast<int>(hv->n_val);
                        }
                        if (const JVal* wv = doc.find("width")) {
                            if (wv->type == JVal::Num) mb.W = static_cast<int>(wv->n_val);
                        }
                        if (const JVal* fv = doc.find("num_frames")) {
                            if (fv->type == JVal::Num) mb.T = static_cast<int>(fv->n_val);
                        }
                        if (const JVal* nv = doc.find("normalize")) {
                            if (nv->type == JVal::Bool) mb.normalize = nv->b_val;
                        }
                        media_blobs.push_back(std::move(mb));
                    }

                    std::string requested_model;
                    if (const JVal* mv = doc.find("model")) {
                        if (mv->type == JVal::Str) requested_model = mv->s_val;
                    }

                    std::string target_id;
                    std::string lora_alias;
                    ot::WorkloadKind route_kind = ot::WorkloadKind::ChatLLM;

                    if (!requested_model.empty() && pool.has_workload(requested_model)) {
                        target_id = requested_model;
                        route_kind = pool.workload_kind(target_id);
                    } else if (!requested_model.empty() && lora_to_chat_id.contains(requested_model)) {
                        target_id = lora_to_chat_id.at(requested_model);
                        lora_alias = requested_model;
                        route_kind = ot::WorkloadKind::ChatLLM;
                    } else if (!media_blobs.empty() && !default_qwen_vl_id.empty()) {
                        target_id = default_qwen_vl_id;
                        route_kind = ot::WorkloadKind::QwenVL;
                    } else if (!default_chat_id.empty()) {
                        target_id = default_chat_id;
                        route_kind = ot::WorkloadKind::ChatLLM;
                    } else if (!default_qwen_vl_id.empty()) {
                        target_id = default_qwen_vl_id;
                        route_kind = ot::WorkloadKind::QwenVL;
                    } else {
                        throw std::invalid_argument("No ChatLLM or QwenVL workload available for /v1/chat/completions");
                    }

                    if (route_kind != ot::WorkloadKind::ChatLLM && route_kind != ot::WorkloadKind::QwenVL) {
                        throw std::invalid_argument("Workload '" + target_id + "' is a dedicated vision model; use /v1/vision/dinov3 or /v1/vision/sam2");
                    }

                    ot::SamplingParams sampling{
                        .top_k = 1,
                        .temperature = 0.0f,
                        .top_p = 1.0f,
                        .min_p = 0.0f,
                        .repetition_penalty = 1.0f,
                        .presence_penalty = 0.0f,
                        .frequency_penalty = 0.0f
                    };
                    if (const JVal* temp_v = doc.find("temperature")) {
                        if (temp_v->type == JVal::Num) {
                            sampling.temperature = static_cast<float>(temp_v->n_val);
                            if (sampling.temperature > 0.0f) sampling.top_k = 50;
                        }
                    }
                    if (const JVal* top_p_v = doc.find("top_p")) {
                        if (top_p_v->type == JVal::Num) sampling.top_p = static_cast<float>(top_p_v->n_val);
                    }
                    if (const JVal* top_k_v = doc.find("top_k")) {
                        if (top_k_v->type == JVal::Num) sampling.top_k = static_cast<int>(top_k_v->n_val);
                    }

                    int max_new_tokens = 64;
                    const JVal* mt_v = doc.find("max_tokens");
                    if (!mt_v) mt_v = doc.find("max_completion_tokens");
                    if (mt_v && mt_v->type == JVal::Num && mt_v->n_val >= 1.0) {
                        max_new_tokens = static_cast<int>(mt_v->n_val);
                    }

                    bool stream = false;
                    if (const JVal* st_v = doc.find("stream")) {
                        if (st_v->type == JVal::Bool) stream = st_v->b_val;
                    }

                    bool has_tools = false;
                    std::string tools_schema_json;
                    bool json_mode = false;
                    std::string json_schema_str;

                    const JVal* tools_v = doc.find("tools");
                    if (tools_v && tools_v->type == JVal::Arr && !tools_v->arr.empty()) {
                        has_tools = true;
                        tools_schema_json = build_openai_tools_schema_str(*tools_v, doc.find("tool_choice"));
                    } else if (const JVal* rf_v = doc.find("response_format")) {
                        if (rf_v->type == JVal::Obj) {
                            const JVal* rtype = rf_v->find("type");
                            if (rtype && rtype->type == JVal::Str) {
                                if (rtype->s_val == "json_object") {
                                    json_mode = true;
                                } else if (rtype->s_val == "json_schema") {
                                    const JVal* js_wrap = rf_v->find("json_schema");
                                    const JVal* sch_obj = (js_wrap && js_wrap->type == JVal::Obj) ? js_wrap->find("schema") : rf_v->find("schema");
                                    if (!sch_obj || sch_obj->type != JVal::Obj) {
                                        throw std::invalid_argument("response_format json_schema requires a schema object");
                                    }
                                    json_schema_str = ot::JsonConstraint::dump_json_value(*sch_obj);
                                }
                            }
                        }
                    }

                    uint64_t my_id = req_seq.fetch_add(1);
                    std::string comp_id = "chatcmpl-orinflow-" + std::to_string(my_id);
                    long created_ts = static_cast<long>(std::time(nullptr));

                    if (route_kind == ot::WorkloadKind::QwenVL) {
                        auto lease = pool.acquire_exclusive<ot::QwenVLBundle>(target_id);
                        float saved_keep = lease->cfg.visual_keep_ratio;
                        if (const JVal* kr = doc.find("visual_keep_ratio")) {
                            if (kr->type == JVal::Num) {
                                lease->engine.set_visual_keep_ratio(static_cast<float>(kr->n_val));
                            }
                        }

                        std::string prompt_txt = format_qwen_vl_prompt(parsed_msgs);
                        std::vector<int32_t> prompt_ids = lease->tokenizer.encode(prompt_txt, false, false);
                        if (prompt_ids.empty()) prompt_ids.push_back(1);

                        std::vector<ot::QwenVLMediaInput> media_inputs;
                        std::vector<int32_t> media_prefix;
                        for (const auto& mb : media_blobs) {
                            if (mb.H <= 0 || mb.W <= 0) {
                                throw std::invalid_argument("QwenVL media requires positive height and width (or media_thw)");
                            }
                            media_inputs.push_back(ot::QwenVLMediaInput{
                                .frames_tchw = std::span<const float>(mb.data),
                                .T = mb.T,
                                .C = mb.C,
                                .H = mb.H,
                                .W = mb.W,
                                .is_video = mb.is_video,
                                .normalize = mb.normalize,
                                .target_h = mb.target_h,
                                .target_w = mb.target_w
                            });
                            int32_t m_tok = mb.is_video ? lease->cfg.video_token_id : lease->cfg.image_token_id;
                            bool found_tok = false;
                            for (int32_t tid : prompt_ids) {
                                if (tid == m_tok) { found_tok = true; break; }
                            }
                            if (!found_tok) media_prefix.push_back(m_tok);
                        }
                        if (!media_prefix.empty()) {
                            prompt_ids.insert(prompt_ids.begin(), media_prefix.begin(), media_prefix.end());
                        }

                        std::unordered_set<int32_t> stop_set;
                        if (lease->tokenizer.eos_id() >= 0) stop_set.insert(lease->tokenizer.eos_id());

                        std::unique_ptr<ot::JsonConstraint> grammar;
                        int vocab_sz = lease->tokenizer.vocab_size();
                        if (has_tools) {
                            grammar = std::make_unique<ot::JsonConstraint>(
                                ot::JsonConstraint::from_schema(tools_schema_json, lease->tokenizer, vocab_sz, stop_set)
                            );
                        } else if (!json_schema_str.empty()) {
                            grammar = std::make_unique<ot::JsonConstraint>(
                                ot::JsonConstraint::from_schema(json_schema_str, lease->tokenizer, vocab_sz, stop_set)
                            );
                        } else if (json_mode) {
                            grammar = std::make_unique<ot::JsonConstraint>(
                                ot::JsonConstraint::from_json_mode(lease->tokenizer, vocab_sz, stop_set)
                            );
                        }

                        ot::QwenVLStats qstats{};
                        auto gen_ids = lease->engine.generate(
                            std::span<const int32_t>(prompt_ids),
                            std::span<const ot::QwenVLMediaInput>(media_inputs),
                            max_new_tokens,
                            sampling,
                            &qstats,
                            stop_set,
                            grammar.get(),
                            true
                        );
                        lease->engine.set_visual_keep_ratio(saved_keep);
                        std::string reply = lease->tokenizer.decode(gen_ids, true);
                        double swap_ms = lease.swap_latency_ms();
                        size_t active_bytes = pool.active_resident_bytes();
                        lease.release();

                        bool hit_stop = (static_cast<int>(gen_ids.size()) < max_new_tokens) ||
                                        (grammar && grammar->is_complete());
                        std::string fin = has_tools && hit_stop ? "tool_calls" : (hit_stop ? "stop" : "length");

                        if (!stream) {
                            std::ostringstream msg_js;
                            if (has_tools && fin == "tool_calls") {
                                JVal tc_doc = ot::JsonConstraint::parse_json_document(reply);
                                const JVal* fn_n = tc_doc.find("name");
                                const JVal* fn_a = tc_doc.find("arguments");
                                std::string fn_name = (fn_n && fn_n->type == JVal::Str) ? fn_n->s_val : "tool";
                                std::string fn_args = fn_a ? ot::JsonConstraint::dump_json_value(*fn_a) : "{}";
                                msg_js << "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_"
                                       << my_id << "\",\"type\":\"function\",\"function\":{\"name\":"
                                       << ot::JsonConstraint::encode_json_string_literal(fn_name)
                                       << ",\"arguments\":"
                                       << ot::JsonConstraint::encode_json_string_literal(fn_args) << "}}]}";
                            } else {
                                msg_js << "{\"role\":\"assistant\",\"content\":"
                                       << ot::JsonConstraint::encode_json_string_literal(reply) << "}";
                            }
                            std::ostringstream js;
                            js << std::fixed << std::setprecision(4)
                               << "{\"id\":" << ot::JsonConstraint::encode_json_string_literal(comp_id)
                               << ",\"object\":\"chat.completion\",\"created\":" << created_ts
                               << ",\"model\":" << ot::JsonConstraint::encode_json_string_literal(target_id)
                               << ",\"choices\":[{\"index\":0,\"message\":" << msg_js.str()
                               << ",\"finish_reason\":\"" << fin << "\"}]"
                               << ",\"usage\":{\"prompt_tokens\":" << qstats.prefill_tokens
                               << ",\"completion_tokens\":" << qstats.generated_tokens
                               << ",\"total_tokens\":" << (qstats.prefill_tokens + qstats.generated_tokens)
                               << ",\"raw_vision_tokens\":" << qstats.raw_vision_tokens
                               << ",\"kept_vision_tokens\":" << qstats.kept_vision_tokens
                               << ",\"pruned_vision_tokens\":" << qstats.pruned_vision_tokens
                               << ",\"pool_swap_ms\":" << swap_ms
                               << ",\"active_resident_bytes\":" << active_bytes << "}}";
                            send_json_response(cfd, 200, "OK", js.str());
                        } else {
                            std::string_view sse_hdr =
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: text/event-stream; charset=utf-8\r\n"
                                "Cache-Control: no-cache\r\n"
                                "Access-Control-Allow-Origin: *\r\n"
                                "Connection: close\r\n\r\n";
                            if (!send_str(cfd, sse_hdr)) return;
                            std::ostringstream ev;
                            ev << "data: {\"id\":" << ot::JsonConstraint::encode_json_string_literal(comp_id)
                               << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                               << ",\"model\":" << ot::JsonConstraint::encode_json_string_literal(target_id)
                               << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":"
                               << ot::JsonConstraint::encode_json_string_literal(reply)
                               << "},\"finish_reason\":null}]}\n\n"
                               << "data: {\"id\":" << ot::JsonConstraint::encode_json_string_literal(comp_id)
                               << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                               << ",\"model\":" << ot::JsonConstraint::encode_json_string_literal(target_id)
                               << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fin << "\"}]}\n\n"
                               << "data: [DONE]\n\n";
                            send_str(cfd, ev.str());
                        }
                        return;
                    }

                    ot::ContinuousBatchServerEngine::RequestSpec spec{};
                    spec.messages = std::move(parsed_msgs);
                    spec.lora_name = lora_alias;
                    if (const JVal* lv = doc.find("lora_scale")) {
                        if (lv->type == JVal::Num) spec.lora_scale = static_cast<float>(lv->n_val);
                    }
                    spec.sampling = sampling;
                    spec.max_new_tokens = max_new_tokens;
                    spec.has_tools = has_tools;
                    spec.tools_schema_json = tools_schema_json;
                    spec.json_mode = json_mode;
                    spec.json_schema_str = json_schema_str;

                    std::string resp_model = !lora_alias.empty() ? lora_alias : target_id;
                    auto lease = pool.acquire_shared<ot::ContinuousBatchServerEngine>(target_id);
                    double swap_ms = lease.swap_latency_ms();
                    auto handle = lease->submit(std::move(spec));

                    auto wait_cancel_settled = [&]() {
                        handle->request_cancel();
                        std::unique_lock<std::mutex> lk(handle->mtx);
                        handle->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return handle->finished; });
                    };

                    if (!stream) {
                        std::unique_lock<std::mutex> lk(handle->mtx);
                        handle->cv.wait(lk, [&]() { return handle->finished; });
                        if (!handle->error_msg.empty()) {
                            std::string em = handle->error_msg;
                            lk.unlock();
                            refresh_chat_telemetry();
                            lease.release();
                            throw std::runtime_error(em);
                        }
                        std::string reply = handle->full_text;
                        const auto st = handle->stats;
                        int jf_toks = handle->jump_forward_tokens;
                        lk.unlock();
                        refresh_chat_telemetry();
                        lease.release();

                        std::string fin = map_finish_reason(st.stop_reason, has_tools);
                        std::ostringstream msg_js;
                        if (has_tools && fin == "tool_calls") {
                            JVal tc_doc = ot::JsonConstraint::parse_json_document(reply);
                            const JVal* fn_n = tc_doc.find("name");
                            const JVal* fn_a = tc_doc.find("arguments");
                            std::string fn_name = (fn_n && fn_n->type == JVal::Str) ? fn_n->s_val : "tool";
                            std::string fn_args = fn_a ? ot::JsonConstraint::dump_json_value(*fn_a) : "{}";
                            msg_js << "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_"
                                   << my_id << "\",\"type\":\"function\",\"function\":{\"name\":"
                                   << ot::JsonConstraint::encode_json_string_literal(fn_name)
                                   << ",\"arguments\":"
                                   << ot::JsonConstraint::encode_json_string_literal(fn_args) << "}}]}";
                        } else {
                            msg_js << "{\"role\":\"assistant\",\"content\":"
                                   << ot::JsonConstraint::encode_json_string_literal(reply) << "}";
                        }

                        std::ostringstream js;
                        js << std::fixed << std::setprecision(4)
                           << "{\"id\":" << ot::JsonConstraint::encode_json_string_literal(comp_id)
                           << ",\"object\":\"chat.completion\",\"created\":" << created_ts
                           << ",\"model\":" << ot::JsonConstraint::encode_json_string_literal(resp_model)
                           << ",\"choices\":[{\"index\":0,\"message\":" << msg_js.str()
                           << ",\"finish_reason\":\"" << fin << "\"}]"
                           << ",\"usage\":{\"prompt_tokens\":" << st.prefill_tokens
                           << ",\"completion_tokens\":" << st.generated_tokens
                           << ",\"total_tokens\":" << (st.prefill_tokens + st.generated_tokens)
                           << ",\"pool_swap_ms\":" << swap_ms
                           << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.prefix_cache_hit_tokens << "}"
                           << ",\"completion_tokens_details\":{\"jump_forward_tokens\":" << jf_toks << ",\"spec_drafted_tokens\":" << st.spec_drafted_tokens << ",\"spec_accepted_tokens\":" << st.spec_accepted_tokens << ",\"spec_rollbacks\":" << st.spec_rollbacks << "}}}";
                        send_json_response(cfd, 200, "OK", js.str());
                    } else {
                        std::string_view sse_hdr =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream; charset=utf-8\r\n"
                            "Cache-Control: no-cache\r\n"
                            "Access-Control-Allow-Origin: *\r\n"
                            "Connection: close\r\n\r\n";
                        if (!send_str(cfd, sse_hdr)) {
                            wait_cancel_settled();
                            refresh_chat_telemetry();
                            return;
                        }

                        std::ostringstream role_ev;
                        role_ev << "data: {\"id\":" << ot::JsonConstraint::encode_json_string_literal(comp_id)
                                << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                                << ",\"model\":" << ot::JsonConstraint::encode_json_string_literal(resp_model)
                                << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
                        if (!send_str(cfd, role_ev.str())) {
                            wait_cancel_settled();
                            refresh_chat_telemetry();
                            return;
                        }

                        while (true) {
                            std::deque<std::string> local_chunks;
                            bool is_done = false;
                            std::string err;
                            {
                                std::unique_lock<std::mutex> lk(handle->mtx);
                                handle->cv.wait(lk, [&]() { return !handle->stream_chunks.empty() || handle->finished; });
                                local_chunks.swap(handle->stream_chunks);
                                is_done = handle->finished;
                                err = handle->error_msg;
                            }
                            for (const auto& delta_text : local_chunks) {
                                if (delta_text.empty()) continue;
                                std::ostringstream ev;
                                ev << "data: {\"id\":" << ot::JsonConstraint::encode_json_string_literal(comp_id)
                                   << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                                   << ",\"model\":" << ot::JsonConstraint::encode_json_string_literal(resp_model)
                                   << ",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
                                   << ot::JsonConstraint::encode_json_string_literal(delta_text)
                                   << "},\"finish_reason\":null}]}\n\n";
                                if (!send_str(cfd, ev.str())) {
                                    wait_cancel_settled();
                                    refresh_chat_telemetry();
                                    return;
                                }
                            }
                            if (is_done) {
                                refresh_chat_telemetry();
                                lease.release();
                                if (!err.empty()) break;
                                const auto& st = handle->stats;
                                std::string fin = map_finish_reason(st.stop_reason, has_tools);
                                std::ostringstream end_ev;
                                end_ev << "data: {\"id\":" << ot::JsonConstraint::encode_json_string_literal(comp_id)
                                       << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                                       << ",\"model\":" << ot::JsonConstraint::encode_json_string_literal(resp_model)
                                       << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fin << "\"}]"
                                       << ",\"usage\":{\"prompt_tokens\":" << st.prefill_tokens
                                       << ",\"completion_tokens\":" << st.generated_tokens
                                       << ",\"total_tokens\":" << (st.prefill_tokens + st.generated_tokens)
                                       << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.prefix_cache_hit_tokens << "}"
                                       << ",\"completion_tokens_details\":{\"jump_forward_tokens\":" << handle->jump_forward_tokens << ",\"spec_drafted_tokens\":" << st.spec_drafted_tokens << ",\"spec_accepted_tokens\":" << st.spec_accepted_tokens << ",\"spec_rollbacks\":" << st.spec_rollbacks << "}}}\n\n"
                                       << "data: [DONE]\n\n";
                                send_str(cfd, end_ev.str());
                                break;
                            }
                        }
                    }
                } catch (const std::exception& req_ex) {
                    std::string err_js = "{\"error\":{\"message\":" + ot::JsonConstraint::encode_json_string_literal(req_ex.what()) + ",\"type\":\"invalid_request_error\"}}";
                    send_json_response(cfd, 400, "Bad Request", err_js);
                }
                return;
            }

            send_json_response(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Endpoint not found\",\"type\":\"not_found\"}}");
        };

        int accepted = 0;
        while (max_requests <= 0 || accepted < max_requests) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) continue;
            accepted++;
            conn_sem.acquire();
            {
                std::lock_guard<std::mutex> lk(wg_mtx);
                inflight_conns++;
            }
            std::thread(handle_client, cfd).detach();
        }

        {
            std::unique_lock<std::mutex> lk(wg_mtx);
            wg_cv.wait(lk, [&]() { return inflight_conns == 0; });
        }
        ::close(srv_fd);
        pool.park_all_idle();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 1;
    }
    return 0;
}

#ifndef ORINFLOW_EMBEDDED_CLI
int main(int argc, char** argv) {
    return orinflow_serve_main(argc, argv);
}
#endif
