#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_JSON_GRAMMAR_HPP
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_JSON_GRAMMAR_HPP

#include <algorithm>
#include <bit>
#include <span>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include "otplan_tokenizer.hpp"

namespace ot {

class JsonConstraint {
public:
    enum class NodeKind : uint8_t {
        Any = 0,
        AnyContainer = 1,
        Object = 2,
        Array = 3,
        String = 4,
        Integer = 5,
        Number = 6,
        Boolean = 7,
        NullVal = 8
    };

    struct SchemaNode {
        NodeKind kind = NodeKind::Any;
        std::vector<std::string> prop_names;
        std::vector<std::string> prop_literals;
        std::vector<int> prop_schemas;
        uint64_t required_mask = 0;
        bool additional_props = true;
        int item_schema = 0;
        int min_items = 0;
        int max_items = 0x3FFFFFFF;
        bool has_enum = false;
        std::vector<std::string> enum_literals;
    };

    enum class FrameKind : uint8_t {
        ExpectValue = 0,
        ObjAfterOpen = 1,
        ObjExpectKey = 2,
        ObjInKey = 3,
        ObjExpectColon = 4,
        ObjAfterVal = 5,
        ArrAfterOpen = 6,
        ArrAfterVal = 7
    };

    struct Frame {
        FrameKind kind = FrameKind::ExpectValue;
        int16_t schema_idx = 0;
        int16_t active_prop = -1;
        uint16_t key_pos = 0;
        uint16_t count = 0;
        uint64_t visited_mask = 0;
        uint64_t cand_mask = 0;
        uint8_t key_free_str = 0;
        uint8_t key_esc = 0;
        uint8_t key_uhex = 0;
        uint8_t key_utf8_rem = 0;
        uint8_t key_utf8_lead = 0;
    };

    enum class LexKind : uint8_t {
        None = 0,
        FreeString = 1,
        EnumLiteral = 2,
        FixedLiteral = 3,
        Number = 4
    };

    enum class NumPhase : uint8_t {
        AfterMinus = 0,
        Zero = 1,
        IntDigits = 2,
        AfterDot = 3,
        FracDigits = 4,
        ExpSign = 5,
        ExpNeedDigit = 6,
        ExpDigits = 7
    };

    struct State {
        Frame stack[32];
        int depth = 0;
        LexKind lex = LexKind::None;
        bool root_started = false;
        bool root_self_delimited = false;
        bool num_int_only = false;
        NumPhase num_phase = NumPhase::IntDigits;
        uint8_t str_esc = 0;
        uint8_t str_uhex = 0;
        uint8_t str_utf8_rem = 0;
        uint8_t str_utf8_lead = 0;
        int16_t enum_schema = -1;
        uint16_t lit_pos = 0;
        uint64_t enum_mask = 0;
        uint8_t fixed_id = 0;
        uint8_t ws_run = 0;
    };

    static std::string encode_json_string_literal(const std::string& raw) {
        std::string out;
        out.reserve(raw.size() + 4);
        out.push_back('"');
        for (unsigned char c : raw) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20U) {
                        const char* hex = "0123456789abcdef";
                        out += "\\u00";
                        out.push_back(hex[(c >> 4) & 0xF]);
                        out.push_back(hex[c & 0xF]);
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        out.push_back('"');
        return out;
    }

    static JsonConstraint from_json_mode(
        const BPETokenizer& tok,
        int model_vocab_size,
        const std::unordered_set<int32_t>& stop_ids
    ) {
        JsonConstraint g;
        SchemaNode any_n{};
        any_n.kind = NodeKind::Any;
        g.m_nodes.push_back(any_n);
        SchemaNode root_n{};
        root_n.kind = NodeKind::AnyContainer;
        g.m_nodes.push_back(root_n);
        g.m_root_idx = 1;
        g.init_vocab(tok, model_vocab_size, stop_ids);
        g.reset();
        return g;
    }

    static JsonConstraint from_schema(
        const std::string& schema_json,
        const BPETokenizer& tok,
        int model_vocab_size,
        const std::unordered_set<int32_t>& stop_ids
    ) {
        JsonConstraint g;
        SchemaNode any_n{};
        any_n.kind = NodeKind::Any;
        g.m_nodes.push_back(any_n);
        MiniParser mp(schema_json);
        JVal root_v = mp.parse_root();
        g.m_root_idx = g.compile_schema_val(root_v);
        g.init_vocab(tok, model_vocab_size, stop_ids);
        g.reset();
        return g;
    }


    void reset() {
        m_state = State{};
        Frame f{};
        f.kind = FrameKind::ExpectValue;
        f.schema_idx = static_cast<int16_t>(m_root_idx);
        m_state.stack[0] = f;
        m_state.depth = 1;
    }

    const State& state() const { return m_state; }
    void set_state(const State& s) { m_state = s; }

    bool is_complete() const {
        return is_state_complete(m_state);
    }

    bool is_self_delimited_complete() const {
        return m_state.root_started && m_state.depth == 0 && m_state.lex == LexKind::None && m_state.root_self_delimited;
    }

    static bool is_state_complete(const State& st) {
        if (!st.root_started || st.depth != 0) return false;
        if (st.lex == LexKind::None) return true;
        if (st.lex == LexKind::Number) {
            return st.num_phase == NumPhase::Zero || st.num_phase == NumPhase::IntDigits ||
                   st.num_phase == NumPhase::FracDigits || st.num_phase == NumPhase::ExpDigits;
        }
        return false;
    }

    bool try_advance_token(State& st, int32_t tok_id) const {
        if (tok_id < 0 || tok_id >= m_vocab_size) return false;
        if (m_is_stop[static_cast<size_t>(tok_id)]) {
            return is_state_complete(st);
        }
        if (m_is_special[static_cast<size_t>(tok_id)]) return false;
        uint32_t off = m_tok_off[static_cast<size_t>(tok_id)];
        uint16_t len = m_tok_len[static_cast<size_t>(tok_id)];
        if (len == 0) return false;
        const uint8_t* ptr = m_byte_pool.data() + off;
        for (uint16_t i = 0; i < len; ++i) {
            if (!step_byte(st, ptr[i])) return false;
        }
        return true;
    }

    bool commit_token(int32_t tok_id) {
        State nxt = m_state;
        if (!try_advance_token(nxt, tok_id)) return false;
        m_state = nxt;
        return true;
    }

    const std::vector<uint32_t>& compute_bitmask() {
        return compute_bitmask_for_state(m_state, m_bitmask_buf);
    }

    const std::vector<uint32_t>& compute_bitmask_for_state(const State& base_st, std::vector<uint32_t>& out_mask) const {
        size_t words = static_cast<size_t>((m_vocab_size + 31) / 32);
        out_mask.assign(words, 0U);

        uint8_t first_ok[256];
        for (int b = 0; b < 256; ++b) {
            State probe = base_st;
            first_ok[b] = step_byte(probe, static_cast<uint8_t>(b)) ? 1U : 0U;
        }
        bool eof_ok = is_state_complete(base_st);
        bool self_done = base_st.root_started && base_st.depth == 0 && base_st.lex == LexKind::None && base_st.root_self_delimited;

        int allowed_count = 0;
        for (int32_t tid = 0; tid < m_vocab_size; ++tid) {
            size_t idx = static_cast<size_t>(tid);
            if (m_is_stop[idx]) {
                if (eof_ok) {
                    out_mask[idx >> 5] |= (1U << (tid & 31));
                    allowed_count++;
                }
                continue;
            }
            if (self_done || m_is_special[idx]) continue;
            uint16_t len = m_tok_len[idx];
            if (len == 0) continue;
            uint32_t off = m_tok_off[idx];
            const uint8_t* ptr = m_byte_pool.data() + off;
            if (!first_ok[ptr[0]]) continue;
            if (len == 1) {
                out_mask[idx >> 5] |= (1U << (tid & 31));
                allowed_count++;
                continue;
            }
            State st = base_st;
            bool ok = true;
            for (uint16_t i = 0; i < len; ++i) {
                if (!step_byte(st, ptr[i])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                out_mask[idx >> 5] |= (1U << (tid & 31));
                allowed_count++;
            }
        }
        if (allowed_count == 0 && !m_stop_list.empty()) {
            int32_t st_id = m_stop_list[0];
            if (st_id >= 0 && st_id < m_vocab_size) {
                out_mask[static_cast<size_t>(st_id) >> 5] |= (1U << (st_id & 31));
            }
        }
        return out_mask;
    }

    int bitmask_words() const { return (m_vocab_size + 31) / 32; }

    std::span<const uint8_t> token_bytes_span(int32_t tok_id) const noexcept {
        if (tok_id < 0 || tok_id >= m_vocab_size) return {};
        uint16_t len = m_tok_len[static_cast<size_t>(tok_id)];
        if (len == 0) return {};
        return std::span<const uint8_t>(m_byte_pool.data() + m_tok_off[static_cast<size_t>(tok_id)], len);
    }

    static int count_allowed_tokens(std::span<const uint32_t> mask) noexcept {
        int total = 0;
        for (uint32_t w : mask) total += std::popcount(w);
        return total;
    }

    static int first_allowed_token(std::span<const uint32_t> mask) noexcept {
        for (size_t wi = 0; wi < mask.size(); ++wi) {
            if (mask[wi] != 0U) {
                return static_cast<int>(wi * 32U) + std::countr_zero(mask[wi]);
            }
        }
        return -1;
    }

    struct JVal {
        enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
        bool b_val = false;
        double n_val = 0.0;
        std::string s_val;
        std::vector<JVal> arr;
        std::vector<std::pair<std::string, JVal>> obj;

        const JVal* find(const std::string& k) const {
            for (const auto& kv : obj) {
                if (kv.first == k) return &kv.second;
            }
            return nullptr;
        }
    };

    static JVal parse_json_document(const std::string& s) {
        return MiniParser(s).parse_root();
    }

    static std::string dump_json_value(const JVal& v) {
        switch (v.type) {
            case JVal::Null:
                return "null";
            case JVal::Bool:
                return v.b_val ? "true" : "false";
            case JVal::Num: {
                char buf[64];
                double iv = 0.0;
                if (std::modf(v.n_val, &iv) == 0.0 && v.n_val >= -9007199254740992.0 && v.n_val <= 9007199254740992.0) {
                    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.n_val));
                } else {
                    std::snprintf(buf, sizeof(buf), "%.15g", v.n_val);
                }
                return std::string(buf);
            }
            case JVal::Str:
                return encode_json_string_literal(v.s_val);
            case JVal::Arr: {
                std::string out = "[";
                for (size_t i = 0; i < v.arr.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out += dump_json_value(v.arr[i]);
                }
                out.push_back(']');
                return out;
            }
            case JVal::Obj: {
                std::string out = "{";
                for (size_t i = 0; i < v.obj.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out += encode_json_string_literal(v.obj[i].first);
                    out.push_back(':');
                    out += dump_json_value(v.obj[i].second);
                }
                out.push_back('}');
                return out;
            }
        }
        return "null";
    }

    std::vector<int32_t> try_jump_forward_tokens(const BPETokenizer& tok, int max_bytes = 64) const {
        State cur = m_state;
        std::string det;
        for (int step = 0; step < max_bytes; ++step) {
            if (is_state_complete(cur)) break;
            if (cur.lex == LexKind::FreeString || cur.lex == LexKind::Number) break;
            if (cur.depth > 0 && cur.stack[cur.depth - 1].kind == FrameKind::ObjInKey &&
                cur.stack[cur.depth - 1].key_free_str) {
                break;
            }
            bool ignore_ws = (cur.lex == LexKind::None) &&
                             !(cur.depth > 0 && cur.stack[cur.depth - 1].kind == FrameKind::ObjInKey);
            int valid_cnt = 0;
            uint8_t unique_b = 0;
            State unique_nxt{};
            for (int b = 0; b < 256; ++b) {
                uint8_t ub = static_cast<uint8_t>(b);
                if (ignore_ws && is_ws(ub)) continue;
                State probe = cur;
                if (step_byte(probe, ub)) {
                    valid_cnt++;
                    if (valid_cnt > 1) break;
                    unique_b = ub;
                    unique_nxt = probe;
                }
            }
            if (valid_cnt != 1) break;
            det.push_back(static_cast<char>(unique_b));
            cur = unique_nxt;
        }
        if (det.empty()) return {};
        auto enc = tok.encode(det, false, false);
        std::vector<int32_t> valid_prefix;
        State verify = m_state;
        for (int32_t tid : enc) {
            if (tid < 0 || tid >= m_vocab_size || m_is_stop[static_cast<size_t>(tid)] || m_is_special[static_cast<size_t>(tid)]) {
                break;
            }
            if (!try_advance_token(verify, tid)) break;
            valid_prefix.push_back(tid);
        }
        return valid_prefix;
    }

    static JsonConstraint from_openai_tools(
        const BPETokenizer& tok,
        const std::string& tools_json_str,
        const std::string& tool_choice_json_str = ""
    ) {
        JVal t_arr = parse_json_document(tools_json_str);
        JVal tc_doc;
        const JVal* tc_ptr = nullptr;
        if (!tool_choice_json_str.empty()) {
            tc_doc = parse_json_document(tool_choice_json_str);
            tc_ptr = &tc_doc;
        }
        std::unordered_set<int32_t> stops;
        if (tok.eos_id() >= 0) stops.insert(tok.eos_id());
        return from_openai_tools(t_arr, tc_ptr, tok, static_cast<int>(tok.vocab_size()), stops);
    }

    static JsonConstraint from_openai_tools(
        const JVal& tools_arr,
        const JVal* tool_choice,
        const BPETokenizer& tok,
        int model_vocab_size,
        const std::unordered_set<int32_t>& stop_ids
    ) {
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
        if (names.empty()) throw std::invalid_argument("No matching function definition in tools");
        std::string name_schema;
        if (names.size() == 1) {
            name_schema = "{\"const\":" + encode_json_string_literal(names[0]) + "}";
        } else {
            name_schema = "{\"enum\":[";
            for (size_t i = 0; i < names.size(); ++i) {
                if (i > 0) name_schema.push_back(',');
                name_schema += encode_json_string_literal(names[i]);
            }
            name_schema += "]}";
            selected_params = nullptr;
        }
        std::string arg_schema = (selected_params && selected_params->type == JVal::Obj)
            ? dump_json_value(*selected_params)
            : "{\"type\":\"object\"}";
        std::string full_schema =
            "{\"type\":\"object\",\"properties\":{\"name\":" + name_schema +
            ",\"arguments\":" + arg_schema +
            "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}";
        return from_schema(full_schema, tok, model_vocab_size, stop_ids);
    }

private:
    class MiniParser {
    public:
        explicit MiniParser(const std::string& s) : m_s(s), m_n(s.size()) {}

        JVal parse_root() {
            skip_ws();
            JVal v = parse_val();
            skip_ws();
            if (m_i != m_n) throw std::invalid_argument("Trailing characters in JSON Schema");
            return v;
        }

    private:
        void skip_ws() {
            while (m_i < m_n && (m_s[m_i] == ' ' || m_s[m_i] == '\t' || m_s[m_i] == '\n' || m_s[m_i] == '\r')) m_i++;
        }

        char peek() const {
            if (m_i >= m_n) throw std::invalid_argument("Unexpected end of JSON Schema");
            return m_s[m_i];
        }

        JVal parse_val() {
            skip_ws();
            char c = peek();
            if (c == '{') return parse_obj();
            if (c == '[') return parse_arr();
            if (c == '"') {
                JVal v; v.type = JVal::Str; v.s_val = parse_str(); return v;
            }
            if (c == 't' && m_s.compare(m_i, 4, "true") == 0) {
                m_i += 4; JVal v; v.type = JVal::Bool; v.b_val = true; return v;
            }
            if (c == 'f' && m_s.compare(m_i, 5, "false") == 0) {
                m_i += 5; JVal v; v.type = JVal::Bool; v.b_val = false; return v;
            }
            if (c == 'n' && m_s.compare(m_i, 4, "null") == 0) {
                m_i += 4; JVal v; v.type = JVal::Null; return v;
            }
            if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_num();
            throw std::invalid_argument("Invalid token in JSON Schema");
        }

        std::string parse_str() {
            if (peek() != '"') throw std::invalid_argument("Expected '\"'");
            m_i++;
            std::string out;
            while (m_i < m_n) {
                char c = m_s[m_i++];
                if (c == '"') return out;
                if (c == '\\') {
                    if (m_i >= m_n) throw std::invalid_argument("Unterminated escape in JSON Schema");
                    char e = m_s[m_i++];
                    switch (e) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            if (m_i + 4 > m_n) throw std::invalid_argument("Short \\u escape");
                            uint32_t cp = 0;
                            for (int k = 0; k < 4; ++k) {
                                char hc = m_s[m_i++];
                                cp <<= 4;
                                if (hc >= '0' && hc <= '9') cp |= (uint32_t)(hc - '0');
                                else if (hc >= 'a' && hc <= 'f') cp |= (uint32_t)(hc - 'a' + 10);
                                else if (hc >= 'A' && hc <= 'F') cp |= (uint32_t)(hc - 'A' + 10);
                                else throw std::invalid_argument("Invalid hex in \\u escape");
                            }
                            if (cp < 0x80U) out.push_back(static_cast<char>(cp));
                            else if (cp < 0x800U) {
                                out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                            } else {
                                out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
                                out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                            }
                            break;
                        }
                        default: throw std::invalid_argument("Invalid escape char");
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw std::invalid_argument("Unterminated string in JSON Schema");
        }

        JVal parse_num() {
            size_t start = m_i;
            if (m_s[m_i] == '-') m_i++;
            while (m_i < m_n && std::isdigit(static_cast<unsigned char>(m_s[m_i]))) m_i++;
            if (m_i < m_n && m_s[m_i] == '.') {
                m_i++;
                while (m_i < m_n && std::isdigit(static_cast<unsigned char>(m_s[m_i]))) m_i++;
            }
            if (m_i < m_n && (m_s[m_i] == 'e' || m_s[m_i] == 'E')) {
                m_i++;
                if (m_i < m_n && (m_s[m_i] == '+' || m_s[m_i] == '-')) m_i++;
                while (m_i < m_n && std::isdigit(static_cast<unsigned char>(m_s[m_i]))) m_i++;
            }
            JVal v;
            v.type = JVal::Num;
            v.n_val = std::stod(m_s.substr(start, m_i - start));
            return v;
        }

        JVal parse_arr() {
            m_i++;
            JVal v; v.type = JVal::Arr;
            skip_ws();
            if (peek() == ']') { m_i++; return v; }
            while (true) {
                v.arr.push_back(parse_val());
                skip_ws();
                char c = peek();
                if (c == ']') { m_i++; return v; }
                if (c != ',') throw std::invalid_argument("Expected ',' or ']' in JSON Schema array");
                m_i++;
            }
        }

        JVal parse_obj() {
            m_i++;
            JVal v; v.type = JVal::Obj;
            skip_ws();
            if (peek() == '}') { m_i++; return v; }
            while (true) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (peek() != ':') throw std::invalid_argument("Expected ':' in JSON Schema object");
                m_i++;
                JVal val = parse_val();
                v.obj.emplace_back(std::move(k), std::move(val));
                skip_ws();
                char c = peek();
                if (c == '}') { m_i++; return v; }
                if (c != ',') throw std::invalid_argument("Expected ',' or '}' in JSON Schema object");
                m_i++;
            }
        }

        const std::string& m_s;
        size_t m_n = 0;
        size_t m_i = 0;
    };

    static std::string jval_to_json_literal(const JVal& v) {
        if (v.type == JVal::Str) return encode_json_string_literal(v.s_val);
        if (v.type == JVal::Bool) return v.b_val ? "true" : "false";
        if (v.type == JVal::Null) return "null";
        if (v.type == JVal::Num) {
            int64_t iv = static_cast<int64_t>(v.n_val);
            if (static_cast<double>(iv) == v.n_val) return std::to_string(iv);
            return std::to_string(v.n_val);
        }
        throw std::invalid_argument("Enum / const supports primitive literals");
    }

    int compile_schema_val(const JVal& v) {
        if (v.type != JVal::Obj) return 0;
        SchemaNode node{};

        const JVal* const_v = v.find("const");
        const JVal* enum_v = v.find("enum");
        if (const_v) {
            node.kind = NodeKind::String;
            node.has_enum = true;
            node.enum_literals.push_back(jval_to_json_literal(*const_v));
            int idx = static_cast<int>(m_nodes.size());
            m_nodes.push_back(std::move(node));
            return idx;
        }
        if (enum_v && enum_v->type == JVal::Arr && !enum_v->arr.empty()) {
            if (enum_v->arr.size() > 64) throw std::invalid_argument("JSON Schema enum supports up to 64 literals");
            node.kind = NodeKind::String;
            node.has_enum = true;
            for (const auto& ev : enum_v->arr) node.enum_literals.push_back(jval_to_json_literal(ev));
            int idx = static_cast<int>(m_nodes.size());
            m_nodes.push_back(std::move(node));
            return idx;
        }

        std::string ty = "any";
        if (const JVal* tv = v.find("type")) {
            if (tv->type == JVal::Str) ty = tv->s_val;
        }
        if (ty == "any" && v.find("properties") != nullptr) ty = "object";
        if (ty == "any" && v.find("items") != nullptr) ty = "array";

        int my_idx = static_cast<int>(m_nodes.size());
        m_nodes.push_back(node);

        if (ty == "object") {
            SchemaNode on{};
            on.kind = NodeKind::Object;
            const JVal* props = v.find("properties");
            on.additional_props = (props == nullptr);
            if (const JVal* ap = v.find("additionalProperties")) {
                if (ap->type == JVal::Bool) on.additional_props = ap->b_val;
            }
            std::unordered_set<std::string> req_set;
            if (const JVal* rq = v.find("required")) {
                if (rq->type == JVal::Arr) {
                    for (const auto& item : rq->arr) {
                        if (item.type == JVal::Str) req_set.insert(item.s_val);
                    }
                }
            }
            if (props && props->type == JVal::Obj) {
                if (props->obj.size() > 64) throw std::invalid_argument("Object schema supports up to 64 properties");
                for (size_t i = 0; i < props->obj.size(); ++i) {
                    const std::string& pname = props->obj[i].first;
                    int child_idx = compile_schema_val(props->obj[i].second);
                    on.prop_names.push_back(pname);
                    on.prop_literals.push_back(encode_json_string_literal(pname));
                    on.prop_schemas.push_back(child_idx);
                    if (req_set.count(pname) > 0) {
                        on.required_mask |= (1ULL << i);
                    }
                }
            }
            m_nodes[static_cast<size_t>(my_idx)] = std::move(on);
        } else if (ty == "array") {
            SchemaNode an{};
            an.kind = NodeKind::Array;
            if (const JVal* it = v.find("items")) an.item_schema = compile_schema_val(*it);
            if (const JVal* mni = v.find("minItems")) {
                if (mni->type == JVal::Num) an.min_items = std::max(0, static_cast<int>(mni->n_val));
            }
            if (const JVal* mxi = v.find("maxItems")) {
                if (mxi->type == JVal::Num) an.max_items = std::max(0, static_cast<int>(mxi->n_val));
            }
            m_nodes[static_cast<size_t>(my_idx)] = std::move(an);
        } else if (ty == "string") {
            m_nodes[static_cast<size_t>(my_idx)].kind = NodeKind::String;
        } else if (ty == "integer") {
            m_nodes[static_cast<size_t>(my_idx)].kind = NodeKind::Integer;
        } else if (ty == "number") {
            m_nodes[static_cast<size_t>(my_idx)].kind = NodeKind::Number;
        } else if (ty == "boolean") {
            m_nodes[static_cast<size_t>(my_idx)].kind = NodeKind::Boolean;
        } else if (ty == "null") {
            m_nodes[static_cast<size_t>(my_idx)].kind = NodeKind::NullVal;
        } else {
            m_nodes[static_cast<size_t>(my_idx)].kind = NodeKind::Any;
        }
        return my_idx;
    }

    void init_vocab(const BPETokenizer& tok, int model_vocab_size, const std::unordered_set<int32_t>& stop_ids) {
        m_vocab_size = model_vocab_size;
        int tok_v = tok.vocab_size();
        m_tok_off.assign(static_cast<size_t>(m_vocab_size), 0U);
        m_tok_len.assign(static_cast<size_t>(m_vocab_size), 0U);
        m_is_special.assign(static_cast<size_t>(m_vocab_size), 1U);
        m_is_stop.assign(static_cast<size_t>(m_vocab_size), 0U);
        m_byte_pool.clear();
        m_stop_list.clear();

        for (int32_t sid : stop_ids) {
            if (sid >= 0 && sid < m_vocab_size) {
                m_is_stop[static_cast<size_t>(sid)] = 1U;
                m_stop_list.push_back(sid);
            }
        }
        if (tok.eos_id() >= 0 && tok.eos_id() < m_vocab_size && !m_is_stop[static_cast<size_t>(tok.eos_id())]) {
            m_is_stop[static_cast<size_t>(tok.eos_id())] = 1U;
            m_stop_list.push_back(static_cast<int32_t>(tok.eos_id()));
        }

        int lim = std::min(m_vocab_size, tok_v);
        for (int32_t id = 0; id < lim; ++id) {
            if (m_is_stop[static_cast<size_t>(id)]) continue;
            bool is_sp = false;
            std::string raw = tok.token_raw_bytes(id, &is_sp);
            if (is_sp || raw.empty()) {
                m_is_special[static_cast<size_t>(id)] = 1U;
                continue;
            }
            m_is_special[static_cast<size_t>(id)] = 0U;
            m_tok_off[static_cast<size_t>(id)] = static_cast<uint32_t>(m_byte_pool.size());
            m_tok_len[static_cast<size_t>(id)] = static_cast<uint16_t>(raw.size());
            m_byte_pool.insert(m_byte_pool.end(), raw.begin(), raw.end());
        }
    }

    static bool is_ws(uint8_t b) {
        return b == ' ' || b == '\n';
    }

    static bool is_hex(uint8_t b) {
        return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
    }

    static bool step_utf8_string_byte(
        uint8_t b, uint8_t& esc, uint8_t& uhex, uint8_t& utf8_rem, uint8_t& utf8_lead, bool& closed
    ) {
        closed = false;
        if (utf8_rem > 0) {
            if ((b & 0xC0U) != 0x80U) return false;
            if (utf8_lead == 0xE0U && b < 0xA0U) return false;
            if (utf8_lead == 0xEDU && b >= 0xA0U) return false;
            if (utf8_lead == 0xF0U && b < 0x90U) return false;
            if (utf8_lead == 0xF4U && b >= 0x90U) return false;
            utf8_lead = 0;
            utf8_rem--;
            return true;
        }
        if (uhex > 0) {
            if (!is_hex(b)) return false;
            uhex--;
            return true;
        }
        if (esc) {
            esc = 0;
            if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') return true;
            if (b == 'u') { uhex = 4; return true; }
            return false;
        }
        if (b == '"') { closed = true; return true; }
        if (b == '\\') { esc = 1; return true; }
        if (b < 0x20U) return false;
        if (b < 0x80U) return true;
        if (b >= 0xC2U && b <= 0xDFU) { utf8_rem = 1; utf8_lead = 0; return true; }
        if (b >= 0xE0U && b <= 0xEFU) { utf8_rem = 2; utf8_lead = b; return true; }
        if (b >= 0xF0U && b <= 0xF4U) { utf8_rem = 3; utf8_lead = b; return true; }
        return false;
    }

    bool step_byte(State& st, uint8_t b) const {
        for (int guard = 0; guard < 8; ++guard) {
            if (st.lex == LexKind::FreeString) {
                bool closed = false;
                if (!step_utf8_string_byte(b, st.str_esc, st.str_uhex, st.str_utf8_rem, st.str_utf8_lead, closed)) return false;
                if (closed) st.lex = LexKind::None;
                return true;
            }
            if (st.lex == LexKind::EnumLiteral) {
                const SchemaNode& sn = m_nodes[static_cast<size_t>(st.enum_schema)];
                uint64_t next_m = 0;
                uint64_t done_m = 0;
                for (size_t i = 0; i < sn.enum_literals.size(); ++i) {
                    if (((st.enum_mask >> i) & 1ULL) == 0ULL) continue;
                    const std::string& lit = sn.enum_literals[i];
                    if (st.lit_pos < lit.size() && static_cast<uint8_t>(lit[st.lit_pos]) == b) {
                        if (static_cast<size_t>(st.lit_pos) + 1U == lit.size()) done_m |= (1ULL << i);
                        else next_m |= (1ULL << i);
                    }
                }
                if (done_m != 0 && next_m == 0) {
                    st.lex = LexKind::None;
                    return true;
                }
                if (next_m != 0) {
                    st.enum_mask = next_m;
                    st.lit_pos++;
                    return true;
                }
                return false;
            }
            if (st.lex == LexKind::FixedLiteral) {
                const char* target = (st.fixed_id == 0) ? "true" : ((st.fixed_id == 1) ? "false" : "null");
                size_t tlen = (st.fixed_id == 1) ? 5U : 4U;
                if (st.lit_pos >= tlen || static_cast<uint8_t>(target[st.lit_pos]) != b) return false;
                st.lit_pos++;
                if (st.lit_pos == tlen) st.lex = LexKind::None;
                return true;
            }
            if (st.lex == LexKind::Number) {
                switch (st.num_phase) {
                    case NumPhase::AfterMinus:
                        if (b == '0') { st.num_phase = NumPhase::Zero; return true; }
                        if (b >= '1' && b <= '9') { st.num_phase = NumPhase::IntDigits; return true; }
                        return false;
                    case NumPhase::Zero:
                        if (b >= '0' && b <= '9') return false;
                        if (!st.num_int_only && b == '.') { st.num_phase = NumPhase::AfterDot; return true; }
                        if (!st.num_int_only && (b == 'e' || b == 'E')) { st.num_phase = NumPhase::ExpSign; return true; }
                        st.lex = LexKind::None;
                        continue;
                    case NumPhase::IntDigits:
                        if (b >= '0' && b <= '9') return true;
                        if (!st.num_int_only && b == '.') { st.num_phase = NumPhase::AfterDot; return true; }
                        if (!st.num_int_only && (b == 'e' || b == 'E')) { st.num_phase = NumPhase::ExpSign; return true; }
                        st.lex = LexKind::None;
                        continue;
                    case NumPhase::AfterDot:
                        if (b >= '0' && b <= '9') { st.num_phase = NumPhase::FracDigits; return true; }
                        return false;
                    case NumPhase::FracDigits:
                        if (b >= '0' && b <= '9') return true;
                        if (b == 'e' || b == 'E') { st.num_phase = NumPhase::ExpSign; return true; }
                        st.lex = LexKind::None;
                        continue;
                    case NumPhase::ExpSign:
                        if (b == '+' || b == '-') { st.num_phase = NumPhase::ExpNeedDigit; return true; }
                        if (b >= '0' && b <= '9') { st.num_phase = NumPhase::ExpDigits; return true; }
                        return false;
                    case NumPhase::ExpNeedDigit:
                        if (b >= '0' && b <= '9') { st.num_phase = NumPhase::ExpDigits; return true; }
                        return false;
                    case NumPhase::ExpDigits:
                        if (b >= '0' && b <= '9') return true;
                        st.lex = LexKind::None;
                        continue;
                }
            }

            if (st.depth == 0) {
                if (!is_ws(b) || st.ws_run >= 2) return false;
                st.ws_run++;
                return true;
            }

            Frame& top = st.stack[st.depth - 1];
            const SchemaNode& sn = m_nodes[static_cast<size_t>(top.schema_idx)];

            if (top.kind == FrameKind::ObjInKey) {
                if (top.key_free_str) {
                    bool closed = false;
                    if (!step_utf8_string_byte(b, top.key_esc, top.key_uhex, top.key_utf8_rem, top.key_utf8_lead, closed)) return false;
                    if (closed) {
                        top.kind = FrameKind::ObjExpectColon;
                        top.active_prop = -1;
                    }
                    return true;
                }
                uint64_t next_m = 0;
                int matched_p = -1;
                for (size_t p = 0; p < sn.prop_literals.size(); ++p) {
                    if (((top.cand_mask >> p) & 1ULL) == 0ULL) continue;
                    const std::string& plit = sn.prop_literals[p];
                    if (top.key_pos < plit.size() && static_cast<uint8_t>(plit[top.key_pos]) == b) {
                        if (static_cast<size_t>(top.key_pos) + 1U == plit.size()) matched_p = static_cast<int>(p);
                        else next_m |= (1ULL << p);
                    }
                }
                if (matched_p >= 0 && next_m == 0) {
                    top.visited_mask |= (1ULL << matched_p);
                    top.active_prop = static_cast<int16_t>(matched_p);
                    top.kind = FrameKind::ObjExpectColon;
                    return true;
                }
                if (next_m != 0) {
                    top.cand_mask = next_m;
                    top.key_pos++;
                    return true;
                }
                return false;
            }

            if (is_ws(b)) {
                if (!st.root_started || st.ws_run >= 2) return false;
                st.ws_run++;
                return true;
            }
            st.ws_run = 0;

            if (top.kind == FrameKind::ObjAfterOpen || top.kind == FrameKind::ObjExpectKey) {
                if (b == '}' && top.kind == FrameKind::ObjAfterOpen) {
                    if ((top.visited_mask & sn.required_mask) != sn.required_mask) return false;
                    st.depth--;
                    return true;
                }
                if (b != '"') return false;
                uint64_t avail = 0;
                for (size_t p = 0; p < sn.prop_literals.size(); ++p) {
                    if (((top.visited_mask >> p) & 1ULL) == 0ULL) avail |= (1ULL << p);
                }
                if (avail != 0 && !sn.additional_props) {
                    top.kind = FrameKind::ObjInKey;
                    top.key_free_str = 0;
                    top.cand_mask = avail;
                    top.key_pos = 1;
                    return true;
                }
                if (sn.additional_props) {
                    top.kind = FrameKind::ObjInKey;
                    top.key_free_str = 1;
                    top.key_esc = 0;
                    top.key_uhex = 0;
                    top.key_utf8_rem = 0;
                    top.key_utf8_lead = 0;
                    return true;
                }
                return false;
            }

            if (top.kind == FrameKind::ObjExpectColon) {
                if (b != ':') return false;
                int child_s = (top.active_prop >= 0) ? sn.prop_schemas[static_cast<size_t>(top.active_prop)] : 0;
                top.kind = FrameKind::ObjAfterVal;
                if (st.depth >= 32) return false;
                Frame vf{};
                vf.kind = FrameKind::ExpectValue;
                vf.schema_idx = static_cast<int16_t>(child_s);
                st.stack[st.depth++] = vf;
                return true;
            }

            if (top.kind == FrameKind::ObjAfterVal) {
                if (b == '}') {
                    if ((top.visited_mask & sn.required_mask) != sn.required_mask) return false;
                    st.depth--;
                    return true;
                }
                if (b == ',') {
                    uint64_t all_props_mask = (sn.prop_literals.size() >= 64)
                        ? ~0ULL
                        : ((1ULL << sn.prop_literals.size()) - 1ULL);
                    bool has_unvisited = (top.visited_mask & all_props_mask) != all_props_mask;
                    if (!sn.additional_props && !has_unvisited) return false;
                    top.kind = FrameKind::ObjExpectKey;
                    return true;
                }
                return false;
            }

            if (top.kind == FrameKind::ArrAfterOpen) {
                if (b == ']') {
                    if (sn.min_items > 0) return false;
                    st.depth--;
                    return true;
                }
                if (sn.max_items <= 0 || st.depth >= 32) return false;
                top.kind = FrameKind::ArrAfterVal;
                top.count = 1;
                Frame vf{};
                vf.kind = FrameKind::ExpectValue;
                vf.schema_idx = static_cast<int16_t>(sn.item_schema);
                st.stack[st.depth++] = vf;
                continue;
            }

            if (top.kind == FrameKind::ArrAfterVal) {
                if (b == ']') {
                    if (top.count < sn.min_items) return false;
                    st.depth--;
                    return true;
                }
                if (b == ',') {
                    if (top.count >= sn.max_items || st.depth >= 32) return false;
                    top.count++;
                    Frame vf{};
                    vf.kind = FrameKind::ExpectValue;
                    vf.schema_idx = static_cast<int16_t>(sn.item_schema);
                    st.stack[st.depth++] = vf;
                    return true;
                }
                return false;
            }

            if (top.kind == FrameKind::ExpectValue) {
                bool is_root = (!st.root_started && st.depth == 1);
                NodeKind nk = sn.kind;

                if (sn.has_enum) {
                    uint64_t m0 = 0, done0 = 0;
                    for (size_t i = 0; i < sn.enum_literals.size(); ++i) {
                        const std::string& lit = sn.enum_literals[i];
                        if (!lit.empty() && static_cast<uint8_t>(lit[0]) == b) {
                            if (lit.size() == 1) done0 |= (1ULL << i);
                            else m0 |= (1ULL << i);
                        }
                    }
                    if (m0 == 0 && done0 == 0) return false;
                    int16_t sidx = top.schema_idx;
                    st.depth--;
                    if (is_root) { st.root_started = true; st.root_self_delimited = true; }
                    if (m0 != 0) {
                        st.lex = LexKind::EnumLiteral;
                        st.enum_schema = sidx;
                        st.enum_mask = m0;
                        st.lit_pos = 1;
                    }
                    return true;
                }

                if (b == '{' && (nk == NodeKind::Object || nk == NodeKind::Any || nk == NodeKind::AnyContainer)) {
                    if (is_root) { st.root_started = true; st.root_self_delimited = true; }
                    top.kind = FrameKind::ObjAfterOpen;
                    top.visited_mask = 0;
                    return true;
                }
                if (b == '[' && (nk == NodeKind::Array || nk == NodeKind::Any || nk == NodeKind::AnyContainer)) {
                    if (is_root) { st.root_started = true; st.root_self_delimited = true; }
                    top.kind = FrameKind::ArrAfterOpen;
                    top.count = 0;
                    return true;
                }
                if (b == '"' && (nk == NodeKind::String || nk == NodeKind::Any)) {
                    st.depth--;
                    if (is_root) { st.root_started = true; st.root_self_delimited = true; }
                    st.lex = LexKind::FreeString;
                    st.str_esc = 0;
                    st.str_uhex = 0;
                    st.str_utf8_rem = 0;
                    st.str_utf8_lead = 0;
                    return true;
                }
                if ((b == 't' || b == 'f') && (nk == NodeKind::Boolean || nk == NodeKind::Any)) {
                    st.depth--;
                    if (is_root) { st.root_started = true; st.root_self_delimited = true; }
                    st.lex = LexKind::FixedLiteral;
                    st.fixed_id = (b == 't') ? 0 : 1;
                    st.lit_pos = 1;
                    return true;
                }
                if (b == 'n' && (nk == NodeKind::NullVal || nk == NodeKind::Any)) {
                    st.depth--;
                    if (is_root) { st.root_started = true; st.root_self_delimited = true; }
                    st.lex = LexKind::FixedLiteral;
                    st.fixed_id = 2;
                    st.lit_pos = 1;
                    return true;
                }
                if ((b == '-' || (b >= '0' && b <= '9')) && (nk == NodeKind::Integer || nk == NodeKind::Number || nk == NodeKind::Any)) {
                    st.depth--;
                    if (is_root) { st.root_started = true; st.root_self_delimited = false; }
                    st.lex = LexKind::Number;
                    st.num_int_only = (nk == NodeKind::Integer);
                    if (b == '-') st.num_phase = NumPhase::AfterMinus;
                    else if (b == '0') st.num_phase = NumPhase::Zero;
                    else st.num_phase = NumPhase::IntDigits;
                    return true;
                }
                return false;
            }
            return false;
        }
        return false;
    }

    std::vector<SchemaNode> m_nodes;
    int m_root_idx = 0;
    int m_vocab_size = 0;
    std::vector<uint8_t> m_byte_pool;
    std::vector<uint32_t> m_tok_off;
    std::vector<uint16_t> m_tok_len;
    std::vector<uint8_t> m_is_special;
    std::vector<uint8_t> m_is_stop;
    std::vector<int32_t> m_stop_list;
    State m_state{};
    std::vector<uint32_t> m_bitmask_buf;
};

}

#endif
