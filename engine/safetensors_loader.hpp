#ifndef APPLE7_SAFETENSORS_LOADER_HPP
#define APPLE7_SAFETENSORS_LOADER_HPP

// =============================================================================
// safetensors_loader.hpp
// Zero-dependency C++17 .safetensors + MLX Q4_G64 weight-slice loader &
// config.json inspector for the Apple7 M1 Metal + CPU-Parity Decode Engine.
//
// Features:
//   - Strict bounds-checked 8-byte LE safetensors header parser
//   - Supports single model.safetensors and sharded model.safetensors.index.json
//   - On-demand tensor slice reads via fseek/fread (never loads full checkpoint)
//   - DTypes: F16, BF16, F32, U32, I32, U8 (+ I8/I16/U16/I64/U64/F64/BOOL)
//   - MLX 4-bit quantized linear (<prefix>.weight [N, K/8] U32 +
//     <prefix>.scales [N, K/64] F16/BF16/F32 + <prefix>.biases [N, K/64])
//     -> exact Q4G64Block packing (36 B / 64 weights, w = q * scale + bias)
//   - Synthetic safetensors writer for deterministic round-trip unit testing
// =============================================================================

#include "cpu_ref_ops.hpp"
#include "q4_types.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <cerrno>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace a7 {

// -----------------------------------------------------------------------------
// BF16 <-> FP32 helpers (round-to-nearest-even)
// -----------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN -> quiet NaN
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

// -----------------------------------------------------------------------------
// Minimal, zero-dependency, bounds-checked JSON parser (max depth 32)
// -----------------------------------------------------------------------------
struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    bool is_int = false;
    std::string sval;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }

    uint64_t as_u64(uint64_t fallback = 0u) const {
        if (kind != Kind::Number) return fallback;
        if (is_int && ival >= 0) return static_cast<uint64_t>(ival);
        if (nval >= 0.0) return static_cast<uint64_t>(nval);
        return fallback;
    }

    double as_double(double fallback = 0.0) const {
        if (kind != Kind::Number) return fallback;
        return is_int ? static_cast<double>(ival) : nval;
    }

    bool as_bool(bool fallback = false) const {
        return (kind == Kind::Bool) ? bval : fallback;
    }

    std::string as_string(const std::string& fallback = "") const {
        return (kind == Kind::String) ? sval : fallback;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s), pos_(0u) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, 0, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing characters after JSON root";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 32;
    const std::string& s_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool parse_value(JsonVal& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "unexpected end of JSON";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth + 1, err);
        if (c == '[') return parse_array(out, depth + 1, err);
        if (c == '"') {
            out.kind = JsonVal::Kind::String;
            return parse_string(out.sval, err);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.kind = JsonVal::Kind::Bool;
            out.bval = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.kind = JsonVal::Kind::Bool;
            out.bval = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.kind = JsonVal::Kind::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        err = std::string("unexpected JSON character '") + c + "'";
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "expected quote";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    err = "unterminated escape in JSON string";
                    return false;
                }
                const char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            err = "short \\u escape in JSON string";
                            return false;
                        }
                        uint32_t cp = 0u;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4u;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else {
                                err = "invalid hex digit in \\u escape";
                                return false;
                            }
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        err = "unknown escape sequence in JSON string";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_number(JsonVal& out, std::string& err) {
        const size_t start = pos_;
        bool is_float = false;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err = "invalid JSON number";
            return false;
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid fractional JSON number";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid exponent in JSON number";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string tok = s_.substr(start, pos_ - start);
        out.kind = JsonVal::Kind::Number;
        char* endp = nullptr;
        out.nval = std::strtod(tok.c_str(), &endp);
        if (!is_float) {
            char* iend = nullptr;
            const long long iv = std::strtoll(tok.c_str(), &iend, 10);
            if (iend && *iend == '\0') {
                out.ival = static_cast<int64_t>(iv);
                out.is_int = true;
            }
        }
        return true;
    }

    bool parse_array(JsonVal& out, int depth, std::string& err) {
        ++pos_; // '['
        out.kind = JsonVal::Kind::Array;
        out.arr.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonVal elem;
            if (!parse_value(elem, depth, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated JSON array";
                return false;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or ']' in JSON array";
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(JsonVal& out, int depth, std::string& err) {
        ++pos_; // '{'
        out.kind = JsonVal::Kind::Object;
        out.obj.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "expected ':' after JSON object key";
                return false;
            }
            ++pos_;
            JsonVal val;
            if (!parse_value(val, depth, err)) return false;
            out.obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated JSON object";
                return false;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or '}' in JSON object";
                return false;
            }
            ++pos_;
        }
    }
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Safetensors DType & Tensor Metadata
// -----------------------------------------------------------------------------
enum class SafetensorsDType {
    F16,
    BF16,
    F32,
    F64,
    U32,
    I32,
    U16,
    I16,
    U8,
    I8,
    U64,
    I64,
    BOOL,
    UNKNOWN
};

inline SafetensorsDType parse_safetensors_dtype(const std::string& s) {
    if (s == "F16")  return SafetensorsDType::F16;
    if (s == "BF16") return SafetensorsDType::BF16;
    if (s == "F32")  return SafetensorsDType::F32;
    if (s == "F64")  return SafetensorsDType::F64;
    if (s == "U32")  return SafetensorsDType::U32;
    if (s == "I32")  return SafetensorsDType::I32;
    if (s == "U16")  return SafetensorsDType::U16;
    if (s == "I16")  return SafetensorsDType::I16;
    if (s == "U8")   return SafetensorsDType::U8;
    if (s == "I8")   return SafetensorsDType::I8;
    if (s == "U64")  return SafetensorsDType::U64;
    if (s == "I64")  return SafetensorsDType::I64;
    if (s == "BOOL") return SafetensorsDType::BOOL;
    return SafetensorsDType::UNKNOWN;
}

inline const char* dtype_name(SafetensorsDType dt) {
    switch (dt) {
        case SafetensorsDType::F16:  return "F16";
        case SafetensorsDType::BF16: return "BF16";
        case SafetensorsDType::F32:  return "F32";
        case SafetensorsDType::F64:  return "F64";
        case SafetensorsDType::U32:  return "U32";
        case SafetensorsDType::I32:  return "I32";
        case SafetensorsDType::U16:  return "U16";
        case SafetensorsDType::I16:  return "I16";
        case SafetensorsDType::U8:   return "U8";
        case SafetensorsDType::I8:   return "I8";
        case SafetensorsDType::U64:  return "U64";
        case SafetensorsDType::I64:  return "I64";
        case SafetensorsDType::BOOL: return "BOOL";
        default:                     return "UNKNOWN";
    }
}

inline size_t dtype_elem_bytes(SafetensorsDType dt) {
    switch (dt) {
        case SafetensorsDType::U8:
        case SafetensorsDType::I8:
        case SafetensorsDType::BOOL: return 1u;
        case SafetensorsDType::F16:
        case SafetensorsDType::BF16:
        case SafetensorsDType::U16:
        case SafetensorsDType::I16:  return 2u;
        case SafetensorsDType::F32:
        case SafetensorsDType::U32:
        case SafetensorsDType::I32:  return 4u;
        case SafetensorsDType::F64:
        case SafetensorsDType::U64:
        case SafetensorsDType::I64:  return 8u;
        default:                     return 0u;
    }
}

struct TensorInfo {
    std::string name;
    SafetensorsDType dtype = SafetensorsDType::UNKNOWN;
    std::vector<uint64_t> shape;
    uint64_t data_begin = 0u;
    uint64_t data_end = 0u;
    std::string shard_path;
    uint64_t data_base_offset = 0u; // 8 + header_len in shard_path

    uint64_t nbytes() const { return data_end - data_begin; }
    uint64_t numel() const {
        if (shape.empty()) return 1u;
        uint64_t n = 1u;
        for (uint64_t d : shape) n *= d;
        return n;
    }
};

// -----------------------------------------------------------------------------
// config.json Model Dimension Inspector
// -----------------------------------------------------------------------------
struct ModelConfigInfo {
    bool loaded = false;
    std::string model_type;
    uint32_t hidden_size = 0u;
    uint32_t num_hidden_layers = 0u;
    uint32_t vocab_size = 0u;
    uint32_t num_attention_heads = 0u;
    uint32_t kv_lora_rank = 0u;
    uint32_t qk_rope_head_dim = 0u;
    uint32_t n_routed_experts = 0u;
    uint32_t num_experts_per_tok = 0u;
    uint32_t quant_group_size = 0u;
    uint32_t quant_bits = 0u;
    uint32_t num_key_value_heads = 0u;
    uint32_t intermediate_size = 0u;
    uint32_t head_dim = 0u;
    uint32_t max_position_embeddings = 0u;
    uint32_t bos_token_id = 0u;
    uint32_t eos_token_id = 0u;
    double   rms_norm_eps = 1e-6;
    double   rope_theta = 10000.0;
    bool     tie_word_embeddings = false;
};

namespace detail {

inline bool path_is_dir(const std::string& p) {
    struct stat st{};
    return (::stat(p.c_str(), &st) == 0) && S_ISDIR(st.st_mode);
}

inline bool path_exists(const std::string& p) {
    struct stat st{};
    return (::stat(p.c_str(), &st) == 0);
}

inline bool file_size_bytes(const std::string& p, uint64_t& out_size) {
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
}

inline std::string parent_dir(const std::string& p) {
    const size_t pos = p.find_last_of('/');
    return (pos == std::string::npos) ? std::string(".") : p.substr(0, pos);
}

inline std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty() || dir == ".") return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline uint64_t read_le64(const uint8_t b[8]) {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(b[i]) << (8u * static_cast<unsigned>(i));
    }
    return v;
}

inline void write_le64(uint8_t b[8], uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        b[i] = static_cast<uint8_t>((v >> (8u * static_cast<unsigned>(i))) & 0xFFu);
    }
}

inline bool read_file_text(const std::string& path, std::string& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

} // namespace detail

inline bool load_model_config(const std::string& dir_or_file, ModelConfigInfo& out, std::string& err) {
    out = ModelConfigInfo{};
    std::string cfg_path = dir_or_file;
    if (detail::path_is_dir(dir_or_file)) {
        cfg_path = detail::join_path(dir_or_file, "config.json");
    } else if (!detail::ends_with(dir_or_file, "config.json")) {
        cfg_path = detail::join_path(detail::parent_dir(dir_or_file), "config.json");
    }
    if (!detail::path_exists(cfg_path)) {
        err = "config.json not found at " + cfg_path;
        return false;
    }
    std::string txt;
    if (!detail::read_file_text(cfg_path, txt, err)) return false;

    JsonVal root;
    JsonParser parser(txt);
    if (!parser.parse(root, err) || root.kind != JsonVal::Kind::Object) {
        if (err.empty()) err = "config.json root is not an object";
        return false;
    }

    auto u32 = [&](const char* k) -> uint32_t {
        const JsonVal* v = root.get(k);
        return v ? static_cast<uint32_t>(v->as_u64(0u)) : 0u;
    };

    if (const JsonVal* mt = root.get("model_type")) out.model_type = mt->as_string();
    out.hidden_size         = u32("hidden_size");
    out.num_hidden_layers   = u32("num_hidden_layers");
    out.vocab_size          = u32("vocab_size");
    out.num_attention_heads = u32("num_attention_heads");
    out.kv_lora_rank        = u32("kv_lora_rank");
    out.qk_rope_head_dim    = u32("qk_rope_head_dim");
    out.n_routed_experts        = u32("n_routed_experts");
    out.num_experts_per_tok     = u32("num_experts_per_tok");
    out.num_key_value_heads     = u32("num_key_value_heads");
    out.intermediate_size       = u32("intermediate_size");
    out.head_dim                = u32("head_dim");
    out.max_position_embeddings = u32("max_position_embeddings");
    out.bos_token_id            = u32("bos_token_id");
    out.eos_token_id            = u32("eos_token_id");
    if (const JsonVal* eps = root.get("rms_norm_eps"))        out.rms_norm_eps        = eps->as_double(1e-6);
    if (const JsonVal* rt  = root.get("rope_theta"))          out.rope_theta          = rt->as_double(10000.0);
    if (const JsonVal* tie = root.get("tie_word_embeddings")) out.tie_word_embeddings = tie->as_bool(false);
    if (out.num_key_value_heads == 0u) out.num_key_value_heads = out.num_attention_heads;
    if (out.head_dim == 0u && out.num_attention_heads > 0u) {
        out.head_dim = out.hidden_size / out.num_attention_heads;
    }

    const JsonVal* q = root.get("quantization");
    if (!q) q = root.get("quantization_config");
    if (q && q->kind == JsonVal::Kind::Object) {
        if (const JsonVal* gs = q->get("group_size")) out.quant_group_size = static_cast<uint32_t>(gs->as_u64(0u));
        if (const JsonVal* bs = q->get("bits"))       out.quant_bits       = static_cast<uint32_t>(bs->as_u64(0u));
    }
    out.loaded = true;
    return true;
}

// -----------------------------------------------------------------------------
// No-Swap Loader Hygiene (Large-Read-Only F_NOCACHE) & I/O Telemetry
// -----------------------------------------------------------------------------
inline uint64_t get_peak_rss_bytes() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0ull;
    }
#ifdef __APPLE__
    // macOS getrusage ru_maxrss is reported in bytes
    return static_cast<uint64_t>(ru.ru_maxrss);
#else
    // Linux getrusage ru_maxrss is reported in KiB
    return static_cast<uint64_t>(ru.ru_maxrss) * 1024ull;
#endif
}

struct SafetensorsLoadOptions {
    bool     no_cache          = false;            // Enable F_NOCACHE (macOS) / pread path for large weight reads
    uint64_t nocache_min_bytes = 1048576ull;       // 1 MiB threshold; tiny headers/norms/biases stay cached
};

struct SafetensorsIoStats {
    uint64_t cached_reads   = 0ull;
    uint64_t cached_bytes   = 0ull;
    uint64_t nocache_reads  = 0ull;
    uint64_t nocache_bytes  = 0ull;
    double   load_wall_ms   = 0.0;
    uint64_t peak_rss_bytes = 0ull;
};

inline SafetensorsLoadOptions default_safetensors_load_options() {
    SafetensorsLoadOptions opts;
    const char* env_nc = std::getenv("ENGINE_NO_CACHE");
    if (env_nc && env_nc[0] != '\0' && std::strcmp(env_nc, "0") != 0) {
        opts.no_cache = true;
    }
    return opts;
}

// -----------------------------------------------------------------------------
// Safetensors Archive (single file or sharded index)
// -----------------------------------------------------------------------------
class SafetensorsArchive {
public:
    static constexpr uint64_t kMaxHeaderBytes = 128ull * 1024ull * 1024ull;

    SafetensorsArchive() : load_opts_(default_safetensors_load_options()) {}
    explicit SafetensorsArchive(const SafetensorsLoadOptions& opts) : load_opts_(opts) {}
    ~SafetensorsArchive() { close_uncached_fds(); }
    SafetensorsArchive(const SafetensorsArchive&) = delete;
    SafetensorsArchive& operator=(const SafetensorsArchive&) = delete;

    void set_load_options(const SafetensorsLoadOptions& opts) {
        if (!opts.no_cache) {
            close_uncached_fds();
        }
        load_opts_ = opts;
    }
    const SafetensorsLoadOptions& load_options() const { return load_opts_; }
    const SafetensorsIoStats& io_stats() const { return io_stats_; }
    void reset_io_stats() { io_stats_ = SafetensorsIoStats{}; }

    bool open(const std::string& path_or_dir, std::string& err) {
        close_uncached_fds();
        tensors_.clear();
        shard_files_.clear();
        io_stats_ = SafetensorsIoStats{};
        source_path_ = path_or_dir;

        if (detail::path_is_dir(path_or_dir)) {
            const std::string idx = detail::join_path(path_or_dir, "model.safetensors.index.json");
            const std::string single = detail::join_path(path_or_dir, "model.safetensors");
            if (detail::path_exists(idx)) {
                return open_sharded_index(idx, err);
            }
            if (detail::path_exists(single)) {
                return open_single_shard(single, nullptr, err);
            }
            err = "directory contains neither model.safetensors.index.json nor model.safetensors: " + path_or_dir;
            return false;
        }
        if (detail::ends_with(path_or_dir, ".index.json")) {
            return open_sharded_index(path_or_dir, err);
        }
        return open_single_shard(path_or_dir, nullptr, err);
    }

    size_t tensor_count() const { return tensors_.size(); }
    size_t shard_count() const { return shard_files_.size(); }
    const std::string& source_path() const { return source_path_; }
    const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    // Read exact raw bytes of one tensor slice without loading the full file.
    // Large weight reads (>= nocache_min_bytes) use pread + F_NOCACHE (macOS) when
    // no_cache is enabled; tiny reads (headers, norms, biases) stay on cached FILE*.
    bool read_tensor_bytes(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        const TensorInfo* ti = find(name);
        if (!ti) {
            err = "tensor not found: " + name;
            return false;
        }
        const uint64_t nbytes = ti->nbytes();
        out.resize(static_cast<size_t>(nbytes));
        if (nbytes == 0u) return true;

        const uint64_t abs_off = ti->data_base_offset + ti->data_begin;

        if (load_opts_.no_cache && nbytes >= load_opts_.nocache_min_bytes) {
            const int fd = get_or_open_uncached_fd(ti->shard_path, err);
            if (fd < 0) {
                return false;
            }
            uint64_t done = 0u;
            while (done < nbytes) {
                const ssize_t r = ::pread(
                    fd,
                    out.data() + done,
                    static_cast<size_t>(nbytes - done),
                    static_cast<off_t>(abs_off + done)
                );
                if (r < 0) {
                    if (errno == EINTR) continue;
                    err = "pread failed on shard: " + ti->shard_path;
                    return false;
                }
                if (r == 0) {
                    err = "short pread (EOF) on tensor '" + name + "'";
                    return false;
                }
                done += static_cast<uint64_t>(r);
            }
            ++io_stats_.nocache_reads;
            io_stats_.nocache_bytes += nbytes;
            return true;
        }

        std::FILE* fp = std::fopen(ti->shard_path.c_str(), "rb");
        if (!fp) {
            err = "failed to open shard for reading: " + ti->shard_path;
            return false;
        }
        if (std::fseek(fp, static_cast<long>(abs_off), SEEK_SET) != 0) {
            std::fclose(fp);
            err = "fseek failed on shard: " + ti->shard_path;
            return false;
        }
        const size_t got = std::fread(out.data(), 1u, static_cast<size_t>(nbytes), fp);
        std::fclose(fp);
        if (got != static_cast<size_t>(nbytes)) {
            err = "short read on tensor '" + name + "'";
            return false;
        }
        ++io_stats_.cached_reads;
        io_stats_.cached_bytes += nbytes;
        return true;
    }

    // Read tensor as FP32 (supports F32, F16, BF16).
    bool read_tensor_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        const TensorInfo* ti = find(name);
        if (!ti) {
            err = "tensor not found: " + name;
            return false;
        }
        std::vector<uint8_t> raw;
        if (!read_tensor_bytes(name, raw, err)) return false;

        const uint64_t n = ti->numel();
        out.resize(static_cast<size_t>(n));
        if (ti->dtype == SafetensorsDType::F32) {
            if (raw.size() != n * 4u) { err = "F32 byte length mismatch"; return false; }
            std::memcpy(out.data(), raw.data(), raw.size());
            return true;
        }
        if (ti->dtype == SafetensorsDType::F16) {
            if (raw.size() != n * 2u) { err = "F16 byte length mismatch"; return false; }
            for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
                const uint16_t h = static_cast<uint16_t>(raw[2u * i]) |
                                   (static_cast<uint16_t>(raw[2u * i + 1u]) << 8u);
                out[i] = f16_to_f32(h);
            }
            return true;
        }
        if (ti->dtype == SafetensorsDType::BF16) {
            if (raw.size() != n * 2u) { err = "BF16 byte length mismatch"; return false; }
            for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
                const uint16_t b = static_cast<uint16_t>(raw[2u * i]) |
                                   (static_cast<uint16_t>(raw[2u * i + 1u]) << 8u);
                out[i] = bf16_to_f32(b);
            }
            return true;
        }
        err = std::string("unsupported dtype for FP32 read: ") + dtype_name(ti->dtype);
        return false;
    }

    // Find the first MLX Q4_G64 linear prefix (<prefix>.weight U32 + .scales + .biases).
    bool find_first_mlx_q4_prefix(std::string& out_prefix) const {
        const std::string suffix = ".weight";
        for (const auto& kv : tensors_) {
            if (!detail::ends_with(kv.first, suffix)) continue;
            if (kv.second.dtype != SafetensorsDType::U32) continue;
            if (kv.second.shape.size() != 2u) continue;
            const std::string prefix = kv.first.substr(0, kv.first.size() - suffix.size());
            const TensorInfo* sc = find(prefix + ".scales");
            const TensorInfo* bi = find(prefix + ".biases");
            if (sc && bi && sc->shape.size() == 2u && bi->shape.size() == 2u) {
                const uint64_t K = kv.second.shape[1] * 8u;
                if (K % 64u == 0u && sc->shape[0] == kv.second.shape[0] && sc->shape[1] == K / 64u &&
                    bi->shape[0] == kv.second.shape[0] && bi->shape[1] == K / 64u) {
                    out_prefix = prefix;
                    return true;
                }
            }
        }
        return false;
    }

private:
    std::string source_path_;
    std::vector<std::string> shard_files_;
    std::map<std::string, TensorInfo> tensors_;
    SafetensorsLoadOptions load_opts_;
    mutable SafetensorsIoStats io_stats_;
    mutable std::map<std::string, int> uncached_fds_;

    void close_uncached_fds() const {
        for (auto& kv : uncached_fds_) {
            if (kv.second >= 0) {
                ::close(kv.second);
            }
        }
        uncached_fds_.clear();
    }

    int get_or_open_uncached_fd(const std::string& shard_path, std::string& err) const {
        auto it = uncached_fds_.find(shard_path);
        if (it != uncached_fds_.end()) {
            return it->second;
        }
        const int fd = ::open(shard_path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "open(O_RDONLY) failed on shard: " + shard_path;
            return -1;
        }
#ifdef __APPLE__
        // macOS F_NOCACHE: bypass unified buffer cache for large weight reads to avoid swap cliffs.
        // Ignored gracefully if the underlying filesystem does not support it.
        (void)::fcntl(fd, F_NOCACHE, 1);
#endif
        uncached_fds_[shard_path] = fd;
        return fd;
    }

    bool open_sharded_index(const std::string& index_path, std::string& err) {
        std::string txt;
        if (!detail::read_file_text(index_path, txt, err)) return false;

        JsonVal root;
        JsonParser parser(txt);
        if (!parser.parse(root, err) || root.kind != JsonVal::Kind::Object) {
            if (err.empty()) err = "index JSON root is not an object";
            return false;
        }
        const JsonVal* wm = root.get("weight_map");
        if (!wm || wm->kind != JsonVal::Kind::Object) {
            err = "index JSON missing object 'weight_map'";
            return false;
        }
        const std::string base_dir = detail::parent_dir(index_path);
        std::map<std::string, std::set<std::string>> shard_to_tensors;
        for (const auto& kv : wm->obj) {
            if (kv.second.kind != JsonVal::Kind::String) {
                err = "non-string shard filename in weight_map";
                return false;
            }
            const std::string shard_full = detail::join_path(base_dir, kv.second.sval);
            shard_to_tensors[shard_full].insert(kv.first);
        }
        if (shard_to_tensors.empty()) {
            err = "weight_map is empty";
            return false;
        }
        for (const auto& kv : shard_to_tensors) {
            if (!open_single_shard(kv.first, &kv.second, err)) return false;
        }
        return true;
    }

    bool open_single_shard(const std::string& shard_path,
                           const std::set<std::string>* filter_names,
                           std::string& err) {
        uint64_t fsize = 0u;
        if (!detail::file_size_bytes(shard_path, fsize)) {
            err = "cannot stat safetensors file: " + shard_path;
            return false;
        }
        if (fsize < 8u) {
            err = "safetensors file too small (< 8 bytes): " + shard_path;
            return false;
        }

        std::FILE* fp = std::fopen(shard_path.c_str(), "rb");
        if (!fp) {
            err = "cannot open safetensors file: " + shard_path;
            return false;
        }
        uint8_t hdr_len_bytes[8];
        if (std::fread(hdr_len_bytes, 1u, 8u, fp) != 8u) {
            std::fclose(fp);
            err = "failed to read 8-byte header length: " + shard_path;
            return false;
        }
        const uint64_t hdr_len = detail::read_le64(hdr_len_bytes);
        if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || hdr_len > fsize - 8u) {
            std::fclose(fp);
            err = "invalid safetensors header length (" + std::to_string(hdr_len) +
                  " vs file size " + std::to_string(fsize) + ")";
            return false;
        }

        std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
        if (std::fread(&hdr_json[0], 1u, static_cast<size_t>(hdr_len), fp) != static_cast<size_t>(hdr_len)) {
            std::fclose(fp);
            err = "failed to read safetensors JSON header: " + shard_path;
            return false;
        }
        std::fclose(fp);

        JsonVal root;
        JsonParser parser(hdr_json);
        if (!parser.parse(root, err) || root.kind != JsonVal::Kind::Object) {
            if (err.empty()) err = "safetensors header is not a JSON object";
            return false;
        }

        const uint64_t data_base = 8u + hdr_len;
        const uint64_t payload_bytes = fsize - data_base;

        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            if (filter_names && filter_names->find(kv.first) == filter_names->end()) continue;
            if (kv.second.kind != JsonVal::Kind::Object) {
                err = "tensor entry '" + kv.first + "' is not a JSON object";
                return false;
            }
            const JsonVal* jdt = kv.second.get("dtype");
            const JsonVal* jsh = kv.second.get("shape");
            const JsonVal* jof = kv.second.get("data_offsets");
            if (!jdt || jdt->kind != JsonVal::Kind::String ||
                !jsh || jsh->kind != JsonVal::Kind::Array ||
                !jof || jof->kind != JsonVal::Kind::Array || jof->arr.size() != 2u) {
                err = "malformed tensor metadata for '" + kv.first + "'";
                return false;
            }
            if (jof->arr[0].kind != JsonVal::Kind::Number || jof->arr[1].kind != JsonVal::Kind::Number ||
                jof->arr[0].nval < 0.0 || jof->arr[1].nval < 0.0) {
                err = "negative or non-numeric data_offsets for '" + kv.first + "'";
                return false;
            }

            TensorInfo ti;
            ti.name = kv.first;
            ti.dtype = parse_safetensors_dtype(jdt->sval);
            if (ti.dtype == SafetensorsDType::UNKNOWN) {
                err = "unknown dtype '" + jdt->sval + "' for tensor '" + kv.first + "'";
                return false;
            }
            uint64_t numel = 1u;
            for (const auto& d : jsh->arr) {
                if (d.kind != JsonVal::Kind::Number || d.nval < 0.0) {
                    err = "invalid shape dimension for '" + kv.first + "'";
                    return false;
                }
                const uint64_t dim = d.as_u64(0u);
                if (dim > 0u && numel > std::numeric_limits<uint64_t>::max() / dim) {
                    err = "shape overflow for '" + kv.first + "'";
                    return false;
                }
                numel *= dim;
                ti.shape.push_back(dim);
            }
            ti.data_begin = jof->arr[0].as_u64(0u);
            ti.data_end   = jof->arr[1].as_u64(0u);
            if (ti.data_begin > ti.data_end || ti.data_end > payload_bytes) {
                err = "data_offsets out of bounds for '" + kv.first + "'";
                return false;
            }
            const size_t elem_b = dtype_elem_bytes(ti.dtype);
            if (elem_b == 0u || (ti.data_end - ti.data_begin) != numel * elem_b) {
                err = "byte size mismatch for '" + kv.first + "'";
                return false;
            }
            ti.shard_path = shard_path;
            ti.data_base_offset = data_base;
            tensors_[ti.name] = std::move(ti);
        }
        shard_files_.push_back(shard_path);
        return true;
    }
};

// -----------------------------------------------------------------------------
// MLX Q4_G64 (<prefix>.weight + .scales + .biases) -> Q4G64Block Converter
// -----------------------------------------------------------------------------
struct MlxQ4Layer {
    std::string prefix;
    uint32_t N = 0u; // output rows
    uint32_t K = 0u; // input cols (multiple of 64)
    std::vector<Q4G64Block> blocks; // N * (K / 64)
    uint64_t raw_file_bytes = 0u;
    SafetensorsDType scales_dtype = SafetensorsDType::UNKNOWN;
};

inline bool load_mlx_q4_g64_layer(const SafetensorsArchive& archive,
                                  const std::string& prefix,
                                  MlxQ4Layer& out,
                                  std::string& err) {
    out = MlxQ4Layer{};
    out.prefix = prefix;

    const TensorInfo* tw = archive.find(prefix + ".weight");
    const TensorInfo* ts = archive.find(prefix + ".scales");
    const TensorInfo* tb = archive.find(prefix + ".biases");
    if (!tw || !ts || !tb) {
        err = "missing MLX Q4_G64 triplet for prefix '" + prefix + "' (.weight/.scales/.biases)";
        return false;
    }
    if (tw->dtype != SafetensorsDType::U32 || tw->shape.size() != 2u) {
        err = "expected 2D U32 weight tensor for '" + prefix + ".weight'";
        return false;
    }
    const uint64_t N = tw->shape[0];
    const uint64_t K_words = tw->shape[1];
    const uint64_t K = K_words * 8u;
    if (N == 0u || K == 0u || (K % 64u) != 0u) {
        err = "MLX Q4_G64 layer dimensions invalid (K must be positive multiple of 64)";
        return false;
    }
    const uint64_t n_groups = K / 64u;
    if (ts->shape.size() != 2u || ts->shape[0] != N || ts->shape[1] != n_groups ||
        tb->shape.size() != 2u || tb->shape[0] != N || tb->shape[1] != n_groups) {
        err = "scales/biases shape mismatch for MLX Q4_G64 prefix '" + prefix + "'";
        return false;
    }

    std::vector<uint8_t> w_raw;
    if (!archive.read_tensor_bytes(prefix + ".weight", w_raw, err)) return false;

    // Fast path: preserve exact F16 bit pattern if scales/biases are already F16
    std::vector<uint16_t> s_f16(static_cast<size_t>(N * n_groups));
    std::vector<uint16_t> b_f16(static_cast<size_t>(N * n_groups));
    auto load_f16_vec = [&](const TensorInfo* ti, const std::string& tname, std::vector<uint16_t>& dst) -> bool {
        if (ti->dtype == SafetensorsDType::F16) {
            std::vector<uint8_t> raw;
            if (!archive.read_tensor_bytes(tname, raw, err)) return false;
            for (size_t i = 0; i < dst.size(); ++i) {
                dst[i] = static_cast<uint16_t>(raw[2u * i]) |
                         (static_cast<uint16_t>(raw[2u * i + 1u]) << 8u);
            }
            return true;
        }
        std::vector<float> fv;
        if (!archive.read_tensor_f32(tname, fv, err)) return false;
        for (size_t i = 0; i < dst.size(); ++i) dst[i] = f32_to_f16(fv[i]);
        return true;
    };

    if (!load_f16_vec(ts, prefix + ".scales", s_f16)) return false;
    if (!load_f16_vec(tb, prefix + ".biases", b_f16)) return false;

    out.N = static_cast<uint32_t>(N);
    out.K = static_cast<uint32_t>(K);
    out.scales_dtype = ts->dtype;
    out.raw_file_bytes = tw->nbytes() + ts->nbytes() + tb->nbytes();
    out.blocks.resize(static_cast<size_t>(N * n_groups));

    // Pack each 64-weight group: 8 consecutive little-endian U32 words = 32 bytes = 64 nibbles
    for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t g = 0; g < n_groups; ++g) {
            const size_t blk_idx = static_cast<size_t>(r * n_groups + g);
            Q4G64Block& blk = out.blocks[blk_idx];
            blk.scale = s_f16[blk_idx];
            blk.bias  = b_f16[blk_idx];
            const size_t word_base = static_cast<size_t>((r * K_words + g * 8u) * 4u);
            for (size_t w = 0; w < 8u; ++w) {
                const size_t off = word_base + w * 4u;
                const uint32_t word = static_cast<uint32_t>(w_raw[off + 0u]) |
                                      (static_cast<uint32_t>(w_raw[off + 1u]) << 8u) |
                                      (static_cast<uint32_t>(w_raw[off + 2u]) << 16u) |
                                      (static_cast<uint32_t>(w_raw[off + 3u]) << 24u);
                blk.qs[w * 4u + 0u] = static_cast<uint8_t>((word >> 0u)  & 0xFFu);
                blk.qs[w * 4u + 1u] = static_cast<uint8_t>((word >> 8u)  & 0xFFu);
                blk.qs[w * 4u + 2u] = static_cast<uint8_t>((word >> 16u) & 0xFFu);
                blk.qs[w * 4u + 3u] = static_cast<uint8_t>((word >> 24u) & 0xFFu);
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Synthetic Safetensors Writer (for round-trip & parity unit testing)
// -----------------------------------------------------------------------------
struct SafetensorsWriteEntry {
    std::string name;
    SafetensorsDType dtype = SafetensorsDType::F32;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

inline bool write_safetensors_file(const std::string& path,
                                   const std::vector<SafetensorsWriteEntry>& entries,
                                   std::string& err) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0u;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0u) hdr << ",";
        const uint64_t end_off = offset + static_cast<uint64_t>(e.data.size());
        hdr << "\"" << json_escape(e.name) << "\":{";
        hdr << "\"dtype\":\"" << dtype_name(e.dtype) << "\",";
        hdr << "\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0u) hdr << ",";
            hdr << e.shape[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << end_off << "]}";
        offset = end_off;
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();

    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        err = "cannot open file for writing: " + path;
        return false;
    }
    uint8_t len_le[8];
    detail::write_le64(len_le, static_cast<uint64_t>(hdr_str.size()));
    if (std::fwrite(len_le, 1u, 8u, fp) != 8u ||
        std::fwrite(hdr_str.data(), 1u, hdr_str.size(), fp) != hdr_str.size()) {
        std::fclose(fp);
        err = "failed to write safetensors header: " + path;
        return false;
    }
    for (const auto& e : entries) {
        if (!e.data.empty() &&
            std::fwrite(e.data.data(), 1u, e.data.size(), fp) != e.data.size()) {
            std::fclose(fp);
            err = "failed to write safetensors tensor payload: " + e.name;
            return false;
        }
    }
    std::fclose(fp);
    return true;
}

// Helper: convert Q4G64Block matrix [N, K/64] into MLX Q4_G64 triplet entries
// (<prefix>.weight U32 [N, K/8], <prefix>.scales F16 [N, K/64], <prefix>.biases F16 [N, K/64]).
inline void make_mlx_q4_g64_entries(const std::string& prefix,
                                    uint32_t N, uint32_t K,
                                    const std::vector<Q4G64Block>& blocks,
                                    std::vector<SafetensorsWriteEntry>& out_entries,
                                    SafetensorsDType sb_dtype = SafetensorsDType::F16) {
    const uint32_t n_groups = K / 64u;
    const uint32_t k_words  = K / 8u;

    SafetensorsWriteEntry ew;
    ew.name = prefix + ".weight";
    ew.dtype = SafetensorsDType::U32;
    ew.shape = {N, k_words};
    ew.data.resize(static_cast<size_t>(N) * k_words * 4u);

    SafetensorsWriteEntry es;
    es.name = prefix + ".scales";
    es.dtype = sb_dtype;
    es.shape = {N, n_groups};
    es.data.resize(static_cast<size_t>(N) * n_groups * dtype_elem_bytes(sb_dtype));

    SafetensorsWriteEntry eb;
    eb.name = prefix + ".biases";
    eb.dtype = sb_dtype;
    eb.shape = {N, n_groups};
    eb.data.resize(static_cast<size_t>(N) * n_groups * dtype_elem_bytes(sb_dtype));

    auto write_sb = [&](std::vector<uint8_t>& buf, size_t idx, uint16_t h16) {
        if (sb_dtype == SafetensorsDType::F16) {
            buf[2u * idx + 0u] = static_cast<uint8_t>(h16 & 0xFFu);
            buf[2u * idx + 1u] = static_cast<uint8_t>((h16 >> 8u) & 0xFFu);
        } else if (sb_dtype == SafetensorsDType::BF16) {
            const uint16_t b16 = f32_to_bf16(f16_to_f32(h16));
            buf[2u * idx + 0u] = static_cast<uint8_t>(b16 & 0xFFu);
            buf[2u * idx + 1u] = static_cast<uint8_t>((b16 >> 8u) & 0xFFu);
        } else {
            const float f = f16_to_f32(h16);
            std::memcpy(&buf[4u * idx], &f, 4u);
        }
    };

    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t g = 0; g < n_groups; ++g) {
            const size_t blk_idx = static_cast<size_t>(r) * n_groups + g;
            const Q4G64Block& blk = blocks[blk_idx];
            write_sb(es.data, blk_idx, blk.scale);
            write_sb(eb.data, blk_idx, blk.bias);
            const size_t byte_base = (static_cast<size_t>(r) * k_words + g * 8u) * 4u;
            std::memcpy(&ew.data[byte_base], blk.qs, 32u);
        }
    }

    out_entries.push_back(std::move(ew));
    out_entries.push_back(std::move(es));
    out_entries.push_back(std::move(eb));
}

} // namespace a7

#endif // APPLE7_SAFETENSORS_LOADER_HPP
