#ifndef APPLE7_BYTE_LEDGER_HPP
#define APPLE7_BYTE_LEDGER_HPP

// =============================================================================
// byte_ledger.hpp — Auditable Per-Token & Per-Layer Byte-Ledger Accounting
// =============================================================================
// Tracks exact memory traffic moved during a single autoregressive decode step:
//   - Weight bytes read (MLA/attention projections, dense/shared FFN, active
//     routed MoE experts for exact K_t, router, norms, embedding, LM head)
//   - KV cache bytes read & written (FP16 standard vs Q8 vs 576-dim MLA)
//   - Activation intermediate bytes read/written
//   - Exact Metal compute-encoder dispatch count
//   - Theoretical decode tok/s at 67%, 54%, and 43.6% of M1 68.25 GB/s peak
//   - Always reports M1_TIMING=PENDING_M1 (never fabricates hardware timings).
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace a7 {

// Apple M1 (16 GB unified LPDDR4X-4266) peak memory bandwidth
static constexpr double M1_PEAK_BW_GBS = 68.25;
static constexpr double M1_EFF_HIGH    = 0.670; // 45.7275 GB/s (best-case large streaming GEMV)
static constexpr double M1_EFF_MID     = 0.540; // 36.8550 GB/s (typical fused MoE decode)
static constexpr double M1_EFF_LOW     = 0.436; // 29.7570 GB/s (conservative / dispatch-heavy)

enum class WeightFormat {
    Q4G64_4P5BPW,     // 36 B / 64 weights  = 4.50 bpw (Q4G64Block)
    TERNARY160_1P8BPW,// 36 B / 160 weights = 1.80 bpw (TernaryBlock160 AoS, 4-B aligned)
    MXFP4_G32_4P25BPW // 17 B / 32 weights  = 4.25 bpw (OCP MXFP4: E2M1 + E8M0 per 32, packed AoS)
};

enum class KvCacheFormat {
    STANDARD_FP16_DECOMP, // DeepSeek decompressed: H * (d_nope + d_r + d_v) * 2 B = 5120 * 2 B
    STANDARD_FP16_MHA128, // Standard 16h x 128 K+V FP16: 4096 * 2 B
    MLA_ABSORBED_FP16     // Compressed latent: (d_c + d_r) * 2 B = 576 * 2 B = 1152 B/tok/layer
};

inline uint64_t matrix_weight_bytes(uint32_t rows, uint32_t cols, WeightFormat fmt) {
    if (fmt == WeightFormat::MXFP4_G32_4P25BPW) {
        const uint64_t blocks = (static_cast<uint64_t>(cols) + 31ull) / 32ull;
        return static_cast<uint64_t>(rows) * blocks * 17ull;
    }
    if (fmt == WeightFormat::Q4G64_4P5BPW) {
        const uint64_t blocks = (static_cast<uint64_t>(cols) + 63ull) / 64ull;
        return static_cast<uint64_t>(rows) * blocks * 36ull;
    } else {
        const uint64_t blocks = (static_cast<uint64_t>(cols) + 159ull) / 160ull;
        return static_cast<uint64_t>(rows) * blocks * 36ull;
    }
}


// Nominal bits per weight (payload + scale metadata) for ledger reporting.
inline double weight_format_bpw(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::Q4G64_4P5BPW:     return 36.0 * 8.0 / 64.0;   // 4.50
        case WeightFormat::TERNARY160_1P8BPW: return 36.0 * 8.0 / 160.0; // 1.80
        case WeightFormat::MXFP4_G32_4P25BPW: return 17.0 * 8.0 / 32.0;  // 4.25
    }
    return 0.0;
}

inline const char* weight_format_name(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::Q4G64_4P5BPW:     return "Q4G64";
        case WeightFormat::TERNARY160_1P8BPW: return "Ternary160";
        case WeightFormat::MXFP4_G32_4P25BPW: return "MXFP4";
    }
    return "?";
}

struct LayerByteLedger {
    uint32_t layer_idx             = 0;
    bool     is_moe                = false;
    uint32_t active_k              = 0;
    uint64_t attn_weight_bytes     = 0; // Q/KV_a/W_UK/W_UV/O projections
    uint64_t ffn_shared_bytes      = 0; // Dense layer 0 FFN or shared experts
    uint64_t ffn_routed_bytes      = 0; // Active K_t routed experts
    uint64_t router_norm_bytes     = 0; // Router gate + RMSNorm weights
    uint64_t kv_bytes_read         = 0;
    uint64_t kv_bytes_written      = 0;
    uint64_t activation_bytes_rw   = 0;
    uint32_t dispatch_count        = 0;

    uint64_t weight_bytes_read() const {
        return attn_weight_bytes + ffn_shared_bytes + ffn_routed_bytes + router_norm_bytes;
    }
    uint64_t total_bytes() const {
        return weight_bytes_read() + kv_bytes_read + kv_bytes_written + activation_bytes_rw;
    }
};

struct TokenByteLedger {
    std::string label;
    uint32_t seq_len               = 0;
    uint64_t embed_lmhead_bytes    = 0; // Embedding row + final norm + LM head
    uint64_t weight_bytes_read     = 0;
    uint64_t kv_bytes_read         = 0;
    uint64_t kv_bytes_written      = 0;
    uint64_t activation_bytes_rw   = 0;
    uint32_t dispatch_count        = 0;
    std::vector<uint32_t> active_k_per_layer;
    // Component breakdown (MXFP4 vs Q4_G64 comparisons)
    uint64_t attn_weight_bytes     = 0;
    uint64_t ffn_shared_bytes      = 0; // dense L0 FFN + shared experts
    uint64_t ffn_routed_bytes      = 0; // active routed experts
    uint64_t router_norm_bytes     = 0;

    void add_layer(const LayerByteLedger& l) {
        weight_bytes_read   += l.weight_bytes_read();
        kv_bytes_read       += l.kv_bytes_read;
        attn_weight_bytes   += l.attn_weight_bytes;
        ffn_shared_bytes    += l.ffn_shared_bytes;
        ffn_routed_bytes    += l.ffn_routed_bytes;
        router_norm_bytes   += l.router_norm_bytes;
        kv_bytes_written    += l.kv_bytes_written;
        activation_bytes_rw += l.activation_bytes_rw;
        dispatch_count      += l.dispatch_count;
        if (l.is_moe) {
            active_k_per_layer.push_back(l.active_k);
        }
    }

    uint64_t total_weight_bytes() const {
        return weight_bytes_read + embed_lmhead_bytes;
    }

    uint64_t total_kv_bytes() const {
        return kv_bytes_read + kv_bytes_written;
    }

    uint64_t total_bytes() const {
        return total_weight_bytes() + total_kv_bytes() + activation_bytes_rw;
    }

    double mean_active_k() const {
        if (active_k_per_layer.empty()) return 0.0;
        double sum = 0.0;
        for (uint32_t k : active_k_per_layer) sum += static_cast<double>(k);
        return sum / static_cast<double>(active_k_per_layer.size());
    }

    static double theoretical_tok_s(uint64_t bytes, double eff) {
        if (bytes == 0) return 0.0;
        const double bw_bytes_s = M1_PEAK_BW_GBS * eff * 1e9;
        return bw_bytes_s / static_cast<double>(bytes);
    }

    double tok_s_67()  const { return theoretical_tok_s(total_bytes(), M1_EFF_HIGH); }
    double tok_s_54()  const { return theoretical_tok_s(total_bytes(), M1_EFF_MID);  }
    double tok_s_436() const { return theoretical_tok_s(total_bytes(), M1_EFF_LOW);  }

    void print_summary_line() const {
        std::printf(
            "%-44s | L=%4u | K_t=%4.2f | W=%7.2f MB | KV=%6.2f MB | Tot=%7.2f MB | disp=%3u | "
            "tok/s@67%%=%5.1f | @54%%=%5.1f | @43.6%%=%5.1f | M1_TIMING=PENDING_M1\n",
            label.c_str(),
            seq_len,
            mean_active_k(),
            static_cast<double>(total_weight_bytes()) / 1e6,
            static_cast<double>(total_kv_bytes()) / 1e6,
            static_cast<double>(total_bytes()) / 1e6,
            dispatch_count,
            tok_s_67(),
            tok_s_54(),
            tok_s_436());
    }
};

} // namespace a7

#endif // APPLE7_BYTE_LEDGER_HPP
