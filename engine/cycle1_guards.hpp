#ifndef APPLE7_CYCLE1_GUARDS_HPP
#define APPLE7_CYCLE1_GUARDS_HPP

// =============================================================================
// cycle1_guards.hpp — AL-4 Sealed Held-Out Hard Bans & Constraints (Cycle 1)
// =============================================================================
// Enforces every GATE A5-C1 (CPU) | PASS ruling from heldout_report.md:
//   1. Candidate #8 (Dynamic Layer Skip):
//      - HARD BAN (KILLED_BY_ADVERSARIAL | FAIL_KV_COHERENCE):
//        NEVER wire kv_omit or kv_stale_copy.
//      - ONLY kv_lightweight_proj + explicit absolute-position RoPE is allowed.
//   2. Candidate #1 / #9 (Combined Stack):
//      - HARD BAN (KILLED_BY_ADVERSARIAL):
//        NEVER ternarize kv_b (W_UK / W_UV); strictly Q4_G64 or MXFP4_G32.
//   3. Candidate #5 (Adaptive Top-K MoE):
//      - HARD CONSTRAINT: BAN unclamped EMAThresholdController (collapses to
//        K=1 on MR-005 phase-shift). Require fixed calibrated p_thresh (0.6656)
//        or clamped p_min floor, plus EXP-005 C=9 when speculating.
//   4. Candidate #11 (Split-Precision Quantized Latent MLA KV):
//      - HARD INVARIANT: k_pe (64-dim) is STRICTLY FP16 (never quantized).
//   5. Candidate #10a (r=256 SVD LM Head):
//      - HARD M1 GATE: Real lm_head.weight top-256 SVD energy >= 85%, else
//        kill 10a and ship 10b (EXP-010 ternary + Q4 top-2048).
// =============================================================================

#include "q4_types.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace a7 {

// -----------------------------------------------------------------------------
// 1. Candidate #8: Layer-Skip KV Coherence Policy (Hard Ban on kv_omit/stale)
// -----------------------------------------------------------------------------

// Active engine enum: ONLY safe modes exist in this type.
enum class LayerSkipKvMode {
    NONE_NO_SKIP,        // All 27 layers execute normally
    KV_LIGHTWEIGHT_PROJ  // Skipped layers run kv_a + abs-pos RoPE + KV write only
};

// Audit/config-parsing enum for explicitly rejecting AL-4 killed policies.
enum class RawLayerSkipKvPolicy {
    NONE_NO_SKIP,
    KV_LIGHTWEIGHT_PROJ,
    BANNED_KV_OMIT,       // KILLED_BY_ADVERSARIAL (FAIL_KV_COHERENCE)
    BANNED_KV_STALE_COPY  // KILLED_BY_ADVERSARIAL (FAIL_KV_COHERENCE)
};

inline bool validate_layer_skip_kv_policy(
    RawLayerSkipKvPolicy policy,
    bool explicit_absolute_rope,
    std::string* reason_out = nullptr)
{
    if (policy == RawLayerSkipKvPolicy::BANNED_KV_OMIT) {
        if (reason_out) *reason_out = "HARD BAN (AL-4 KILLED): #8 kv_omit violates KV coherence (FAIL_KV_COHERENCE)";
        return false;
    }
    if (policy == RawLayerSkipKvPolicy::BANNED_KV_STALE_COPY) {
        if (reason_out) *reason_out = "HARD BAN (AL-4 KILLED): #8 kv_stale_copy degrades KV coherence (FAIL_KV_COHERENCE)";
        return false;
    }
    if (policy == RawLayerSkipKvPolicy::KV_LIGHTWEIGHT_PROJ && !explicit_absolute_rope) {
        if (reason_out) *reason_out = "HARD CONSTRAINT (AL-4): #8 kv_lightweight_proj requires explicit absolute-position RoPE";
        return false;
    }
    if (reason_out) *reason_out = "OK";
    return true;
}

inline LayerSkipKvMode checked_layer_skip_mode(
    RawLayerSkipKvPolicy policy,
    bool explicit_absolute_rope)
{
    std::string reason;
    if (!validate_layer_skip_kv_policy(policy, explicit_absolute_rope, &reason)) {
        throw std::invalid_argument(reason);
    }
    return (policy == RawLayerSkipKvPolicy::KV_LIGHTWEIGHT_PROJ)
               ? LayerSkipKvMode::KV_LIGHTWEIGHT_PROJ
               : LayerSkipKvMode::NONE_NO_SKIP;
}

// -----------------------------------------------------------------------------
// 2. Candidate #1 / #9: kv_b Non-Ternary Hard Ban
// -----------------------------------------------------------------------------
inline bool is_allowed_kv_b_format_id(int fmt_id, int ternary_fmt_id, std::string* reason_out = nullptr) {
    if (fmt_id == ternary_fmt_id) {
        if (reason_out) *reason_out = "HARD BAN (AL-4 KILLED): kv_b (W_UK/W_UV) must NEVER be ternarized; use Q4_G64 or MXFP4_G32";
        return false;
    }
    if (reason_out) *reason_out = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// 3. Candidate #5: Adaptive Top-K Controller (Hard Ban on Unclamped EMA)
// -----------------------------------------------------------------------------
static constexpr float    A7_C5_CALIBRATED_P_THRESH = 0.6656f; // AL-4 calibrated fixed threshold
static constexpr float    A7_C5_DEFAULT_P_MIN       = 0.5000f; // Hard clamp floor preventing K=1 collapse
static constexpr uint32_t A7_EXP005_SPEC_BUDGET_C   = 9u;      // EXP-005 C=9 when speculating

enum class AdaptiveTopKControllerMode {
    FIXED_CALIBRATED_P_THRESH, // Recommended: fixed p_thresh = 0.6656
    CLAMPED_P_MIN_CONTROLLER,  // Allowed: adaptive p_thresh clamped to >= p_min
    BANNED_UNCLAMPED_EMA       // HARD BAN (AL-4): collapses to K=1 on MR-005 phase-shift
};

struct AdaptiveTopKConfig {
    AdaptiveTopKControllerMode mode       = AdaptiveTopKControllerMode::FIXED_CALIBRATED_P_THRESH;
    float    p_thresh                     = A7_C5_CALIBRATED_P_THRESH;
    float    p_min                        = A7_C5_DEFAULT_P_MIN;
    uint32_t k_min                        = 1u;
    uint32_t k_max                        = 6u;
    bool     speculative_verify           = false;
    uint32_t spec_expert_budget_c         = A7_EXP005_SPEC_BUDGET_C;
};

inline bool validate_adaptive_topk_config(
    const AdaptiveTopKConfig& cfg,
    std::string* reason_out = nullptr)
{
    if (cfg.mode == AdaptiveTopKControllerMode::BANNED_UNCLAMPED_EMA) {
        if (reason_out) *reason_out = "HARD CONSTRAINT (AL-4): Unclamped EMAThresholdController is BANNED (collapses to K=1 on MR-005)";
        return false;
    }
    if (cfg.p_min <= 0.0f || cfg.p_min > 1.0f) {
        if (reason_out) *reason_out = "Invalid AdaptiveTopKConfig: p_min must be in (0, 1]";
        return false;
    }
    if (cfg.p_thresh < cfg.p_min || cfg.p_thresh > 1.0f) {
        if (reason_out) *reason_out = "Invalid AdaptiveTopKConfig: p_thresh must satisfy p_min <= p_thresh <= 1.0";
        return false;
    }
    if (cfg.k_min == 0u || cfg.k_min > cfg.k_max) {
        if (reason_out) *reason_out = "Invalid AdaptiveTopKConfig: require 1 <= k_min <= k_max";
        return false;
    }
    if (cfg.speculative_verify && cfg.spec_expert_budget_c != A7_EXP005_SPEC_BUDGET_C) {
        if (reason_out) *reason_out = "HARD CONSTRAINT (AL-4): Speculative MoE verification requires EXP-005 C=9";
        return false;
    }
    if (reason_out) *reason_out = "OK";
    return true;
}

// Cumulative-mass Adaptive Top-K routing (mass_mode="topk", renorm="none").
// Uses fixed calibrated p_thresh or clamped max(p_thresh, p_min).
inline uint32_t select_adaptive_topk_safe(
    const float* probs,
    uint32_t n_experts,
    const AdaptiveTopKConfig& cfg,
    uint32_t* out_ids,
    float* out_weights,
    float routed_scaling_factor = 1.0f)
{
    std::string reason;
    if (!validate_adaptive_topk_config(cfg, &reason)) {
        throw std::invalid_argument(reason);
    }
    const uint32_t k_max = std::min(cfg.k_max, n_experts);
    std::vector<uint32_t> order(n_experts);
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + k_max, order.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (probs[a] != probs[b]) return probs[a] > probs[b];
                          return a < b;
                      });

    double topk_sum = 0.0;
    for (uint32_t i = 0; i < k_max; ++i) topk_sum += static_cast<double>(probs[order[i]]);
    const double eff_p = static_cast<double>(std::max(cfg.p_thresh, cfg.p_min));

    uint32_t active_k = cfg.k_min;
    double cum = 0.0;
    for (uint32_t i = 0; i < k_max; ++i) {
        cum += static_cast<double>(probs[order[i]]);
        if (i + 1u >= cfg.k_min) {
            active_k = i + 1u;
            if (topk_sum > 0.0 && (cum / topk_sum) >= eff_p) {
                break;
            }
        }
    }

    for (uint32_t i = 0; i < k_max; ++i) {
        out_ids[i]     = order[i];
        out_weights[i] = (i < active_k) ? (probs[order[i]] * routed_scaling_factor) : 0.0f;
    }
    return active_k;
}

// Clamped p_min controller update: strictly clamped to [p_min, 0.99] so
// MR-005 phase-shift bursts can NEVER collapse K -> 1.
inline float update_clamped_p_thresh(
    float current_p_thresh,
    float observed_k,
    float target_k,
    float p_min,
    float step = 0.02f)
{
    const float next = current_p_thresh + step * (target_k - observed_k);
    return std::max(p_min, std::min(0.99f, next));
}

// -----------------------------------------------------------------------------
// 4. Candidate #10a: Hard M1 SVD Energy Gate (>= 85%)
// -----------------------------------------------------------------------------
static constexpr double A7_C10A_MIN_SVD_ENERGY = 0.85;

inline bool check_c10a_svd_energy_gate(double captured_energy_ratio) {
    return captured_energy_ratio >= A7_C10A_MIN_SVD_ENERGY;
}

// -----------------------------------------------------------------------------
// 5. Candidate #11: Strict FP16 k_pe Guard
// -----------------------------------------------------------------------------
enum class MlaKpePrecision {
    STRICT_FP16,
    BANNED_QUANTIZED_KPE
};

inline bool validate_mla_kpe_precision(MlaKpePrecision prec, std::string* reason_out = nullptr) {
    if (prec != MlaKpePrecision::STRICT_FP16) {
        if (reason_out) *reason_out = "HARD INVARIANT (#11): k_pe (64-dim) must remain STRICTLY FP16 (128 B/layer/tok)";
        return false;
    }
    if (reason_out) *reason_out = "OK";
    return true;
}

} // namespace a7

#endif // APPLE7_CYCLE1_GUARDS_HPP
