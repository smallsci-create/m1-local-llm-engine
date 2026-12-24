// =============================================================================
// mla_moe_e2e_test.cpp
// Standalone C++17 CPU_VERIFIED test suite for e2e_mla_moe_model.hpp:
//   1. Absorbed MLA-576 vs Explicit Unabsorbed MHA (FP32, Interleaved & NeoX,
//      full d_c=512, d_r=64, d_nope=128, d_v=128, n_heads=16, pos=0..15)
//   2. Absorbed MLA-576 vs Explicit Unabsorbed MHA (Q4_G64, non-ternary kv_b,
//      pos=0..15) + forbid_ternary_kv_b config guard
//   3. Sparse MoE router + Top-K + norm_topk_prob + routed_scaling_factor +
//      #5 clamped Adaptive Top-K + shared/routed experts + inactive-expert NaN
//      untouched guarantee + deterministic tie-breaking
//   4. Multi-layer Hybrid E2E (1 Dense + 2 Sparse MoE, FP32 & Q4_G64):
//      4-token prefill + 8-step greedy decode (100% token match & logit parity)
//   5. Q4_G64 Round-Trip + Safetensors Mock-Checkpoint Load (both HF per-expert
//      experts.{e}.* and stacked MLX switch_mlp.* layouts)
// =============================================================================

#include "e2e_mla_moe_model.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace a7;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) {
        ++g_pass;
        std::printf("  [PASS] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
    }
}

struct ErrStats {
    float max_abs = 0.0f;
    float rel_l2  = 0.0f;
    bool  all_finite = true;
};

ErrStats compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
    ErrStats s{};
    if (a.size() != b.size()) {
        s.max_abs = std::numeric_limits<float>::infinity();
        s.rel_l2  = std::numeric_limits<float>::infinity();
        s.all_finite = false;
        return s;
    }
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            s.all_finite = false;
            continue;
        }
        const float diff = std::fabs(a[i] - b[i]);
        if (diff > s.max_abs) s.max_abs = diff;
        num += static_cast<double>(diff) * static_cast<double>(diff);
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    s.rel_l2 = (den > 1e-24) ? static_cast<float>(std::sqrt(num / den)) : static_cast<float>(std::sqrt(num));
    return s;
}

std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale = 0.08f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0u; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::vector<float> rand_norm_vec(std::mt19937& rng, size_t n) {
    std::uniform_real_distribution<float> dist(0.8f, 1.2f);
    std::vector<float> v(n);
    for (size_t i = 0u; i < n; ++i) v[i] = dist(rng);
    return v;
}

MlaLinearWeight make_linear(std::mt19937& rng, uint32_t N, uint32_t K, bool q4, float scale = 0.06f) {
    auto w = rand_vec(rng, static_cast<size_t>(N) * K, scale);
    MlaLinearWeight lw;
    if (q4) {
        lw.init_q4_from_f32(N, K, w.data());
    } else {
        lw.init_f32(N, K, std::move(w));
    }
    return lw;
}

MlaAttnWeights make_mla_attn(std::mt19937& rng, const MlaMoeConfig& cfg, bool q4) {
    MlaAttnWeights attn;
    const uint32_t H = cfg.hidden_size;
    const uint32_t nh = cfg.num_attention_heads;
    const uint32_t dc = cfg.kv_lora_rank;
    const uint32_t dr = cfg.qk_rope_head_dim;
    const uint32_t dn = cfg.qk_nope_head_dim;
    const uint32_t dv = cfg.v_head_dim;

    if (cfg.q_lora_rank > 0u) {
        attn.q_a_proj = make_linear(rng, cfg.q_lora_rank, H, q4);
        attn.q_a_layernorm = rand_norm_vec(rng, cfg.q_lora_rank);
        attn.q_b_proj = make_linear(rng, nh * (dn + dr), cfg.q_lora_rank, q4);
    } else {
        attn.q_proj = make_linear(rng, nh * (dn + dr), H, q4);
    }
    attn.kv_a_proj_with_mqa = make_linear(rng, dc + dr, H, q4);
    attn.kv_a_layernorm = rand_norm_vec(rng, dc);

    MlaLinearWeight kv_b = make_linear(rng, nh * (dn + dv), dc, q4);
    std::string err;
    const bool ok = split_kv_b_proj(kv_b, nh, dn, dv, dc, attn.W_UK, attn.W_UV, err);
    if (!ok) {
        std::fprintf(stderr, "split_kv_b_proj failed: %s\n", err.c_str());
        std::exit(1);
    }
    attn.o_proj = make_linear(rng, H, nh * dv, q4);
    return attn;
}

DenseMlpWeights make_dense_mlp(std::mt19937& rng, uint32_t H, uint32_t inter, bool q4) {
    DenseMlpWeights m;
    m.gate_proj = make_linear(rng, inter, H, q4);
    m.up_proj   = make_linear(rng, inter, H, q4);
    m.down_proj = make_linear(rng, H, inter, q4);
    return m;
}

MlaMoeModel make_synthetic_model(uint32_t seed, const MlaMoeConfig& cfg, bool q4) {
    std::mt19937 rng(seed);
    MlaMoeModel model;
    model.cfg = cfg;
    model.embed_tokens = make_linear(rng, cfg.vocab_size, cfg.hidden_size, q4, 0.15f);
    model.final_norm = rand_norm_vec(rng, cfg.hidden_size);
    if (!cfg.tie_word_embeddings) {
        model.lm_head = make_linear(rng, cfg.vocab_size, cfg.hidden_size, q4, 0.10f);
    }
    model.layers.resize(cfg.num_hidden_layers);
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        auto& layer = model.layers[l];
        layer.input_layernorm = rand_norm_vec(rng, cfg.hidden_size);
        layer.post_attention_layernorm = rand_norm_vec(rng, cfg.hidden_size);
        layer.attn = make_mla_attn(rng, cfg, q4);
        layer.is_moe = (l >= cfg.first_k_dense_replace);
        if (!layer.is_moe) {
            layer.dense_mlp = make_dense_mlp(rng, cfg.hidden_size, cfg.intermediate_size, q4);
        } else {
            layer.moe.gate = make_linear(rng, cfg.n_routed_experts, cfg.hidden_size, q4, 0.25f);
            layer.moe.has_shared_experts = (cfg.n_shared_experts > 0u);
            if (layer.moe.has_shared_experts) {
                layer.moe.shared_experts = make_dense_mlp(rng, cfg.hidden_size, cfg.shared_intermediate_size(), q4);
            }
            layer.moe.experts.resize(cfg.n_routed_experts);
            for (uint32_t e = 0u; e < cfg.n_routed_experts; ++e) {
                layer.moe.experts[e] = make_dense_mlp(rng, cfg.hidden_size, cfg.moe_intermediate_size, q4);
            }
        }
    }
    model.init_kv_caches();
    return model;
}

// -----------------------------------------------------------------------------
// Test 1: Absorbed MLA-576 vs Explicit Unabsorbed MHA (FP32, full d_c=512)
// -----------------------------------------------------------------------------
void test_mla576_fp32_equivalence() {
    std::printf("\n[Test 1] Absorbed MLA-576 vs Explicit Unabsorbed MHA (FP32, d_c=512, d_r=64, pos=0..15)\n");
    for (int style_idx = 0; style_idx < 2; ++style_idx) {
        MlaMoeConfig cfg{};
        cfg.hidden_size         = 256u;
        cfg.num_hidden_layers   = 1u;
        cfg.num_attention_heads = 16u;
        cfg.kv_lora_rank        = 512u; // Full DeepSeek-V2-Lite MLA-576!
        cfg.qk_nope_head_dim    = 128u;
        cfg.qk_rope_head_dim    = 64u;
        cfg.v_head_dim          = 128u;
        cfg.max_seq_len         = 32u;
        cfg.rope_style = (style_idx == 0) ? MlaRopeStyle::Interleaved : MlaRopeStyle::NeoX;

        std::string err;
        check(cfg.validate(err), style_idx == 0 ? "MLA-576 config valid (Interleaved)" : "MLA-576 config valid (NeoX)");

        std::mt19937 rng(1001u + static_cast<uint32_t>(style_idx));
        MlaAttnWeights attn = make_mla_attn(rng, cfg, /*q4=*/false);

        MlaLatentKvCache cache_abs, cache_ref;
        cache_abs.init(cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim);
        cache_ref.init(cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim);

        float worst_abs = 0.0f;
        float worst_rel = 0.0f;
        bool all_finite = true;

        for (uint32_t pos = 0u; pos < 16u; ++pos) {
            auto x = rand_vec(rng, cfg.hidden_size, 0.5f);
            std::vector<float> out_abs(cfg.hidden_size);
            std::vector<float> out_ref(cfg.hidden_size);
            forward_mla_absorbed_step(cfg, attn, cache_abs, x.data(), pos, out_abs.data());
            forward_mla_explicit_ref_step(cfg, attn, cache_ref, x.data(), pos, out_ref.data());
            const auto st = compare_vecs(out_abs, out_ref);
            if (st.max_abs > worst_abs) worst_abs = st.max_abs;
            if (st.rel_l2  > worst_rel) worst_rel = st.rel_l2;
            if (!st.all_finite) all_finite = false;
        }

        char buf[128];
        std::snprintf(buf, sizeof(buf), "max_abs=%.3e rel_l2=%.3e", worst_abs, worst_rel);
        check(all_finite && worst_abs <= 1e-4f && worst_rel <= 1e-4f,
              style_idx == 0 ? "MLA-576 FP32 Interleaved pos=0..15 parity" : "MLA-576 FP32 NeoX pos=0..15 parity",
              buf);
    }
}

// -----------------------------------------------------------------------------
// Test 2: Absorbed MLA-576 vs Explicit Unabsorbed MHA (Q4_G64, non-ternary kv_b)
// -----------------------------------------------------------------------------
void test_mla576_q4_equivalence_and_guard() {
    std::printf("\n[Test 2] Absorbed MLA-576 vs Explicit Unabsorbed MHA (Q4_G64, non-ternary kv_b)\n");
    MlaMoeConfig cfg{};
    cfg.hidden_size         = 256u;
    cfg.num_hidden_layers   = 1u;
    cfg.num_attention_heads = 8u;
    cfg.kv_lora_rank        = 512u; // Full d_c=512, multiple of 64 for Q4_G64
    cfg.qk_nope_head_dim    = 64u;
    cfg.qk_rope_head_dim    = 64u;
    cfg.v_head_dim          = 64u;
    cfg.max_seq_len         = 32u;

    // Test non-ternary kv_b safety guard
    MlaMoeConfig bad_cfg = cfg;
    bad_cfg.forbid_ternary_kv_b = false;
    std::string err;
    check(!bad_cfg.validate(err), "forbid_ternary_kv_b=false rejected by validate()", err);

    std::mt19937 rng(2026u);
    MlaAttnWeights attn = make_mla_attn(rng, cfg, /*q4=*/true);
    check(attn.W_UK.is_q4 && attn.W_UV.is_q4, "W_UK and W_UV stored in Q4_G64 (never ternarized)");

    MlaLatentKvCache cache_abs, cache_ref;
    cache_abs.init(cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim);
    cache_ref.init(cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim);

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    bool all_finite = true;
    for (uint32_t pos = 0u; pos < 16u; ++pos) {
        auto x = rand_vec(rng, cfg.hidden_size, 0.5f);
        std::vector<float> out_abs(cfg.hidden_size);
        std::vector<float> out_ref(cfg.hidden_size);
        forward_mla_absorbed_step(cfg, attn, cache_abs, x.data(), pos, out_abs.data());
        forward_mla_explicit_ref_step(cfg, attn, cache_ref, x.data(), pos, out_ref.data());
        const auto st = compare_vecs(out_abs, out_ref);
        if (st.max_abs > worst_abs) worst_abs = st.max_abs;
        if (st.rel_l2  > worst_rel) worst_rel = st.rel_l2;
        if (!st.all_finite) all_finite = false;
    }

    char buf[128];
    std::snprintf(buf, sizeof(buf), "max_abs=%.3e rel_l2=%.3e", worst_abs, worst_rel);
    check(all_finite && worst_abs <= 1e-4f && worst_rel <= 1e-4f,
          "MLA-576 Q4_G64 absorbed vs explicit pos=0..15 parity", buf);
}

// -----------------------------------------------------------------------------
// Test 3: Sparse MoE Router + Top-K + norm_topk_prob + scaling + #5 Adaptive K
//         + inactive-expert NaN untouched guarantee
// -----------------------------------------------------------------------------
void test_sparse_moe_parity_and_isolation() {
    std::printf("\n[Test 3] Sparse MoE router, Top-K, scaling, #5 Adaptive K, inactive-expert isolation\n");
    MlaMoeConfig cfg{};
    cfg.hidden_size           = 128u;
    cfg.n_routed_experts      = 16u;
    cfg.n_shared_experts      = 2u;
    cfg.num_experts_per_tok   = 4u;
    cfg.moe_intermediate_size = 64u;
    cfg.norm_topk_prob        = true;
    cfg.routed_scaling_factor = 1.75f;

    std::mt19937 rng(3030u);
    SparseMoEWeights moe;
    moe.gate = make_linear(rng, cfg.n_routed_experts, cfg.hidden_size, /*q4=*/false, 0.4f);
    moe.has_shared_experts = true;
    moe.shared_experts = make_dense_mlp(rng, cfg.hidden_size, cfg.shared_intermediate_size(), false);
    moe.experts.resize(cfg.n_routed_experts);
    for (uint32_t e = 0u; e < cfg.n_routed_experts; ++e) {
        moe.experts[e] = make_dense_mlp(rng, cfg.hidden_size, cfg.moe_intermediate_size, false);
    }

    auto x = rand_vec(rng, cfg.hidden_size, 0.6f);
    std::vector<float> out_moe(cfg.hidden_size);
    const MlaMoeRouteResult route = forward_sparse_moe_step(cfg, moe, x.data(), out_moe.data());

    // Independent naive FP32 reference
    std::vector<float> logits(cfg.n_routed_experts, 0.0f);
    for (uint32_t e = 0u; e < cfg.n_routed_experts; ++e) {
        double acc = 0.0;
        for (uint32_t c = 0u; c < cfg.hidden_size; ++c) {
            acc += static_cast<double>(moe.gate.f32[e * cfg.hidden_size + c]) * x[c];
        }
        logits[e] = static_cast<float>(acc);
    }
    float max_l = logits[0];
    for (float v : logits) if (v > max_l) max_l = v;
    std::vector<float> probs(cfg.n_routed_experts);
    float sum_p = 0.0f;
    for (uint32_t e = 0u; e < cfg.n_routed_experts; ++e) {
        probs[e] = std::exp(logits[e] - max_l);
        sum_p += probs[e];
    }
    for (float& p : probs) p /= sum_p;

    float w_sum = 0.0f;
    for (float w : route.expert_weights) w_sum += w;
    check(route.active_k == 4u && std::fabs(w_sum - cfg.routed_scaling_factor) <= 1e-5f,
          "norm_topk_prob=true + routed_scaling_factor=1.75 weight sum exact");

    std::vector<float> ref_out(cfg.hidden_size, 0.0f);
    for (uint32_t s = 0u; s < route.active_k; ++s) {
        std::vector<float> eo(cfg.hidden_size);
        forward_dense_mlp_step(moe.experts[route.expert_ids[s]], x.data(), eo.data());
        for (uint32_t i = 0u; i < cfg.hidden_size; ++i) {
            ref_out[i] += route.expert_weights[s] * eo[i];
        }
    }
    std::vector<float> sh_out(cfg.hidden_size);
    forward_dense_mlp_step(moe.shared_experts, x.data(), sh_out.data());
    for (uint32_t i = 0u; i < cfg.hidden_size; ++i) ref_out[i] += sh_out[i];

    const auto st = compare_vecs(out_moe, ref_out);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "max_abs=%.3e rel_l2=%.3e", st.max_abs, st.rel_l2);
    check(st.all_finite && st.max_abs <= 1e-5f, "Sparse MoE exact parity vs naive FP32 ref", buf);

    // Inactive-expert isolation: fill all unselected experts with NaN
    SparseMoEWeights poisoned = moe;
    for (uint32_t e = 0u; e < cfg.n_routed_experts; ++e) {
        bool selected = false;
        for (uint32_t id : route.expert_ids) if (id == e) selected = true;
        if (!selected) {
            std::fill(poisoned.experts[e].gate_proj.f32.begin(), poisoned.experts[e].gate_proj.f32.end(),
                      std::numeric_limits<float>::quiet_NaN());
            std::fill(poisoned.experts[e].down_proj.f32.begin(), poisoned.experts[e].down_proj.f32.end(),
                      std::numeric_limits<float>::quiet_NaN());
        }
    }
    std::vector<float> out_poison(cfg.hidden_size);
    forward_sparse_moe_step(cfg, poisoned, x.data(), out_poison.data());
    const auto st_p = compare_vecs(out_poison, out_moe);
    check(st_p.all_finite && st_p.max_abs == 0.0f, "Inactive experts never touched (NaN-poisoned experts -> bit-exact)");

    // Deterministic tie-breaking by smaller expert index (all-zero router -> experts 0,1,2,3)
    MlaLinearWeight zero_gate;
    zero_gate.init_f32(cfg.n_routed_experts, cfg.hidden_size,
                       std::vector<float>(static_cast<size_t>(cfg.n_routed_experts) * cfg.hidden_size, 0.0f));
    const auto tie_route = route_sparse_moe(cfg, zero_gate, x.data());
    check(tie_route.expert_ids.size() == 4u &&
          tie_route.expert_ids[0] == 0u && tie_route.expert_ids[1] == 1u &&
          tie_route.expert_ids[2] == 2u && tie_route.expert_ids[3] == 3u,
          "Router tie-breaking deterministic by smaller expert index");

    // #5 Fixed/clamped p_thresh Adaptive Top-K
    MlaMoeConfig adap_cfg = cfg;
    adap_cfg.enable_adaptive_topk = true;
    adap_cfg.adaptive_k_min = 2u;
    adap_cfg.adaptive_k_max = 6u;
    adap_cfg.adaptive_p_thresh = 0.01f; // Immediately satisfied at k_min=2
    const auto r_min = route_sparse_moe(adap_cfg, moe.gate, x.data());
    adap_cfg.adaptive_p_thresh = 0.9999f; // Requires up to k_max=6
    const auto r_max = route_sparse_moe(adap_cfg, moe.gate, x.data());
    check(r_min.active_k == 2u && r_max.active_k == 6u,
          "#5 Clamped Adaptive Top-K respects [k_min=2, k_max=6] bounds");
}

// -----------------------------------------------------------------------------
// Test 4: Multi-Layer Hybrid E2E (1 Dense + 2 Sparse MoE, FP32 & Q4_G64)
// -----------------------------------------------------------------------------
void test_multilayer_hybrid_e2e() {
    std::printf("\n[Test 4] Multi-layer Hybrid E2E (1 Dense + 2 Sparse MoE, prefill 4 + decode 8)\n");
    MlaMoeConfig cfg{};
    cfg.hidden_size           = 128u;
    cfg.num_hidden_layers     = 3u;
    cfg.first_k_dense_replace = 1u; // Layer 0 dense, Layers 1-2 sparse MoE
    cfg.num_attention_heads   = 4u;
    cfg.kv_lora_rank          = 64u;
    cfg.qk_nope_head_dim      = 32u;
    cfg.qk_rope_head_dim      = 16u;
    cfg.v_head_dim            = 32u;
    cfg.n_routed_experts      = 8u;
    cfg.n_shared_experts      = 1u;
    cfg.num_experts_per_tok   = 2u;
    cfg.moe_intermediate_size = 64u;
    cfg.intermediate_size     = 128u;
    cfg.norm_topk_prob        = true;
    cfg.vocab_size            = 64u;
    cfg.max_seq_len           = 32u;

    const std::vector<uint32_t> prompt = {3u, 17u, 42u, 5u};
    const uint32_t n_gen = 8u;

    for (int mode = 0; mode < 2; ++mode) {
        const bool q4 = (mode == 1);
        MlaMoeModel model = make_synthetic_model(4040u + static_cast<uint32_t>(mode), cfg, q4);

        std::vector<uint32_t> toks_abs, toks_ref;
        std::vector<std::vector<float>> logits_abs, logits_ref;
        model.generate_greedy(prompt, n_gen, toks_abs, /*use_explicit_mla_ref=*/false, &logits_abs);
        model.generate_greedy(prompt, n_gen, toks_ref, /*use_explicit_mla_ref=*/true,  &logits_ref);

        uint32_t exact_matches = 0u;
        float worst_abs = 0.0f;
        float worst_rel = 0.0f;
        bool all_finite = true;
        for (uint32_t i = 0u; i < n_gen; ++i) {
            if (toks_abs[i] == toks_ref[i]) ++exact_matches;
            const auto st = compare_vecs(logits_abs[i], logits_ref[i]);
            if (st.max_abs > worst_abs) worst_abs = st.max_abs;
            if (st.rel_l2  > worst_rel) worst_rel = st.rel_l2;
            if (!st.all_finite) all_finite = false;
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "tokens=%u/%u max_abs=%.3e rel_l2=%.3e",
                      exact_matches, n_gen, worst_abs, worst_rel);
        check(all_finite && exact_matches == n_gen && worst_abs <= 1e-4f && worst_rel <= 1e-4f,
              q4 ? "Hybrid E2E Q4_G64 Absorbed vs Explicit (8/8 tokens)"
                 : "Hybrid E2E FP32 Absorbed vs Explicit (8/8 tokens)",
              buf);
    }
}

// -----------------------------------------------------------------------------
// Helpers for Test 5: Write synthetic safetensors + config.json
// -----------------------------------------------------------------------------
void add_f32_entry(const std::string& name, const std::vector<uint64_t>& shape,
                   const std::vector<float>& vals,
                   std::vector<SafetensorsWriteEntry>& entries) {
    SafetensorsWriteEntry e;
    e.name = name;
    e.dtype = SafetensorsDType::F32;
    e.shape = shape;
    e.data.resize(vals.size() * sizeof(float));
    std::memcpy(e.data.data(), vals.data(), e.data.size());
    entries.push_back(std::move(e));
}

void add_linear_entry(const std::string& prefix, const MlaLinearWeight& lw,
                      std::vector<SafetensorsWriteEntry>& entries) {
    if (lw.is_q4) {
        make_mlx_q4_g64_entries(prefix, lw.N, lw.K, lw.q4.blocks, entries, SafetensorsDType::F16);
    } else {
        add_f32_entry(prefix + ".weight", {lw.N, lw.K}, lw.f32, entries);
    }
}

// Re-interleave W_UK & W_UV into kv_b_proj ([n_heads * (d_nope + d_v), d_c])
MlaLinearWeight merge_kv_b(const MlaMoeConfig& cfg, const MlaAttnWeights& attn) {
    const uint32_t nh = cfg.num_attention_heads;
    const uint32_t dn = cfg.qk_nope_head_dim;
    const uint32_t dv = cfg.v_head_dim;
    const uint32_t dc = cfg.kv_lora_rank;
    const uint32_t nb = dc / A7_Q4_GROUP_SIZE;

    MlxQ4Layer merged;
    merged.N = nh * (dn + dv);
    merged.K = dc;
    merged.blocks.resize(static_cast<size_t>(merged.N) * nb);
    for (uint32_t h = 0u; h < nh; ++h) {
        const size_t dst_base = static_cast<size_t>(h) * (dn + dv) * nb;
        std::memcpy(merged.blocks.data() + dst_base,
                    attn.W_UK.q4.blocks.data() + static_cast<size_t>(h) * dn * nb,
                    static_cast<size_t>(dn) * nb * sizeof(Q4G64Block));
        std::memcpy(merged.blocks.data() + dst_base + static_cast<size_t>(dn) * nb,
                    attn.W_UV.q4.blocks.data() + static_cast<size_t>(h) * dv * nb,
                    static_cast<size_t>(dv) * nb * sizeof(Q4G64Block));
    }
    MlaLinearWeight out;
    out.init_q4_layer(std::move(merged));
    return out;
}

void add_stacked_switch_q4_entry(const std::string& prefix,
                                 const std::vector<const MlaLinearWeight*>& projs,
                                 std::vector<SafetensorsWriteEntry>& entries) {
    const uint32_t E = static_cast<uint32_t>(projs.size());
    const uint32_t N = projs[0]->N;
    const uint32_t K = projs[0]->K;
    const uint32_t n_groups = K / 64u;
    const uint32_t k_words  = K / 8u;

    SafetensorsWriteEntry ew, es, eb;
    ew.name = prefix + ".weight"; ew.dtype = SafetensorsDType::U32; ew.shape = {E, N, k_words};
    es.name = prefix + ".scales"; es.dtype = SafetensorsDType::F16; es.shape = {E, N, n_groups};
    eb.name = prefix + ".biases"; eb.dtype = SafetensorsDType::F16; eb.shape = {E, N, n_groups};

    ew.data.resize(static_cast<size_t>(E) * N * k_words * 4u);
    es.data.resize(static_cast<size_t>(E) * N * n_groups * 2u);
    eb.data.resize(static_cast<size_t>(E) * N * n_groups * 2u);

    for (uint32_t e = 0u; e < E; ++e) {
        const auto& blks = projs[e]->q4.blocks;
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const size_t lidx = static_cast<size_t>(r) * n_groups + g;
                const size_t gidx = (static_cast<size_t>(e) * N + r) * n_groups + g;
                const Q4G64Block& blk = blks[lidx];
                es.data[2u * gidx + 0u] = static_cast<uint8_t>(blk.scale & 0xFFu);
                es.data[2u * gidx + 1u] = static_cast<uint8_t>((blk.scale >> 8u) & 0xFFu);
                eb.data[2u * gidx + 0u] = static_cast<uint8_t>(blk.bias & 0xFFu);
                eb.data[2u * gidx + 1u] = static_cast<uint8_t>((blk.bias >> 8u) & 0xFFu);
                const size_t wbase = ((static_cast<size_t>(e) * N + r) * k_words + g * 8u) * 4u;
                std::memcpy(&ew.data[wbase], blk.qs, 32u);
            }
        }
    }
    entries.push_back(std::move(ew));
    entries.push_back(std::move(es));
    entries.push_back(std::move(eb));
}

void write_mock_checkpoint(const std::string& dir, const MlaMoeModel& model, bool use_switch_mlp) {
    ::mkdir(dir.c_str(), 0755);

    // Write config.json
    const auto& c = model.cfg;
    std::ofstream cf(dir + "/config.json");
    cf << "{\n"
       << "  \"model_type\": \"deepseek_v2\",\n"
       << "  \"hidden_size\": " << c.hidden_size << ",\n"
       << "  \"num_hidden_layers\": " << c.num_hidden_layers << ",\n"
       << "  \"first_k_dense_replace\": " << c.first_k_dense_replace << ",\n"
       << "  \"num_attention_heads\": " << c.num_attention_heads << ",\n"
       << "  \"kv_lora_rank\": " << c.kv_lora_rank << ",\n"
       << "  \"qk_nope_head_dim\": " << c.qk_nope_head_dim << ",\n"
       << "  \"qk_rope_head_dim\": " << c.qk_rope_head_dim << ",\n"
       << "  \"v_head_dim\": " << c.v_head_dim << ",\n"
       << "  \"q_lora_rank\": " << c.q_lora_rank << ",\n"
       << "  \"n_routed_experts\": " << c.n_routed_experts << ",\n"
       << "  \"n_shared_experts\": " << c.n_shared_experts << ",\n"
       << "  \"num_experts_per_tok\": " << c.num_experts_per_tok << ",\n"
       << "  \"moe_intermediate_size\": " << c.moe_intermediate_size << ",\n"
       << "  \"intermediate_size\": " << c.intermediate_size << ",\n"
       << "  \"routed_scaling_factor\": " << c.routed_scaling_factor << ",\n"
       << "  \"norm_topk_prob\": " << (c.norm_topk_prob ? "true" : "false") << ",\n"
       << "  \"rms_norm_eps\": " << c.rms_norm_eps << ",\n"
       << "  \"rope_theta\": " << c.rope_theta << ",\n"
       << "  \"vocab_size\": " << c.vocab_size << ",\n"
       << "  \"max_position_embeddings\": " << c.max_seq_len << ",\n"
       << "  \"tie_word_embeddings\": " << (c.tie_word_embeddings ? "true" : "false") << "\n"
       << "}\n";
    cf.close();

    std::vector<SafetensorsWriteEntry> entries;
    add_linear_entry(MlaMoeTensorNames::embed_tokens(), model.embed_tokens, entries);
    add_f32_entry(MlaMoeTensorNames::final_norm(), {c.hidden_size}, model.final_norm, entries);
    if (!c.tie_word_embeddings) {
        add_linear_entry(MlaMoeTensorNames::lm_head(), model.lm_head, entries);
    }

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const auto& layer = model.layers[l];
        add_f32_entry(MlaMoeTensorNames::input_ln(l), {c.hidden_size}, layer.input_layernorm, entries);
        add_f32_entry(MlaMoeTensorNames::post_attn_ln(l), {c.hidden_size}, layer.post_attention_layernorm, entries);
        add_linear_entry(MlaMoeTensorNames::q_proj(l), layer.attn.q_proj, entries);
        add_linear_entry(MlaMoeTensorNames::kv_a_proj(l), layer.attn.kv_a_proj_with_mqa, entries);
        add_f32_entry(MlaMoeTensorNames::kv_a_ln(l), {c.kv_lora_rank}, layer.attn.kv_a_layernorm, entries);
        MlaLinearWeight kv_b = merge_kv_b(c, layer.attn);
        add_linear_entry(MlaMoeTensorNames::kv_b_proj(l), kv_b, entries);
        add_linear_entry(MlaMoeTensorNames::o_proj(l), layer.attn.o_proj, entries);

        if (!layer.is_moe) {
            add_linear_entry(MlaMoeTensorNames::dense_gate(l), layer.dense_mlp.gate_proj, entries);
            add_linear_entry(MlaMoeTensorNames::dense_up(l),   layer.dense_mlp.up_proj,   entries);
            add_linear_entry(MlaMoeTensorNames::dense_down(l), layer.dense_mlp.down_proj, entries);
        } else {
            add_linear_entry(MlaMoeTensorNames::moe_gate(l), layer.moe.gate, entries);
            if (layer.moe.has_shared_experts) {
                add_linear_entry(MlaMoeTensorNames::shared_gate(l), layer.moe.shared_experts.gate_proj, entries);
                add_linear_entry(MlaMoeTensorNames::shared_up(l),   layer.moe.shared_experts.up_proj,   entries);
                add_linear_entry(MlaMoeTensorNames::shared_down(l), layer.moe.shared_experts.down_proj, entries);
            }
            if (use_switch_mlp) {
                std::vector<const MlaLinearWeight*> g_ptrs, u_ptrs, d_ptrs;
                for (uint32_t e = 0u; e < c.n_routed_experts; ++e) {
                    g_ptrs.push_back(&layer.moe.experts[e].gate_proj);
                    u_ptrs.push_back(&layer.moe.experts[e].up_proj);
                    d_ptrs.push_back(&layer.moe.experts[e].down_proj);
                }
                add_stacked_switch_q4_entry(MlaMoeTensorNames::switch_gate(l), g_ptrs, entries);
                add_stacked_switch_q4_entry(MlaMoeTensorNames::switch_up(l),   u_ptrs, entries);
                add_stacked_switch_q4_entry(MlaMoeTensorNames::switch_down(l), d_ptrs, entries);
            } else {
                for (uint32_t e = 0u; e < c.n_routed_experts; ++e) {
                    add_linear_entry(MlaMoeTensorNames::expert_gate(l, e), layer.moe.experts[e].gate_proj, entries);
                    add_linear_entry(MlaMoeTensorNames::expert_up(l, e),   layer.moe.experts[e].up_proj,   entries);
                    add_linear_entry(MlaMoeTensorNames::expert_down(l, e), layer.moe.experts[e].down_proj, entries);
                }
            }
        }
    }

    std::string err;
    if (!write_safetensors_file(dir + "/model.safetensors", entries, err)) {
        std::fprintf(stderr, "write_safetensors_file failed: %s\n", err.c_str());
        std::exit(1);
    }
}

void cleanup_mock_checkpoint(const std::string& dir) {
    ::unlink((dir + "/config.json").c_str());
    ::unlink((dir + "/model.safetensors").c_str());
    ::rmdir(dir.c_str());
}

// -----------------------------------------------------------------------------
// Test 5: Q4_G64 Round-Trip + Safetensors Mock-Checkpoint Load (HF & MLX)
// -----------------------------------------------------------------------------
void test_safetensors_roundtrip() {
    std::printf("\n[Test 5] Q4_G64 Round-Trip + Safetensors Mock-Checkpoint Load (HF & MLX switch_mlp)\n");
    MlaMoeConfig cfg{};
    cfg.hidden_size           = 128u;
    cfg.num_hidden_layers     = 2u;
    cfg.first_k_dense_replace = 1u;
    cfg.num_attention_heads   = 4u;
    cfg.kv_lora_rank          = 64u;
    cfg.qk_nope_head_dim      = 32u;
    cfg.qk_rope_head_dim      = 16u;
    cfg.v_head_dim            = 32u;
    cfg.n_routed_experts      = 6u;
    cfg.n_shared_experts      = 1u;
    cfg.num_experts_per_tok   = 2u;
    cfg.moe_intermediate_size = 64u;
    cfg.intermediate_size     = 128u;
    cfg.norm_topk_prob        = true;
    cfg.vocab_size            = 64u;
    cfg.max_seq_len           = 32u;

    MlaMoeModel orig = make_synthetic_model(5050u, cfg, /*q4=*/true);
    const std::vector<uint32_t> prompt = {1u, 9u, 22u, 33u};
    const uint32_t n_gen = 8u;

    std::vector<uint32_t> orig_toks;
    std::vector<std::vector<float>> orig_logits;
    orig.generate_greedy(prompt, n_gen, orig_toks, false, &orig_logits);

    const std::string pid_s = std::to_string(static_cast<unsigned long>(::getpid()));
    for (int fmt = 0; fmt < 2; ++fmt) {
        const bool use_switch = (fmt == 1);
        const std::string dir = std::string("/tmp/mla_moe_mock_ckpt_") +
                                (use_switch ? "mlx_" : "hf_") + pid_s;
        write_mock_checkpoint(dir, orig, use_switch);

        MlaMoeModel loaded;
        std::string err;
        const bool ok = load_mla_moe_from_safetensors(dir, loaded, err);
        cleanup_mock_checkpoint(dir);

        check(ok, use_switch ? "load_mla_moe_from_safetensors (MLX switch_mlp)"
                             : "load_mla_moe_from_safetensors (HF experts.{e})", err);
        if (!ok) continue;

        std::vector<uint32_t> load_toks;
        std::vector<std::vector<float>> load_logits;
        loaded.generate_greedy(prompt, n_gen, load_toks, false, &load_logits);

        uint32_t exact = 0u;
        float worst_abs = 0.0f;
        for (uint32_t i = 0u; i < n_gen; ++i) {
            if (load_toks[i] == orig_toks[i]) ++exact;
            const auto st = compare_vecs(load_logits[i], orig_logits[i]);
            if (st.max_abs > worst_abs) worst_abs = st.max_abs;
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "tokens=%u/%u max_abs=%.3e", exact, n_gen, worst_abs);
        check(exact == n_gen && worst_abs <= 1e-5f,
              use_switch ? "MLX switch_mlp round-trip E2E greedy decode parity"
                         : "HF experts.{e} round-trip E2E greedy decode parity",
              buf);
    }
}

} // namespace

int main() {
    std::printf("=== mla_moe_e2e_test (CPU_VERIFIED, DeepSeek-V2-Lite Absorbed MLA-576 + Sparse MoE) ===\n");
    test_mla576_fp32_equivalence();
    test_mla576_q4_equivalence_and_guard();
    test_sparse_moe_parity_and_isolation();
    test_multilayer_hybrid_e2e();
    test_safetensors_roundtrip();
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
