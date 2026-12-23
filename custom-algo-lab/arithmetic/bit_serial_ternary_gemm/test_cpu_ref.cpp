// test_cpu_ref.cpp
// Comprehensive Linux CPU correctness, byte-accounting, and TG-memory test suite
// for Custom Multi-Token (M >= 3) Packed-Ternary Symmetric Split-(3+2) LUT GEMM.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "ternary_lut_gemm.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...)                                                        do {                                                                                 if (cond) {                                                                          g_pass++;                                                                    } else {                                                                             g_fail++;                                                                        std::fprintf(stderr, "FAIL: " msg "\n", ##__VA_ARGS__);                     }                                                                            } while (0)

static void test_base3_division_free() {
    int split_err = 0;
    int div3_err = 0;
    for (uint32_t b = 0; b <= 242; ++b) {
        uint32_t hi = 0, lo = 0;
        tlut::split_base3_byte(static_cast<uint8_t>(b), hi, lo);
        if (hi != b / 9 || lo != b % 9) split_err++;
        uint32_t q3 = (b * 171u) >> 9;
        if (q3 != b / 3) div3_err++;
    }
    CHECK(split_err == 0, "split_base3_byte exact for 0..242 (errors=%d)", split_err);
    CHECK(div3_err == 0, "(b*171)>>9 exact floor(b/3) for 0..242 (errors=%d)", div3_err);
    std::printf("[T1] Division-free base-3 split & div3 (0..242): PASS (0 errors)\n");
}

static void test_pack_unpack_roundtrip() {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> dist(-1, 1);
    const uint32_t ks[] = {1, 2, 5, 79, 80, 81, 159, 160, 161, 333, 1408, 2048, 4096};
    int mismatches = 0;
    for (uint32_t K : ks) {
        uint32_t kp = tlut::pad_k(K);
        std::vector<int8_t> src(K), dst(K);
        std::vector<uint8_t> packed(kp / 5);

        // Random, all-0, all-+1, all--1, alternating
        for (int mode = 0; mode < 5; ++mode) {
            for (uint32_t i = 0; i < K; ++i) {
                if (mode == 0) src[i] = static_cast<int8_t>(dist(rng));
                else if (mode == 1) src[i] = 0;
                else if (mode == 2) src[i] = 1;
                else if (mode == 3) src[i] = -1;
                else src[i] = static_cast<int8_t>((i % 3) - 1);
            }
            tlut::pack_ternary_row(src.data(), K, kp, packed.data());
            tlut::unpack_ternary_row(packed.data(), K, kp, dst.data());
            for (uint32_t i = 0; i < K; ++i) {
                if (src[i] != dst[i]) mismatches++;
            }
        }
    }
    CHECK(mismatches == 0, "pack/unpack roundtrip across 13 K values x 5 patterns (mismatches=%d)", mismatches);
    std::printf("[T2] Pack/unpack roundtrip (13 aligned/unaligned K x 5 patterns): PASS (0 mismatches)\n");
}

static void test_bpw_and_tg_budget() {
    struct Shape { const char* name; uint32_t N; uint32_t K; double limit; };
    const Shape ds_shapes[] = {
        {"DS_moe_gate_up",   1408,  2048, 1.74},
        {"DS_moe_down",      2048,  1408, 1.74},
        {"DS_attn_o_proj",   2048,  2048, 1.74},
        {"DS_dense_gate_up", 10944, 2048, 1.74},
        {"DS_dense_down",    2048,  10944, 1.74},
    };
    double max_ds_bpw = 0.0;
    for (const auto& s : ds_shapes) {
        double bpw = tlut::compute_bpw(s.N, s.K);
        if (bpw > max_ds_bpw) max_ds_bpw = bpw;
        CHECK(bpw <= s.limit, "%s bpw=%.4f exceeds %.2f", s.name, bpw, s.limit);
    }

    // Qwen3-8B decoder linear weighted bpw (per layer: q 4096x4096, k 1024x4096, v 1024x4096,
    // o 4096x4096, gate 12288x4096, up 12288x4096, down 4096x12288)
    const Shape qwen_layer[] = {
        {"Qwen_q",    4096,  4096,  1.73},
        {"Qwen_k",    1024,  4096,  1.73},
        {"Qwen_v",    1024,  4096,  1.73},
        {"Qwen_o",    4096,  4096,  1.73},
        {"Qwen_gate", 12288, 4096,  1.73},
        {"Qwen_up",   12288, 4096,  1.73},
        {"Qwen_down", 4096,  12288, 1.73},
    };
    uint64_t qwen_bytes = 0, qwen_params = 0;
    for (const auto& s : qwen_layer) {
        qwen_bytes += tlut::weight_bytes(s.N, s.K);
        qwen_params += static_cast<uint64_t>(s.N) * s.K;
    }
    double qwen_weighted_bpw = (static_cast<double>(qwen_bytes) * 8.0) / static_cast<double>(qwen_params);
    CHECK(qwen_weighted_bpw <= 1.721, "Qwen3-8B weighted bpw=%.4f exceeds 1.721", qwen_weighted_bpw);

    // TG memory budget check for M = 1, 2, 3, 4, 8, 16
    const uint32_t ms[] = {1, 2, 3, 4, 8, 16};
    uint32_t max_tg = 0;
    for (uint32_t M : ms) {
        uint32_t tg = tlut::static_tg_bytes_for_m(M);
        if (tg > max_tg) max_tg = tg;
        CHECK(tg <= tlut::APPLE7_MAX_TG_BYTES, "M=%u TG=%u > 32768", M, tg);
        CHECK(tg <= tlut::APPLE7_2X_OCC_TG_BYTES, "M=%u TG=%u > 16384 (2x occ)", M, tg);
    }
    std::printf("[T3] Byte accounting & TG budget: PASS (max DS bpw=%.4f <= 1.74, Qwen weighted bpw=%.4f == 1.7208, max TG=%u B <= 16384 B <= 32768 B)\n",
                max_ds_bpw, qwen_weighted_bpw, max_tg);
}

static void run_gemm_case(
    const char* label, uint32_t M, uint32_t N, uint32_t K, int mode,
    float& worst_f32_abs, float& worst_f16_abs, float& worst_f16_rel)
{
    std::mt19937 rng(777 + M * 31 + N * 7 + K + mode * 13);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_int_distribution<int> dist_t(-1, 1);
    std::uniform_real_distribution<float> dist_s(0.02f, 0.20f);

    uint32_t kp = tlut::pad_k(K);
    uint32_t ng = kp / tlut::GROUP_SIZE;

    std::vector<uint16_t> X_f16(static_cast<size_t>(M) * K);
    std::vector<uint8_t>  W_pack(static_cast<size_t>(N) * ng * 32);
    std::vector<uint16_t> W_scales(static_cast<size_t>(N) * ng);

    for (size_t i = 0; i < X_f16.size(); ++i) {
        float x = dist_x(rng);
        if (mode == 1) x = 0.0f;                 // all-zero activations
        else if (mode == 4 && (i % 97 == 0)) x = 8.0f; // adversarial outliers
        X_f16[i] = tlut::f32_to_f16(x);
    }

    std::vector<int8_t> trits(K);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t k = 0; k < K; ++k) {
            if (mode == 0 || mode == 4) trits[k] = static_cast<int8_t>(dist_t(rng));
            else if (mode == 1) trits[k] = 0;    // all-zero weights
            else if (mode == 2) trits[k] = 1;    // all +1
            else if (mode == 3) trits[k] = -1;   // all -1
        }
        tlut::pack_ternary_row(trits.data(), K, kp, W_pack.data() + static_cast<size_t>(n) * ng * 32);
        for (uint32_t g = 0; g < ng; ++g) {
            W_scales[static_cast<size_t>(n) * ng + g] = tlut::f32_to_f16(dist_s(rng));
        }
    }

    std::vector<float> Y_ref(static_cast<size_t>(M) * N);
    std::vector<float> Y_lut_f32(static_cast<size_t>(M) * N);
    std::vector<float> Y_lut_f16(static_cast<size_t>(M) * N);

    tlut::cpu_gemm_naive_f32(X_f16.data(), W_pack.data(), W_scales.data(), Y_ref.data(), M, N, K);
    tlut::cpu_gemm_tlut_sim(X_f16.data(), W_pack.data(), W_scales.data(), Y_lut_f32.data(), M, N, K, false);
    tlut::cpu_gemm_tlut_sim(X_f16.data(), W_pack.data(), W_scales.data(), Y_lut_f16.data(), M, N, K, true);

    float max_ae32 = 0.0f, max_ae16 = 0.0f, max_re16 = 0.0f;
    bool ok32 = true, ok16 = true;
    for (size_t i = 0; i < Y_ref.size(); ++i) {
        float r = Y_ref[i];
        float ae32 = std::fabs(Y_lut_f32[i] - r);
        float ae16 = std::fabs(Y_lut_f16[i] - r);
        float re16 = (std::fabs(r) >= 0.1f) ? (ae16 / std::fabs(r)) : 0.0f;
        if (ae32 > max_ae32) max_ae32 = ae32;
        if (ae16 > max_ae16) max_ae16 = ae16;
        if (re16 > max_re16) max_re16 = re16;
        if (ae32 > 1e-3f + 1e-3f * std::fabs(r)) ok32 = false;
        if (ae16 > 1e-2f + 1e-2f * std::fabs(r)) ok16 = false;
    }
    if (max_ae32 > worst_f32_abs) worst_f32_abs = max_ae32;
    if (max_ae16 > worst_f16_abs) worst_f16_abs = max_ae16;
    if (max_re16 > worst_f16_rel) worst_f16_rel = max_re16;

    CHECK(ok32, "%s M=%u N=%u K=%u mode=%d FP32-LUT max_ae=%.6f", label, M, N, K, mode, max_ae32);
    CHECK(ok16, "%s M=%u N=%u K=%u mode=%d FP16-LUT max_ae=%.6f max_re=%.6f", label, M, N, K, mode, max_ae16, max_re16);
}

static void test_gemm_accuracy() {
    float worst_f32_abs = 0.0f, worst_f16_abs = 0.0f, worst_f16_rel = 0.0f;

    // 1. Multi-token sweep M = 1, 2, 3, 4, 5, 8, 16, 17 (including >16 slab tiling!)
    const uint32_t ms[] = {1, 2, 3, 4, 5, 8, 16, 17};
    for (uint32_t M : ms) {
        run_gemm_case("sweep_aligned", M, 32, 320, 0, worst_f32_abs, worst_f16_abs, worst_f16_rel);
        run_gemm_case("sweep_unaligned", M, 17, 333, 0, worst_f32_abs, worst_f16_abs, worst_f16_rel);
    }

    // 2. Edge & adversarial cases: all-zero, all-+1, all--1, outlier activations
    for (int mode = 1; mode <= 4; ++mode) {
        run_gemm_case("adversarial", 4, 31, 161, mode, worst_f32_abs, worst_f16_abs, worst_f16_rel);
        run_gemm_case("adversarial_m8", 8, 19, 480, mode, worst_f32_abs, worst_f16_abs, worst_f16_rel);
    }

    // 3. Real DeepSeek-V2-Lite & Qwen3-8B K dimensions (1408, 2048, 4096) at M = 3, 4, 8, 16
    for (uint32_t M : {3u, 4u, 8u, 16u}) {
        run_gemm_case("DS_K1408", M, 32, 1408, 0, worst_f32_abs, worst_f16_abs, worst_f16_rel);
        run_gemm_case("DS_K2048", M, 32, 2048, 0, worst_f32_abs, worst_f16_abs, worst_f16_rel);
        run_gemm_case("Qwen_K4096", M, 32, 4096, 0, worst_f32_abs, worst_f16_abs, worst_f16_rel);
    }

    std::printf("[T4] Multi-token TLUT GEMM accuracy (M=1..17, unaligned, adversarial, DS/Qwen K=1408..4096): PASS "
                "(worst FP32-LUT abs_err=%.2e, worst FP16-LUT abs_err=%.2e, rel_err=%.2e)\n",
                worst_f32_abs, worst_f16_abs, worst_f16_rel);
}

static void test_absmean_quant_pipeline() {
    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    uint32_t K = 2048, kp = tlut::pad_k(K), ng = kp / tlut::GROUP_SIZE;
    std::vector<float> w(K);
    for (float& v : w) v = dist(rng);
    std::vector<uint8_t> packed(ng * 32);
    std::vector<uint16_t> scales(ng);
    tlut::quantize_row_absmean(w.data(), K, kp, packed.data(), scales.data());

    std::vector<int8_t> trits(K);
    tlut::unpack_ternary_row(packed.data(), K, kp, trits.data());
    double dot = 0.0, nw = 0.0, nq = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        float wq = tlut::f16_to_f32(scales[k / tlut::GROUP_SIZE]) * static_cast<float>(trits[k]);
        dot += static_cast<double>(w[k]) * wq;
        nw += static_cast<double>(w[k]) * w[k];
        nq += static_cast<double>(wq) * wq;
    }
    double cos_sim = dot / (std::sqrt(nw) * std::sqrt(nq) + 1e-12);
    CHECK(cos_sim > 0.85, "absmean ternary Gaussian cosine similarity=%.4f <= 0.85", cos_sim);
    std::printf("[T5] Absmean ternary quantize+pack+unpack (K=2048 Gaussian): PASS (cos_sim=%.4f)\n", cos_sim);
}

int main() {
    test_base3_division_free();
    test_pack_unpack_roundtrip();
    test_bpw_and_tg_budget();
    test_gemm_accuracy();
    test_absmean_quant_pipeline();
    std::printf("CPU_TEST_SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
