// test_cpu_ref.cpp -- CPU reference correctness & byte-accounting suite for Candidate #10
// Wave 5 Cycle 1, Arithmetic Inventor (AL-2)
// Compile: clang++ -std=c++17 -O2 -Wall -Wextra -Werror -I/workspace/engine test_cpu_ref.cpp -o test_cpu_ref

#include "two_stage_lm_head.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

using namespace lmhead;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {     if (cond) { ++g_pass; }     else { ++g_fail; std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } } while (0)

static std::vector<float> dense_matvec(const std::vector<float>& W, uint32_t rows, uint32_t cols, const float* x) {
    std::vector<float> y(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const float* row = W.data() + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(row[c]) * static_cast<double>(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
    return y;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double md = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return md;
}

static void test_byte_accounting() {
    const ByteAccounting b = compute_byte_accounting(kDSVocab, kDSHidden, kDSShortlistM, kDSRank10a);

    CHECK(b.full_q4_bytes       == 117964800ull, "DS full Q4_G64 LM head == 117,964,800 B");
    CHECK(b.stage2_q4_bytes     ==   2359296ull, "DS Stage-2 M=2048 Q4_G64 == 2,359,296 B");
    CHECK(b.v10a_u_bytes        ==    294912ull, "10a U_T (256x2048 Q4_G64) == 294,912 B");
    CHECK(b.v10a_v_bytes        ==  14745600ull, "10a V_mat (102400x256 Q4_G64) == 14,745,600 B");
    CHECK(b.v10a_coarse_bytes   ==  15040512ull, "10a coarse total == 15,040,512 B");
    CHECK(b.v10a_total_bytes    ==  17399808ull, "10a total bytes/tok == 17,399,808 B");
    CHECK(b.v10a_saved_bytes    == 100564992ull, "10a saved bytes == 100,564,992 B");
    CHECK(std::fabs(b.v10a_coarse_bpw - 0.57375) < 1e-12, "10a coarse bpw == 0.57375");
    CHECK(std::fabs(b.v10a_reduction_pct - 85.25) < 1e-9, "10a reduction == 85.25%");

    CHECK(b.v10b_k_pad          == 2080u,        "10b K=2048 padded to 2080");
    CHECK(b.v10b_groups_per_row == 13u,          "10b groups/row == 13");
    CHECK(b.v10b_row_bytes      == 442ull,       "10b row bytes == 442 B");
    CHECK(b.v10b_coarse_bytes   == 45260800ull,  "10b coarse total == 45,260,800 B");
    CHECK(b.v10b_total_bytes    == 47620096ull,  "10b total bytes/tok == 47,620,096 B");
    CHECK(b.v10b_saved_bytes    == 70344704ull,  "10b saved bytes == 70,344,704 B");
    CHECK(std::fabs(b.v10b_coarse_bpw - 1.7265625) < 1e-12, "10b coarse bpw == 1.7265625 exact");
    CHECK(std::fabs(b.v10b_reduction_pct - 59.6319444444) < 1e-6, "10b reduction == 59.6319%");

    // Safe stack cap verification (436,292,082.4832 B at 2K; 483,478,002.4832 B at 4K)
    const double safe_2k = 436292082.4832;
    const double safe_4k = 483478002.4832;
    const double cap10a_2k = 100.0 * static_cast<double>(b.v10a_saved_bytes) / safe_2k;
    const double cap10a_4k = 100.0 * static_cast<double>(b.v10a_saved_bytes) / safe_4k;
    const double cap10b_2k = 100.0 * static_cast<double>(b.v10b_saved_bytes) / safe_2k;
    const double cap10b_4k = 100.0 * static_cast<double>(b.v10b_saved_bytes) / safe_4k;
    CHECK(std::fabs(cap10a_2k - 23.0499) < 1e-3, "10a 2K safe-stack cap == 23.05%");
    CHECK(std::fabs(cap10a_4k - 20.8003) < 1e-3, "10a 4K safe-stack cap == 20.80%");
    CHECK(std::fabs(cap10b_2k - 16.1233) < 1e-3, "10b 2K safe-stack cap == 16.12%");
    CHECK(std::fabs(cap10b_4k - 14.5497) < 1e-3, "10b 4K safe-stack cap == 14.55%");
}

static void test_trit_pack_roundtrip() {
    bool all_ok = true;
    for (int8_t t0 = -1; t0 <= 1; ++t0)
    for (int8_t t1 = -1; t1 <= 1; ++t1)
    for (int8_t t2 = -1; t2 <= 1; ++t2)
    for (int8_t t3 = -1; t3 <= 1; ++t3)
    for (int8_t t4 = -1; t4 <= 1; ++t4) {
        const uint8_t b = pack_5_trits(t0, t1, t2, t3, t4);
        int8_t u[5];
        unpack_5_trits(b, u);
        if (b > 242u || u[0] != t0 || u[1] != t1 || u[2] != t2 || u[3] != t3 || u[4] != t4) {
            all_ok = false;
        }
    }
    CHECK(all_ok, "All 243 base-3 5-trit pack/unpack round-trips exact");
    CHECK(pack_5_trits(0, 0, 0, 0, 0) == 121u, "All-zero 5-trit byte == 121");
}

static void test_q4_and_ternary_gemv_exactness() {
    std::mt19937 rng(20261223u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Test exact DS hidden dim K=2048 (non-multiple of 160 -> K_pad=2080) and K=333 (non-multiple of 64 & 160)
    const uint32_t shapes[][2] = {{64u, 2048u}, {48u, 333u}, {128u, 256u}};
    for (const auto& sh : shapes) {
        const uint32_t R = sh[0], K = sh[1];
        std::vector<float> W(static_cast<size_t>(R) * K);
        std::vector<float> x(K);
        for (float& v : W) v = dist(rng) * 0.5f - 0.15f; // includes negative bias
        for (float& v : x) v = dist(rng) * 0.75f;

        Q4Matrix Q = quantize_q4_g64(W.data(), R, K);
        std::vector<float> W_q4_dq = dequantize_q4_g64(Q);
        std::vector<float> y_q4 = q4_g64_gemv(Q, x.data());
        std::vector<float> y_q4_ref = dense_matvec(W_q4_dq, R, K, x.data());
        CHECK(max_abs_diff(y_q4, y_q4_ref) <= 1e-4, "Q4_G64 factored GEMV matches dense dequantized matvec <= 1e-4");

        TernaryExp010Matrix T = quantize_ternary_exp010(W.data(), R, K);
        CHECK(T.k_pad == pad_k_ternary(K), "Ternary K_pad == ceil(K/160)*160");
        std::vector<float> W_t_dq = dequantize_ternary_exp010(T);
        std::vector<float> y_t = ternary_exp010_gemv(T, x.data());
        std::vector<float> y_t_ref = dense_matvec(W_t_dq, R, K, x.data());
        CHECK(max_abs_diff(y_t, y_t_ref) <= 1e-4, "EXP-010 ternary GEMV matches dense unpacked matvec <= 1e-4");
    }
}

static void verify_two_stage_invariants(
    const TwoStageResult& res,
    const std::vector<float>& y_full_q4,
    uint32_t V,
    uint32_t M,
    const char* label)
{
    const uint32_t expected_m = std::min(M, V);
    CHECK(res.coarse_logits.size() == V, label);
    CHECK(res.shortlist_ids.size() == expected_m, label);
    CHECK(res.shortlist_logits.size() == expected_m, label);
    CHECK(res.full_masked.size() == V, label);

    std::unordered_set<uint32_t> seen;
    bool ids_valid = true;
    bool sorted_desc = true;
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (uint32_t i = 0; i < expected_m; ++i) {
        const uint32_t id = res.shortlist_ids[i];
        if (id >= V || !seen.insert(id).second) ids_valid = false;
        if (i > 0) {
            const uint32_t prev = res.shortlist_ids[i - 1];
            const float sp = res.coarse_logits[prev];
            const float sc = res.coarse_logits[id];
            if (sc > sp || (sc == sp && id < prev)) sorted_desc = false;
        }
        const double diff = std::fabs(static_cast<double>(res.shortlist_logits[i]) - static_cast<double>(y_full_q4[id]));
        max_abs = std::max(max_abs, diff);
        const double denom = std::max(1.0, std::fabs(static_cast<double>(y_full_q4[id])));
        max_rel = std::max(max_rel, diff / denom);
        if (res.full_masked[id] != res.shortlist_logits[i]) ids_valid = false;
    }
    CHECK(ids_valid, "Shortlist IDs unique, in-range, and match full_masked");
    CHECK(sorted_desc, "Shortlist IDs sorted descending by coarse score with ascending tie-break");
    CHECK(max_abs <= 1e-5 && max_rel <= 1e-5, "Stage-2 shortlisted logits exact vs full Q4_G64 (<= 1e-5)");

    bool non_shortlist_neg_inf = true;
    for (uint32_t r = 0; r < V; ++r) {
        if (seen.find(r) == seen.end()) {
            if (!std::isinf(res.full_masked[r]) || res.full_masked[r] > 0.0f) {
                non_shortlist_neg_inf = false;
            }
        }
    }
    CHECK(non_shortlist_neg_inf, "Non-shortlisted rows strictly masked to -inf");

    // Verify argmax over shortlist
    uint32_t exp_best_id = res.shortlist_ids[0];
    float exp_best_val = res.shortlist_logits[0];
    for (uint32_t i = 1; i < expected_m; ++i) {
        if (res.shortlist_logits[i] > exp_best_val ||
            (res.shortlist_logits[i] == exp_best_val && res.shortlist_ids[i] < exp_best_id)) {
            exp_best_val = res.shortlist_logits[i];
            exp_best_id = res.shortlist_ids[i];
        }
    }
    CHECK(res.argmax_id == exp_best_id && res.argmax_logit == exp_best_val, "Argmax matches shortlisted exact best");
}

static void test_variants_10a_and_10b_end_to_end() {
    std::mt19937 rng(424242u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const uint32_t V = 1024u;
    const uint32_t D = 2048u; // Exact DS hidden dim!
    const uint32_t r = 256u;  // Exact DS 10a rank!
    const uint32_t M = 64u;

    // Synthesize W = V_f * U_T_f + small noise so 10a & 10b are realistic
    std::vector<float> U_T_f(static_cast<size_t>(r) * D);
    std::vector<float> V_f(static_cast<size_t>(V) * r);
    for (float& v : U_T_f) v = dist(rng) * 0.05f;
    for (float& v : V_f)   v = dist(rng) * 0.08f;

    std::vector<float> W(static_cast<size_t>(V) * D, 0.0f);
    for (uint32_t i = 0; i < V; ++i) {
        for (uint32_t k = 0; k < 16u; ++k) { // fast structured synthesis
            const float vi = V_f[static_cast<size_t>(i) * r + k];
            const float* urow = U_T_f.data() + static_cast<size_t>(k) * D;
            float* wrow = W.data() + static_cast<size_t>(i) * D;
            for (uint32_t c = 0; c < D; ++c) wrow[c] += vi * urow[c];
        }
        float* wrow = W.data() + static_cast<size_t>(i) * D;
        for (uint32_t c = 0; c < D; ++c) wrow[c] += dist(rng) * 0.02f;
    }

    std::vector<float> x(D);
    for (float& v : x) v = dist(rng);

    const Q4Matrix W_q4   = quantize_q4_g64(W.data(), V, D);
    const Q4Matrix U_T_q4 = quantize_q4_g64(U_T_f.data(), r, D);
    const Q4Matrix V_q4   = quantize_q4_g64(V_f.data(), V, r);
    const TernaryExp010Matrix T_10b = quantize_ternary_exp010(W.data(), V, D);

    const std::vector<float> y_full = q4_g64_gemv(W_q4, x.data());

    // Verify 10a Stage-1 factored GEMV vs explicit dequantized dense matvecs
    const std::vector<float> U_dq = dequantize_q4_g64(U_T_q4);
    const std::vector<float> V_dq = dequantize_q4_g64(V_q4);
    const std::vector<float> h_ref = dense_matvec(U_dq, r, D, x.data());
    const std::vector<float> z10a_ref = dense_matvec(V_dq, V, r, h_ref.data());

    const TwoStageResult res10a = run_variant_10a(U_T_q4, V_q4, W_q4, x.data(), M);
    CHECK(max_abs_diff(res10a.coarse_logits, z10a_ref) <= 1e-4, "10a Stage-1 V@(U^T x) matches dense dequantized <= 1e-4");
    verify_two_stage_invariants(res10a, y_full, V, M, "10a invariants");

    const TwoStageResult res10b = run_variant_10b(T_10b, W_q4, x.data(), M);
    verify_two_stage_invariants(res10b, y_full, V, M, "10b invariants");

    // Edge case: M >= V
    const TwoStageResult res_all = run_variant_10b(T_10b, W_q4, x.data(), V + 100u);
    verify_two_stage_invariants(res_all, y_full, V, V + 100u, "10b M >= V edge case");

    // Edge case: x == 0
    std::vector<float> x_zero(D, 0.0f);
    const TwoStageResult res_zero = run_variant_10a(U_T_q4, V_q4, W_q4, x_zero.data(), M);
    const std::vector<float> y_zero = q4_g64_gemv(W_q4, x_zero.data());
    verify_two_stage_invariants(res_zero, y_zero, V, M, "10a zero-x duplicate-score tie-break");
    CHECK(res_zero.shortlist_ids[0] == 0u && res_zero.shortlist_ids[M - 1] == M - 1u,
          "Tie-break orders duplicate coarse scores ascending by row_id");
}

static void test_full_scale_ds_stage2() {
    // Full DeepSeek-V2-Lite LM head geometry: V = 102,400, D = 2,048, M = 2,048
    Q4Matrix W_ds;
    W_ds.rows = kDSVocab;
    W_ds.cols = kDSHidden;
    W_ds.blocks_per_row = kDSHidden / kQ4Group; // 32
    W_ds.blocks.resize(static_cast<size_t>(kDSVocab) * W_ds.blocks_per_row);
    CHECK(W_ds.blocks.size() * sizeof(Q4G64Block) == 117964800ull,
          "Full-scale DS Q4Matrix memory footprint == 117,964,800 B exact");

    // Populate deterministic non-trivial blocks on 2,048 scattered shortlist rows
    std::vector<uint32_t> shortlist(kDSShortlistM);
    for (uint32_t i = 0; i < kDSShortlistM; ++i) {
        shortlist[i] = (i * 49u + 17u) % kDSVocab;
        Q4G64Block* rblks = W_ds.blocks.data() + static_cast<size_t>(shortlist[i]) * W_ds.blocks_per_row;
        for (uint32_t b = 0; b < W_ds.blocks_per_row; ++b) {
            rblks[b].scale = float_to_f16(0.01f * static_cast<float>((b % 7u) + 1u));
            rblks[b].bias  = float_to_f16(-0.04f * static_cast<float>((i % 5u) + 1u));
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint8_t lo = static_cast<uint8_t>((i + b + j) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((i * 3u + b + j) & 0x0Fu);
                rblks[b].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    std::vector<float> x(kDSHidden);
    for (uint32_t c = 0; c < kDSHidden; ++c) {
        x[c] = std::sin(0.013f * static_cast<float>(c));
    }

    TwoStageResult res;
    run_stage2_indexed(W_ds, x.data(), shortlist, res);

    double max_err = 0.0;
    for (uint32_t i = 0; i < kDSShortlistM; ++i) {
        const float exact = q4_g64_row_dot(W_ds, shortlist[i], x.data());
        max_err = std::max(max_err, std::fabs(static_cast<double>(res.shortlist_logits[i]) - static_cast<double>(exact)));
    }
    CHECK(max_err == 0.0, "Full-scale DS V=102400 D=2048 M=2048 Stage-2 indexed matches exact row dot (0.0 diff)");
    CHECK(res.shortlist_logits.size() == kDSShortlistM, "Full-scale DS Stage-2 returned exactly 2,048 logits");
}

int main() {
    test_byte_accounting();
    test_trit_pack_roundtrip();
    test_q4_and_ternary_gemv_exactness();
    test_variants_10a_and_10b_end_to_end();
    test_full_scale_ds_stage2();

    std::printf("SUMMARY: passed=%d failed=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    std::printf("RESULT: %s\n", (g_fail == 0) ? "PASS" : "FAIL");
    return (g_fail == 0) ? 0 : 1;
}
