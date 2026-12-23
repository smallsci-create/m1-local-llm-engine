// a5_cand10_cpp.cpp — AL-4 A5 C++ adversarial test for Candidate #10 (Two-Stage LM Head)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "/workspace/custom-algo-lab/arithmetic/two_stage_lm_head/two_stage_lm_head.h"

struct ErrM { double max_abs = 0, max_rel = 0, max_comb = 0; bool fin = true; };
static ErrM check_stage2(const lmhead::Q4Matrix& Wq4, const float* x, const lmhead::TwoStageResult& res) {
    ErrM e;
    for (size_t i = 0; i < res.shortlist_ids.size(); ++i) {
        uint32_t row = res.shortlist_ids[i];
        float ref = lmhead::q4_g64_row_dot(Wq4, row, x);
        float got = res.shortlist_logits[i];
        if (!std::isfinite(ref) || !std::isfinite(got)) { e.fin = false; continue; }
        double d = std::fabs((double)ref - (double)got);
        e.max_abs = std::max(e.max_abs, d);
        if (std::fabs(ref) > 1e-3f) e.max_rel = std::max(e.max_rel, d / std::fabs(ref));
        e.max_comb = std::max(e.max_comb, d / (1e-2 + 1e-2 * std::fabs(ref)));
    }
    return e;
}

int main() {
    // 1. Exact DeepSeek-V2-Lite byte accounting
    auto b = lmhead::compute_byte_accounting(102400, 2048, 2048, 256);
    bool bytes_ok = (b.full_q4_bytes == 117964800ULL) &&
                    (b.v10a_total_bytes == 17399808ULL) &&
                    (b.v10b_total_bytes == 47620096ULL);
    std::printf("C10_BYTES|ok=%d|full_q4=%llu|10a_total=%llu(red=%.2f%%)|10b_total=%llu(red=%.2f%%,bpw=%.6f)\n",
        (int)bytes_ok,
        (unsigned long long)b.full_q4_bytes,
        (unsigned long long)b.v10a_total_bytes, b.v10a_reduction_pct,
        (unsigned long long)b.v10b_total_bytes, b.v10b_reduction_pct, b.v10b_coarse_bpw);

    // 2. Held-out non-power-of-2 / odd group-64 & group-160 boundary shapes x M_tok in {1, 2, 4, 8}
    struct S { const char* name; uint32_t V, D, r, M_short, M_tok; };
    const S shapes[] = {
        {"HS_odd_small",   131,   63,  32,  17, 1},
        {"HS_g64_minus1",  509,  127,  64,  31, 2},
        {"HS_g64_plus1",   521,  129,  64,  33, 4},
        {"HS_g160_minus1", 509,  159,  64,  63, 4},
        {"HS_g160_plus1",  521,  161,  64,  65, 8},
        {"HS_prime_2k",   2053, 2053, 128, 127, 4},
        {"HS_ds_plus1",   4097, 2049, 256, 257, 8},
        {"HS_M_ge_V",      127,  257,  64, 200, 2},
    };
    std::mt19937 rng(20261223);
    std::normal_distribution<float> nd(0.0f, 0.03f);
    std::normal_distribution<float> nx(0.0f, 0.5f);

    int pass = 0, fail = 0;
    double worst_abs = 0.0, worst_comb = 0.0;
    for (const auto& s : shapes) {
        std::vector<float> W(static_cast<size_t>(s.V) * s.D);
        for (auto& v : W) v = nd(rng);
        auto Wq4 = lmhead::quantize_q4_g64(W.data(), s.V, s.D);
        auto T10b = lmhead::quantize_ternary_exp010(W.data(), s.V, s.D);

        // Synthetic factored U_T (r x D) and V_mat (V x r) for 10a shape/edge check
        std::vector<float> Ut(static_cast<size_t>(s.r) * s.D), Vm(static_cast<size_t>(s.V) * s.r);
        for (auto& v : Ut) v = nd(rng);
        for (auto& v : Vm) v = nd(rng);
        auto Ut_q4 = lmhead::quantize_q4_g64(Ut.data(), s.r, s.D);
        auto Vm_q4 = lmhead::quantize_q4_g64(Vm.data(), s.V, s.r);

        bool shape_ok = true;
        for (uint32_t m = 0; m < s.M_tok; ++m) {
            std::vector<float> x(s.D);
            for (auto& v : x) v = nx(rng);
            auto r10a = lmhead::run_variant_10a(Ut_q4, Vm_q4, Wq4, x.data(), s.M_short);
            auto r10b = lmhead::run_variant_10b(T10b, Wq4, x.data(), s.M_short);
            auto ea = check_stage2(Wq4, x.data(), r10a);
            auto eb = check_stage2(Wq4, x.data(), r10b);
            worst_abs = std::max({worst_abs, ea.max_abs, eb.max_abs});
            worst_comb = std::max({worst_comb, ea.max_comb, eb.max_comb});
            if (!ea.fin || ea.max_comb > 1.0 || !eb.fin || eb.max_comb > 1.0) shape_ok = false;
            // Verify shortlist size == min(M_short, V)
            uint32_t exp_m = std::min(s.M_short, s.V);
            if (r10a.shortlist_ids.size() != exp_m || r10b.shortlist_ids.size() != exp_m) shape_ok = false;
        }
        if (shape_ok) pass++; else { fail++; std::printf("  [C10 FAIL] %s\n", s.name); }
    }
    std::printf("C10_SHAPES|pass=%d|fail=%d|worst_abs=%.4g|worst_comb=%.4g\n", pass, fail, worst_abs, worst_comb);

    // 3. Numeric edge cases: zero weights, 50x outlier activations, large mag 1024, alternating signs
    {
        uint32_t V = 509, D = 2053, M_short = 64;
        std::vector<float> Wz(V * D, 0.0f), W(V * D), X(D);
        for (auto& v : W) v = nd(rng);
        for (auto& v : X) v = nx(rng);
        auto Wz_q4 = lmhead::quantize_q4_g64(Wz.data(), V, D);
        auto Tz = lmhead::quantize_ternary_exp010(Wz.data(), V, D);
        auto rz = lmhead::run_variant_10b(Tz, Wz_q4, X.data(), M_short);
        auto ez = check_stage2(Wz_q4, X.data(), rz);

        auto Wq4 = lmhead::quantize_q4_g64(W.data(), V, D);
        auto T10b = lmhead::quantize_ternary_exp010(W.data(), V, D);
        std::vector<float> Xout = X;
        for (size_t i = 0; i < D; i += 100) Xout[i] *= 50.0f;
        auto ro = lmhead::run_variant_10b(T10b, Wq4, Xout.data(), M_short);
        auto eo = check_stage2(Wq4, Xout.data(), ro);

        std::vector<float> Xbig(D, 1024.0f);
        auto rb = lmhead::run_variant_10b(T10b, Wq4, Xbig.data(), M_short);
        auto eb = check_stage2(Wq4, Xbig.data(), rb);

        std::printf("C10_EDGES|zero_row:ok=%d,fin=%d,abs=%.4g|outlier50x:ok=%d,fin=%d,abs=%.4g|large1024:ok=%d,fin=%d,abs=%.4g\n",
            (int)(ez.fin && ez.max_comb <= 1.0), (int)ez.fin, ez.max_abs,
            (int)(eo.fin && eo.max_comb <= 1.0), (int)eo.fin, eo.max_abs,
            (int)(eb.fin && eb.max_comb <= 1.0), (int)eb.fin, eb.max_abs);
    }
    return 0;
}
