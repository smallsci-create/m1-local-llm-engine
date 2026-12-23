// a5_cpp_kernels.cpp — AL-4 Adversarial Evaluator Cycle 1 A5 CPU harness
// Directly includes AL-2 #1 (ternary_lut_gemm.h) and AL-2 #2 (sparse_2to4_q4.h) read-only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "/workspace/custom-algo-lab/arithmetic/bit_serial_ternary_gemm/ternary_lut_gemm.h"
#include "/workspace/custom-algo-lab/arithmetic/sparse_2to4_q4_gemv/sparse_2to4_q4.h"

struct ShapeRec {
    std::string id;
    std::string family;
    bool held_out;
    uint32_t M, K, N, group_size;
};

struct ErrMetric {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double max_comb = 0.0; // max |a-b| / (atol + rtol*|ref|)
    bool finite = true;
};

static ErrMetric eval_err(const std::vector<float>& ref, const std::vector<float>& got,
                          double atol = 1e-2, double rtol = 1e-2) {
    ErrMetric e;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) { e.finite = false; continue; }
        double d = std::fabs(a - b);
        e.max_abs = std::max(e.max_abs, d);
        if (std::fabs(a) > 1e-3) e.max_rel = std::max(e.max_rel, d / std::fabs(a));
        e.max_comb = std::max(e.max_comb, d / (atol + rtol * std::fabs(a)));
    }
    return e;
}

static ErrMetric eval_err_d(const std::vector<double>& ref, const std::vector<float>& got,
                            double atol = 1e-2, double rtol = 1e-2) {
    ErrMetric e;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) { e.finite = false; continue; }
        double d = std::fabs(a - b);
        e.max_abs = std::max(e.max_abs, d);
        if (std::fabs(a) > 1e-3) e.max_rel = std::max(e.max_rel, d / std::fabs(a));
        e.max_comb = std::max(e.max_comb, d / (atol + rtol * std::fabs(a)));
    }
    return e;
}

int main() {
    std::vector<ShapeRec> shapes;
    {
        std::ifstream fin("/workspace/custom-algo-lab/a5_results/shapes_unique.tsv");
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            ShapeRec s;
            int ho = 0;
            iss >> s.id >> s.family >> ho >> s.M >> s.K >> s.N >> s.group_size;
            s.held_out = (ho != 0);
            shapes.push_back(s);
        }
    }
    std::printf("Loaded %zu unique shapes\n", shapes.size());

    // =========================================================================
    // CANDIDATE #1: Bit-Serial / LUT 1.58-bit Ternary GEMM (tlut)
    // =========================================================================
    std::printf("\n=== CANDIDATE #1: ternary_lut_gemm.h ===\n");
    std::mt19937 rng1(20261223);
    std::normal_distribution<float> nd_w(0.0f, 0.02f);
    std::normal_distribution<float> nd_x(0.0f, 0.5f);

    int c1_pass = 0, c1_fail = 0, c1_tg_fail = 0;
    double c1_worst_abs = 0, c1_worst_rel = 0, c1_worst_comb = 0;
    double c1_min_bpw = 1e9, c1_max_bpw = 0;
    std::string c1_worst_shape, c1_max_bpw_shape;
    int c1_ho_count = 0;
    double c1_ho_max_bpw = 0;
    double c1_in_dist_saving = 1.0 - (1.70 / 4.5); // 62.22% weight byte saving

    for (const auto& s : shapes) {
        // Test exact bpw and TG budget on FULL (M, K, N)
        double bpw = tlut::compute_bpw(s.N, s.K);
        if (bpw < c1_min_bpw) c1_min_bpw = bpw;
        if (bpw > c1_max_bpw) { c1_max_bpw = bpw; c1_max_bpw_shape = s.id; }
        if (s.held_out) {
            c1_ho_count++;
            if (bpw > c1_ho_max_bpw) c1_ho_max_bpw = bpw;
        }
        uint32_t tg_bytes = tlut::static_tg_bytes_for_m(s.M);
        if (tg_bytes > tlut::APPLE7_MAX_TG_BYTES) c1_tg_fail++;

        // For numerical verification on CPU, test FULL K and FULL M, and cap N_test to min(N, 128)
        // when N > 128 so all 96 shapes run in a few seconds while exercising exact K-tails, M-slabs,
        // and N-tails (we test N_test = N if N <= 256, else 128 + (N % 16) to preserve N mod 16 tail!).
        uint32_t N_test = (s.N <= 256) ? s.N : (128u + (s.N % 16u));
        uint32_t kp = tlut::pad_k(s.K);
        uint32_t ng = kp / tlut::GROUP_SIZE;

        std::vector<uint8_t> W_packed(static_cast<size_t>(N_test) * ng * 32);
        std::vector<uint16_t> W_scales(static_cast<size_t>(N_test) * ng);
        std::vector<float> w_row(s.K);
        for (uint32_t n = 0; n < N_test; ++n) {
            for (uint32_t k = 0; k < s.K; ++k) w_row[k] = nd_w(rng1);
            tlut::quantize_row_absmean(w_row.data(), s.K, kp,
                W_packed.data() + static_cast<size_t>(n) * ng * 32,
                W_scales.data() + static_cast<size_t>(n) * ng);
        }
        std::vector<uint16_t> X_f16(static_cast<size_t>(s.M) * s.K);
        for (auto& v : X_f16) v = tlut::f32_to_f16(nd_x(rng1));

        std::vector<float> Y_ref(static_cast<size_t>(s.M) * N_test);
        std::vector<float> Y_sim(static_cast<size_t>(s.M) * N_test);
        tlut::cpu_gemm_naive_f32(X_f16.data(), W_packed.data(), W_scales.data(), Y_ref.data(), s.M, N_test, s.K);
        tlut::cpu_gemm_tlut_sim(X_f16.data(), W_packed.data(), W_scales.data(), Y_sim.data(), s.M, N_test, s.K, true);

        ErrMetric e = eval_err(Y_ref, Y_sim, 1e-2, 1e-2);
        if (e.finite && e.max_comb <= 1.0) c1_pass++;
        else {
            c1_fail++;
            std::printf("  [C1 SHAPE FAIL] %s (%s) M=%u K=%u N=%u(test=%u): finite=%d max_abs=%.4g max_rel=%.4g comb=%.4g\n",
                s.id.c_str(), s.family.c_str(), s.M, s.K, s.N, N_test, (int)e.finite, e.max_abs, e.max_rel, e.max_comb);
        }
        if (e.max_abs > c1_worst_abs) { c1_worst_abs = e.max_abs; c1_worst_shape = s.id; }
        if (e.max_rel > c1_worst_rel) c1_worst_rel = e.max_rel;
        if (e.max_comb > c1_worst_comb) c1_worst_comb = e.max_comb;
    }
    double c1_ho_worst_saving = 1.0 - (c1_ho_max_bpw / 4.5);
    double c1_shrinkage = (c1_in_dist_saving - c1_ho_worst_saving) / c1_in_dist_saving * 100.0;
    std::printf("C1_SHAPES_SUMMARY|pass=%d|fail=%d|tg_fail=%d|worst_abs=%.6g|worst_rel=%.6g|worst_comb=%.6g|worst_shape=%s|min_bpw=%.4f|max_bpw=%.4f(%s)|ho_max_bpw=%.4f|byte_saving_shrinkage_pct=%.2f\n",
        c1_pass, c1_fail, c1_tg_fail, c1_worst_abs, c1_worst_rel, c1_worst_comb, c1_worst_shape.c_str(),
        c1_min_bpw, c1_max_bpw, c1_max_bpw_shape.c_str(), c1_ho_max_bpw, c1_shrinkage);

    // Numeric edge cases for #1
    std::printf("--- C1 Numeric Edge Cases ---\n");
    auto run_c1_edge = [&](const char* id, uint32_t M, uint32_t N, uint32_t K,
                           const std::vector<float>& W_f32, const std::vector<float>& X_f32,
                           bool zero_scales = false, bool subnormal_scales = false, bool all_zero_trits = false, bool extreme_codes = false) {
        uint32_t kp = tlut::pad_k(K);
        uint32_t ng = kp / tlut::GROUP_SIZE;
        std::vector<uint8_t> Wp(static_cast<size_t>(N) * ng * 32, 0);
        std::vector<uint16_t> Ws(static_cast<size_t>(N) * ng, 0);
        for (uint32_t n = 0; n < N; ++n) {
            if (all_zero_trits) {
                std::vector<int8_t> zt(K, 0);
                tlut::pack_ternary_row(zt.data(), K, kp, Wp.data() + static_cast<size_t>(n) * ng * 32);
                for (uint32_t g = 0; g < ng; ++g) Ws[n * ng + g] = tlut::f32_to_f16(0.05f);
            } else if (extreme_codes) {
                for (uint32_t b = 0; b < ng * 32; ++b) Wp[n * ng * 32 + b] = static_cast<uint8_t>((n * 37 + b) % 243);
                for (uint32_t g = 0; g < ng; ++g) Ws[n * ng + g] = tlut::f32_to_f16(0.05f);
            } else {
                tlut::quantize_row_absmean(&W_f32[n * K], K, kp,
                    Wp.data() + static_cast<size_t>(n) * ng * 32,
                    Ws.data() + static_cast<size_t>(n) * ng);
            }
            if (zero_scales) for (uint32_t g = 0; g < ng; ++g) Ws[n * ng + g] = 0;
            if (subnormal_scales) for (uint32_t g = 0; g < ng; ++g) Ws[n * ng + g] = tlut::f32_to_f16(2e-5f);
        }
        std::vector<uint16_t> X16(M * K);
        for (size_t i = 0; i < X16.size(); ++i) X16[i] = tlut::f32_to_f16(X_f32[i]);
        std::vector<float> Yref(M * N), Ysim16(M * N), Ysim32(M * N);
        tlut::cpu_gemm_naive_f32(X16.data(), Wp.data(), Ws.data(), Yref.data(), M, N, K);
        tlut::cpu_gemm_tlut_sim(X16.data(), Wp.data(), Ws.data(), Ysim16.data(), M, N, K, true);
        tlut::cpu_gemm_tlut_sim(X16.data(), Wp.data(), Ws.data(), Ysim32.data(), M, N, K, false);
        ErrMetric e16 = eval_err(Yref, Ysim16, 1e-2, 1e-2);
        ErrMetric e32 = eval_err(Yref, Ysim32, 1e-2, 1e-2);
        std::printf("C1_EDGE|%s|fp16_lut:ok=%d,fin=%d,abs=%.4g,rel=%.4g,comb=%.4g|fp32_lut:ok=%d,fin=%d,abs=%.4g,rel=%.4g,comb=%.4g\n",
            id, (int)(e16.finite && e16.max_comb <= 1.0), (int)e16.finite, e16.max_abs, e16.max_rel, e16.max_comb,
            (int)(e32.finite && e32.max_comb <= 1.0), (int)e32.finite, e32.max_abs, e32.max_rel, e32.max_comb);
    };

    {
        uint32_t M = 4, N = 32, K = 2053;
        std::vector<float> W(N * K), X(M * K);
        for (auto& v : W) v = nd_w(rng1);
        for (auto& v : X) v = nd_x(rng1);
        run_c1_edge("HN-01_zero_scale", M, N, K, W, X, true, false, false, false);
        std::vector<float> Wz(N * K, 0.0f);
        run_c1_edge("HN-02_zero_row", M, N, K, Wz, X);
        std::vector<float> Xout = X;
        for (size_t i = 0; i < Xout.size(); i += 100) Xout[i] *= 50.0f;
        run_c1_edge("HN-04_outlier_50x", M, N, K, W, Xout);
        run_c1_edge("HN-05_subnormal_scale", M, N, K, W, X, false, true, false, false);
        std::vector<float> Xbig(M * K, 1024.0f); // FP16 max/64 ~ 1023.5
        run_c1_edge("HN-06_large_mag_1024", M, N, K, W, Xbig);
        std::vector<float> Xhuge(M * K, 25000.0f); // 3 * 25000 > FP16 max (65504) -> tests FP16 LUT overflow!
        run_c1_edge("HN-06b_fp16_lut_overflow_25k", M, N, K, W, Xhuge);
        std::vector<float> Xalt(M * K);
        for (size_t i = 0; i < Xalt.size(); ++i) Xalt[i] = (i & 1) ? -1.5f : 1.5f;
        run_c1_edge("HN-07_alternating_signs", M, N, K, W, Xalt);
        run_c1_edge("HN-08_all_zero_trits", M, N, K, W, X, false, false, true, false);
        run_c1_edge("HN-09_lut_extreme_codes", M, N, K, W, X, false, false, false, true);
    }

    // =========================================================================
    // CANDIDATE #2: 2:4 Structured Sparse Q4G64 GEMV (s24)
    // =========================================================================
    std::printf("\n=== CANDIDATE #2: sparse_2to4_q4.h ===\n");
    std::mt19937 rng2(20261224);
    int c2_pass = 0, c2_fail = 0, c2_inv_fail = 0;
    double c2_worst_abs = 0, c2_worst_rel = 0, c2_worst_comb = 0;
    double c2_min_bpw = 1e9, c2_max_bpw = 0, c2_ho_max_bpw = 0;
    std::string c2_worst_shape, c2_max_bpw_shape;
    double c2_in_dist_saving = 1.0 - (3.50 / 4.5); // 22.22% weight byte saving

    for (const auto& s : shapes) {
        // Exact bpw on FULL (N, K)
        uint64_t bytes_full = static_cast<uint64_t>(s.N) * (s24::pad64(s.K) / s24::GROUP) * s24::SPARSE_BLOCK_BYTES;
        double bpw = (static_cast<double>(bytes_full) * 8.0) / (static_cast<double>(s.N) * s.K);
        if (bpw < c2_min_bpw) c2_min_bpw = bpw;
        if (bpw > c2_max_bpw) { c2_max_bpw = bpw; c2_max_bpw_shape = s.id; }
        if (s.held_out && bpw > c2_ho_max_bpw) c2_ho_max_bpw = bpw;

        uint32_t N_test = (s.N <= 256) ? s.N : (128u + (s.N % 16u));
        std::vector<float> W(static_cast<size_t>(N_test) * s.K);
        for (auto& v : W) v = nd_w(rng2);
        s24::SparseMatrix SM = s24::pack_2to4_q4(W.data(), N_test, s.K);
        auto inv = s24::check_invariants(SM);
        if (inv.bad_index_range_or_dup > 0) c2_inv_fail++;

        std::vector<float> X(static_cast<size_t>(s.M) * s.K);
        for (auto& v : X) v = s24::round_f16(nd_x(rng2));

        std::vector<float> Y_got;
        s24::factored_gemm(SM, X.data(), s.M, Y_got);

        std::vector<double> Y_ref(static_cast<size_t>(s.M) * N_test);
        for (uint32_t m = 0; m < s.M; ++m) {
            std::vector<double> ym;
            s24::dense_reference_gemv(SM, X.data() + static_cast<size_t>(m) * s.K, ym);
            std::copy(ym.begin(), ym.end(), Y_ref.begin() + static_cast<size_t>(m) * N_test);
        }

        ErrMetric e = eval_err_d(Y_ref, Y_got, 1e-2, 1e-2);
        if (e.finite && e.max_comb <= 1.0 && inv.bad_index_range_or_dup == 0) c2_pass++;
        else {
            c2_fail++;
            std::printf("  [C2 SHAPE FAIL] %s (%s) M=%u K=%u N=%u(test=%u): finite=%d max_abs=%.4g max_rel=%.4g comb=%.4g inv_bad=%zu\n",
                s.id.c_str(), s.family.c_str(), s.M, s.K, s.N, N_test, (int)e.finite, e.max_abs, e.max_rel, e.max_comb, inv.bad_index_range_or_dup);
        }
        if (e.max_abs > c2_worst_abs) { c2_worst_abs = e.max_abs; c2_worst_shape = s.id; }
        if (e.max_rel > c2_worst_rel) c2_worst_rel = e.max_rel;
        if (e.max_comb > c2_worst_comb) c2_worst_comb = e.max_comb;
    }
    double c2_ho_worst_saving = 1.0 - (c2_ho_max_bpw / 4.5);
    double c2_shrinkage = (c2_in_dist_saving - c2_ho_worst_saving) / c2_in_dist_saving * 100.0;
    std::printf("C2_SHAPES_SUMMARY|pass=%d|fail=%d|inv_fail=%d|worst_abs=%.6g|worst_rel=%.6g|worst_comb=%.6g|worst_shape=%s|min_bpw=%.4f|max_bpw=%.4f(%s)|ho_max_bpw=%.4f|byte_saving_shrinkage_pct=%.2f\n",
        c2_pass, c2_fail, c2_inv_fail, c2_worst_abs, c2_worst_rel, c2_worst_comb, c2_worst_shape.c_str(),
        c2_min_bpw, c2_max_bpw, c2_max_bpw_shape.c_str(), c2_ho_max_bpw, c2_shrinkage);

    // Numeric edge cases for #2
    std::printf("--- C2 Numeric Edge Cases ---\n");
    auto run_c2_edge = [&](const char* id, uint32_t M, uint32_t N, uint32_t K,
                           const std::vector<float>& W, const std::vector<float>& X,
                           bool override_aff = false, float sc = 0.0f, float bi = 0.0f) {
        s24::SparseMatrix SM = s24::pack_2to4_q4(W.data(), N, K);
        if (override_aff) {
            for (auto& blk : SM.blocks) s24::set_block_affine(blk, sc, bi);
        }
        auto inv = s24::check_invariants(SM);
        std::vector<float> Y_got;
        s24::factored_gemm(SM, X.data(), M, Y_got);
        std::vector<double> Y_ref(static_cast<size_t>(M) * N);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<double> ym;
            s24::dense_reference_gemv(SM, X.data() + static_cast<size_t>(m) * K, ym);
            std::copy(ym.begin(), ym.end(), Y_ref.begin() + static_cast<size_t>(m) * N);
        }
        ErrMetric e = eval_err_d(Y_ref, Y_got, 1e-2, 1e-2);
        std::printf("C2_EDGE|%s|ok=%d,fin=%d,inv_bad=%zu,abs=%.4g,rel=%.4g,comb=%.4g\n",
            id, (int)(e.finite && e.max_comb <= 1.0 && inv.bad_index_range_or_dup == 0),
            (int)e.finite, inv.bad_index_range_or_dup, e.max_abs, e.max_rel, e.max_comb);
    };

    {
        uint32_t M = 4, N = 32, K = 2053;
        std::vector<float> W(N * K), X(M * K);
        for (auto& v : W) v = nd_w(rng2);
        for (auto& v : X) v = s24::round_f16(nd_x(rng2));
        run_c2_edge("HN-01_zero_scale_bias", M, N, K, W, X, true, 0.0f, 0.0f);
        std::vector<float> Wz(N * K, 0.0f);
        run_c2_edge("HN-02_zero_row", M, N, K, Wz, X);
        std::vector<float> Wc(N * K, 0.125f);
        run_c2_edge("HN-03_constant_nonzero", M, N, K, Wc, X);
        std::vector<float> Xout = X;
        for (size_t i = 0; i < Xout.size(); i += 100) Xout[i] *= 50.0f;
        run_c2_edge("HN-04_outlier_50x", M, N, K, W, Xout);
        run_c2_edge("HN-05_subnormal_scale", M, N, K, W, X, true, 2e-5f, -1e-5f);
        std::vector<float> Xbig(M * K, 1024.0f);
        run_c2_edge("HN-06_large_mag_1024", M, N, K, W, Xbig);
        std::vector<float> Xalt(M * K);
        for (size_t i = 0; i < Xalt.size(); ++i) Xalt[i] = (i & 1) ? -1.5f : 1.5f;
        run_c2_edge("HN-07_alternating_signs", M, N, K, W, Xalt);
        run_c2_edge("HN-12_neg_bias_asym", M, N, K, W, X, true, -0.05f, -50.0f);
    }

    return 0;
}
