// test_cpu_ref.cpp -- CPU correctness & byte-accounting suite for the custom
// 2:4 structured sparse Q4G64 GEMV (Wave 5 A2, AL-2 Priority #2).
// Build: clang++ -std=c++17 -O2 -Wall -Wextra test_cpu_ref.cpp -o test_cpu_ref
#include "sparse_2to4_q4.h"
#include <cstdio>
#include <random>
#include <string>

using namespace s24;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const std::string& name) {
    if (ok) { ++g_pass; std::printf("PASS  %s\n", name.c_str()); }
    else    { ++g_fail; std::printf("FAIL  %s\n", name.c_str()); }
}

struct ErrStats { double max_abs = 0, max_rel = 0, max_comb = 0; bool finite = true; };
// combined criterion |a-b| <= atol + rtol*|ref|
static ErrStats compare(const std::vector<double>& ref, const std::vector<float>& got, double atol, double rtol) {
    ErrStats e;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        if (!std::isfinite(b) || !std::isfinite(a)) { e.finite = false; continue; }
        const double d = std::fabs(a - b);
        e.max_abs = std::max(e.max_abs, d);
        if (std::fabs(a) > 1e-3) e.max_rel = std::max(e.max_rel, d / std::fabs(a));
        e.max_comb = std::max(e.max_comb, d / (atol + rtol * std::fabs(a)));
    }
    return e;
}
static bool within(const ErrStats& e) { return e.finite && e.max_comb <= 1.0; }

static std::vector<float> rand_w(size_t n, std::mt19937& rng, float sd = 0.02f) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
static std::vector<float> rand_x(size_t n, std::mt19937& rng, float sd = 1.0f, bool f16 = false) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (auto& x : v) { x = nd(rng); if (f16) x = round_f16(x); }
    return v;
}

struct Shape { const char* model; uint32_t M, K; };
static const Shape kShapes[] = {
    {"DeepSeek-V2-Lite", 2048, 1408}, {"DeepSeek-V2-Lite", 1408, 2048},
    {"DeepSeek-V2-Lite", 2048, 2048}, {"DeepSeek-V2-Lite", 2048, 10944},
    {"Qwen3-8B", 4096, 4096}, {"Qwen3-8B", 4096, 12288}, {"Qwen3-8B", 12288, 4096},
};

static double g_worst_abs32 = 0, g_worst_rel32 = 0, g_worst_abs16 = 0, g_worst_rel16 = 0;
static double g_worst_naive = 0;

int main() {
    std::mt19937 rng(0xC0FFEEu);
    std::printf("== 1. Block size / bpw accounting\n");
    std::printf("sizeof(Sparse2to4Q4G64Block) = %zu bytes\n", sizeof(Sparse2to4Q4G64Block));
    check(sizeof(Sparse2to4Q4G64Block) == 28, "sizeof == 28");
    std::printf("bpw sparse = %.4f (28*8/64), bpw dense Q4G64 = %.4f (36*8/64), ratio = %.6f, reduction = %.4f%%\n",
                bpw_sparse(), bpw_dense_q4(), bpw_sparse() / bpw_dense_q4(),
                100.0 * (1.0 - bpw_sparse() / bpw_dense_q4()));
    check(bpw_sparse() == 3.5, "bpw == 3.50 exactly");
    check(bpw_dense_q4() == 4.5, "dense bpw == 4.50");
    {
        // component accounting: kept values 16 B, indices 8 B, scale+bias 4 B
        const size_t kept_bytes = offsetof(Sparse2to4Q4G64Block, qs) == 12 ? 16 : 0;
        const size_t idx_bytes = 8, meta_bytes = 4;
        std::printf("components per 64 orig weights: kept=%zu B (%.2f bpw) idx=%zu B (%.2f bpw) scale+bias=%zu B (%.2f bpw)\n",
                    kept_bytes, kept_bytes * 8.0 / 64, idx_bytes, idx_bytes * 8.0 / 64, meta_bytes, meta_bytes * 8.0 / 64);
        check(kept_bytes + idx_bytes + meta_bytes == 28, "16 + 8 + 4 == 28");
    }

    std::printf("\n== 2. Packing round-trip of field accessors / nibble layout\n");
    {
        Sparse2to4Q4G64Block b{};
        std::memset(&b, 0, sizeof b);
        bool ok = true;
        for (uint32_t g = 0; g < 16; ++g) set_meta(b, g, (g * 7u + 3u) & 15u);
        for (uint32_t g = 0; g < 16; ++g) ok = ok && get_meta(b, g) == ((g * 7u + 3u) & 15u);
        for (uint32_t j = 0; j < 32; ++j) set_q(b, j, (j * 5u + 1u) & 15u);
        for (uint32_t j = 0; j < 32; ++j) ok = ok && get_q(b, j) == ((j * 5u + 1u) & 15u);
        // qs[g] holds group g's two kept values: low nibble = slot 2g, high = slot 2g+1
        for (uint32_t g = 0; g < 16; ++g)
            ok = ok && (b.qs[g] & 15u) == get_q(b, 2 * g) && (b.qs[g] >> 4) == get_q(b, 2 * g + 1);
        // idx nibble order: low nibble of idx[0] = group 0
        ok = ok && (b.idx[0] & 15u) == get_meta(b, 0) && (b.idx[0] >> 4) == get_meta(b, 1);
        check(ok, "meta/q nibble accessors independent and ordered as documented");
        // branchless sel4
        bool s_ok = true;
        const float v[4] = {10, 20, 30, 40};
        for (uint32_t i = 0; i < 4; ++i) s_ok = s_ok && sel4(v[0], v[1], v[2], v[3], i) == v[i];
        check(s_ok, "branchless sel4 picks x[i] for i=0..3");
        // FP16 bit conversion
        check(f16_bits_to_f32(f32_to_f16_bits(0.5f)) == 0.5f && f16_bits_to_f32(f32_to_f16_bits(-8.0f)) == -8.0f,
              "FP16 bit round trip");
    }

    std::printf("\n== 3. 2:4 sparsity invariant + dequant consistency + model shapes\n");
    for (const Shape& sh : kShapes) {
        auto W = rand_w(static_cast<size_t>(sh.M) * sh.K, rng);
        SparseMatrix S = pack_2to4_q4(W.data(), sh.M, sh.K);
        char tag[128];
        std::snprintf(tag, sizeof tag, "%s %ux%u", sh.model, sh.M, sh.K);

        InvariantReport R = check_invariants(S);
        std::printf("%-28s blocks=%zu groups=%zu bad_index=%zu bytes=%zu (%.4f bpw)\n", tag, R.blocks,
                    R.groups_checked, R.bad_index_range_or_dup, S.bytes(), S.bytes() * 8.0 / (double(sh.M) * S.Kp));
        check(R.bad_index_range_or_dup == 0, std::string(tag) + ": 2:4 invariant (0<=i0<i1<=3) in every group");
        check(S.bytes() == static_cast<size_t>(sh.M) * S.nb * 28, std::string(tag) + ": stored bytes == M*nb*28");

        // dequant must be exactly zero at pruned positions: exactly 2 nonzeros-or-kept slots per 4 ->
        // count kept positions structurally = 2 per group (zeros among kept allowed), check pruned are 0.
        {
            std::vector<float> Wd;
            dequantize_dense(S, Wd);
            size_t pruned_nonzero = 0, kept_mismatch = 0;
            for (uint32_t r = 0; r < sh.M; ++r) {
                for (uint32_t b = 0; b < S.nb; ++b) {
                    const auto& blk = S.blocks[static_cast<size_t>(r) * S.nb + b];
                    const float s = f16_bits_to_f32(blk.scale), z = f16_bits_to_f32(blk.bias);
                    for (uint32_t g = 0; g < 16; ++g) {
                        const uint32_t meta = get_meta(blk, g);
                        const uint32_t i0 = meta_idx0(meta), i1 = meta_idx1(meta);
                        for (uint32_t p = 0; p < 4; ++p) {
                            const uint32_t k = b * 64 + g * 4 + p;
                            if (k >= sh.K) continue;
                            const float w = Wd[static_cast<size_t>(r) * sh.K + k];
                            if (p == i0) { if (w != s * get_q(blk, 2 * g) + z) ++kept_mismatch; }
                            else if (p == i1) { if (w != s * get_q(blk, 2 * g + 1) + z) ++kept_mismatch; }
                            else if (w != 0.0f) ++pruned_nonzero;
                        }
                    }
                }
            }
            check(pruned_nonzero == 0 && kept_mismatch == 0,
                  std::string(tag) + ": dequant: pruned positions == 0, kept == scale*q+bias");
        }
        // kept set equals top-2 |w| per group of 4 (verify selection)
        {
            size_t bad = 0;
            for (uint32_t r = 0; r < sh.M; r += 97) {
                for (uint32_t b = 0; b < S.nb; ++b) {
                    const auto& blk = S.blocks[static_cast<size_t>(r) * S.nb + b];
                    for (uint32_t g = 0; g < 16; ++g) {
                        float w4[4] = {0, 0, 0, 0};
                        for (uint32_t p = 0; p < 4; ++p) {
                            uint32_t k = b * 64 + g * 4 + p;
                            if (k < sh.K) w4[p] = W[static_cast<size_t>(r) * sh.K + k];
                        }
                        uint32_t a, c;
                        select_2of4(w4, a, c);
                        const uint32_t meta = get_meta(blk, g);
                        if (meta_idx0(meta) != a || meta_idx1(meta) != c) ++bad;
                    }
                }
            }
            check(bad == 0, std::string(tag) + ": stored indices == top-2 |w| selection");
        }

        // FP32 activations
        {
            auto x = rand_x(sh.K, rng);
            std::vector<double> dense, naive;
            std::vector<float> fac;
            dense_reference_gemv(S, x.data(), dense);
            naive_sparse_gemv(S, x.data(), naive);
            factored_gemv(S, x.data(), fac);
            ErrStats e1 = compare(dense, fac, 1e-5, 1e-5);
            std::vector<float> nv(naive.begin(), naive.end());
            ErrStats e2 = compare(dense, nv, 1e-5, 1e-5);
            g_worst_abs32 = std::max(g_worst_abs32, e1.max_abs);
            g_worst_rel32 = std::max(g_worst_rel32, e1.max_rel);
            g_worst_naive = std::max(g_worst_naive, e2.max_abs);
            std::printf("   FP32 x: factored vs dense-ref max_abs=%.3e max_rel=%.3e | naive-sparse vs dense max_abs=%.3e\n",
                        e1.max_abs, e1.max_rel, e2.max_abs);
            check(within(e1), std::string(tag) + ": factored-FMA == dense dequant GEMV (FP32, 1e-5)");
            check(within(e2), std::string(tag) + ": naive sparse == dense dequant GEMV (1e-5)");
        }
        // FP16 activations
        {
            auto x = rand_x(sh.K, rng, 1.0f, true);
            std::vector<double> dense;
            std::vector<float> fac;
            dense_reference_gemv(S, x.data(), dense);
            factored_gemv(S, x.data(), fac);
            ErrStats e1 = compare(dense, fac, 1e-2, 1e-2);
            g_worst_abs16 = std::max(g_worst_abs16, e1.max_abs);
            g_worst_rel16 = std::max(g_worst_rel16, e1.max_rel);
            std::printf("   FP16 x: factored vs dense-ref max_abs=%.3e max_rel=%.3e\n", e1.max_abs, e1.max_rel);
            check(within(e1), std::string(tag) + ": factored-FMA == dense dequant GEMV (FP16 x, 1e-2)");
        }
        // theoretical bytes
        {
            const double n = double(sh.M) * sh.K;
            const double sparse_bytes = double(sh.M) * S.nb * 28.0;
            const double dense_bytes = double(sh.M) * ((sh.K + 63) / 64) * 36.0;
            std::printf("   bytes: sparse=%.0f dense_q4=%.0f saved=%.2f%% (weights=%.0f)\n", sparse_bytes, dense_bytes,
                        100.0 * (1.0 - sparse_bytes / dense_bytes), n);
        }
    }

    std::printf("\n== 4. Edge cases\n");
    struct Edge { const char* name; uint32_t M, K; int kind; };
    const Edge edges[] = {
        {"all-zero weights", 8, 256, 0},
        {"negative scale/bias override", 16, 512, 1},
        {"extreme activations (1e3)", 16, 512, 2},
        {"extreme activations (1e-3)", 16, 512, 3},
        {"unaligned K=100 (not multiple of 64)", 7, 100, 4},
        {"unaligned K=10946", 5, 10946, 4},
        {"K=4 (single group of 4)", 3, 4, 4},
        {"M=1 K=64", 1, 64, 4},
        {"unaligned M=17 K=1408", 17, 1408, 4},
        {"constant weights", 4, 128, 5},
        {"ties / duplicate magnitudes", 4, 128, 6},
        {"large dynamic range weights", 8, 1024, 7},
    };
    for (const Edge& e : edges) {
        auto W = rand_w(static_cast<size_t>(e.M) * e.K, rng);
        auto x = rand_x(e.K, rng);
        if (e.kind == 0) std::fill(W.begin(), W.end(), 0.0f);
        if (e.kind == 2) for (auto& v : x) v *= 1e3f;
        if (e.kind == 3) for (auto& v : x) v *= 1e-3f;
        if (e.kind == 5) std::fill(W.begin(), W.end(), 0.3f);
        if (e.kind == 6) for (size_t i = 0; i < W.size(); ++i) W[i] = (i % 2) ? 0.5f : -0.5f;
        if (e.kind == 7) for (size_t i = 0; i < W.size(); ++i) W[i] *= (i % 13 == 0) ? 50.0f : 1e-3f;
        SparseMatrix S = pack_2to4_q4(W.data(), e.M, e.K);
        if (e.kind == 1) {
            // negative scale with positive bias, and negative bias: overwrite affine params
            for (size_t i = 0; i < S.blocks.size(); ++i) {
                if (i % 2) set_block_affine(S.blocks[i], -0.013f, 0.07f);
                else set_block_affine(S.blocks[i], 0.021f, -0.15f);
            }
        }
        InvariantReport R = check_invariants(S);
        std::vector<double> dense;
        std::vector<float> fac;
        dense_reference_gemv(S, x.data(), dense);
        factored_gemv(S, x.data(), fac);
        // relative tolerance scaled for extreme activations: use combined atol+rtol with atol relative to output magnitude
        double mag = 0;
        for (double d : dense) mag = std::max(mag, std::fabs(d));
        ErrStats st = compare(dense, fac, 1e-5 * std::max(1.0, mag), 1e-5);
        std::printf("%-38s Kp=%u bad_index=%zu max_abs=%.3e max_rel=%.3e\n", e.name, S.Kp, R.bad_index_range_or_dup,
                    st.max_abs, st.max_rel);
        check(R.bad_index_range_or_dup == 0, std::string(e.name) + ": 2:4 invariant");
        check(within(st), std::string(e.name) + ": factored == dense ref");
        if (e.kind == 0) {
            bool z = true;
            for (float v : fac) z = z && v == 0.0f;
            check(z, "all-zero weights -> zero output");
        }
    }

    std::printf("\n== 5. Small-batch M=1..4 factored GEMM vs dense ref\n");
    {
        const uint32_t M = 1408, K = 2048;
        auto W = rand_w(static_cast<size_t>(M) * K, rng);
        SparseMatrix S = pack_2to4_q4(W.data(), M, K);
        for (uint32_t Mb = 1; Mb <= 4; ++Mb) {
            auto X = rand_x(static_cast<size_t>(Mb) * K, rng, 1.0f, true);
            std::vector<float> Y;
            factored_gemm(S, X.data(), Mb, Y);
            bool ok = true;
            double worst = 0;
            for (uint32_t m = 0; m < Mb; ++m) {
                std::vector<double> dense;
                dense_reference_gemv(S, X.data() + static_cast<size_t>(m) * K, dense);
                std::vector<float> ym(Y.begin() + static_cast<size_t>(m) * M, Y.begin() + static_cast<size_t>(m + 1) * M);
                ErrStats st = compare(dense, ym, 1e-2, 1e-2);
                ok = ok && within(st);
                worst = std::max(worst, st.max_abs);
            }
            std::printf("Mb=%u max_abs=%.3e\n", Mb, worst);
            check(ok, "batch Mb=" + std::to_string(Mb) + " factored GEMM == dense ref");
        }
    }

    std::printf("\n== 6. Quantization sanity: kept-value reconstruction error bounded by scale/2\n");
    {
        const uint32_t M = 64, K = 1024;
        auto W = rand_w(static_cast<size_t>(M) * K, rng);
        SparseMatrix S = pack_2to4_q4(W.data(), M, K);
        std::vector<float> Wd;
        dequantize_dense(S, Wd);
        double worst_ratio = 0;
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t b = 0; b < S.nb; ++b) {
                const auto& blk = S.blocks[static_cast<size_t>(r) * S.nb + b];
                const float s = f16_bits_to_f32(blk.scale);
                for (uint32_t g = 0; g < 16; ++g) {
                    const uint32_t meta = get_meta(blk, g);
                    const uint32_t pos[2] = {meta_idx0(meta), meta_idx1(meta)};
                    for (uint32_t t = 0; t < 2; ++t) {
                        uint32_t k = b * 64 + g * 4 + pos[t];
                        double err = std::fabs(double(Wd[static_cast<size_t>(r) * K + k]) - W[static_cast<size_t>(r) * K + k]);
                        if (s > 0) worst_ratio = std::max(worst_ratio, err / s);
                    }
                }
            }
        }
        std::printf("max |recon err| / scale on kept values = %.4f (expect <= ~0.5 + fp16 rounding)\n", worst_ratio);
        check(worst_ratio <= 0.55, "kept reconstruction error <= 0.55 * scale");
    }

    std::printf("\nSUMMARY max_abs(FP32 shapes)=%.3e max_rel(FP32 shapes)=%.3e | max_abs(FP16 x)=%.3e max_rel(FP16 x)=%.3e | naive-vs-dense max_abs=%.3e\n",
                g_worst_abs32, g_worst_rel32, g_worst_abs16, g_worst_rel16, g_worst_naive);
    std::printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
