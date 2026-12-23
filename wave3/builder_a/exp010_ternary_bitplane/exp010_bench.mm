// exp010_bench.mm
// EXP-010 (bit-level, decode): 1.58-bit ternary GEMV, 5 trits/byte base-3 packing,
// FP16 scale per 160 weights (34 B / 160 = 1.700 bpw stored).
// Kill criteria (queue.tsv): kill if < +3 tok/s decode at 4K, or if dPPL > +3% vs
// 4-bit baseline (quality kill takes precedence).
// Self-contained Objective-C++ Metal runner: compiles exp010_ternary_gemv.metal at
// runtime, prints pipeline TG stats, checks GPU vs CPU on all target shapes, and
// times the kernel. Prints EXP-010|... lines only (gate lines are the Referee's job).
// M1 tok/s: PENDING_M1 until run on the Apple M1.
//
// Build (macOS + Xcode CLT):
//   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation exp010_bench.mm -o exp010_bench
// Run:
//   ./exp010_bench [path/to/exp010_ternary_gemv.metal] [--quick]

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const uint32_t GROUP = 160;
static const uint32_t SG_PER_TG = 8;
static const char* EXP = "EXP-010";

static uint32_t pad_k(uint32_t K) { return ((K + GROUP - 1) / GROUP) * GROUP; }

// ---------------------------------------------------------------- packing (CPU)
static void pack_row(const int8_t* t, uint32_t Kp, uint8_t* out) {
    for (uint32_t b = 0; b < Kp / 5; ++b) {
        uint32_t v = 0, m = 1;
        for (uint32_t i = 0; i < 5; ++i) { v += static_cast<uint32_t>(t[b * 5 + i] + 1) * m; m *= 3; }
        out[b] = static_cast<uint8_t>(v);
    }
}
static void unpack_row(const uint8_t* p, uint32_t nbytes, int8_t* t) {
    for (uint32_t b = 0; b < nbytes; ++b) {
        uint32_t v = p[b];
        for (uint32_t i = 0; i < 5; ++i) { uint32_t q = v / 3; t[b * 5 + i] = static_cast<int8_t>(static_cast<int>(v - 3 * q) - 1); v = q; }
    }
}

struct TernaryMatrix {
    uint32_t M, K, Kp, groups;
    std::vector<uint8_t> packed;    // M * (Kp/5)
    std::vector<_Float16> scales;   // M * groups
    std::vector<int8_t> trits;      // M * Kp (reference copy)
};

// BitNet-style absmean ternarization per 160-group (same as exp010_ref.py).
static TernaryMatrix ternarize(const std::vector<float>& W, uint32_t M, uint32_t K) {
    TernaryMatrix T;
    T.M = M; T.K = K; T.Kp = pad_k(K); T.groups = T.Kp / GROUP;
    T.packed.assign(static_cast<size_t>(M) * (T.Kp / 5), 0);
    T.scales.assign(static_cast<size_t>(M) * T.groups, _Float16(0));
    T.trits.assign(static_cast<size_t>(M) * T.Kp, 0);
    std::vector<int8_t> row(T.Kp);
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t g = 0; g < T.groups; ++g) {
            double a = 0.0;
            for (uint32_t i = 0; i < GROUP; ++i) {
                uint32_t k = g * GROUP + i;
                a += (k < K) ? std::fabs(static_cast<double>(W[static_cast<size_t>(r) * K + k])) : 0.0;
            }
            _Float16 s = static_cast<_Float16>(std::max(a / GROUP, 1e-8));
            T.scales[static_cast<size_t>(r) * T.groups + g] = s;
            float sf = static_cast<float>(s);
            for (uint32_t i = 0; i < GROUP; ++i) {
                uint32_t k = g * GROUP + i;
                float w = (k < K) ? W[static_cast<size_t>(r) * K + k] : 0.0f;
                float q = std::nearbyint(w / sf);
                q = std::min(1.0f, std::max(-1.0f, q));
                row[k] = static_cast<int8_t>(q);
            }
        }
        std::memcpy(&T.trits[static_cast<size_t>(r) * T.Kp], row.data(), T.Kp);
        pack_row(row.data(), T.Kp, &T.packed[static_cast<size_t>(r) * (T.Kp / 5)]);
    }
    return T;
}

// CPU reference: dequantize + FP64 dot (independent of the kernel's ordering).
static void cpu_reference(const TernaryMatrix& T, const std::vector<_Float16>& x, std::vector<double>& y) {
    y.assign(T.M, 0.0);
    for (uint32_t r = 0; r < T.M; ++r) {
        double acc = 0.0;
        for (uint32_t g = 0; g < T.groups; ++g) {
            double s = static_cast<double>(static_cast<float>(T.scales[static_cast<size_t>(r) * T.groups + g]));
            double p = 0.0;
            for (uint32_t i = 0; i < GROUP; ++i) {
                uint32_t k = g * GROUP + i;
                if (k < T.K) p += static_cast<double>(T.trits[static_cast<size_t>(r) * T.Kp + k]) * static_cast<double>(static_cast<float>(x[k]));
            }
            acc += s * p;
        }
        y[r] = acc;
    }
}

static bool pack_roundtrip_ok(const TernaryMatrix& T) {
    std::vector<int8_t> t(T.Kp);
    for (uint32_t r = 0; r < T.M; ++r) {
        unpack_row(&T.packed[static_cast<size_t>(r) * (T.Kp / 5)], T.Kp / 5, t.data());
        if (std::memcmp(t.data(), &T.trits[static_cast<size_t>(r) * T.Kp], T.Kp) != 0) return false;
    }
    return true;
}

// ---------------------------------------------------------------- Metal helpers
struct Ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso;
    id<MTLComputePipelineState> pso_f16;
};

static id<MTLBuffer> make_buf(id<MTLDevice> d, const void* src, size_t bytes) {
    id<MTLBuffer> b = [d newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (src && bytes) std::memcpy([b contents], src, bytes);
    return b;
}

struct Shape { const char* model; const char* name; uint32_t M; uint32_t K; };

struct Gemv {
    id<MTLBuffer> packed, scales, x, y, w16;
    uint32_t M, K, Kp;
    size_t weight_bytes;
};

static Gemv upload(Ctx& c, const TernaryMatrix& T, const std::vector<_Float16>& x, const std::vector<float>& W) {
    Gemv g;
    g.M = T.M; g.K = T.K; g.Kp = T.Kp;
    g.packed = make_buf(c.dev, T.packed.data(), T.packed.size());
    g.scales = make_buf(c.dev, T.scales.data(), T.scales.size() * sizeof(_Float16));
    std::vector<_Float16> xp(T.Kp, _Float16(0));
    for (uint32_t k = 0; k < T.K; ++k) xp[k] = x[k];
    g.x = make_buf(c.dev, xp.data(), xp.size() * sizeof(_Float16));
    g.y = make_buf(c.dev, nullptr, static_cast<size_t>(T.M) * sizeof(float));
    std::vector<_Float16> w16(W.size());
    for (size_t i = 0; i < W.size(); ++i) w16[i] = static_cast<_Float16>(W[i]);
    g.w16 = make_buf(c.dev, w16.data(), w16.size() * sizeof(_Float16));
    g.weight_bytes = T.packed.size() + T.scales.size() * sizeof(_Float16);
    return g;
}

static void encode_ternary(id<MTLComputeCommandEncoder> enc, Ctx& c, Gemv& g) {
    [enc setComputePipelineState:c.pso];
    [enc setBuffer:g.packed offset:0 atIndex:0];
    [enc setBuffer:g.scales offset:0 atIndex:1];
    [enc setBuffer:g.x offset:0 atIndex:2];
    [enc setBuffer:g.y offset:0 atIndex:3];
    [enc setBytes:&g.M length:sizeof(uint32_t) atIndex:4];
    [enc setBytes:&g.Kp length:sizeof(uint32_t) atIndex:5];
    NSUInteger ntg = (g.M + SG_PER_TG - 1) / SG_PER_TG;
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(SG_PER_TG * 32, 1, 1)];
}

static void encode_f16(id<MTLComputeCommandEncoder> enc, Ctx& c, Gemv& g) {
    [enc setComputePipelineState:c.pso_f16];
    [enc setBuffer:g.w16 offset:0 atIndex:0];
    [enc setBuffer:g.x offset:0 atIndex:1];
    [enc setBuffer:g.y offset:0 atIndex:2];
    [enc setBytes:&g.M length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&g.K length:sizeof(uint32_t) atIndex:4];
    NSUInteger ntg = (g.M + SG_PER_TG - 1) / SG_PER_TG;
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(SG_PER_TG * 32, 1, 1)];
}

// Runs 'reps' dispatches of each Gemv in 'gs' (round-robin) in one command buffer.
// Returns GPU seconds per dispatch.
static double time_dispatches(Ctx& c, const std::vector<Gemv*>& gs, int reps, bool f16) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int n = 0;
    for (int r = 0; r < reps; ++r)
        for (Gemv* g : gs) { if (f16) encode_f16(enc, c, *g); else encode_ternary(enc, c, *g); ++n; }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
        std::fprintf(stderr, "ERROR: command buffer failed\n");
        std::exit(2);
    }
    return ([cb GPUEndTime] - [cb GPUStartTime]) / std::max(n, 1);
}

static bool check(const std::vector<double>& ref, const float* got, uint32_t M, double& err_rms, double& max_abs) {
    double ss = 0.0; max_abs = 0.0;
    for (uint32_t i = 0; i < M; ++i) ss += ref[i] * ref[i];
    double rms = std::sqrt(ss / std::max<uint32_t>(M, 1));
    for (uint32_t i = 0; i < M; ++i) max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
    err_rms = rms > 0 ? max_abs / rms : max_abs;
    bool finite = true;
    for (uint32_t i = 0; i < M; ++i) finite = finite && std::isfinite(got[i]);
    return finite && err_rms < 1e-4;
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        std::string metal_path = "exp010_ternary_gemv.metal";
        bool quick = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--quick") quick = true; else metal_path = a;
        }
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path.c_str()]
                                                 encoding:NSUTF8StringEncoding error:&err];
        if (src == nil) { std::fprintf(stderr, "ERROR: cannot read %s\n", metal_path.c_str()); return 1; }
        Ctx c;
        c.dev = MTLCreateSystemDefaultDevice();
        if (c.dev == nil) { std::fprintf(stderr, "ERROR: no Metal device\n"); return 1; }
        id<MTLLibrary> lib = [c.dev newLibraryWithSource:src options:[[MTLCompileOptions alloc] init] error:&err];
        if (lib == nil) {
            std::fprintf(stderr, "ERROR: MSL compile failed: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"ternary_gemv_q1_58"];
        id<MTLFunction> fn16 = [lib newFunctionWithName:@"gemv_f16_baseline"];
        if (fn == nil || fn16 == nil) { std::fprintf(stderr, "ERROR: kernel not found\n"); return 1; }
        c.pso = [c.dev newComputePipelineStateWithFunction:fn error:&err];
        c.pso_f16 = [c.dev newComputePipelineStateWithFunction:fn16 error:&err];
        if (c.pso == nil || c.pso_f16 == nil) { std::fprintf(stderr, "ERROR: pipeline creation failed\n"); return 1; }
        c.queue = [c.dev newCommandQueue];

        std::printf("%s|DEVICE|name=%s|unified_memory=%s\n", EXP, [[c.dev name] UTF8String], [c.dev hasUnifiedMemory] ? "YES" : "NO");
        std::printf("%s|PIPELINE|kernel=ternary_gemv_q1_58|staticThreadgroupMemoryLength=%llu|maxTotalThreadsPerThreadgroup=%llu|threadExecutionWidth=%llu|threads_per_tg=%u\n",
                    EXP, (unsigned long long)[c.pso staticThreadgroupMemoryLength],
                    (unsigned long long)[c.pso maxTotalThreadsPerThreadgroup],
                    (unsigned long long)[c.pso threadExecutionWidth], SG_PER_TG * 32);
        std::printf("%s|FORMAT|group=%u|bytes_per_group=%u|bpw_stored=%.4f|encoding=5_trits_per_byte_base3\n",
                    EXP, GROUP, GROUP / 5 + 2, (GROUP / 5 + 2) * 8.0 / GROUP);

        std::vector<Shape> shapes = {
            {"Qwen3-8B", "q/o_proj", 4096, 4096},
            {"Qwen3-8B", "gate/up_proj", 12288, 4096},
            {"Qwen3-8B", "down_proj", 4096, 12288},
            {"Qwen3-8B", "k/v_proj", 1024, 4096},
            {"DeepSeek-V2-Lite", "expert_gate/up", 1408, 2048},
            {"DeepSeek-V2-Lite", "expert_down", 2048, 1408},
            {"DeepSeek-V2-Lite", "o_proj", 2048, 2048},
            {"DeepSeek-V2-Lite", "dense_down", 2048, 10944},
        };
        std::mt19937 rng(1010);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        int failures = 0;
        const int warm = quick ? 2 : 10;
        const int reps = quick ? 5 : 50;

        for (const Shape& s : shapes) {
            std::vector<float> W(static_cast<size_t>(s.M) * s.K);
            for (auto& w : W) w = 0.02f * nd(rng);
            std::vector<_Float16> x(s.K);
            for (auto& v : x) v = static_cast<_Float16>(nd(rng));
            TernaryMatrix T = ternarize(W, s.M, s.K);
            bool rt = pack_roundtrip_ok(T);
            Gemv g = upload(c, T, x, W);
            std::vector<double> ref;
            cpu_reference(T, x, ref);

            // correctness
            time_dispatches(c, std::vector<Gemv*>{&g}, 1, false);
            double err_rms = 0, max_abs = 0;
            bool ok = check(ref, static_cast<const float*>([g.y contents]), s.M, err_rms, max_abs) && rt;
            failures += !ok;
            std::printf("%s|CORRECTNESS|model=%s|tensor=%s|M=%u|K=%u|K_pad=%u|weight_bytes=%zu|bpw_logical=%.4f|pack_roundtrip=%s|max_abs=%.3e|max_abs_over_rms=%.3e|status=%s\n",
                        EXP, s.model, s.name, s.M, s.K, T.Kp, g.weight_bytes,
                        g.weight_bytes * 8.0 / (static_cast<double>(s.M) * s.K), rt ? "PASS" : "FAIL",
                        max_abs, err_rms, ok ? "PASS" : "FAIL");

            // timing (median of 3 samples)
            time_dispatches(c, std::vector<Gemv*>{&g}, warm, false);
            std::vector<double> ts, tb;
            for (int i = 0; i < 3; ++i) ts.push_back(time_dispatches(c, std::vector<Gemv*>{&g}, reps, false));
            time_dispatches(c, std::vector<Gemv*>{&g}, warm, true);
            for (int i = 0; i < 3; ++i) tb.push_back(time_dispatches(c, std::vector<Gemv*>{&g}, reps, true));
            std::sort(ts.begin(), ts.end()); std::sort(tb.begin(), tb.end());
            double gbps = static_cast<double>(g.weight_bytes) / ts[1] / 1e9;
            double gbps16 = static_cast<double>(s.M) * s.K * 2.0 / tb[1] / 1e9;
            std::printf("%s|KERNEL_TIMING|model=%s|tensor=%s|M=%u|K=%u|ternary_gpu_ms=%.4f|ternary_weight_GBps=%.2f|f16_baseline_gpu_ms=%.4f|f16_weight_GBps=%.2f|time_ratio_f16_over_ternary=%.3f|note=kernel_only_this_device|model_tok_s=PENDING_M1\n",
                        EXP, s.model, s.name, s.M, s.K, ts[1] * 1e3, gbps, tb[1] * 1e3, gbps16, tb[1] / ts[1]);
        }

        // DeepSeek-V2-Lite MoE step: 6 active experts x (gate, up, down), looped in one command buffer.
        {
            std::vector<Gemv> gs;
            std::vector<std::vector<double>> refs;
            bool all_ok = true;
            for (int e = 0; e < 6; ++e) {
                const uint32_t dims[3][2] = {{1408, 2048}, {1408, 2048}, {2048, 1408}};
                for (int j = 0; j < 3; ++j) {
                    uint32_t M = dims[j][0], K = dims[j][1];
                    std::vector<float> W(static_cast<size_t>(M) * K);
                    for (auto& w : W) w = 0.02f * nd(rng);
                    std::vector<_Float16> x(K);
                    for (auto& v : x) v = static_cast<_Float16>(nd(rng));
                    TernaryMatrix T = ternarize(W, M, K);
                    gs.push_back(upload(c, T, x, W));
                    std::vector<double> ref;
                    cpu_reference(T, x, ref);
                    refs.push_back(ref);
                }
            }
            std::vector<Gemv*> ptrs;
            for (auto& g : gs) ptrs.push_back(&g);
            time_dispatches(c, ptrs, 1, false);
            double worst = 0.0;
            for (size_t i = 0; i < gs.size(); ++i) {
                double e_rms = 0, m_abs = 0;
                bool ok = check(refs[i], static_cast<const float*>([gs[i].y contents]), gs[i].M, e_rms, m_abs);
                worst = std::max(worst, e_rms);
                all_ok = all_ok && ok;
            }
            failures += !all_ok;
            time_dispatches(c, ptrs, 3, false);
            std::vector<double> ts;
            for (int i = 0; i < 3; ++i) ts.push_back(time_dispatches(c, ptrs, quick ? 3 : 20, false));
            std::sort(ts.begin(), ts.end());
            size_t bytes = 0;
            for (auto& g : gs) bytes += g.weight_bytes;
            std::printf("%s|MOE_STEP|model=DeepSeek-V2-Lite|mode=looped|experts=6|gemvs=%zu|weight_bytes=%zu|worst_max_abs_over_rms=%.3e|correctness=%s|step_gpu_ms=%.4f|weight_GBps=%.2f|model_tok_s=PENDING_M1\n",
                        EXP, gs.size(), bytes, worst, all_ok ? "PASS" : "FAIL", ts[1] * gs.size() * 1e3,
                        static_cast<double>(bytes) / (ts[1] * gs.size()) / 1e9);

            // fused: 6 experts' gate+up share the same input x -> one GEMV with 12*1408 rows.
            {
                uint32_t M = 12 * 1408, K = 2048;
                std::vector<float> W(static_cast<size_t>(M) * K);
                for (auto& w : W) w = 0.02f * nd(rng);
                std::vector<_Float16> x(K);
                for (auto& v : x) v = static_cast<_Float16>(nd(rng));
                TernaryMatrix T = ternarize(W, M, K);
                Gemv g = upload(c, T, x, W);
                std::vector<double> ref;
                cpu_reference(T, x, ref);
                time_dispatches(c, std::vector<Gemv*>{&g}, 1, false);
                double e_rms = 0, m_abs = 0;
                bool ok = check(ref, static_cast<const float*>([g.y contents]), M, e_rms, m_abs);
                failures += !ok;
                time_dispatches(c, std::vector<Gemv*>{&g}, warm, false);
                std::vector<double> tf;
                for (int i = 0; i < 3; ++i) tf.push_back(time_dispatches(c, std::vector<Gemv*>{&g}, reps, false));
                std::sort(tf.begin(), tf.end());
                std::printf("%s|MOE_STEP|model=DeepSeek-V2-Lite|mode=fused_gate_up|experts=6|M=%u|K=%u|weight_bytes=%zu|max_abs_over_rms=%.3e|correctness=%s|gpu_ms=%.4f|weight_GBps=%.2f|model_tok_s=PENDING_M1\n",
                            EXP, M, K, g.weight_bytes, e_rms, ok ? "PASS" : "FAIL", tf[1] * 1e3,
                            static_cast<double>(g.weight_bytes) / tf[1] / 1e9);
            }
        }
        std::printf("%s|SUMMARY|correctness=%s|failures=%d|model_tok_s=PENDING_M1|note=decode_tok_s_delta_and_dPPL_vs_4bit_are_evaluated_by_the_Referee_after_M1_runs\n",
                    EXP, failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 3;
    }
}
