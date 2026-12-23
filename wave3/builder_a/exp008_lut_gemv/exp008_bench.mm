// exp008_bench.mm
// EXP-008 (lookup/LUT, decode): T-MAC / LUT-GEMM 2-bit bitplane lookup GEMV.
// 128-weight groups, 32 B bitplane payload + FP16 scale + FP16 zero = 36 B (2.25 bpw).
// K_TILE=1024 -> 8192 B LUT (+32 B group sums) static threadgroup memory.
// Kill criteria (queue.tsv): kill if < +2 tok/s decode at 4K, or if the LUT kernel's
// effective DRAM bandwidth is < 80% of the MLX 4-bit GEMV bandwidth.
// Self-contained Objective-C++ Metal runner: compiles exp008_lut_gemv.metal at runtime,
// prints staticThreadgroupMemoryLength (checks <= 9.2 KB), checks GPU vs CPU on all
// target shapes (asymmetric and symmetric), times the kernel and an FP16 GEMV baseline.
// Prints EXP-008|... lines only (gate lines are the Referee's job).
// M1 tok/s: PENDING_M1 until run on the Apple M1.
//
// Build (macOS + Xcode CLT):
//   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation exp008_bench.mm -o exp008_bench
// Run:
//   ./exp008_bench [path/to/exp008_lut_gemv.metal] [--quick]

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

static const uint32_t GROUP = 128;
static const uint32_t SG_PER_TG = 8;
static const char* EXP = "EXP-008";
static const size_t TG_LIMIT_3TG = 9420;  // 9.2 KiB

static uint32_t pad_k(uint32_t K) { return ((K + GROUP - 1) / GROUP) * GROUP; }

struct Q2Matrix {
    uint32_t M, K, Kp, nq;
    std::vector<uint8_t> b0, b1;     // M * nq * 16 each
    std::vector<_Float16> scales, zeros;  // M * nq
    std::vector<uint8_t> q;          // M * Kp reference codes
};

static void pack_plane(const uint8_t* bits, uint8_t* out) {  // 128 bits -> 16 bytes
    for (uint32_t b = 0; b < 16; ++b) {
        uint32_t lo = 0, hi = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            lo |= static_cast<uint32_t>(bits[b * 8 + i] & 1) << i;
            hi |= static_cast<uint32_t>(bits[b * 8 + 4 + i] & 1) << i;
        }
        out[b] = static_cast<uint8_t>(lo | (hi << 4));
    }
}
static void unpack_plane(const uint8_t* in, uint8_t* bits) {
    for (uint32_t b = 0; b < 16; ++b) {
        uint32_t lo = in[b] & 15, hi = in[b] >> 4;
        for (uint32_t i = 0; i < 4; ++i) {
            bits[b * 8 + i] = static_cast<uint8_t>((lo >> i) & 1);
            bits[b * 8 + 4 + i] = static_cast<uint8_t>((hi >> i) & 1);
        }
    }
}

static Q2Matrix quantize(const std::vector<float>& W, uint32_t M, uint32_t K, bool symmetric) {
    Q2Matrix Q;
    Q.M = M; Q.K = K; Q.Kp = pad_k(K); Q.nq = Q.Kp / GROUP;
    size_t ng = static_cast<size_t>(M) * Q.nq;
    Q.b0.assign(ng * 16, 0); Q.b1.assign(ng * 16, 0);
    Q.scales.assign(ng, _Float16(0)); Q.zeros.assign(ng, _Float16(0));
    Q.q.assign(static_cast<size_t>(M) * Q.Kp, 0);
    std::vector<float> g(GROUP);
    uint8_t bits0[GROUP], bits1[GROUP];
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t gi = 0; gi < Q.nq; ++gi) {
            float mn = 1e30f, mx = -1e30f, am = 0.0f;
            for (uint32_t i = 0; i < GROUP; ++i) {
                uint32_t k = gi * GROUP + i;
                g[i] = (k < K) ? W[static_cast<size_t>(r) * K + k] : 0.0f;
                mn = std::min(mn, g[i]); mx = std::max(mx, g[i]); am = std::max(am, std::fabs(g[i]));
            }
            _Float16 s, z;
            if (symmetric) {
                s = static_cast<_Float16>(std::max(am / 2.0f, 1e-8f));
                z = static_cast<_Float16>(-2.0f * static_cast<float>(s));
            } else {
                s = static_cast<_Float16>(std::max((mx - mn) / 3.0f, 1e-8f));
                z = static_cast<_Float16>(mn);
            }
            size_t idx = static_cast<size_t>(r) * Q.nq + gi;
            Q.scales[idx] = s; Q.zeros[idx] = z;
            float sf = static_cast<float>(s), zf = static_cast<float>(z);
            for (uint32_t i = 0; i < GROUP; ++i) {
                float qq = std::nearbyint((g[i] - zf) / sf);
                qq = std::min(3.0f, std::max(0.0f, qq));
                uint8_t c = static_cast<uint8_t>(qq);
                Q.q[static_cast<size_t>(r) * Q.Kp + gi * GROUP + i] = c;
                bits0[i] = c & 1; bits1[i] = (c >> 1) & 1;
            }
            pack_plane(bits0, &Q.b0[idx * 16]);
            pack_plane(bits1, &Q.b1[idx * 16]);
        }
    }
    return Q;
}

static bool pack_roundtrip_ok(const Q2Matrix& Q) {
    uint8_t p0[GROUP], p1[GROUP];
    for (size_t idx = 0; idx < Q.scales.size(); ++idx) {
        unpack_plane(&Q.b0[idx * 16], p0);
        unpack_plane(&Q.b1[idx * 16], p1);
        size_t r = idx / Q.nq, gi = idx % Q.nq;
        for (uint32_t i = 0; i < GROUP; ++i) {
            uint8_t c = static_cast<uint8_t>(p0[i] | (p1[i] << 1));
            if (c != Q.q[r * Q.Kp + gi * GROUP + i]) return false;
        }
    }
    return true;
}

// CPU reference: direct dequantized GEMV in FP64.
static void cpu_reference(const Q2Matrix& Q, const std::vector<_Float16>& x, std::vector<double>& y) {
    y.assign(Q.M, 0.0);
    for (uint32_t r = 0; r < Q.M; ++r) {
        double acc = 0.0;
        for (uint32_t gi = 0; gi < Q.nq; ++gi) {
            size_t idx = static_cast<size_t>(r) * Q.nq + gi;
            double s = static_cast<double>(static_cast<float>(Q.scales[idx]));
            double z = static_cast<double>(static_cast<float>(Q.zeros[idx]));
            for (uint32_t i = 0; i < GROUP; ++i) {
                uint32_t k = gi * GROUP + i;
                if (k < Q.K) {
                    double w = s * Q.q[static_cast<size_t>(r) * Q.Kp + k] + z;
                    acc += w * static_cast<double>(static_cast<float>(x[k]));
                }
            }
        }
        y[r] = acc;
    }
}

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

struct Gemv {
    id<MTLBuffer> b0, b1, scales, zeros, x, y, w16;
    uint32_t M, K, Kp;
    size_t weight_bytes;
};

static Gemv upload(Ctx& c, const Q2Matrix& Q, const std::vector<_Float16>& x, const std::vector<float>& W, bool symmetric) {
    Gemv g;
    g.M = Q.M; g.K = Q.K; g.Kp = Q.Kp;
    g.b0 = make_buf(c.dev, Q.b0.data(), Q.b0.size());
    g.b1 = make_buf(c.dev, Q.b1.data(), Q.b1.size());
    g.scales = make_buf(c.dev, Q.scales.data(), Q.scales.size() * 2);
    g.zeros = make_buf(c.dev, Q.zeros.data(), Q.zeros.size() * 2);
    std::vector<_Float16> xp(Q.Kp, _Float16(0));
    for (uint32_t k = 0; k < Q.K; ++k) xp[k] = x[k];
    g.x = make_buf(c.dev, xp.data(), xp.size() * 2);
    g.y = make_buf(c.dev, nullptr, static_cast<size_t>(Q.M) * sizeof(float));
    std::vector<_Float16> w16(W.size());
    for (size_t i = 0; i < W.size(); ++i) w16[i] = static_cast<_Float16>(W[i]);
    g.w16 = make_buf(c.dev, w16.data(), w16.size() * 2);
    g.weight_bytes = Q.b0.size() + Q.b1.size() + Q.scales.size() * 2 + (symmetric ? 0 : Q.zeros.size() * 2);
    return g;
}

static void encode_lut(id<MTLComputeCommandEncoder> enc, Ctx& c, Gemv& g) {
    [enc setComputePipelineState:c.pso];
    [enc setBuffer:g.b0 offset:0 atIndex:0];
    [enc setBuffer:g.b1 offset:0 atIndex:1];
    [enc setBuffer:g.scales offset:0 atIndex:2];
    [enc setBuffer:g.zeros offset:0 atIndex:3];
    [enc setBuffer:g.x offset:0 atIndex:4];
    [enc setBuffer:g.y offset:0 atIndex:5];
    [enc setBytes:&g.M length:sizeof(uint32_t) atIndex:6];
    [enc setBytes:&g.Kp length:sizeof(uint32_t) atIndex:7];   // K arg = K_pad (x zero padded)
    [enc setBytes:&g.Kp length:sizeof(uint32_t) atIndex:8];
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

static double time_dispatches(Ctx& c, const std::vector<Gemv*>& gs, int reps, bool f16) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int n = 0;
    for (int r = 0; r < reps; ++r)
        for (Gemv* g : gs) { if (f16) encode_f16(enc, c, *g); else encode_lut(enc, c, *g); ++n; }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
        std::fprintf(stderr, "ERROR: command buffer failed\n");
        std::exit(2);
    }
    return ([cb GPUEndTime] - [cb GPUStartTime]) / std::max(n, 1);
}

static bool check(const std::vector<double>& ref, const float* got, uint32_t M, double& err_rms) {
    double ss = 0.0, max_abs = 0.0;
    for (uint32_t i = 0; i < M; ++i) ss += ref[i] * ref[i];
    double rms = std::sqrt(ss / std::max<uint32_t>(M, 1));
    bool finite = true;
    for (uint32_t i = 0; i < M; ++i) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
        finite = finite && std::isfinite(got[i]);
    }
    err_rms = rms > 0 ? max_abs / rms : max_abs;
    return finite && err_rms < 5e-3;   // FP16 LUT tolerance
}

struct Shape { const char* model; const char* name; uint32_t M; uint32_t K; };

int main(int argc, const char** argv) {
    @autoreleasepool {
        std::string metal_path = "exp008_lut_gemv.metal";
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
        id<MTLFunction> fn = [lib newFunctionWithName:@"lut_gemv_2bit_tmac"];
        id<MTLFunction> fn16 = [lib newFunctionWithName:@"gemv_f16_baseline"];
        if (fn == nil || fn16 == nil) { std::fprintf(stderr, "ERROR: kernel not found\n"); return 1; }
        c.pso = [c.dev newComputePipelineStateWithFunction:fn error:&err];
        c.pso_f16 = [c.dev newComputePipelineStateWithFunction:fn16 error:&err];
        if (c.pso == nil || c.pso_f16 == nil) { std::fprintf(stderr, "ERROR: pipeline creation failed\n"); return 1; }
        c.queue = [c.dev newCommandQueue];

        size_t tgmem = static_cast<size_t>([c.pso staticThreadgroupMemoryLength]);
        bool tg_ok = tgmem <= TG_LIMIT_3TG;
        std::printf("%s|DEVICE|name=%s|unified_memory=%s\n", EXP, [[c.dev name] UTF8String], [c.dev hasUnifiedMemory] ? "YES" : "NO");
        std::printf("%s|PIPELINE|kernel=lut_gemv_2bit_tmac|staticThreadgroupMemoryLength=%zu|expected_static_bytes=8224|limit_3tg_per_core=%zu|tg_le_9_2KB=%s|maxTotalThreadsPerThreadgroup=%llu|threadExecutionWidth=%llu|threads_per_tg=%u\n",
                    EXP, tgmem, TG_LIMIT_3TG, tg_ok ? "PASS" : "FAIL",
                    (unsigned long long)[c.pso maxTotalThreadsPerThreadgroup],
                    (unsigned long long)[c.pso threadExecutionWidth], SG_PER_TG * 32);
        std::printf("%s|FORMAT|group=%u|bytes_per_group_asym=36|bpw_asym=2.2500|bytes_per_group_sym=34|bpw_sym=2.1250|K_TILE=1024\n", EXP, GROUP);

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
        std::mt19937 rng(808);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        int failures = tg_ok ? 0 : 1;
        const int warm = quick ? 2 : 10;
        const int reps = quick ? 5 : 50;

        for (int mode = 0; mode < 2; ++mode) {
            bool sym = mode == 1;
            for (const Shape& s : shapes) {
                std::vector<float> W(static_cast<size_t>(s.M) * s.K);
                for (auto& w : W) w = 0.02f * nd(rng);
                std::vector<_Float16> x(s.K);
                for (auto& v : x) v = static_cast<_Float16>(nd(rng));
                Q2Matrix Q = quantize(W, s.M, s.K, sym);
                bool rt = pack_roundtrip_ok(Q);
                Gemv g = upload(c, Q, x, W, sym);
                std::vector<double> ref;
                cpu_reference(Q, x, ref);
                time_dispatches(c, std::vector<Gemv*>{&g}, 1, false);
                double err_rms = 0;
                bool ok = check(ref, static_cast<const float*>([g.y contents]), s.M, err_rms) && rt;
                failures += !ok;
                std::printf("%s|CORRECTNESS|mode=%s|model=%s|tensor=%s|M=%u|K=%u|K_pad=%u|weight_bytes=%zu|bpw_logical=%.4f|pack_roundtrip=%s|max_abs_over_rms=%.3e|tol=5e-3|status=%s\n",
                            EXP, sym ? "sym" : "asym", s.model, s.name, s.M, s.K, Q.Kp, g.weight_bytes,
                            g.weight_bytes * 8.0 / (static_cast<double>(s.M) * s.K), rt ? "PASS" : "FAIL",
                            err_rms, ok ? "PASS" : "FAIL");
                if (sym) continue;  // timing on the asymmetric (stored zero) layout

                time_dispatches(c, std::vector<Gemv*>{&g}, warm, false);
                std::vector<double> ts, tb;
                for (int i = 0; i < 3; ++i) ts.push_back(time_dispatches(c, std::vector<Gemv*>{&g}, reps, false));
                time_dispatches(c, std::vector<Gemv*>{&g}, warm, true);
                for (int i = 0; i < 3; ++i) tb.push_back(time_dispatches(c, std::vector<Gemv*>{&g}, reps, true));
                std::sort(ts.begin(), ts.end()); std::sort(tb.begin(), tb.end());
                double gbps = static_cast<double>(g.weight_bytes) / ts[1] / 1e9;
                double gbps16 = static_cast<double>(s.M) * s.K * 2.0 / tb[1] / 1e9;
                std::printf("%s|KERNEL_TIMING|model=%s|tensor=%s|M=%u|K=%u|lut_gpu_ms=%.4f|lut_weight_GBps=%.2f|f16_baseline_gpu_ms=%.4f|f16_weight_GBps=%.2f|note=kernel_only_this_device;_MLX_4bit_GEMV_bandwidth_for_the_80%%_kill_check_must_be_measured_separately_on_M1|model_tok_s=PENDING_M1\n",
                            EXP, s.model, s.name, s.M, s.K, ts[1] * 1e3, gbps, tb[1] * 1e3, gbps16);
            }
        }

        // DeepSeek-V2-Lite MoE step: 6 active experts x (gate, up, down), looped.
        {
            std::vector<Gemv> gs;
            std::vector<std::vector<double>> refs;
            for (int e = 0; e < 6; ++e) {
                const uint32_t dims[3][2] = {{1408, 2048}, {1408, 2048}, {2048, 1408}};
                for (int j = 0; j < 3; ++j) {
                    uint32_t M = dims[j][0], K = dims[j][1];
                    std::vector<float> W(static_cast<size_t>(M) * K);
                    for (auto& w : W) w = 0.02f * nd(rng);
                    std::vector<_Float16> x(K);
                    for (auto& v : x) v = static_cast<_Float16>(nd(rng));
                    Q2Matrix Q = quantize(W, M, K, false);
                    gs.push_back(upload(c, Q, x, W, false));
                    std::vector<double> ref;
                    cpu_reference(Q, x, ref);
                    refs.push_back(ref);
                }
            }
            std::vector<Gemv*> ptrs;
            for (auto& g : gs) ptrs.push_back(&g);
            time_dispatches(c, ptrs, 1, false);
            double worst = 0.0;
            bool all_ok = true;
            for (size_t i = 0; i < gs.size(); ++i) {
                double e_rms = 0;
                bool ok = check(refs[i], static_cast<const float*>([gs[i].y contents]), gs[i].M, e_rms);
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

            // fused gate+up of 6 experts (shared input): 12*1408 rows.
            uint32_t M = 12 * 1408, K = 2048;
            std::vector<float> W(static_cast<size_t>(M) * K);
            for (auto& w : W) w = 0.02f * nd(rng);
            std::vector<_Float16> x(K);
            for (auto& v : x) v = static_cast<_Float16>(nd(rng));
            Q2Matrix Q = quantize(W, M, K, false);
            Gemv g = upload(c, Q, x, W, false);
            std::vector<double> ref;
            cpu_reference(Q, x, ref);
            time_dispatches(c, std::vector<Gemv*>{&g}, 1, false);
            double e_rms = 0;
            bool ok = check(ref, static_cast<const float*>([g.y contents]), M, e_rms);
            failures += !ok;
            time_dispatches(c, std::vector<Gemv*>{&g}, warm, false);
            std::vector<double> tf;
            for (int i = 0; i < 3; ++i) tf.push_back(time_dispatches(c, std::vector<Gemv*>{&g}, reps, false));
            std::sort(tf.begin(), tf.end());
            std::printf("%s|MOE_STEP|model=DeepSeek-V2-Lite|mode=fused_gate_up|experts=6|M=%u|K=%u|weight_bytes=%zu|max_abs_over_rms=%.3e|correctness=%s|gpu_ms=%.4f|weight_GBps=%.2f|model_tok_s=PENDING_M1\n",
                        EXP, M, K, g.weight_bytes, e_rms, ok ? "PASS" : "FAIL", tf[1] * 1e3,
                        static_cast<double>(g.weight_bytes) / tf[1] / 1e9);
        }
        std::printf("%s|SUMMARY|correctness=%s|failures=%d|model_tok_s=PENDING_M1|note=decode_tok_s_delta_and_MLX_4bit_bandwidth_ratio_are_evaluated_by_the_Referee_after_M1_runs\n",
                    EXP, failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 3;
    }
}
