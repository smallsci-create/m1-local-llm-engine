// run_m1_bench.mm -- Objective-C++ Metal host harness for the custom 2:4 sparse Q4G64 GEMV.
// Wave 5 Module A2, AL-2 Priority #2.  origin = CUSTOM ; mechanism_novel = YES
//
// Build (macOS, Apple M1, Xcode CLT):
//   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation run_m1_bench.mm -o run_m1_bench
// Run:
//   ./run_m1_bench sparse_2to4_q4_gemv.metal [--quick] [--iters N]
//
// Reports cold-compile time (source -> library -> pipelines, first compile in this process)
// separately from warm dispatch GPU time. All timings are only valid when run on the M1;
// until then every hardware timing is PENDING_M1.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "sparse_2to4_q4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace s24;

static const char* TAG = "S24Q4";

struct Sparse2to4GemvParams {
    uint32_t M, K, Kp, nb, Mb, _pad0, _pad1, _pad2;
};
static_assert(sizeof(Sparse2to4GemvParams) == 32, "params size");

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static id<MTLBuffer> make_buf(id<MTLDevice> d, const void* src, size_t bytes) {
    id<MTLBuffer> b = [d newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (src && bytes) std::memcpy([b contents], src, bytes);
    return b;
}

struct Shape { const char* model; const char* name; uint32_t M; uint32_t K; };
static const Shape kShapes[] = {
    {"DeepSeek-V2-Lite", "attn_qkv/o-like", 2048, 1408},
    {"DeepSeek-V2-Lite", "1408x2048",       1408, 2048},
    {"DeepSeek-V2-Lite", "2048x2048",       2048, 2048},
    {"DeepSeek-V2-Lite", "expert_up/gate",  2048, 10944},
    {"Qwen3-8B",         "q/o_proj",        4096, 4096},
    {"Qwen3-8B",         "gate/up_proj",    4096, 12288},
    {"Qwen3-8B",         "down_proj",       12288, 4096},
};

struct Err { double max_abs = 0, max_rel = 0; bool ok = true; };
static Err compare(const std::vector<float>& ref, const float* got, double atol, double rtol) {
    Err e;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        if (!std::isfinite(b)) { e.ok = false; continue; }
        const double d = std::fabs(a - b);
        e.max_abs = std::max(e.max_abs, d);
        if (std::fabs(a) > 1e-3) e.max_rel = std::max(e.max_rel, d / std::fabs(a));
        if (d > atol + rtol * std::fabs(a)) e.ok = false;
    }
    return e;
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        std::string metal_path = "sparse_2to4_q4_gemv.metal";
        bool quick = false;
        int iters = 50;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--quick") quick = true;
            else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
            else metal_path = a;
        }
        if (quick) iters = 5;

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path.c_str()]
                                                 encoding:NSUTF8StringEncoding error:&err];
        if (src == nil) { std::fprintf(stderr, "ERROR: cannot read %s\n", metal_path.c_str()); return 1; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) { std::fprintf(stderr, "ERROR: no Metal device\n"); return 1; }

        // ---------------- cold compile (timed separately) ----------------
        const double t0 = now_ms();
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:[[MTLCompileOptions alloc] init] error:&err];
        const double t1 = now_ms();
        if (lib == nil) {
            std::fprintf(stderr, "ERROR: MSL compile failed: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
            return 1;
        }
        id<MTLFunction> fn1 = [lib newFunctionWithName:@"sparse_2to4_q4_gemv_f16"];
        id<MTLFunction> fnB = [lib newFunctionWithName:@"sparse_2to4_q4_gemm_mb4_f16"];
        if (fn1 == nil || fnB == nil) { std::fprintf(stderr, "ERROR: kernel not found\n"); return 1; }
        id<MTLComputePipelineState> pso1 = [dev newComputePipelineStateWithFunction:fn1 error:&err];
        id<MTLComputePipelineState> psoB = [dev newComputePipelineStateWithFunction:fnB error:&err];
        const double t2 = now_ms();
        if (pso1 == nil || psoB == nil) { std::fprintf(stderr, "ERROR: pipeline creation failed\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        const size_t tg1 = static_cast<size_t>([pso1 staticThreadgroupMemoryLength]);
        const size_t tgB = static_cast<size_t>([psoB staticThreadgroupMemoryLength]);
        const size_t tgmax = static_cast<size_t>([dev maxThreadgroupMemoryLength]);
        std::printf("%s|DEVICE|name=%s|unified_memory=%s|maxThreadgroupMemoryLength=%zu\n", TAG,
                    [[dev name] UTF8String], [dev hasUnifiedMemory] ? "YES" : "NO", tgmax);
        std::printf("%s|COLD_COMPILE|library_ms=%.3f|pipeline_ms=%.3f|total_ms=%.3f|note=first_compile_in_process_OS_shader_cache_may_warm_it\n",
                    TAG, t1 - t0, t2 - t1, t2 - t0);
        std::printf("%s|PIPELINE|kernel=sparse_2to4_q4_gemv_f16|staticThreadgroupMemoryLength=%zu|expected=16384|le_32KB=%s|threadExecutionWidth=%llu|maxTotalThreadsPerThreadgroup=%llu\n",
                    TAG, tg1, tg1 <= 32768 ? "PASS" : "FAIL", (unsigned long long)[pso1 threadExecutionWidth],
                    (unsigned long long)[pso1 maxTotalThreadsPerThreadgroup]);
        std::printf("%s|PIPELINE|kernel=sparse_2to4_q4_gemm_mb4_f16|staticThreadgroupMemoryLength=%zu|expected=16384|le_32KB=%s\n",
                    TAG, tgB, tgB <= 32768 ? "PASS" : "FAIL");
        bool all_ok = (tg1 <= 32768) && (tgB <= 32768);

        std::mt19937 rng(0xC0FFEEu);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        for (const Shape& sh : kShapes) {
            const uint32_t M = sh.M, K = sh.K;
            std::normal_distribution<float> wd(0.0f, 0.02f);
            std::vector<float> W(static_cast<size_t>(M) * K);
            for (auto& v : W) v = wd(rng);
            SparseMatrix S = pack_2to4_q4(W.data(), M, K);
            const uint32_t Kp = S.Kp;

            const uint32_t MbMax = 4;
            std::vector<_Float16> X(static_cast<size_t>(MbMax) * Kp, _Float16(0));
            std::vector<std::vector<float>> Xf(MbMax, std::vector<float>(K));
            for (uint32_t m = 0; m < MbMax; ++m)
                for (uint32_t k = 0; k < K; ++k) {
                    _Float16 h = static_cast<_Float16>(nd(rng));
                    X[static_cast<size_t>(m) * Kp + k] = h;
                    Xf[m][k] = static_cast<float>(h);
                }

            id<MTLBuffer> bW = make_buf(dev, S.blocks.data(), S.bytes());
            id<MTLBuffer> bX = make_buf(dev, X.data(), X.size() * sizeof(_Float16));
            id<MTLBuffer> bY = make_buf(dev, nullptr, static_cast<size_t>(MbMax) * M * sizeof(float));

            const double sparse_bytes = static_cast<double>(S.bytes());
            const double dense_bytes = static_cast<double>(M) * S.nb * 36.0;
            std::printf("%s|BYTES|model=%s|shape=%ux%u|Kp=%u|sparse_bytes=%.0f|dense_q4g64_bytes=%.0f|sparse_bpw=%.4f|dense_bpw=%.4f|weight_byte_reduction_pct=%.4f\n",
                        TAG, sh.model, M, K, Kp, sparse_bytes, dense_bytes,
                        sparse_bytes * 8.0 / (double(M) * Kp), dense_bytes * 8.0 / (double(M) * S.nb * 64.0),
                        100.0 * (1.0 - sparse_bytes / dense_bytes));

            // -------- correctness: M=1 kernel and Mb kernel for Mb=1..4 --------
            for (uint32_t Mb = 1; Mb <= MbMax; ++Mb) {
                Sparse2to4GemvParams p{M, K, Kp, S.nb, Mb, 0, 0, 0};
                const bool use_m1_kernel = (Mb == 1);
                for (int variant = 0; variant < (use_m1_kernel ? 2 : 1); ++variant) {
                    const bool m1k = use_m1_kernel && variant == 0;
                    id<MTLComputePipelineState> pso = m1k ? pso1 : psoB;
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:bX offset:0 atIndex:1];
                    [enc setBuffer:bY offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    const NSUInteger ntg = (M + 3) / 4;
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, m1k ? 1 : Mb) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] == MTLCommandBufferStatusError) {
                        std::fprintf(stderr, "ERROR: command buffer failed\n");
                        return 2;
                    }
                    const float* got = static_cast<const float*>([bY contents]);
                    bool ok = true; double ma = 0, mr = 0, ma_cpu = 0;
                    const uint32_t rows = m1k ? 1 : Mb;
                    for (uint32_t m = 0; m < rows; ++m) {
                        std::vector<float> cpu;
                        factored_gemv(S, Xf[m].data(), cpu);      // CPU reference (same factored algorithm)
                        std::vector<double> dense;
                        dense_reference_gemv(S, Xf[m].data(), dense);  // dense dequant reference (FP64)
                        std::vector<float> denf(dense.begin(), dense.end());
                        Err e1 = compare(cpu, got + static_cast<size_t>(m) * M, 1e-2, 1e-2);
                        Err e2 = compare(denf, got + static_cast<size_t>(m) * M, 1e-2, 1e-2);
                        ok = ok && e1.ok && e2.ok;
                        ma = std::max(ma, e2.max_abs); mr = std::max(mr, e2.max_rel); ma_cpu = std::max(ma_cpu, e1.max_abs);
                    }
                    all_ok = all_ok && ok;
                    std::printf("%s|CHECK|model=%s|shape=%ux%u|kernel=%s|Mb=%u|max_abs_vs_dense=%.3e|max_rel_vs_dense=%.3e|max_abs_vs_cpu_factored=%.3e|tol=atol1e-2_rtol1e-2|%s\n",
                                TAG, sh.model, M, K, m1k ? "gemv_f16" : "gemm_mb4_f16", rows, ma, mr, ma_cpu, ok ? "PASS" : "FAIL");
                }
            }

            // -------- warm timing (M=1 kernel), reported separately from cold compile --------
            {
                Sparse2to4GemvParams p{M, K, Kp, S.nb, 1, 0, 0, 0};
                // warm-up
                for (int w = 0; w < 3; ++w) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso1];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:bX offset:0 atIndex:1];
                    [enc setBuffer:bY offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso1];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                for (int r = 0; r < iters; ++r)
                    [enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const double gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3 / iters;
                const double gbps = gpu_ms > 0 ? (sparse_bytes + double(Kp) * 2.0 + double(M) * 4.0) / (gpu_ms * 1e6) : 0.0;
                std::printf("%s|WARM_TIMING|model=%s|shape=%ux%u|iters=%d|gpu_ms_per_dispatch=%.4f|effective_GBps=%.2f|dense_q4_baseline_ms=NOT_MEASURED_BY_THIS_HARNESS|speedup_vs_dense=PENDING_M1\n",
                            TAG, sh.model, M, K, iters, gpu_ms, gbps);
            }
        }
        std::printf("%s|RESULT|%s|hardware_timings_are_valid_only_on_Apple_M1\n", TAG, all_ok ? "PASS" : "FAIL");
        return all_ok ? 0 : 1;
    }
}
