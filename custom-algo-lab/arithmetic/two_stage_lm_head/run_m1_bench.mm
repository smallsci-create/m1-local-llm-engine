// run_m1_bench.mm -- Objective-C++ Metal host harness for Candidate #10 (Two-Stage LM Head)
// Wave 5 Cycle 1, Arithmetic Inventor (AL-2)
// Provenance:
//   origin: CUSTOM
//   mechanism_novel: YES
//   hardware_timings: PENDING_M1
//
// Build (macOS, Apple M1, Xcode CLT):
//   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -I/workspace/engine -framework Metal -framework Foundation run_m1_bench.mm -o run_m1_bench
// Run:
//   ./run_m1_bench two_stage_lm_head_apple7.metal [--quick] [--iters N]
//
// Reports cold-compile time (MSL source -> MTLLibrary -> MTLComputePipelineState)
// strictly separately from warm GPU dispatch time, and verifies Stage-2 exactness
// against the CPU reference (atol <= 1e-2, rtol <= 1e-2).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "two_stage_lm_head.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace lmhead;

struct LmHeadQ4Params {
    uint32_t rows;
    uint32_t cols;
    uint32_t blocks_per_row;
    uint32_t pad0;
};

struct LmHeadTernaryParams {
    uint32_t rows;
    uint32_t cols;
    uint32_t k_pad;
    uint32_t groups_per_row;
};

struct LmHeadStage2Params {
    uint32_t shortlist_m;
    uint32_t cols;
    uint32_t blocks_per_row;
    uint32_t pad0;
};

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static id<MTLBuffer> make_buf(id<MTLDevice> dev, const void* src, size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                       options:MTLResourceStorageModeShared];
    if (src && bytes) std::memcpy([b contents], src, bytes);
    return b;
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool ok = true;
};

static ErrStats check_close(const std::vector<float>& ref, const float* got, double atol, double rtol) {
    ErrStats e;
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
        std::string metal_path = "two_stage_lm_head_apple7.metal";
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
                                                 encoding:NSUTF8StringEncoding
                                                    error:&err];
        if (src == nil) {
            std::fprintf(stderr, "ERROR: cannot read %s\n", metal_path.c_str());
            return 1;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            std::fprintf(stderr, "ERROR: no Metal device\n");
            return 1;
        }
        std::printf("DEVICE: %s\n", [[dev name] UTF8String]);
        std::printf("PROVENANCE: origin=CUSTOM mechanism_novel=YES\n");

        // ---------------------------------------------------------------------
        // Separate COLD-COMPILE timer (source -> MTLLibrary -> pipelines)
        // ---------------------------------------------------------------------
        const double t_c0 = now_ms();
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (lib == nil) {
            std::fprintf(stderr, "ERROR: MSL compile failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }
        id<MTLFunction> fn_u   = [lib newFunctionWithName:@"lm_head_10a_stage1_u_q4g64"];
        id<MTLFunction> fn_v   = [lib newFunctionWithName:@"lm_head_10a_stage1_v_q4g64"];
        id<MTLFunction> fn_t   = [lib newFunctionWithName:@"lm_head_10b_stage1_ternary_exp010"];
        id<MTLFunction> fn_s2  = [lib newFunctionWithName:@"lm_head_stage2_q4g64_indexed"];
        if (!fn_u || !fn_v || !fn_t || !fn_s2) {
            std::fprintf(stderr, "ERROR: missing kernel entry point in %s\n", metal_path.c_str());
            return 1;
        }
        id<MTLComputePipelineState> pso_u  = [dev newComputePipelineStateWithFunction:fn_u  error:&err];
        id<MTLComputePipelineState> pso_v  = [dev newComputePipelineStateWithFunction:fn_v  error:&err];
        id<MTLComputePipelineState> pso_t  = [dev newComputePipelineStateWithFunction:fn_t  error:&err];
        id<MTLComputePipelineState> pso_s2 = [dev newComputePipelineStateWithFunction:fn_s2 error:&err];
        const double cold_compile_ms = now_ms() - t_c0;
        std::printf("COLD_COMPILE_MS: %.3f\n", cold_compile_ms);

        // Exact DeepSeek-V2-Lite dimensions: V=102,400, D=2,048, r=256, M=2,048
        const uint32_t V = kDSVocab;
        const uint32_t D = kDSHidden;
        const uint32_t r = kDSRank10a;
        const uint32_t M = kDSShortlistM;
        const ByteAccounting ba = compute_byte_accounting(V, D, M, r);
        std::printf("BYTES: full_q4=%llu 10a_total=%llu 10b_total=%llu stage2=%llu\n",
                    (unsigned long long)ba.full_q4_bytes,
                    (unsigned long long)ba.v10a_total_bytes,
                    (unsigned long long)ba.v10b_total_bytes,
                    (unsigned long long)ba.stage2_q4_bytes);

        // Allocate full-scale DS weight buffers with deterministic synthetic data
        std::mt19937 rng(1337u);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> x(D);
        for (float& v : x) v = nd(rng);

        // Construct U_T (256x2048 Q4), V_mat (102400x256 Q4), T_10b (102400x2080 ternary), W_full (102400x2048 Q4)
        Q4Matrix U_T_q4;
        U_T_q4.rows = r; U_T_q4.cols = D; U_T_q4.blocks_per_row = D / kQ4Group;
        U_T_q4.blocks.resize(static_cast<size_t>(r) * U_T_q4.blocks_per_row);

        Q4Matrix V_q4;
        V_q4.rows = V; V_q4.cols = r; V_q4.blocks_per_row = r / kQ4Group;
        V_q4.blocks.resize(static_cast<size_t>(V) * V_q4.blocks_per_row);

        Q4Matrix W_full_q4;
        W_full_q4.rows = V; W_full_q4.cols = D; W_full_q4.blocks_per_row = D / kQ4Group;
        W_full_q4.blocks.resize(static_cast<size_t>(V) * W_full_q4.blocks_per_row);

        TernaryExp010Matrix T_10b;
        T_10b.rows = V; T_10b.cols = D; T_10b.k_pad = pad_k_ternary(D);
        T_10b.groups_per_row = T_10b.k_pad / kTernaryGroup;
        T_10b.qs.assign(static_cast<size_t>(V) * T_10b.groups_per_row * kBytesPerTernaryGroup, 121u);
        T_10b.scales.assign(static_cast<size_t>(V) * T_10b.groups_per_row, float_to_f16(0.05f));

        // Deterministic fast initialization (non-zero blocks across all buffers)
        for (size_t i = 0; i < U_T_q4.blocks.size(); ++i) {
            U_T_q4.blocks[i].scale = float_to_f16(0.02f);
            U_T_q4.blocks[i].bias  = float_to_f16(-0.15f);
            for (int j = 0; j < 32; ++j) U_T_q4.blocks[i].qs[j] = static_cast<uint8_t>((i + j) & 0xFFu);
        }
        for (size_t i = 0; i < V_q4.blocks.size(); ++i) {
            V_q4.blocks[i].scale = float_to_f16(0.015f);
            V_q4.blocks[i].bias  = float_to_f16(-0.11f);
            for (int j = 0; j < 32; ++j) V_q4.blocks[i].qs[j] = static_cast<uint8_t>((i * 3u + j) & 0xFFu);
        }
        std::vector<uint32_t> shortlist(M);
        for (uint32_t i = 0; i < M; ++i) {
            shortlist[i] = (i * 49u + 7u) % V;
            Q4G64Block* rblks = W_full_q4.blocks.data() + static_cast<size_t>(shortlist[i]) * W_full_q4.blocks_per_row;
            for (uint32_t b = 0; b < W_full_q4.blocks_per_row; ++b) {
                rblks[b].scale = float_to_f16(0.01f * static_cast<float>((b % 5u) + 1u));
                rblks[b].bias  = float_to_f16(-0.08f);
                for (int j = 0; j < 32; ++j) rblks[b].qs[j] = static_cast<uint8_t>((i + b + j) & 0xFFu);
            }
        }
        for (size_t i = 0; i < T_10b.qs.size(); i += 17) {
            T_10b.qs[i] = static_cast<uint8_t>(i % 243u);
        }

        // CPU reference for Stage 2 exactness check
        TwoStageResult cpu_s2;
        run_stage2_indexed(W_full_q4, x.data(), shortlist, cpu_s2);
        std::vector<float> cpu_h = q4_g64_gemv(U_T_q4, x.data());

        // Metal buffers
        id<MTLBuffer> buf_x      = make_buf(dev, x.data(), x.size() * sizeof(float));
        id<MTLBuffer> buf_u      = make_buf(dev, U_T_q4.blocks.data(), U_T_q4.blocks.size() * sizeof(Q4G64Block));
        id<MTLBuffer> buf_h      = make_buf(dev, nullptr, r * sizeof(float));
        id<MTLBuffer> buf_v      = make_buf(dev, V_q4.blocks.data(), V_q4.blocks.size() * sizeof(Q4G64Block));
        id<MTLBuffer> buf_z      = make_buf(dev, nullptr, V * sizeof(float));
        id<MTLBuffer> buf_t_qs   = make_buf(dev, T_10b.qs.data(), T_10b.qs.size());
        id<MTLBuffer> buf_t_sc   = make_buf(dev, T_10b.scales.data(), T_10b.scales.size() * sizeof(uint16_t));
        id<MTLBuffer> buf_w      = make_buf(dev, W_full_q4.blocks.data(), W_full_q4.blocks.size() * sizeof(Q4G64Block));
        id<MTLBuffer> buf_ids    = make_buf(dev, shortlist.data(), M * sizeof(uint32_t));
        id<MTLBuffer> buf_s2_out = make_buf(dev, nullptr, M * sizeof(float));

        LmHeadQ4Params pu{r, D, U_T_q4.blocks_per_row, 0};
        LmHeadQ4Params pv{V, r, V_q4.blocks_per_row, 0};
        LmHeadTernaryParams pt{V, D, T_10b.k_pad, T_10b.groups_per_row};
        LmHeadStage2Params ps2{M, D, W_full_q4.blocks_per_row, 0};

        id<MTLCommandQueue> q = [dev newCommandQueue];
        const MTLSize tg = MTLSizeMake(128, 1, 1);

        auto dispatch_10a = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_u];
            [enc setBuffer:buf_u offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            [enc setBuffer:buf_h offset:0 atIndex:2];
            [enc setBytes:&pu length:sizeof(pu) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((r + 3u) / 4u, 1, 1) threadsPerThreadgroup:tg];

            [enc setComputePipelineState:pso_v];
            [enc setBuffer:buf_v offset:0 atIndex:0];
            [enc setBuffer:buf_h offset:0 atIndex:1];
            [enc setBuffer:buf_z offset:0 atIndex:2];
            [enc setBytes:&pv length:sizeof(pv) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((V + 3u) / 4u, 1, 1) threadsPerThreadgroup:tg];

            [enc setComputePipelineState:pso_s2];
            [enc setBuffer:buf_w offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            [enc setBuffer:buf_ids offset:0 atIndex:2];
            [enc setBuffer:buf_s2_out offset:0 atIndex:3];
            [enc setBytes:&ps2 length:sizeof(ps2) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        auto dispatch_10b = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_t];
            [enc setBuffer:buf_t_qs offset:0 atIndex:0];
            [enc setBuffer:buf_t_sc offset:0 atIndex:1];
            [enc setBuffer:buf_x offset:0 atIndex:2];
            [enc setBuffer:buf_z offset:0 atIndex:3];
            [enc setBytes:&pt length:sizeof(pt) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 3u) / 4u, 1, 1) threadsPerThreadgroup:tg];

            [enc setComputePipelineState:pso_s2];
            [enc setBuffer:buf_w offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            [enc setBuffer:buf_ids offset:0 atIndex:2];
            [enc setBuffer:buf_s2_out offset:0 atIndex:3];
            [enc setBytes:&ps2 length:sizeof(ps2) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        // Warmup + accuracy verification
        dispatch_10a();
        const ErrStats eh  = check_close(cpu_h, static_cast<const float*>([buf_h contents]), 1e-2, 1e-2);
        const ErrStats es2 = check_close(cpu_s2.shortlist_logits, static_cast<const float*>([buf_s2_out contents]), 1e-2, 1e-2);
        std::printf("VERIFY_10A_U:      %s (max_abs=%.3e max_rel=%.3e)\n", eh.ok ? "PASS" : "FAIL", eh.max_abs, eh.max_rel);
        std::printf("VERIFY_STAGE2_Q4:  %s (max_abs=%.3e max_rel=%.3e)\n", es2.ok ? "PASS" : "FAIL", es2.max_abs, es2.max_rel);

        // Timed warm runs (10a)
        const double t10a_0 = now_ms();
        for (int it = 0; it < iters; ++it) dispatch_10a();
        const double ms_10a = (now_ms() - t10a_0) / static_cast<double>(iters);
        const double bw_10a = (static_cast<double>(ba.v10a_total_bytes) / 1e9) / (ms_10a / 1e3);

        // Timed warm runs (10b)
        dispatch_10b();
        const double t10b_0 = now_ms();
        for (int it = 0; it < iters; ++it) dispatch_10b();
        const double ms_10b = (now_ms() - t10b_0) / static_cast<double>(iters);
        const double bw_10b = (static_cast<double>(ba.v10b_total_bytes) / 1e9) / (ms_10b / 1e3);

        std::printf("WARM_10A_MS: %.4f  EFF_BW_GBS: %.2f\n", ms_10a, bw_10a);
        std::printf("WARM_10B_MS: %.4f  EFF_BW_GBS: %.2f\n", ms_10b, bw_10b);
        return (eh.ok && es2.ok) ? 0 : 1;
    }
}
