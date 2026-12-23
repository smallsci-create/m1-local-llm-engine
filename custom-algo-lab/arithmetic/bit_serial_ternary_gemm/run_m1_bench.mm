// run_m1_bench.mm
// Apple7 M1 Objective-C++ Metal host harness for Custom Multi-Token Ternary LUT GEMM
// Reports cold-compile time separately from warm dispatch time.
// Verifies GPU vs CPU reference (atol <= 1e-2, rtol <= 1e-2) on DeepSeek-V2-Lite
// and Qwen3-8B linear shapes across M = 1, 2, 3, 4, 8, 16.
//
// Build & Run (macOS M1):
//   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation run_m1_bench.mm -o run_m1_bench && ./run_m1_bench ternary_lut_gemm.metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ternary_lut_gemm.h"

struct BenchShape {
    const char* model;
    const char* name;
    uint32_t N;
    uint32_t K;
};

static const BenchShape kShapes[] = {
    {"DeepSeek-V2-Lite", "moe_gate_up",   1408,  2048},
    {"DeepSeek-V2-Lite", "moe_down",      2048,  1408},
    {"DeepSeek-V2-Lite", "attn_o_proj",   2048,  2048},
    {"DeepSeek-V2-Lite", "dense_gate_up", 10944, 2048},
    {"DeepSeek-V2-Lite", "dense_down",    2048,  10944},
    {"Qwen3-8B",         "attn_q_o",      4096,  4096},
    {"Qwen3-8B",         "ffn_gate_up",   12288, 4096},
    {"Qwen3-8B",         "ffn_down",      4096,  12288},
};

static const uint32_t kBatchSizes[] = {1, 2, 3, 4, 8, 16};

static id<MTLComputePipelineState> compile_kernel(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name, double* out_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    NSString* ns_name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
    if (!fn) {
        std::fprintf(stderr, "ERROR: Metal function '%s' not found\n", fn_name);
        std::exit(2);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) {
        *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    if (!pso) {
        std::fprintf(stderr, "ERROR: Pipeline '%s' failed: %s\n",
                     fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
        std::exit(3);
    }
    return pso;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* metal_path = (argc > 1) ? argv[1] : "ternary_lut_gemm.metal";
        const int warmup_iters = 5;
        const int bench_iters  = 30;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "ERROR: No Metal device available\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            std::fprintf(stderr, "ERROR: Failed to read '%s': %s\n",
                         metal_path, err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }

        // ---- COLD COMPILE TIMER (reported separately from warm dispatch) ----
        auto tc0 = std::chrono::steady_clock::now();
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        auto tc1 = std::chrono::steady_clock::now();
        if (!lib) {
            std::fprintf(stderr, "ERROR: Metal compile failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 2;
        }
        double lib_compile_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

        double pso_m1m2_ms = 0.0, pso_m4_ms = 0.0, pso_m8_ms = 0.0, pso_m16_ms = 0.0;
        id<MTLComputePipelineState> pso_m1m2 = compile_kernel(dev, lib, "ternary_gemv_m1m2",   &pso_m1m2_ms);
        id<MTLComputePipelineState> pso_m4   = compile_kernel(dev, lib, "ternary_lut_gemm_m4",  &pso_m4_ms);
        id<MTLComputePipelineState> pso_m8   = compile_kernel(dev, lib, "ternary_lut_gemm_m8",  &pso_m8_ms);
        id<MTLComputePipelineState> pso_m16  = compile_kernel(dev, lib, "ternary_lut_gemm_m16", &pso_m16_ms);
        double total_cold_compile_ms = lib_compile_ms + pso_m1m2_ms + pso_m4_ms + pso_m8_ms + pso_m16_ms;

        std::printf("{\"event\":\"device_and_compile\",\"device\":\"%s\",\"max_tg_bytes\":%lu,"
                    "\"cold_compile_ms\":%.3f,\"lib_compile_ms\":%.3f,"
                    "\"pso_ms\":{\"m1m2\":%.3f,\"m4\":%.3f,\"m8\":%.3f,\"m16\":%.3f},"
                    "\"static_tg_bytes\":{\"m1m2\":%lu,\"m4\":%lu,\"m8\":%lu,\"m16\":%lu}}\n",
                    [[dev name] UTF8String],
                    (unsigned long)[dev maxThreadgroupMemoryLength],
                    total_cold_compile_ms, lib_compile_ms,
                    pso_m1m2_ms, pso_m4_ms, pso_m8_ms, pso_m16_ms,
                    (unsigned long)[pso_m1m2 staticThreadgroupMemoryLength],
                    (unsigned long)[pso_m4 staticThreadgroupMemoryLength],
                    (unsigned long)[pso_m8 staticThreadgroupMemoryLength],
                    (unsigned long)[pso_m16 staticThreadgroupMemoryLength]);

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
        std::uniform_int_distribution<int> dist_t(-1, 1);
        std::uniform_real_distribution<float> dist_s(0.02f, 0.25f);

        int total_pass = 0, total_fail = 0;

        for (const auto& sh : kShapes) {
            uint32_t N = sh.N;
            uint32_t K = sh.K;
            uint32_t Kp = tlut::pad_k(K);
            uint32_t ng = Kp / tlut::GROUP_SIZE;

            size_t w_pack_bytes  = static_cast<size_t>(N) * ng * 32;
            size_t w_scale_bytes = static_cast<size_t>(N) * ng * 2;
            id<MTLBuffer> buf_W = [dev newBufferWithLength:w_pack_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_S = [dev newBufferWithLength:w_scale_bytes options:MTLResourceStorageModeShared];

            uint8_t*  w_ptr = static_cast<uint8_t*>([buf_W contents]);
            uint16_t* s_ptr = static_cast<uint16_t*>([buf_S contents]);
            std::vector<int8_t> tmp_trits(K);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t k = 0; k < K; ++k) tmp_trits[k] = static_cast<int8_t>(dist_t(rng));
                tlut::pack_ternary_row(tmp_trits.data(), K, Kp, w_ptr + static_cast<size_t>(n) * ng * 32);
                for (uint32_t g = 0; g < ng; ++g) {
                    s_ptr[static_cast<size_t>(n) * ng + g] = tlut::f32_to_f16(dist_s(rng));
                }
            }

            uint32_t max_M = 16;
            id<MTLBuffer> buf_X = [dev newBufferWithLength:static_cast<size_t>(max_M) * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_Y = [dev newBufferWithLength:static_cast<size_t>(max_M) * N * 4 options:MTLResourceStorageModeShared];
            uint16_t* x_ptr = static_cast<uint16_t*>([buf_X contents]);
            for (size_t i = 0; i < static_cast<size_t>(max_M) * K; ++i) {
                x_ptr[i] = tlut::f32_to_f16(dist_x(rng));
            }

            for (uint32_t M : kBatchSizes) {
                tlut::TernaryGemmParams p{M, N, K, Kp, ng, 0};

                id<MTLComputePipelineState> pso = nil;
                MTLSize grid;
                const char* kernel_tag = "";
                if (M <= 2) {
                    pso = pso_m1m2;
                    grid = MTLSizeMake((N + 7) / 8, 1, 1);
                    kernel_tag = "m1m2";
                } else if (M <= 4) {
                    pso = pso_m4;
                    grid = MTLSizeMake((N + 15) / 16, (M + 3) / 4, 1);
                    kernel_tag = "m4";
                } else if (M <= 8) {
                    pso = pso_m8;
                    grid = MTLSizeMake((N + 15) / 16, (M + 7) / 8, 1);
                    kernel_tag = "m8";
                } else {
                    pso = pso_m16;
                    grid = MTLSizeMake((N + 15) / 16, (M + 15) / 16, 1);
                    kernel_tag = "m16";
                }
                MTLSize tg = MTLSizeMake(256, 1, 1);

                // Warmup + single verification dispatch
                std::vector<double> gpu_ms;
                gpu_ms.reserve(bench_iters);
                for (int it = 0; it < warmup_iters + bench_iters; ++it) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:buf_X offset:0 atIndex:0];
                    [enc setBuffer:buf_W offset:0 atIndex:1];
                    [enc setBuffer:buf_S offset:0 atIndex:2];
                    [enc setBuffer:buf_Y offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] != MTLCommandBufferStatusCompleted) {
                        std::fprintf(stderr, "ERROR: GPU command buffer failed on %s M=%u\n", sh.name, M);
                        return 4;
                    }
                    if (it >= warmup_iters) {
                        double dt_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                        gpu_ms.push_back(dt_ms);
                    }
                }

                std::sort(gpu_ms.begin(), gpu_ms.end());
                double median_ms = gpu_ms[gpu_ms.size() / 2];

                // Effective DRAM traffic: W_packed + W_scales + X_f16 + Y_f32
                double total_bytes = static_cast<double>(w_pack_bytes + w_scale_bytes)
                                   + static_cast<double>(M) * K * 2.0
                                   + static_cast<double>(M) * N * 4.0;
                double effective_gb_s = (median_ms > 0.0) ? (total_bytes / (median_ms * 1e6)) : 0.0;

                // CPU reference check (first min(N, 128) rows or full? Full N for exact verification!)
                std::vector<float> y_ref(static_cast<size_t>(M) * N);
                tlut::cpu_gemm_naive_f32(x_ptr, w_ptr, s_ptr, y_ref.data(), M, N, K);

                const float* y_gpu = static_cast<const float*>([buf_Y contents]);
                float max_abs_err = 0.0f;
                float max_rel_err = 0.0f;
                bool ok = true;
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    float ae = std::fabs(y_gpu[i] - y_ref[i]);
                    float re = ae / std::max(std::fabs(y_ref[i]), 1e-6f);
                    if (ae > max_abs_err) max_abs_err = ae;
                    if (re > max_rel_err) max_rel_err = re;
                    if (ae > 1e-2f + 1e-2f * std::fabs(y_ref[i])) ok = false;
                }
                if (ok) total_pass++; else total_fail++;

                std::printf("{\"event\":\"bench\",\"model\":\"%s\",\"shape\":\"%s\","
                            "\"M\":%u,\"N\":%u,\"K\":%u,\"kernel\":\"%s\","
                            "\"bpw\":%.4f,\"static_tg_bytes\":%lu,"
                            "\"cold_compile_ms\":%.3f,\"median_ms\":%.4f,"
                            "\"effective_gb_s\":%.2f,\"max_abs_err\":%.6f,"
                            "\"max_rel_err\":%.6f,\"pass\":%s}\n",
                            sh.model, sh.name, M, N, K, kernel_tag,
                            tlut::compute_bpw(N, K),
                            (unsigned long)[pso staticThreadgroupMemoryLength],
                            total_cold_compile_ms, median_ms,
                            effective_gb_s, max_abs_err, max_rel_err,
                            ok ? "true" : "false");
            }
        }

        std::printf("{\"event\":\"summary\",\"pass\":%d,\"fail\":%d,\"cold_compile_ms\":%.3f}\n",
                    total_pass, total_fail, total_cold_compile_ms);
        return (total_fail == 0) ? 0 : 5;
    }
}
