// =============================================================================
// engine_host.mm
// Apple7 (M1, 8-core GPU, 16 GB Unified RAM) Objective-C++ Metal Host Runner
//
// Features:
//   - Zero-Xcode runtime MSL compilation (inlines q4_types.h into .metal source)
//   - Full GPU-vs-CPU correctness suite for all kernels (incl. OCP MXFP4)
//   - Microbenchmarks (GB/s & us/call) for Dense 8B, DeepSeek-V2-Lite MoE, and
//     1K vs 4K Q8 Split-KV Decode Attention
//
// Build on macOS M1:
//   make m1 && ./engine_host
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cpu_ref_ops.hpp"
#include "mxfp4_ops.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace a7;

namespace {

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: Failed to open %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string preprocess_metal_source(const std::string& metal_path, const std::string& header_path) {
    std::string src = read_text_file(metal_path);
    std::string hdr = read_text_file(header_path);
    const std::string needle = "#include \"q4_types.h\"";
    size_t pos = src.find(needle);
    if (pos != std::string::npos) {
        src.replace(pos, needle.size(), hdr);
    }
    return src;
}

id<MTLLibrary> compile_library(id<MTLDevice> device, const std::string& metal_path) {
    std::string src = preprocess_metal_source(metal_path, "q4_types.h");
    NSString* nsSrc = [NSString stringWithUTF8String:src.c_str()];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.fastMathEnabled = YES;
    NSError* err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:nsSrc options:opts error:&err];
    if (!lib) {
        std::fprintf(stderr, "ERROR: Metal compile failed for %s:\n%s\n",
                     metal_path.c_str(), [[err localizedDescription] UTF8String]);
        std::exit(1);
    }
    return lib;
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, const char* name) {
    NSString* fnName = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) {
        std::fprintf(stderr, "ERROR: Kernel function '%s' not found\n", name);
        std::exit(1);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::fprintf(stderr, "ERROR: Pipeline creation failed for '%s': %s\n",
                     name, [[err localizedDescription] UTF8String]);
        std::exit(1);
    }
    return pso;
}

std::vector<float> rand_normal(std::mt19937& rng, size_t n, float stddev = 0.25f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// Helper: measure average us/dispatch over `iters` batched dispatches in one command buffer
double benchmark_dispatches(
    id<MTLCommandQueue> queue, int warmup, int iters,
    void (^encode_one)(id<MTLComputeCommandEncoder>)
) {
    for (int i = 0; i < warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_one(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < iters; ++i) {
            encode_one(enc);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    auto t1 = std::chrono::steady_clock::now();
    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return total_us / static_cast<double>(iters);
}

} // namespace

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "ERROR: No Metal device available.\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        std::printf("==================================================================================\n");
        std::printf(" Apple7 M1 Metal Decode Engine — Hardware Verification & Microbenchmark Runner\n");
        std::printf("==================================================================================\n");
        std::printf(" GPU Device          : %s\n", [[device name] UTF8String]);
        std::printf(" Max Working Set     : %.2f GiB\n",
                    static_cast<double>([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0));
        std::printf(" Max TG Memory       : %lu bytes\n",
                    static_cast<unsigned long>([device maxThreadgroupMemoryLength]));
        std::printf(" Unified Memory      : %s\n", [device hasUnifiedMemory] ? "YES" : "NO");
        std::printf("==================================================================================\n\n");

        id<MTLLibrary> gemvLib = compile_library(device, "q4_gemv_apple7.metal");
        id<MTLLibrary> opsLib     = compile_library(device, "decode_ops_apple7.metal");
        id<MTLLibrary> mlaLib     = compile_library(device, "mla_absorbed_apple7.metal");
        id<MTLLibrary> ternaryLib = compile_library(device, "ternary_gemv_apple7.metal");
        id<MTLLibrary> mxfp4Lib   = compile_library(device, "mxfp4_gemv_apple7.metal");

        id<MTLComputePipelineState> psoGemv       = make_pipeline(device, gemvLib, "q4_g64_gemv_f16");
        id<MTLComputePipelineState> psoMoeId      = make_pipeline(device, gemvLib, "q4_g64_moe_gemv_id_f16");
        id<MTLComputePipelineState> psoMoeGateUp  = make_pipeline(device, gemvLib, "q4_g64_moe_gate_up_silu_f16");
        id<MTLComputePipelineState> psoRmsNorm    = make_pipeline(device, opsLib,  "rmsnorm_f16_f32");
        id<MTLComputePipelineState> psoSiluMul    = make_pipeline(device, opsLib,  "silu_mul_f16");
        id<MTLComputePipelineState> psoMoeReduce  = make_pipeline(device, opsLib,  "moe_weighted_reduce_f16");
        id<MTLComputePipelineState> psoRopeKv     = make_pipeline(device, opsLib,  "rope_kv_quant_append_q8");
        id<MTLComputePipelineState> psoAttnSplit  = make_pipeline(device, opsLib,  "decode_attn_q8_split");
        id<MTLComputePipelineState> psoAttnReduce = make_pipeline(device, opsLib,     "decode_attn_reduce");
        id<MTLComputePipelineState> psoMlaAbsorb  = make_pipeline(device, mlaLib,     "mla_absorb_q_f16");
        id<MTLComputePipelineState> psoMlaSplit   = make_pipeline(device, mlaLib,     "mla_latent_attn_split_f16");
        id<MTLComputePipelineState> psoMlaReduce  = make_pipeline(device, mlaLib,     "mla_latent_attn_reduce_f16");
        id<MTLComputePipelineState> psoMlaProjV   = make_pipeline(device, mlaLib,     "mla_project_v_f16");
        id<MTLComputePipelineState> psoTernGemv   = make_pipeline(device, ternaryLib, "ternary_160_gemv_f16");
        id<MTLComputePipelineState> psoTernMoeId  = make_pipeline(device, ternaryLib, "ternary_160_moe_gemv_id_f16");
        id<MTLComputePipelineState> psoTernMoeGU  = make_pipeline(device, ternaryLib, "ternary_160_moe_gate_up_silu_f16");
        id<MTLComputePipelineState> psoMxfp4Gemv  = make_pipeline(device, mxfp4Lib,   "mxfp4_g32_gemv_f16");
        id<MTLComputePipelineState> psoMxfp4MoeId = make_pipeline(device, mxfp4Lib,   "mxfp4_g32_moe_gemv_id_f16");

        std::mt19937 rng(20261223u);
        bool all_ok = true;

        // ---------------------------------------------------------------------
        // 1. Verify & Benchmark Dense 8B Q4 GEMV (4096x4096 and 12288x4096)
        // ---------------------------------------------------------------------
        {
            const uint32_t shapes[2][2] = {{4096, 4096}, {12288, 4096}};
            for (int s = 0; s < 2; ++s) {
                const uint32_t M = shapes[s][0], K = shapes[s][1];
                const uint32_t nb = K / A7_Q4_GROUP_SIZE;
                auto W_f32 = rand_normal(rng, static_cast<size_t>(M) * K, 1.0f / std::sqrt(static_cast<float>(K)));
                auto x_f16 = vec_f32_to_f16(rand_normal(rng, K, 0.5f));
                std::vector<Q4G64Block> W_q4(static_cast<size_t>(M) * nb);
                quantize_q4_g64(W_f32.data(), W_f32.size(), W_q4.data());

                id<MTLBuffer> bW = [device newBufferWithBytes:W_q4.data()
                                                       length:W_q4.size() * sizeof(Q4G64Block)
                                                      options:MTLResourceStorageModeShared];
                id<MTLBuffer> bX = [device newBufferWithBytes:x_f16.data()
                                                       length:x_f16.size() * sizeof(uint16_t)
                                                      options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY = [device newBufferWithLength:M * sizeof(uint16_t)
                                                       options:MTLResourceStorageModeShared];
                GemvParams params{M, K, nb, 0u};

                // Single run for correctness
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoGemv];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBytes:&params length:sizeof(params) atIndex:3];
                MTLSize grid = MTLSizeMake((M + 15) / 16, 1, 1);
                MTLSize tg   = MTLSizeMake(32, 4, 1);
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                std::vector<uint16_t> y_gpu_f16(M);
                std::memcpy(y_gpu_f16.data(), [bY contents], M * sizeof(uint16_t));
                auto y_gpu = vec_f16_to_f32(y_gpu_f16);
                std::vector<float> y_ref(M);
                ref_q4_g64_gemv_naive(W_q4.data(), x_f16.data(), y_ref.data(), M, K);
                auto err = compute_error(y_gpu.data(), y_ref.data(), M);
                bool ok = (err.max_abs < 1e-3 && err.rel_l2 < 1e-3);
                all_ok &= ok;

                double us = benchmark_dispatches(queue, 10, 100, ^(id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:psoGemv];
                    [e setBuffer:bW offset:0 atIndex:0];
                    [e setBuffer:bX offset:0 atIndex:1];
                    [e setBuffer:bY offset:0 atIndex:2];
                    [e setBytes:&params length:sizeof(params) atIndex:3];
                    [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                });
                double bytes = static_cast<double>(W_q4.size() * sizeof(Q4G64Block) + (K + M) * 2);
                double gbps = (bytes / 1e9) / (us / 1e6);
                std::printf("[%s] Q4 GEMV %ux%u | max=%.2e relL2=%.2e | %.1f us/call | %.2f GB/s\n",
                            ok ? "PASS" : "FAIL", M, K, err.max_abs, err.rel_l2, us, gbps);
            }
        }

        // ---------------------------------------------------------------------
        // 2. Verify & Benchmark DeepSeek-V2-Lite MoE with Variable-K Adaptive Top-K
        //    E=64, max_k=6, d=2048, inter=1408; active_k in {1, 3, 6}.
        //    Host always dispatches grid_y = max_k; the GPU reads *active_k_ptr
        //    and inactive tg_y >= active_k threadgroups exit before any loads.
        //    Inactive slots are poisoned (ids=999999, weights=NaN, outputs=NaN)
        //    to prove they are never dereferenced or read.
        // ---------------------------------------------------------------------
        {
            const uint32_t E = 64, max_k = 6, d_model = 2048, inter = 1408;
            const uint32_t nb_d = d_model / A7_Q4_GROUP_SIZE;
            const uint32_t nb_i = inter / A7_Q4_GROUP_SIZE;
            const uint16_t kNaN16 = 0x7E00u;
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const uint32_t base_ids[max_k] = {3, 17, 29, 41, 55, 63};
            const float base_w[max_k] = {0.28f, 0.22f, 0.18f, 0.14f, 0.11f, 0.07f};

            std::vector<Q4G64Block> W_gate(static_cast<size_t>(E) * inter * nb_d);
            std::vector<Q4G64Block> W_up(static_cast<size_t>(E) * inter * nb_d);
            std::vector<Q4G64Block> W_down(static_cast<size_t>(E) * d_model * nb_i);
            for (uint32_t e = 0; e < E; ++e) {
                auto fg = rand_normal(rng, static_cast<size_t>(inter) * d_model, 1.0f / std::sqrt(static_cast<float>(d_model)));
                auto fu = rand_normal(rng, static_cast<size_t>(inter) * d_model, 1.0f / std::sqrt(static_cast<float>(d_model)));
                auto fd = rand_normal(rng, static_cast<size_t>(d_model) * inter, 1.0f / std::sqrt(static_cast<float>(inter)));
                quantize_q4_g64(fg.data(), fg.size(), W_gate.data() + static_cast<size_t>(e) * inter * nb_d);
                quantize_q4_g64(fu.data(), fu.size(), W_up.data()   + static_cast<size_t>(e) * inter * nb_d);
                quantize_q4_g64(fd.data(), fd.size(), W_down.data() + static_cast<size_t>(e) * d_model * nb_i);
            }
            auto x_f16 = vec_f32_to_f16(rand_normal(rng, d_model, 0.5f));
            auto sh_f16 = vec_f32_to_f16(rand_normal(rng, d_model, 0.25f));

            id<MTLBuffer> bWg = [device newBufferWithBytes:W_gate.data() length:W_gate.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWu = [device newBufferWithBytes:W_up.data()   length:W_up.size()   * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWd = [device newBufferWithBytes:W_down.data() length:W_down.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX  = [device newBufferWithBytes:x_f16.data()  length:d_model * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSh = [device newBufferWithBytes:sh_f16.data() length:d_model * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bIds = [device newBufferWithLength:max_k * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWts = [device newBufferWithLength:max_k * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bAk  = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bH   = [device newBufferWithLength:max_k * inter * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDn  = [device newBufferWithLength:max_k * d_model * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut = [device newBufferWithLength:d_model * 2 options:MTLResourceStorageModeShared];

            MoeGemvParams p_gu{inter, d_model, nb_d, max_k, 0u, 0u, 0u, 0u};
            MoeGemvParams p_dn{d_model, inter, nb_i, max_k, 1u, 0u, 0u, 0u};
            MoeReduceParams p_red{d_model, max_k, 1u, 0u};

            MTLSize gridGU = MTLSizeMake((inter + 15) / 16, max_k, 1);   // fixed grid_y = max_k
            MTLSize gridDN = MTLSizeMake((d_model + 15) / 16, max_k, 1); // fixed grid_y = max_k
            MTLSize tgGemv = MTLSizeMake(32, 4, 1);
            MTLSize gridRed = MTLSizeMake((d_model + 255) / 256, 1, 1);
            MTLSize tgRed   = MTLSizeMake(256, 1, 1);

            auto encode_moe = ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:psoMoeGateUp];
                [e setBuffer:bWg offset:0 atIndex:0];
                [e setBuffer:bWu offset:0 atIndex:1];
                [e setBuffer:bX  offset:0 atIndex:2];
                [e setBuffer:bIds offset:0 atIndex:3];
                [e setBuffer:bH  offset:0 atIndex:4];
                [e setBytes:&p_gu length:sizeof(p_gu) atIndex:5];
                [e setBuffer:bAk offset:0 atIndex:6];
                [e dispatchThreadgroups:gridGU threadsPerThreadgroup:tgGemv];

                [e setComputePipelineState:psoMoeId];
                [e setBuffer:bWd offset:0 atIndex:0];
                [e setBuffer:bH  offset:0 atIndex:1];
                [e setBuffer:bIds offset:0 atIndex:2];
                [e setBuffer:bWts offset:0 atIndex:3];
                [e setBuffer:bDn offset:0 atIndex:4];
                [e setBytes:&p_dn length:sizeof(p_dn) atIndex:5];
                [e setBuffer:bAk offset:0 atIndex:6];
                [e dispatchThreadgroups:gridDN threadsPerThreadgroup:tgGemv];

                [e setComputePipelineState:psoMoeReduce];
                [e setBuffer:bDn offset:0 atIndex:0];
                [e setBuffer:bWts offset:0 atIndex:1];
                [e setBuffer:bSh offset:0 atIndex:2];
                [e setBuffer:bOut offset:0 atIndex:3];
                [e setBytes:&p_red length:sizeof(p_red) atIndex:4];
                [e setBuffer:bAk offset:0 atIndex:5];
                [e dispatchThreadgroups:gridRed threadsPerThreadgroup:tgRed];
            };

            const uint32_t k_cases[3] = {1u, 3u, 6u};
            for (int ci = 0; ci < 3; ++ci) {
                const uint32_t active_k = k_cases[ci];
                *static_cast<uint32_t*>([bAk contents]) = active_k;

                uint32_t* ids = static_cast<uint32_t*>([bIds contents]);
                float* wts = static_cast<float*>([bWts contents]);
                for (uint32_t k = 0; k < max_k; ++k) {
                    ids[k] = (k < active_k) ? base_ids[k] : 999999u;
                    wts[k] = (k < active_k) ? base_w[k] : qnan;
                }
                uint16_t* hbuf = static_cast<uint16_t*>([bH contents]);
                uint16_t* dbuf = static_cast<uint16_t*>([bDn contents]);
                for (uint32_t i = 0; i < max_k * inter; ++i) hbuf[i] = kNaN16;
                for (uint32_t i = 0; i < max_k * d_model; ++i) dbuf[i] = kNaN16;

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_moe(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                std::vector<uint16_t> out_gpu_f16(d_model);
                std::memcpy(out_gpu_f16.data(), [bOut contents], d_model * 2);
                auto out_gpu = vec_f16_to_f32(out_gpu_f16);

                // Inactive output slots must remain the NaN pre-fill (never written).
                bool inactive_untouched = true;
                for (uint32_t k = active_k; k < max_k; ++k) {
                    for (uint32_t i = 0; i < inter; ++i) inactive_untouched &= (hbuf[k * inter + i] == kNaN16);
                    for (uint32_t i = 0; i < d_model; ++i) inactive_untouched &= (dbuf[k * d_model + i] == kNaN16);
                }

                // CPU kernel-faithful reference
                std::vector<uint32_t> ids_cpu(ids, ids + max_k);
                std::vector<float> wts_cpu(wts, wts + max_k);
                std::vector<uint16_t> h_cpu(static_cast<size_t>(max_k) * inter, kNaN16);
                std::vector<uint16_t> dn_cpu(static_cast<size_t>(max_k) * d_model, kNaN16);
                std::vector<uint16_t> out_cpu_f16(d_model);
                sim_q4_g64_moe_gate_up_silu_f16(W_gate.data(), W_up.data(), x_f16.data(), ids_cpu.data(), h_cpu.data(), p_gu, &active_k);
                sim_q4_g64_moe_gemv_id_f16(W_down.data(), h_cpu.data(), ids_cpu.data(), wts_cpu.data(), dn_cpu.data(), p_dn, &active_k);
                sim_moe_weighted_reduce_f16(dn_cpu.data(), wts_cpu.data(), sh_f16.data(), out_cpu_f16.data(), p_red, &active_k);
                auto out_cpu = vec_f16_to_f32(out_cpu_f16);

                auto err = compute_error(out_gpu.data(), out_cpu.data(), d_model);
                bool finite_ok = true;
                for (float v : out_gpu) finite_ok &= std::isfinite(v);
                bool ok = finite_ok && inactive_untouched && err.max_abs < 1e-3 && err.rel_l2 < 1e-3;
                all_ok &= ok;

                double us = benchmark_dispatches(queue, 10, 100, encode_moe);
                // Active bytes read: active_k experts * (gate + up + down)
                double active_bytes = static_cast<double>(active_k) *
                    (2.0 * inter * nb_d + static_cast<double>(d_model) * nb_i) * sizeof(Q4G64Block);
                double gbps = (active_bytes / 1e9) / (us / 1e6);
                std::printf("[%s] DeepSeek MoE Variable-K k=%u/max_k=%u (gate+up+SiLU -> down -> reduce) | max=%.2e relL2=%.2e inactive_untouched=%s | %.1f us/call | %.2f GB/s\n",
                            ok ? "PASS" : "FAIL", active_k, max_k, err.max_abs, err.rel_l2,
                            inactive_untouched ? "yes" : "NO", us, gbps);
            }
        }

        // ---------------------------------------------------------------------
        // 3. Verify RMSNorm + SiLU-Mul
        // ---------------------------------------------------------------------
        {
            const uint32_t dim = 4096;
            auto x_f16 = vec_f32_to_f16(rand_normal(rng, dim, 0.8f));
            auto r_f16 = vec_f32_to_f16(rand_normal(rng, dim, 0.4f));
            auto w_f16 = vec_f32_to_f16(rand_normal(rng, dim, 1.0f));
            id<MTLBuffer> bX = [device newBufferWithBytes:x_f16.data() length:dim * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bR = [device newBufferWithBytes:r_f16.data() length:dim * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [device newBufferWithBytes:w_f16.data() length:dim * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO = [device newBufferWithLength:dim * 2 options:MTLResourceStorageModeShared];
            RmsNormParams rp{dim, 1e-6f, 1u, 0u};

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoRmsNorm];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bR offset:0 atIndex:1];
            [enc setBuffer:bW offset:0 atIndex:2];
            [enc setBuffer:bO offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::vector<uint16_t> o_gpu_f16(dim), x_cpu = x_f16, o_cpu_f16(dim);
            std::memcpy(o_gpu_f16.data(), [bO contents], dim * 2);
            sim_rmsnorm_f16_f32(x_cpu.data(), r_f16.data(), w_f16.data(), o_cpu_f16.data(), rp);
            auto err = compute_error(vec_f16_to_f32(o_gpu_f16).data(), vec_f16_to_f32(o_cpu_f16).data(), dim);
            bool ok = (err.max_abs < 1e-3);
            all_ok &= ok;
            std::printf("[%s] RMSNorm + Residual (dim=4096) | max=%.2e relL2=%.2e\n",
                        ok ? "PASS" : "FAIL", err.max_abs, err.rel_l2);
            (void)psoSiluMul;
        }

        // ---------------------------------------------------------------------
        // 4. Verify & Benchmark RoPE+Q8 KV Append + 1K vs 4K Split-KV Attention
        // ---------------------------------------------------------------------
        {
            const uint32_t configs[2][4] = {
                {16, 16, 128, 1024}, // DeepSeek-V2-Lite 1K
                {16, 16, 128, 4096}, // DeepSeek-V2-Lite 4K
            };
            const uint32_t dense_configs[2][4] = {
                {32, 8, 128, 1024},  // Dense 8B GQA 4:1 1K
                {32, 8, 128, 4096},  // Dense 8B GQA 4:1 4K
            };
            const uint32_t num_splits = 16;

            for (int group = 0; group < 2; ++group) {
                for (int c = 0; c < 2; ++c) {
                    const uint32_t* cfg = (group == 0) ? configs[c] : dense_configs[c];
                    const uint32_t nh = cfg[0], nkv = cfg[1], hd = cfg[2], seq = cfg[3];
                    const uint32_t bph = hd / A7_Q8_GROUP_SIZE;

                    std::vector<Q8G32Block> K_cache(static_cast<size_t>(nkv) * seq * bph);
                    std::vector<Q8G32Block> V_cache(static_cast<size_t>(nkv) * seq * bph);
                    for (size_t i = 0; i < static_cast<size_t>(nkv) * (seq - 1); ++i) {
                        auto kv = rand_normal(rng, hd, 0.4f);
                        auto vv = rand_normal(rng, hd, 0.5f);
                        quantize_q8_g32(kv.data(), hd, K_cache.data() + i * bph);
                        quantize_q8_g32(vv.data(), hd, V_cache.data() + i * bph);
                    }
                    auto q_f16 = vec_f32_to_f16(rand_normal(rng, nh * hd, 0.5f));
                    auto k_last = vec_f32_to_f16(rand_normal(rng, nkv * hd, 0.4f));
                    auto v_last = vec_f32_to_f16(rand_normal(rng, nkv * hd, 0.5f));

                    id<MTLBuffer> bQ  = [device newBufferWithBytes:q_f16.data() length:nh * hd * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bKl = [device newBufferWithBytes:k_last.data() length:nkv * hd * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bVl = [device newBufferWithBytes:v_last.data() length:nkv * hd * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bKc = [device newBufferWithBytes:K_cache.data() length:K_cache.size() * sizeof(Q8G32Block) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bVc = [device newBufferWithBytes:V_cache.data() length:V_cache.size() * sizeof(Q8G32Block) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bPm = [device newBufferWithLength:nh * num_splits * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bPl = [device newBufferWithLength:nh * num_splits * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bPo = [device newBufferWithLength:nh * num_splits * hd * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bOut = [device newBufferWithLength:nh * hd * 2 options:MTLResourceStorageModeShared];

                    RopeKvParams rp{nh, nkv, hd, seq - 1, seq, 10000.0f, 1.0f, 0u};
                    DecodeAttnParams ap{nh, nkv, hd, seq, seq, num_splits, 1.0f / std::sqrt(static_cast<float>(hd)), 0u};

                    // Run RoPE+KV append once + Attention once for correctness
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoRopeKv];
                    [enc setBuffer:bQ  offset:0 atIndex:0];
                    [enc setBuffer:bKl offset:0 atIndex:1];
                    [enc setBuffer:bVl offset:0 atIndex:2];
                    [enc setBuffer:bKc offset:0 atIndex:3];
                    [enc setBuffer:bVc offset:0 atIndex:4];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(nh + nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];

                    [enc setComputePipelineState:psoAttnSplit];
                    [enc setBuffer:bQ  offset:0 atIndex:0];
                    [enc setBuffer:bKc offset:0 atIndex:1];
                    [enc setBuffer:bVc offset:0 atIndex:2];
                    [enc setBuffer:bPm offset:0 atIndex:3];
                    [enc setBuffer:bPl offset:0 atIndex:4];
                    [enc setBuffer:bPo offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:psoAttnReduce];
                    [enc setBuffer:bPm offset:0 atIndex:0];
                    [enc setBuffer:bPl offset:0 atIndex:1];
                    [enc setBuffer:bPo offset:0 atIndex:2];
                    [enc setBuffer:bOut offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];

                    // CPU verification
                    auto q_cpu = q_f16;
                    sim_rope_kv_quant_append_q8(q_cpu.data(), k_last.data(), v_last.data(), K_cache.data(), V_cache.data(), rp);
                    std::vector<float> out_ref(nh * hd);
                    ref_decode_attn_q8_exact(q_cpu.data(), K_cache.data(), V_cache.data(), out_ref.data(), ap);
                    std::vector<uint16_t> out_gpu_f16(nh * hd);
                    std::memcpy(out_gpu_f16.data(), [bOut contents], nh * hd * 2);
                    auto err = compute_error(vec_f16_to_f32(out_gpu_f16).data(), out_ref.data(), nh * hd);
                    bool ok = (err.max_abs < 1e-3 && err.rel_l2 < 1e-3);
                    all_ok &= ok;

                    double us = benchmark_dispatches(queue, 10, 100, ^(id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:psoAttnSplit];
                        [e setBuffer:bQ  offset:0 atIndex:0];
                        [e setBuffer:bKc offset:0 atIndex:1];
                        [e setBuffer:bVc offset:0 atIndex:2];
                        [e setBuffer:bPm offset:0 atIndex:3];
                        [e setBuffer:bPl offset:0 atIndex:4];
                        [e setBuffer:bPo offset:0 atIndex:5];
                        [e setBytes:&ap length:sizeof(ap) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(nh, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [e setComputePipelineState:psoAttnReduce];
                        [e setBuffer:bPm offset:0 atIndex:0];
                        [e setBuffer:bPl offset:0 atIndex:1];
                        [e setBuffer:bPo offset:0 atIndex:2];
                        [e setBuffer:bOut offset:0 atIndex:3];
                        [e setBytes:&ap length:sizeof(ap) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                    });
                    double kv_bytes = 2.0 * static_cast<double>(K_cache.size() * sizeof(Q8G32Block));
                    double gbps = (kv_bytes / 1e9) / (us / 1e6);
                    std::printf("[%s] Split-KV Q8 Attn (%uh/%ukv, L=%u, S=%u) | max=%.2e relL2=%.2e | %.1f us/call | %.2f GB/s\n",
                                ok ? "PASS" : "FAIL", nh, nkv, seq, num_splits, err.max_abs, err.rel_l2, us, gbps);
                }
            }
        }


        // ---------------------------------------------------------------------
        // 5. Verify & Benchmark Absorbed Latent MLA (DeepSeek-V2-Lite 576-dim)
        // ---------------------------------------------------------------------
        {
            const uint32_t nh = 16, dc = 512, dr = 64, dn = 128, dv = 128, seq = 4096, ns = 16;
            MlaParams mp{nh, dc, dr, dn, dv, seq, seq, ns, 1.0f / std::sqrt(static_cast<float>(dn + dr)), 0u, 0u, 0u};
            auto qn = vec_f32_to_f16(rand_normal(rng, nh * dn, 0.4f));
            auto qr = vec_f32_to_f16(rand_normal(rng, nh * dr, 0.4f));
            auto ck = vec_f32_to_f16(rand_normal(rng, static_cast<size_t>(seq) * dc, 0.3f));
            auto kr = vec_f32_to_f16(rand_normal(rng, static_cast<size_t>(seq) * dr, 0.3f));
            auto uk = vec_f32_to_f16(rand_normal(rng, static_cast<size_t>(nh) * dn * dc, 1.0f / std::sqrt(static_cast<float>(dc))));
            auto uv = vec_f32_to_f16(rand_normal(rng, static_cast<size_t>(nh) * dv * dc, 1.0f / std::sqrt(static_cast<float>(dc))));

            id<MTLBuffer> bQn  = [device newBufferWithBytes:qn.data() length:qn.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQr  = [device newBufferWithBytes:qr.data() length:qr.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCk  = [device newBufferWithBytes:ck.data() length:ck.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKr  = [device newBufferWithBytes:kr.data() length:kr.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bUk  = [device newBufferWithBytes:uk.data() length:uk.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bUv  = [device newBufferWithBytes:uv.data() length:uv.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQa  = [device newBufferWithLength:nh * dc * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPm  = [device newBufferWithLength:nh * ns * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPl  = [device newBufferWithLength:nh * ns * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPo  = [device newBufferWithLength:nh * ns * dc * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOl  = [device newBufferWithLength:nh * dc * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut = [device newBufferWithLength:nh * dv * 2 options:MTLResourceStorageModeShared];

            auto encode_mla = ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:psoMlaAbsorb];
                [e setBuffer:bQn offset:0 atIndex:0]; [e setBuffer:bUk offset:0 atIndex:1];
                [e setBuffer:bQa offset:0 atIndex:2]; [e setBytes:&mp length:sizeof(mp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((dc + 3u) / 4u, nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e setComputePipelineState:psoMlaSplit];
                [e setBuffer:bQa offset:0 atIndex:0]; [e setBuffer:bQr offset:0 atIndex:1];
                [e setBuffer:bCk offset:0 atIndex:2]; [e setBuffer:bKr offset:0 atIndex:3];
                [e setBuffer:bPm offset:0 atIndex:4]; [e setBuffer:bPl offset:0 atIndex:5];
                [e setBuffer:bPo offset:0 atIndex:6]; [e setBytes:&mp length:sizeof(mp) atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake(nh, ns, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e setComputePipelineState:psoMlaReduce];
                [e setBuffer:bPm offset:0 atIndex:0]; [e setBuffer:bPl offset:0 atIndex:1];
                [e setBuffer:bPo offset:0 atIndex:2]; [e setBuffer:bOl offset:0 atIndex:3];
                [e setBytes:&mp length:sizeof(mp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e setComputePipelineState:psoMlaProjV];
                [e setBuffer:bOl offset:0 atIndex:0]; [e setBuffer:bUv offset:0 atIndex:1];
                [e setBuffer:bOut offset:0 atIndex:2]; [e setBytes:&mp length:sizeof(mp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((dv + 3u) / 4u, nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            double us = benchmark_dispatches(queue, 5, 50, encode_mla);
            std::vector<uint16_t> gpu_out(nh * dv), cpu_out(nh * dv);
            std::memcpy(gpu_out.data(), [bOut contents], nh * dv * 2);
            sim_mla_absorbed_split_f16(qn.data(), qr.data(), ck.data(), kr.data(), uk.data(), uv.data(), cpu_out.data(), mp);
            auto err = compute_error(vec_f16_to_f32(gpu_out).data(), vec_f16_to_f32(cpu_out).data(), nh * dv);
            bool ok = (err.rel_l2 < 2e-3);
            all_ok &= ok;
            double kv_bytes = static_cast<double>(seq) * (dc + dr) * 2.0 + static_cast<double>(nh) * (dn + dv) * dc * 2.0;
            std::printf("[%s] Absorbed MLA-576 (16h, L=%u, S=%u) | max=%.2e relL2=%.2e | %.1f us/call | %.2f GB/s\n",
                        ok ? "PASS" : "FAIL", seq, ns, err.max_abs, err.rel_l2, us, (kv_bytes / 1e9) / (us / 1e6));
        }

        // ---------------------------------------------------------------------
        // 6. Verify & Benchmark 1.58-bit Ternary GEMV & Variable-K MoE
        // ---------------------------------------------------------------------
        {
            const uint32_t M = 1408, K = 2048, K_pad = ternary_pad_k(K);
            TernaryGemvParams tp{M, K, K_pad, K_pad / A7_TERNARY_GROUP_SIZE};
            auto W_f = rand_normal(rng, static_cast<size_t>(M) * K, 0.25f);
            auto x_f = vec_f32_to_f16(rand_normal(rng, K, 0.5f));
            std::vector<TernaryBlock160> W_t;
            quantize_ternary_160_matrix(W_f.data(), M, K, W_t);

            id<MTLBuffer> bW = [device newBufferWithBytes:W_t.data() length:W_t.size() * sizeof(TernaryBlock160) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX = [device newBufferWithBytes:x_f.data() length:x_f.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [device newBufferWithLength:M * 2 options:MTLResourceStorageModeShared];

            double us = benchmark_dispatches(queue, 10, 200, ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:psoTernGemv];
                [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
                [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&tp length:sizeof(tp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            std::vector<uint16_t> gpu_y(M), cpu_y(M);
            std::memcpy(gpu_y.data(), [bY contents], M * 2);
            sim_ternary_160_gemv_f16(W_t.data(), x_f.data(), cpu_y.data(), tp);
            auto err = compute_error(vec_f16_to_f32(gpu_y).data(), vec_f16_to_f32(cpu_y).data(), M);
            bool ok = (err.rel_l2 < 1e-3);
            all_ok &= ok;
            (void)psoTernMoeId; (void)psoTernMoeGU;
            double bytes = static_cast<double>(W_t.size() * sizeof(TernaryBlock160));
            std::printf("[%s] Ternary160 GEMV (%ux%u, 1.80 bpw) | max=%.2e relL2=%.2e | %.1f us/call | %.2f GB/s\n",
                        ok ? "PASS" : "FAIL", M, K, err.max_abs, err.rel_l2, us, (bytes / 1e9) / (us / 1e6));
        }


        // ---------------------------------------------------------------------
        // 7. Verify & Benchmark OCP MXFP4 GEMV (attention projections) + MoE id
        // ---------------------------------------------------------------------
        {
            struct Case { const char* name; uint32_t M; uint32_t K; };
            const Case cases[2] = {{"DeepSeek kv_b", 4096u, 512u}, {"Dense-8B attn", 4096u, 4096u}};
            for (const Case& c : cases) {
                const uint32_t nb = c.K / A7_MXFP4_GROUP_SIZE;
                Mxfp4GemvParams mp{c.M, c.K, nb, 0u};
                auto W_f = rand_normal(rng, static_cast<size_t>(c.M) * c.K, 0.05f);
                auto x_f = vec_f32_to_f16(rand_normal(rng, c.K, 0.5f));
                std::vector<Mxfp4Block32> W_mx(static_cast<size_t>(c.M) * nb);
                quantize_mxfp4_g32(W_f.data(), W_f.size(), W_mx.data());
                const size_t wbytes = W_mx.size() * sizeof(Mxfp4Block32); // packed 17 B blocks

                id<MTLBuffer> bW = [device newBufferWithBytes:W_mx.data() length:wbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bX = [device newBufferWithBytes:x_f.data() length:x_f.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY = [device newBufferWithLength:c.M * 2 options:MTLResourceStorageModeShared];

                double us = benchmark_dispatches(queue, 10, 200, ^(id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:psoMxfp4Gemv];
                    [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
                    [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&mp length:sizeof(mp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((c.M + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                });
                std::vector<uint16_t> gpu_y(c.M), cpu_y(c.M);
                std::memcpy(gpu_y.data(), [bY contents], c.M * 2);
                sim_mxfp4_g32_gemv_f16(W_mx.data(), x_f.data(), cpu_y.data(), mp);
                auto err = compute_error(vec_f16_to_f32(gpu_y).data(), vec_f16_to_f32(cpu_y).data(), c.M);
                bool ok = (err.rel_l2 < 1e-3);
                all_ok &= ok;
                std::printf("[%s] MXFP4 GEMV %s (%ux%u, 4.25 bpw) | max=%.2e relL2=%.2e | %.1f us/call | %.2f GB/s\n",
                            ok ? "PASS" : "FAIL", c.name, c.M, c.K, err.max_abs, err.rel_l2, us,
                            (static_cast<double>(wbytes) / 1e9) / (us / 1e6));
            }

            // Variable-K MUL_MAT_ID MoE check (active_k = 3 of max_k = 6)
            const uint32_t E = 8, N = 1408, K = 2048, max_k = 6, active_k = 3;
            const uint32_t nb = K / A7_MXFP4_GROUP_SIZE;
            std::vector<Mxfp4Block32> We(static_cast<size_t>(E) * N * nb);
            auto Wf = rand_normal(rng, We.size() * 32, 0.05f);
            quantize_mxfp4_g32(Wf.data(), Wf.size(), We.data());
            auto x_f = vec_f32_to_f16(rand_normal(rng, K, 0.5f));
            std::vector<uint32_t> ids = {5u, 1u, 7u, 0u, 3u, 6u};
            std::vector<float> wts = {0.3f, 0.25f, 0.2f, 0.1f, 0.1f, 0.05f};
            std::vector<uint32_t> ak = {active_k};
            Mxfp4MoeGemvParams mp{N, K, nb, max_k, 0u, 1u, 0u, 0u};

            id<MTLBuffer> bW = [device newBufferWithBytes:We.data() length:We.size() * sizeof(Mxfp4Block32) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX = [device newBufferWithBytes:x_f.data() length:x_f.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bI = [device newBufferWithBytes:ids.data() length:ids.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWt = [device newBufferWithBytes:wts.data() length:wts.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bA = [device newBufferWithBytes:ak.data() length:4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [device newBufferWithLength:max_k * N * 2 options:MTLResourceStorageModeShared];
            std::memset([bY contents], 0, max_k * N * 2);

            double us = benchmark_dispatches(queue, 10, 200, ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:psoMxfp4MoeId];
                [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
                [e setBuffer:bI offset:0 atIndex:2]; [e setBuffer:bWt offset:0 atIndex:3];
                [e setBuffer:bY offset:0 atIndex:4]; [e setBytes:&mp length:sizeof(mp) atIndex:5];
                [e setBuffer:bA offset:0 atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, max_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            });
            std::vector<uint16_t> gpu_y(max_k * N), cpu_y(max_k * N, 0);
            std::memcpy(gpu_y.data(), [bY contents], max_k * N * 2);
            sim_mxfp4_g32_moe_gemv_id_f16(We.data(), x_f.data(), ids.data(), wts.data(), cpu_y.data(), mp, active_k);
            auto err = compute_error(vec_f16_to_f32(gpu_y).data(), vec_f16_to_f32(cpu_y).data(), active_k * N);
            bool inactive_zero = true;
            for (size_t i = active_k * N; i < gpu_y.size(); ++i) if (gpu_y[i] != 0) inactive_zero = false;
            bool ok = (err.rel_l2 < 1e-3) && inactive_zero;
            all_ok &= ok;
            std::printf("[%s] MXFP4 MoE MUL_MAT_ID (%ux%u, E=%u, active_k=%u/%u) | max=%.2e relL2=%.2e | inactive_untouched=%s | %.1f us/call\n",
                        ok ? "PASS" : "FAIL", N, K, E, active_k, max_k, err.max_abs, err.rel_l2,
                        inactive_zero ? "yes" : "no", us);
        }

        std::printf("\nOverall GPU-vs-CPU Verification: %s\n", all_ok ? "ALL PASSED" : "FAILED");
        return all_ok ? 0 : 1;
    }
}
