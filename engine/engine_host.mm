// =============================================================================
// engine_host.mm
// Apple7 (M1, 8-core GPU, 16 GB Unified RAM) Objective-C++ Metal Host Runner
//
// Features:
//   - Zero-Xcode runtime MSL compilation (inlines q4_types.h into .metal source)
//   - Full GPU-vs-CPU correctness suite for all kernels (incl. OCP MXFP4)
//   - Mandatory Cycle 1 M1 CI A/B hooks (--ab-ternary-vs-q4, --ab-mla-kv,
//     --ab-lm-head-gate, --m1-ci-ab) with optional --json output
//   - Single-command-buffer fused 1-layer decode + LM head harness (--bench-layer)
//     with MTLSharedEvent pipelining and GPUStartTime/GPUEndTime timestamps
//   - Real MLX .safetensors weight-slice GPU parity & timing (--load-safetensors)
//
// Build on macOS M1:
//   make m1 && ./engine_host
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cpu_ref_ops.hpp"
#include "mxfp4_ops.hpp"
#include "mla_ternary_ops.hpp"
#include "cycle1_guards.hpp"
#include "two_stage_lm_head_ops.hpp"
#include "mla_quant_latent_ops.hpp"
#include "safetensors_loader.hpp"
#include "e2e_q4_model.hpp"

#include <algorithm>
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

// Fast deterministic filler for large benchmark weight buffers (avoids multi-second CPU RNG setup in CI)
void fill_q4_blocks_fast(std::vector<Q4G64Block>& blocks, uint32_t seed) {
    uint32_t s = seed ? seed : 0x9E3779B9u;
    const uint16_t sc = f32_to_f16(0.03125f);
    const uint16_t bi = f32_to_f16(-0.25f);
    for (size_t i = 0; i < blocks.size(); ++i) {
        blocks[i].scale = sc;
        blocks[i].bias  = bi;
        for (int j = 0; j < 32; j += 4) {
            s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
            blocks[i].qs[j + 0] = static_cast<uint8_t>(s & 0xFFu);
            blocks[i].qs[j + 1] = static_cast<uint8_t>((s >> 8u) & 0xFFu);
            blocks[i].qs[j + 2] = static_cast<uint8_t>((s >> 16u) & 0xFFu);
            blocks[i].qs[j + 3] = static_cast<uint8_t>((s >> 24u) & 0xFFu);
        }
    }
}

void fill_mxfp4_blocks_fast(std::vector<Mxfp4Block32>& blocks, uint32_t seed) {
    uint32_t s = seed ? seed : 0xA5A55A5Au;
    for (size_t i = 0; i < blocks.size(); ++i) {
        blocks[i].e8m0 = 123u; // 2^-4 scale
        for (int j = 0; j < 16; j += 4) {
            s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
            blocks[i].qs[j + 0] = static_cast<uint8_t>(s & 0xFFu);
            blocks[i].qs[j + 1] = static_cast<uint8_t>((s >> 8u) & 0xFFu);
            blocks[i].qs[j + 2] = static_cast<uint8_t>((s >> 16u) & 0xFFu);
            blocks[i].qs[j + 3] = static_cast<uint8_t>((s >> 24u) & 0xFFu);
        }
    }
}

void fill_q8_g64_blocks_fast(std::vector<Q8G64Block>& blocks, uint32_t seed) {
    uint32_t s = seed ? seed : 0x13579BDFu;
    const uint16_t sc = f32_to_f16(0.0078125f);
    const uint16_t bi = f32_to_f16(-1.0f);
    for (size_t i = 0; i < blocks.size(); ++i) {
        blocks[i].scale = sc;
        blocks[i].bias  = bi;
        for (int j = 0; j < 64; j += 4) {
            s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
            blocks[i].qs[j + 0] = static_cast<uint8_t>(s & 0xFFu);
            blocks[i].qs[j + 1] = static_cast<uint8_t>((s >> 8u) & 0xFFu);
            blocks[i].qs[j + 2] = static_cast<uint8_t>((s >> 16u) & 0xFFu);
            blocks[i].qs[j + 3] = static_cast<uint8_t>((s >> 24u) & 0xFFu);
        }
    }
}

void fill_q4_blocks_raw(Q4G64Block* blocks, size_t n, uint32_t seed) {
    uint32_t s = seed ? seed : 0x9E3779B9u;
    const uint16_t sc = f32_to_f16(0.03125f);
    const uint16_t bi = f32_to_f16(-0.25f);
    for (size_t i = 0; i < n; ++i) {
        blocks[i].scale = sc;
        blocks[i].bias  = bi;
        for (int j = 0; j < 32; j += 4) {
            s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
            blocks[i].qs[j + 0] = static_cast<uint8_t>(s & 0xFFu);
            blocks[i].qs[j + 1] = static_cast<uint8_t>((s >> 8u) & 0xFFu);
            blocks[i].qs[j + 2] = static_cast<uint8_t>((s >> 16u) & 0xFFu);
            blocks[i].qs[j + 3] = static_cast<uint8_t>((s >> 24u) & 0xFFu);
        }
    }
}

void fill_mxfp4_blocks_raw(Mxfp4Block32* blocks, size_t n, uint32_t seed) {
    uint32_t s = seed ? seed : 0xA5A55A5Au;
    for (size_t i = 0; i < n; ++i) {
        blocks[i].e8m0 = 123u; // 2^-4 scale
        for (int j = 0; j < 16; j += 4) {
            s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
            blocks[i].qs[j + 0] = static_cast<uint8_t>(s & 0xFFu);
            blocks[i].qs[j + 1] = static_cast<uint8_t>((s >> 8u) & 0xFFu);
            blocks[i].qs[j + 2] = static_cast<uint8_t>((s >> 16u) & 0xFFu);
            blocks[i].qs[j + 3] = static_cast<uint8_t>((s >> 24u) & 0xFFu);
        }
    }
}

void fill_ternary_blocks_raw(TernaryBlock160* blocks, size_t n, uint32_t seed) {
    uint32_t s = seed ? seed : 0x517CC1B7u;
    const uint16_t sc = f32_to_f16(0.03125f);
    for (size_t i = 0; i < n; ++i) {
        blocks[i].scale = sc;
        blocks[i].pad   = 0u;
        for (int j = 0; j < 32; j += 4) {
            s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
            blocks[i].qs[j + 0] = static_cast<uint8_t>((s & 0xFFu) % 243u);
            blocks[i].qs[j + 1] = static_cast<uint8_t>(((s >> 8u) & 0xFFu) % 243u);
            blocks[i].qs[j + 2] = static_cast<uint8_t>(((s >> 16u) & 0xFFu) % 243u);
            blocks[i].qs[j + 3] = static_cast<uint8_t>(((s >> 24u) & 0xFFu) % 243u);
        }
    }
}

struct ParityCheckResult {
    double   max_abs       = std::numeric_limits<double>::quiet_NaN();
    double   rel_l2        = std::numeric_limits<double>::quiet_NaN();
    uint32_t rows_checked  = 0u;
    uint32_t rows_total    = 0u;
    bool     has_nonfinite = false;
    bool     ok            = false;
};

ParityCheckResult verify_fp16_output(
    const uint16_t* gpu_f16, const uint16_t* cpu_f16, uint32_t M,
    double atol = 1e-2, double rtol = 1e-2
) {
    ParityCheckResult res{};
    res.rows_total = M;
    double max_abs = 0.0;
    double diff_sq = 0.0;
    double ref_sq  = 0.0;
    uint32_t matched = 0u;
    for (uint32_t i = 0; i < M; ++i) {
        const float g = f16_to_f32(gpu_f16[i]);
        const float c = f16_to_f32(cpu_f16[i]);
        if (!std::isfinite(g) || !std::isfinite(c)) {
            res.has_nonfinite = true;
            continue;
        }
        const double d = std::fabs(static_cast<double>(g) - static_cast<double>(c));
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq  += static_cast<double>(c) * static_cast<double>(c);
        if (d <= atol + rtol * std::fabs(static_cast<double>(c))) {
            ++matched;
        }
    }
    res.rows_checked = matched;
    if (res.has_nonfinite) {
        res.max_abs = std::numeric_limits<double>::quiet_NaN();
        res.rel_l2  = std::numeric_limits<double>::quiet_NaN();
        res.ok      = false;
    } else {
        res.max_abs = max_abs;
        res.rel_l2  = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-12);
        res.ok      = (matched == M) && (max_abs <= atol);
    }
    return res;
}

double compute_median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct TimingPair {
    double gpu_us  = 0.0; // > 0 when Metal GPUStartTime/GPUEndTime supported
    double wall_us = 0.0;
    double effective_us() const { return (gpu_us > 0.0) ? gpu_us : wall_us; }
};

// Helper: measure average us/dispatch over `iters` batched dispatches in one command buffer
TimingPair benchmark_dispatches_timed(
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

    TimingPair tp{};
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
        const double gs = cb.GPUStartTime;
        const double ge = cb.GPUEndTime;
        if (gs > 0.0 && ge > gs) {
            tp.gpu_us = ((ge - gs) * 1e6) / static_cast<double>(iters);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    tp.wall_us = total_us / static_cast<double>(iters);
    return tp;
}

double benchmark_dispatches(
    id<MTLCommandQueue> queue, int warmup, int iters,
    void (^encode_one)(id<MTLComputeCommandEncoder>)
) {
    return benchmark_dispatches_timed(queue, warmup, iters, encode_one).effective_us();
}

// =============================================================================
// Mandatory Cycle 1 M1 CI A/B Hooks (PENDING_M1 until run on base Apple M1)
//   --ab-ternary-vs-q4 : #1 TernaryBlock160 vs Q4_G64 vs MXFP4_G32 GEMV
//   --ab-mla-kv        : #11 q4_g64 vs mxfp4_g32 vs q8_g64 vs #9 FP16 MLA KV
//   --ab-lm-head-gate  : #10a SVD (>=85% gate) vs #10b EXP-010 Ternary vs Q4
//   --m1-ci-ab         : run all three A/B hooks
//   --json             : emit machine-parseable JSON instead of M1_CI_AB|...
// =============================================================================

struct AbEntry {
    std::string hook;
    std::string variant;
    std::string extra_key;
    std::string extra_val;
    uint64_t bytes = 0u;
    double gpu_us  = 0.0;
    double wall_us = 0.0;
    double us      = 0.0;
    double gbs     = 0.0;
    std::string svd_gate_min;
    // Cold-ring & timed-dispatch CPU parity metadata (used by --ab-ternary-vs-q4)
    bool        has_verification = false;
    double      working_set_mb   = 0.0;
    uint32_t    slots            = 0u;
    std::string timing_source = "";
    double      max_abs          = 0.0;
    double      rel_l2           = 0.0;
    uint32_t    rows_checked     = 0u;
    uint32_t    rows_total       = 0u;
    bool        verified         = true;
};

// Cold-DRAM single-dispatch benchmark + NaN-poisoned timed-dispatch CPU parity check.
// Rotates across a >= 128 MiB ring buffer of distinct weight matrices so every timed
// iteration misses M1 L2 + SLC and reads from DRAM, and verifies 100% of rows (0..M-1)
// on the exact final timed dispatch.
struct ColdAbResult {
    TimingPair        timing;
    std::string       timing_source;
    double            working_set_mb = 0.0;
    uint32_t          slots          = 0u;
    uint64_t          total_bytes    = 0u;
    ParityCheckResult parity;
};

std::vector<AbEntry> run_ab_ternary_vs_q4(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                          std::mt19937& rng, bool emit_text) {
    id<MTLLibrary> libQ4   = compile_library(device, "q4_gemv_apple7.metal");
    id<MTLLibrary> libMx   = compile_library(device, "mxfp4_gemv_apple7.metal");
    id<MTLLibrary> libTern = compile_library(device, "ternary_gemv_apple7.metal");

    id<MTLComputePipelineState> psoQ4   = make_pipeline(device, libQ4,   "q4_g64_gemv_f16");
    id<MTLComputePipelineState> psoMx   = make_pipeline(device, libMx,   "mxfp4_g32_gemv_f16");
    id<MTLComputePipelineState> psoTern = make_pipeline(device, libTern, "ternary_160_gemv_f16");

    const uint32_t M = 1408u, K = 2048u; // DeepSeek-V2-Lite expert projection
    const uint32_t K_pad = ternary_pad_k(K);
    const uint32_t t_blocks_row = K_pad / A7_TERNARY_GROUP_SIZE;
    const size_t   TARGET_WORKING_SET = 128ULL * 1024ULL * 1024ULL; // >= 128 MiB (defeats M1 L2 + SLC)
    const size_t   WARMUP_ITERS = 8u;
    const size_t   TIMED_ITERS  = 40u;

    auto xf = rand_normal(rng, K, 0.3f);
    auto xh = vec_f32_to_f16(xf);
    const size_t x_bytes = xh.size() * sizeof(uint16_t);
    const size_t y_bytes = static_cast<size_t>(M) * sizeof(uint16_t);

    id<MTLBuffer> bX = [device newBufferWithBytes:xh.data() length:x_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY = [device newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

    GemvParams        gp{M, K, K / A7_Q4_GROUP_SIZE, 0u};
    Mxfp4GemvParams   mp{M, K, K / A7_MXFP4_GROUP_SIZE, 0u};
    TernaryGemvParams tp{M, K, K_pad, t_blocks_row};

    auto run_cold_variant = [&](
        size_t weight_bytes_per_slot,
        void (^fill_slot)(uint8_t* slot_ptr, uint32_t slot_idx),
        void (^encode_slot)(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> ring_buf, NSUInteger byte_offset),
        void (^cpu_ref_slot)(const uint8_t* slot_ptr, uint16_t* cpu_y)
    ) -> ColdAbResult {
        ColdAbResult res{};
        const size_t aligned_slot_bytes = (weight_bytes_per_slot + 255ULL) & ~255ULL;
        const size_t num_slots = std::max<size_t>(
            2u, (TARGET_WORKING_SET + aligned_slot_bytes - 1u) / aligned_slot_bytes);
        const size_t ring_bytes = num_slots * aligned_slot_bytes;
        res.slots          = static_cast<uint32_t>(num_slots);
        res.working_set_mb = static_cast<double>(ring_bytes) / (1024.0 * 1024.0);
        res.total_bytes    = static_cast<uint64_t>(weight_bytes_per_slot + x_bytes + y_bytes);

        @autoreleasepool {
            id<MTLBuffer> bRing = [device newBufferWithLength:ring_bytes options:MTLResourceStorageModeShared];
            uint8_t* ring_ptr = static_cast<uint8_t*>([bRing contents]);
            for (size_t s = 0; s < num_slots; ++s) {
                fill_slot(ring_ptr + s * aligned_slot_bytes, static_cast<uint32_t>(s));
            }

            // Warmup on distinct initial slots
            for (size_t i = 0; i < WARMUP_ITERS; ++i) {
                const size_t slot = i % num_slots;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_slot(enc, bRing, static_cast<NSUInteger>(slot * aligned_slot_bytes));
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }

            // Timed cold iterations (1 GEMV per command buffer, Metal GPU timestamps)
            std::vector<double> gpu_samples;
            std::vector<double> wall_samples;
            gpu_samples.reserve(TIMED_ITERS);
            wall_samples.reserve(TIMED_ITERS);

            size_t verified_slot = 0u;
            for (size_t i = 0; i < TIMED_ITERS; ++i) {
                const size_t slot = (WARMUP_ITERS + i) % num_slots;
                const bool is_last = (i + 1u == TIMED_ITERS);
                if (is_last) {
                    // Poison output buffer with FP16 NaN (0x7E00) so any uncomputed row fails immediately
                    uint16_t* y_ptr = static_cast<uint16_t*>([bY contents]);
                    std::fill_n(y_ptr, M, static_cast<uint16_t>(0x7E00u));
                    verified_slot = slot;
                }
                auto t0 = std::chrono::steady_clock::now();
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_slot(enc, bRing, static_cast<NSUInteger>(slot * aligned_slot_bytes));
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const double gs = cb.GPUStartTime;
                    const double ge = cb.GPUEndTime;
                    if (gs > 0.0 && ge > gs) {
                        gpu_samples.push_back((ge - gs) * 1e6);
                    }
                }
                auto t1 = std::chrono::steady_clock::now();
                wall_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }

            res.timing.gpu_us  = gpu_samples.empty() ? 0.0 : compute_median(gpu_samples);
            res.timing.wall_us = compute_median(wall_samples);
            res.timing_source  = (res.timing.gpu_us > 0.0) ? "gpu" : "wall";

            // Verify 100% of rows (0..M-1) from the exact final timed dispatch against CPU reference
            std::vector<uint16_t> gpu_y(M);
            std::vector<uint16_t> cpu_y(M, static_cast<uint16_t>(0x7E00u));
            std::memcpy(gpu_y.data(), [bY contents], y_bytes);
            cpu_ref_slot(ring_ptr + verified_slot * aligned_slot_bytes, cpu_y.data());
            res.parity = verify_fp16_output(gpu_y.data(), cpu_y.data(), M);
        }
        return res;
    };

    const size_t q4_blocks_slot   = static_cast<size_t>(M) * (K / A7_Q4_GROUP_SIZE);
    const size_t mx_blocks_slot   = static_cast<size_t>(M) * (K / A7_MXFP4_GROUP_SIZE);
    const size_t tern_blocks_slot = static_cast<size_t>(M) * t_blocks_row;

    // 1. Q4_G64 (16 rows/TG, TG=(32,4,1))
    ColdAbResult r_q4 = run_cold_variant(
        q4_blocks_slot * sizeof(Q4G64Block),
        ^(uint8_t* ptr, uint32_t s) {
            fill_q4_blocks_raw(reinterpret_cast<Q4G64Block*>(ptr), q4_blocks_slot, 0x10203040u ^ (s * 0x9E3779B9u));
        },
        ^(id<MTLComputeCommandEncoder> e, id<MTLBuffer> ring, NSUInteger off) {
            [e setComputePipelineState:psoQ4];
            [e setBuffer:ring offset:off atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
            [e setBuffer:bY   offset:0   atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        },
        ^(const uint8_t* ptr, uint16_t* cpu_y) {
            sim_q4_g64_gemv_f16(reinterpret_cast<const Q4G64Block*>(ptr), xh.data(), cpu_y, M, K);
        }
    );

    // 2. MXFP4_G32 (16 rows/TG, TG=(32,4,1))
    ColdAbResult r_mx = run_cold_variant(
        mx_blocks_slot * sizeof(Mxfp4Block32),
        ^(uint8_t* ptr, uint32_t s) {
            fill_mxfp4_blocks_raw(reinterpret_cast<Mxfp4Block32*>(ptr), mx_blocks_slot, 0x20304050u ^ (s * 0x9E3779B9u));
        },
        ^(id<MTLComputeCommandEncoder> e, id<MTLBuffer> ring, NSUInteger off) {
            [e setComputePipelineState:psoMx];
            [e setBuffer:ring offset:off atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
            [e setBuffer:bY   offset:0   atIndex:2]; [e setBytes:&mp length:sizeof(mp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        },
        ^(const uint8_t* ptr, uint16_t* cpu_y) {
            sim_mxfp4_g32_gemv_f16(reinterpret_cast<const Mxfp4Block32*>(ptr), xh.data(), cpu_y, mp);
        }
    );

    // 3. TernaryBlock160 (4 rows/TG, TG=(128,1,1))
    ColdAbResult r_t = run_cold_variant(
        tern_blocks_slot * sizeof(TernaryBlock160),
        ^(uint8_t* ptr, uint32_t s) {
            fill_ternary_blocks_raw(reinterpret_cast<TernaryBlock160*>(ptr), tern_blocks_slot, 0x30405060u ^ (s * 0x9E3779B9u));
        },
        ^(id<MTLComputeCommandEncoder> e, id<MTLBuffer> ring, NSUInteger off) {
            [e setComputePipelineState:psoTern];
            [e setBuffer:ring offset:off atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
            [e setBuffer:bY   offset:0   atIndex:2]; [e setBytes:&tp length:sizeof(tp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        },
        ^(const uint8_t* ptr, uint16_t* cpu_y) {
            sim_ternary_160_gemv_f16(reinterpret_cast<const TernaryBlock160*>(ptr), xh.data(), cpu_y, tp);
        }
    );

    std::vector<AbEntry> out;
    auto push = [&](const char* variant, const ColdAbResult& r) {
        const double eff = r.timing.effective_us();
        const double gbs = (eff > 0.0) ? ((static_cast<double>(r.total_bytes) / 1e9) / (eff * 1e-6)) : 0.0;
        if (emit_text) {
            std::printf(
                "M1_CI_AB|hook=ternary_vs_q4|variant=%s|shape=1408x2048|bytes=%llu|working_set_mb=%.2f|slots=%u|"
                "timing_source=%s|gpu_us=%.2f|wall_us=%.2f|gbs=%.2f|max_abs=%.2e|rel_l2=%.2e|rows_checked=%u/%u|verified=%d\n",
                variant, static_cast<unsigned long long>(r.total_bytes), r.working_set_mb, r.slots,
                r.timing_source.c_str(), r.timing.gpu_us, r.timing.wall_us, gbs,
                r.parity.max_abs, r.parity.rel_l2, r.parity.rows_checked, r.parity.rows_total,
                r.parity.ok ? 1 : 0);
        }
        AbEntry entry{};
        entry.hook             = "ternary_vs_q4";
        entry.variant          = variant;
        entry.extra_key        = "shape";
        entry.extra_val        = "1408x2048";
        entry.bytes            = r.total_bytes;
        entry.gpu_us           = r.timing.gpu_us;
        entry.wall_us          = r.timing.wall_us;
        entry.us               = eff;
        entry.gbs              = gbs;
        entry.has_verification = true;
        entry.working_set_mb   = r.working_set_mb;
        entry.slots            = r.slots;
        entry.timing_source    = r.timing_source;
        entry.max_abs          = r.parity.max_abs;
        entry.rel_l2           = r.parity.rel_l2;
        entry.rows_checked     = r.parity.rows_checked;
        entry.rows_total       = r.parity.rows_total;
        entry.verified         = r.parity.ok;
        out.push_back(entry);
    };
    push("q4_g64",       r_q4);
    push("mxfp4_g32",    r_mx);
    push("ternary_g160", r_t);
    return out;
}

std::vector<AbEntry> run_ab_mla_kv(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                   std::mt19937& rng, bool emit_text) {
    id<MTLLibrary> libMla11 = compile_library(device, "mla_quant_latent_apple7.metal");
    id<MTLComputePipelineState> psoQ4  = make_pipeline(device, libMla11, "mla_latent_decode_q4g64_apple7");
    id<MTLComputePipelineState> psoMx  = make_pipeline(device, libMla11, "mla_latent_decode_mxfp4g32_apple7");
    id<MTLComputePipelineState> psoQ8  = make_pipeline(device, libMla11, "mla_latent_decode_q8g64_apple7");
    id<MTLComputePipelineState> psoRed = make_pipeline(device, libMla11, "mla_latent_split_reduce_apple7");

    const uint32_t H = 16u, dc = 512u, dr = 64u, T = 4096u, S = 16u;
    const float scale = 1.0f / std::sqrt(192.0f);
    auto qa_h  = vec_f32_to_f16(rand_normal(rng, H * dc, 0.2f));
    auto qp_h  = vec_f32_to_f16(rand_normal(rng, H * dr, 0.2f));
    auto ckv_f = rand_normal(rng, static_cast<size_t>(T) * dc, 0.2f);
    auto kpe_h = vec_f32_to_f16(rand_normal(rng, static_cast<size_t>(T) * dr, 0.2f));

    std::vector<Q4G64Block>    c_q4(static_cast<size_t>(T) * 8u);
    std::vector<Mxfp4Block32>  c_mx(static_cast<size_t>(T) * 16u);
    std::vector<Q8G64Block>    c_q8(static_cast<size_t>(T) * 8u);
    for (uint32_t t = 0; t < T; ++t) {
        quantize_c_kv_q4_g64(ckv_f.data() + static_cast<size_t>(t) * dc,    c_q4.data() + static_cast<size_t>(t) * 8u);
        quantize_c_kv_mxfp4_g32(ckv_f.data() + static_cast<size_t>(t) * dc, c_mx.data() + static_cast<size_t>(t) * 16u);
        quantize_c_kv_q8_g64(ckv_f.data() + static_cast<size_t>(t) * dc,    c_q8.data() + static_cast<size_t>(t) * 8u);
    }

    id<MTLBuffer> bQa  = [device newBufferWithBytes:qa_h.data()  length:qa_h.size() * 2  options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQp  = [device newBufferWithBytes:qp_h.data()  length:qp_h.size() * 2  options:MTLResourceStorageModeShared];
    id<MTLBuffer> bKpe = [device newBufferWithBytes:kpe_h.data() length:kpe_h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQ4  = [device newBufferWithBytes:c_q4.data()  length:c_q4.size() * sizeof(Q4G64Block)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMx  = [device newBufferWithBytes:c_mx.data()  length:c_mx.size() * sizeof(Mxfp4Block32) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQ8  = [device newBufferWithBytes:c_q8.data()  length:c_q8.size() * sizeof(Q8G64Block)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPm  = [device newBufferWithLength:S * H * 4          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPl  = [device newBufferWithLength:S * H * 4          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPo  = [device newBufferWithLength:S * H * dc * 4     options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOut = [device newBufferWithLength:H * dc * 2         options:MTLResourceStorageModeShared];

    MLALatentQuantParams p{T, S, scale, 0u};
    std::vector<AbEntry> out;

    auto bench_variant = [&](const char* name, id<MTLComputePipelineState> pso, id<MTLBuffer> bCkv, size_t kv_bytes) {
        TimingPair tm = benchmark_dispatches_timed(queue, 5, 100, ^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pso];
            [e setBuffer:bQa offset:0 atIndex:0];  [e setBuffer:bQp offset:0 atIndex:1];
            [e setBuffer:bCkv offset:0 atIndex:2]; [e setBuffer:bKpe offset:0 atIndex:3];
            [e setBuffer:bPm offset:0 atIndex:4];  [e setBuffer:bPl offset:0 atIndex:5];
            [e setBuffer:bPo offset:0 atIndex:6];  [e setBytes:&p length:sizeof(p) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            [e setComputePipelineState:psoRed];
            [e setBuffer:bPm offset:0 atIndex:0]; [e setBuffer:bPl offset:0 atIndex:1];
            [e setBuffer:bPo offset:0 atIndex:2]; [e setBuffer:bOut offset:0 atIndex:3];
            [e setBytes:&p length:sizeof(p) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        });
        const double eff = tm.effective_us();
        const double gbs = (eff > 0.0) ? ((static_cast<double>(kv_bytes) / 1e9) / (eff * 1e-6)) : 0.0;
        if (emit_text) {
            std::printf("M1_CI_AB|hook=mla_kv_4k|variant=%s|L=%u|bytes=%zu|us=%.2f|gbs=%.2f\n",
                        name, T, kv_bytes, eff, gbs);
        }
        out.push_back({"mla_kv_4k", name, "L", std::to_string(T), kv_bytes, tm.gpu_us, tm.wall_us, eff, gbs, ""});
    };
    bench_variant("c11_q4_g64",    psoQ4, bQ4, static_cast<size_t>(T) * 416u);
    bench_variant("c11_mxfp4_g32", psoMx, bMx, static_cast<size_t>(T) * 400u);
    bench_variant("c11_q8_g64",    psoQ8, bQ8, static_cast<size_t>(T) * 672u);

    // #9 FP16 absorbed MLA reference (1,152 B/layer/tok) for direct A/B against #11
    id<MTLLibrary> libMla9 = compile_library(device, "mla_absorbed_apple7.metal");
    id<MTLComputePipelineState> pso9Split = make_pipeline(device, libMla9, "mla_latent_attn_split_f16");
    id<MTLComputePipelineState> pso9Red   = make_pipeline(device, libMla9, "mla_latent_attn_reduce_f16");
    auto ckv_h = vec_f32_to_f16(ckv_f);
    id<MTLBuffer> bCkv9 = [device newBufferWithBytes:ckv_h.data() length:ckv_h.size() * 2 options:MTLResourceStorageModeShared];
    MlaParams mp9{}; mp9.n_heads = H; mp9.d_c = dc; mp9.d_r = dr; mp9.d_nope = 128u; mp9.d_v = 128u; mp9.seq_len = T; mp9.num_splits = S; mp9.scale = scale; mp9.max_seq_len = T;
    TimingPair tm_c9 = benchmark_dispatches_timed(queue, 5, 100, ^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pso9Split];
        [e setBuffer:bQa offset:0 atIndex:0];   [e setBuffer:bQp offset:0 atIndex:1];
        [e setBuffer:bCkv9 offset:0 atIndex:2]; [e setBuffer:bKpe offset:0 atIndex:3];
        [e setBuffer:bPm offset:0 atIndex:4];   [e setBuffer:bPl offset:0 atIndex:5];
        [e setBuffer:bPo offset:0 atIndex:6];   [e setBytes:&mp9 length:sizeof(mp9) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(H, S, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:pso9Red];
        [e setBuffer:bPm offset:0 atIndex:0]; [e setBuffer:bPl offset:0 atIndex:1];
        [e setBuffer:bPo offset:0 atIndex:2]; [e setBuffer:bOut offset:0 atIndex:3];
        [e setBytes:&mp9 length:sizeof(mp9) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });
    const size_t c9_bytes = static_cast<size_t>(T) * 1152u;
    const double c9_eff = tm_c9.effective_us();
    const double c9_gbs = (c9_eff > 0.0) ? ((static_cast<double>(c9_bytes) / 1e9) / (c9_eff * 1e-6)) : 0.0;
    if (emit_text) {
        std::printf("M1_CI_AB|hook=mla_kv_4k|variant=c9_fp16_ref|L=%u|bytes=%zu|us=%.2f|gbs=%.2f\n",
                    T, c9_bytes, c9_eff, c9_gbs);
    }
    out.push_back({"mla_kv_4k", "c9_fp16_ref", "L", std::to_string(T), c9_bytes, tm_c9.gpu_us, tm_c9.wall_us, c9_eff, c9_gbs, ""});
    return out;
}

std::vector<AbEntry> run_ab_lm_head_gate(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                         std::mt19937& rng, bool emit_text) {
    id<MTLLibrary> libLm = compile_library(device, "two_stage_lm_head_apple7.metal");
    id<MTLComputePipelineState> pso10aU   = make_pipeline(device, libLm, "lm_head_10a_stage1_u_q4g64");
    id<MTLComputePipelineState> pso10aV   = make_pipeline(device, libLm, "lm_head_10a_stage1_v_q4g64");
    id<MTLComputePipelineState> pso10b    = make_pipeline(device, libLm, "lm_head_10b_stage1_ternary_exp010");
    id<MTLComputePipelineState> psoStage2 = make_pipeline(device, libLm, "lm_head_stage2_q4g64_indexed");

    // Representative scaled Vocab (V=8192, D=2048, r=256, M=2048) for fast CI A/B microbench
    const uint32_t V = 8192u, D = 2048u, r = 256u, M = 2048u;
    const uint32_t b_d = D / 64u, b_r = r / 64u;
    auto xf = rand_normal(rng, D, 0.25f);
    std::vector<Q4G64Block> U_q4(static_cast<size_t>(r) * b_d);
    std::vector<Q4G64Block> V_q4(static_cast<size_t>(V) * b_r);
    std::vector<Q4G64Block> W_q4(static_cast<size_t>(V) * b_d);
    auto Wf = rand_normal(rng, static_cast<size_t>(V) * D, 0.1f);
    quantize_q4_g64(Wf.data(), Wf.size(), W_q4.data());
    auto Uf = rand_normal(rng, static_cast<size_t>(r) * D, 0.1f);
    quantize_q4_g64(Uf.data(), Uf.size(), U_q4.data());
    auto Vf = rand_normal(rng, static_cast<size_t>(V) * r, 0.1f);
    quantize_q4_g64(Vf.data(), Vf.size(), V_q4.data());
    Exp010TernaryMatrix T_mat = quantize_exp010_ternary(Wf.data(), V, D);

    std::vector<uint32_t> shortlist(M);
    for (uint32_t i = 0; i < M; ++i) shortlist[i] = i * 4u;

    id<MTLBuffer> bX  = [device newBufferWithBytes:xf.data() length:xf.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bU  = [device newBufferWithBytes:U_q4.data() length:U_q4.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bV  = [device newBufferWithBytes:V_q4.data() length:V_q4.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bW  = [device newBufferWithBytes:W_q4.data() length:W_q4.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTp = [device newBufferWithBytes:T_mat.packed_trits.data() length:T_mat.packed_trits.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTs = [device newBufferWithBytes:T_mat.scales.data() length:T_mat.scales.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSl = [device newBufferWithBytes:shortlist.data() length:shortlist.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bH  = [device newBufferWithLength:r * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bZ  = [device newBufferWithLength:V * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bS2 = [device newBufferWithLength:M * 4 options:MTLResourceStorageModeShared];

    LmHeadQ4Params pu{r, D, b_d, 0u}, pv{V, r, b_r, 0u};
    LmHeadTernaryParams pt{V, D, T_mat.k_pad, T_mat.groups_per_row};
    LmHeadStage2Params ps2{M, D, b_d, 0u};

    TimingPair t_10a = benchmark_dispatches_timed(queue, 5, 100, ^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pso10aU];
        [e setBuffer:bU offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
        [e setBuffer:bH offset:0 atIndex:2]; [e setBytes:&pu length:sizeof(pu) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((r + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:pso10aV];
        [e setBuffer:bV offset:0 atIndex:0]; [e setBuffer:bH offset:0 atIndex:1];
        [e setBuffer:bZ offset:0 atIndex:2]; [e setBytes:&pv length:sizeof(pv) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((V + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:psoStage2];
        [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
        [e setBuffer:bSl offset:0 atIndex:2]; [e setBuffer:bS2 offset:0 atIndex:3];
        [e setBytes:&ps2 length:sizeof(ps2) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });

    TimingPair t_10b = benchmark_dispatches_timed(queue, 5, 100, ^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pso10b];
        [e setBuffer:bTp offset:0 atIndex:0]; [e setBuffer:bTs offset:0 atIndex:1];
        [e setBuffer:bX  offset:0 atIndex:2]; [e setBuffer:bZ  offset:0 atIndex:3];
        [e setBytes:&pt length:sizeof(pt) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((V + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:psoStage2];
        [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
        [e setBuffer:bSl offset:0 atIndex:2]; [e setBuffer:bS2 offset:0 atIndex:3];
        [e setBytes:&ps2 length:sizeof(ps2) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });

    const LmHeadByteSummary bs = compute_lm_head_byte_summary(V, D, M, r);
    const double eff_10a = t_10a.effective_us();
    const double eff_10b = t_10b.effective_us();
    const double gbs_10a = (eff_10a > 0.0) ? ((static_cast<double>(bs.v10a_total_bytes) / 1e9) / (eff_10a * 1e-6)) : 0.0;
    const double gbs_10b = (eff_10b > 0.0) ? ((static_cast<double>(bs.v10b_total_bytes) / 1e9) / (eff_10b * 1e-6)) : 0.0;
    if (emit_text) {
        std::printf("M1_CI_AB|hook=lm_head_gate|variant=c10a_svd_q4|V=%u|bytes=%llu|us=%.2f|svd_gate_min=0.85\n",
                    V, static_cast<unsigned long long>(bs.v10a_total_bytes), eff_10a);
        std::printf("M1_CI_AB|hook=lm_head_gate|variant=c10b_ternary_exp010|V=%u|bytes=%llu|us=%.2f|svd_gate_min=none\n",
                    V, static_cast<unsigned long long>(bs.v10b_total_bytes), eff_10b);
    }
    return {
        {"lm_head_gate", "c10a_svd_q4",         "V", std::to_string(V), bs.v10a_total_bytes, t_10a.gpu_us, t_10a.wall_us, eff_10a, gbs_10a, "0.85"},
        {"lm_head_gate", "c10b_ternary_exp010", "V", std::to_string(V), bs.v10b_total_bytes, t_10b.gpu_us, t_10b.wall_us, eff_10b, gbs_10b, "none"}
    };
}

void print_ab_json(const std::string& device_name, const std::vector<AbEntry>& entries) {
    std::printf("{\n  \"status\": \"MEASURED_METAL\",\n  \"device\": \"%s\",\n  \"results\": [\n",
                json_escape(device_name).c_str());
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        std::printf("    {\"hook\": \"%s\", \"variant\": \"%s\", \"%s\": \"%s\", "
                    "\"bytes\": %llu, \"gpu_us\": %.3f, \"wall_us\": %.3f, \"us\": %.3f, \"gbs\": %.3f",
                    json_escape(e.hook).c_str(), json_escape(e.variant).c_str(),
                    json_escape(e.extra_key).c_str(), json_escape(e.extra_val).c_str(),
                    static_cast<unsigned long long>(e.bytes), e.gpu_us, e.wall_us, e.us, e.gbs);
        if (!e.svd_gate_min.empty()) {
            std::printf(", \"svd_gate_min\": \"%s\"", json_escape(e.svd_gate_min).c_str());
        }
        if (e.has_verification) {
            std::printf(", \"working_set_mb\": %.2f, \"slots\": %u, \"timing_source\": \"%s\"",
                        e.working_set_mb, e.slots, json_escape(e.timing_source).c_str());
            if (std::isfinite(e.max_abs)) {
                std::printf(", \"max_abs\": %.6e", e.max_abs);
            } else {
                std::printf(", \"max_abs\": null");
            }
            if (std::isfinite(e.rel_l2)) {
                std::printf(", \"rel_l2\": %.6e", e.rel_l2);
            } else {
                std::printf(", \"rel_l2\": null");
            }
            std::printf(", \"rows_checked\": %u, \"rows_total\": %u, \"verified\": %s",
                        e.rows_checked, e.rows_total, e.verified ? "true" : "false");
        }
        std::printf("}%s\n", (i + 1u < entries.size()) ? "," : "");
    }
    std::printf("  ]\n}\n");
}

// =============================================================================
// Single-Command-Buffer Fused 1-Layer Decode + LM Head Harness (--bench-layer)
//   Wires all 7 .metal shaders into ONE zero-CPU-sync MTLCommandBuffer per step:
//     1. Pre-attention rmsnorm_f16_f32
//     2. #9/#11 Absorbed Quantized-Latent MLA (q_proj -> mla_absorb_q_f16 ->
//        mla_latent_decode_{q4|mxfp4|q8} or #9 fp16 split -> reduce ->
//        mla_project_v_f16 -> o_proj)
//     3. Post-attention rmsnorm_f16_f32 + residual
//     4. #5 Clamped Adaptive Top-K MoE (zero-CPU-sync active_k_ptr, shared
//        expert + routed gate_up_silu + down_proj + moe_weighted_reduce_f16)
//     5. Final rmsnorm_f16_f32 + #10a / #10b / Q4 LM head
//   Records MTLSharedEvent signal per step and GPUStartTime/GPUEndTime timestamps.
// =============================================================================
struct BenchLayerConfig {
    uint32_t ctx = 4096u;
    std::string kv_fmt = "q4";   // fp16 | q8 | q4 | mxfp4
    std::string lm_mode = "10a"; // 10a | 10b | q4
    uint32_t active_k = 3u;      // 1..6
    int iters = 20;
    int warmup = 5;
    bool json = false;
};

int run_bench_layer(id<MTLDevice> device, id<MTLCommandQueue> queue, const BenchLayerConfig& cfg) {
    // Validate flags
    if (cfg.kv_fmt != "fp16" && cfg.kv_fmt != "q8" && cfg.kv_fmt != "q4" && cfg.kv_fmt != "mxfp4") {
        std::fprintf(stderr, "ERROR: --kv-fmt must be one of fp16|q8|q4|mxfp4 (got '%s')\n", cfg.kv_fmt.c_str());
        return 1;
    }
    if (cfg.lm_mode != "10a" && cfg.lm_mode != "10b" && cfg.lm_mode != "q4") {
        std::fprintf(stderr, "ERROR: --lm-mode must be one of 10a|10b|q4 (got '%s')\n", cfg.lm_mode.c_str());
        return 1;
    }
    const uint32_t active_k = std::max(1u, std::min(6u, cfg.active_k));
    const uint32_t T = std::max(1u, cfg.ctx);

    // Compile all 7 Apple7 Metal shader libraries
    id<MTLLibrary> libQ4    = compile_library(device, "q4_gemv_apple7.metal");
    id<MTLLibrary> libOps   = compile_library(device, "decode_ops_apple7.metal");
    id<MTLLibrary> libMla9  = compile_library(device, "mla_absorbed_apple7.metal");
    id<MTLLibrary> libMla11 = compile_library(device, "mla_quant_latent_apple7.metal");
    id<MTLLibrary> libLm    = compile_library(device, "two_stage_lm_head_apple7.metal");
    // Also verify ternary & mxfp4 libraries compile cleanly in the fused harness
    id<MTLLibrary> libTern  = compile_library(device, "ternary_gemv_apple7.metal");
    id<MTLLibrary> libMx    = compile_library(device, "mxfp4_gemv_apple7.metal");
    (void)libTern; (void)libMx;

    id<MTLComputePipelineState> psoRms        = make_pipeline(device, libOps,   "rmsnorm_f16_f32");
    id<MTLComputePipelineState> psoSilu       = make_pipeline(device, libOps,   "silu_mul_f16");
    id<MTLComputePipelineState> psoMoeReduce  = make_pipeline(device, libOps,   "moe_weighted_reduce_f16");
    id<MTLComputePipelineState> psoGemvQ4     = make_pipeline(device, libQ4,    "q4_g64_gemv_f16");
    id<MTLComputePipelineState> psoMoeGateUp  = make_pipeline(device, libQ4,    "q4_g64_moe_gate_up_silu_f16");
    id<MTLComputePipelineState> psoMoeDown    = make_pipeline(device, libQ4,    "q4_g64_moe_gemv_id_f16");
    id<MTLComputePipelineState> psoMlaAbsorb  = make_pipeline(device, libMla9,  "mla_absorb_q_f16");
    id<MTLComputePipelineState> psoMlaProjV   = make_pipeline(device, libMla9,  "mla_project_v_f16");
    id<MTLComputePipelineState> psoMla9Split  = make_pipeline(device, libMla9,  "mla_latent_attn_split_f16");
    id<MTLComputePipelineState> psoMla9Red    = make_pipeline(device, libMla9,  "mla_latent_attn_reduce_f16");
    id<MTLComputePipelineState> psoMla11Q4    = make_pipeline(device, libMla11, "mla_latent_decode_q4g64_apple7");
    id<MTLComputePipelineState> psoMla11Mx    = make_pipeline(device, libMla11, "mla_latent_decode_mxfp4g32_apple7");
    id<MTLComputePipelineState> psoMla11Q8    = make_pipeline(device, libMla11, "mla_latent_decode_q8g64_apple7");
    id<MTLComputePipelineState> psoMla11Red   = make_pipeline(device, libMla11, "mla_latent_split_reduce_apple7");
    id<MTLComputePipelineState> pso10aU       = make_pipeline(device, libLm,    "lm_head_10a_stage1_u_q4g64");
    id<MTLComputePipelineState> pso10aV       = make_pipeline(device, libLm,    "lm_head_10a_stage1_v_q4g64");
    id<MTLComputePipelineState> pso10b        = make_pipeline(device, libLm,    "lm_head_10b_stage1_ternary_exp010");
    id<MTLComputePipelineState> psoTopK       = make_pipeline(device, libLm,    "lm_head_coarse_tile_topk_pass1");
    id<MTLComputePipelineState> psoStage2     = make_pipeline(device, libLm,    "lm_head_stage2_q4g64_indexed");

    // DeepSeek-V2-Lite 16B-A2.4B single-layer + LM head dimensions
    const uint32_t D = 2048u, H = 16u, dc = 512u, dr = 64u, dn = 128u, dv = 128u;
    const uint32_t sh_inter = 2816u, moe_inter = 1408u, max_k = 6u, E_buf = 8u;
    const uint32_t S = 16u;
    const uint32_t V = 102400u, lm_r = 256u, lm_M = 2048u, tile_k = 32u;
    const uint32_t num_tiles = (V + 1023u) / 1024u;
    const uint32_t nb_d = D / 64u, nb_sh = sh_inter / 64u, nb_moe = moe_inter / 64u, nb_r = lm_r / 64u;

    // Allocate & initialize activations + norms
    std::vector<uint16_t> ones_h(D, f32_to_f16(1.0f));
    std::vector<uint16_t> x_init(D, f32_to_f16(0.125f));
    std::vector<float> x_lm_init(D, 0.125f);
    id<MTLBuffer> bX        = [device newBufferWithBytes:x_init.data()    length:D * 2        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bNorm1    = [device newBufferWithLength:D * 2                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bNorm2    = [device newBufferWithLength:D * 2                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bNorm3    = [device newBufferWithLength:D * 2                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bRmsW     = [device newBufferWithBytes:ones_h.data()    length:D * 2        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bXLm      = [device newBufferWithBytes:x_lm_init.data() length:D * 4        options:MTLResourceStorageModeShared];

    // Attention weights (Q4_G64 for q_proj & o_proj; FP16 W_UK/W_UV)
    std::vector<Q4G64Block> w_q(static_cast<size_t>(D) * nb_d);
    std::vector<Q4G64Block> w_o(static_cast<size_t>(D) * nb_d);
    fill_q4_blocks_fast(w_q, 101u);
    fill_q4_blocks_fast(w_o, 102u);
    std::vector<uint16_t> w_uk(static_cast<size_t>(H) * dn * dc, f32_to_f16(0.02f));
    std::vector<uint16_t> w_uv(static_cast<size_t>(H) * dv * dc, f32_to_f16(0.02f));

    id<MTLBuffer> bWq       = [device newBufferWithBytes:w_q.data()  length:w_q.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bWo       = [device newBufferWithBytes:w_o.data()  length:w_o.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bWuk      = [device newBufferWithBytes:w_uk.data() length:w_uk.size() * 2                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bWuv      = [device newBufferWithBytes:w_uv.data() length:w_uv.size() * 2                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQn       = [device newBufferWithLength:static_cast<size_t>(H) * dn * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQa       = [device newBufferWithLength:static_cast<size_t>(H) * dc * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQr       = [device newBufferWithLength:static_cast<size_t>(H) * dr * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPm       = [device newBufferWithLength:static_cast<size_t>(S) * H * 4  options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPl       = [device newBufferWithLength:static_cast<size_t>(S) * H * 4  options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPo       = [device newBufferWithLength:static_cast<size_t>(S) * H * dc * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOl       = [device newBufferWithLength:static_cast<size_t>(H) * dc * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bAttnV    = [device newBufferWithLength:static_cast<size_t>(H) * dv * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bAttnOut  = [device newBufferWithLength:D * 2                           options:MTLResourceStorageModeShared];

    // KV Cache buffer (format selected by --kv-fmt; k_pe strictly FP16)
    std::vector<uint16_t> kpe_h(static_cast<size_t>(T) * dr, f32_to_f16(0.05f));
    id<MTLBuffer> bKpe = [device newBufferWithBytes:kpe_h.data() length:kpe_h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCkv = nil;
    uint64_t kv_bytes_per_layer = 0u;
    if (cfg.kv_fmt == "q4") {
        std::vector<Q4G64Block> ckv(static_cast<size_t>(T) * (dc / 64u));
        fill_q4_blocks_fast(ckv, 201u);
        bCkv = [device newBufferWithBytes:ckv.data() length:ckv.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
        kv_bytes_per_layer = static_cast<uint64_t>(T) * 416ull;
    } else if (cfg.kv_fmt == "mxfp4") {
        std::vector<Mxfp4Block32> ckv(static_cast<size_t>(T) * (dc / 32u));
        fill_mxfp4_blocks_fast(ckv, 202u);
        bCkv = [device newBufferWithBytes:ckv.data() length:ckv.size() * sizeof(Mxfp4Block32) options:MTLResourceStorageModeShared];
        kv_bytes_per_layer = static_cast<uint64_t>(T) * 400ull;
    } else if (cfg.kv_fmt == "q8") {
        std::vector<Q8G64Block> ckv(static_cast<size_t>(T) * (dc / 64u));
        fill_q8_g64_blocks_fast(ckv, 203u);
        bCkv = [device newBufferWithBytes:ckv.data() length:ckv.size() * sizeof(Q8G64Block) options:MTLResourceStorageModeShared];
        kv_bytes_per_layer = static_cast<uint64_t>(T) * 672ull;
    } else {
        std::vector<uint16_t> ckv(static_cast<size_t>(T) * dc, f32_to_f16(0.05f));
        bCkv = [device newBufferWithBytes:ckv.data() length:ckv.size() * 2 options:MTLResourceStorageModeShared];
        kv_bytes_per_layer = static_cast<uint64_t>(T) * 1152ull;
    }

    // Shared + Routed MoE weights (Q4_G64)
    std::vector<Q4G64Block> sh_g(static_cast<size_t>(sh_inter) * nb_d);
    std::vector<Q4G64Block> sh_u(static_cast<size_t>(sh_inter) * nb_d);
    std::vector<Q4G64Block> sh_d(static_cast<size_t>(D) * nb_sh);
    fill_q4_blocks_fast(sh_g, 301u); fill_q4_blocks_fast(sh_u, 302u); fill_q4_blocks_fast(sh_d, 303u);
    std::vector<Q4G64Block> moe_g(static_cast<size_t>(E_buf) * moe_inter * nb_d);
    std::vector<Q4G64Block> moe_u(static_cast<size_t>(E_buf) * moe_inter * nb_d);
    std::vector<Q4G64Block> moe_d(static_cast<size_t>(E_buf) * D * nb_moe);
    fill_q4_blocks_fast(moe_g, 401u); fill_q4_blocks_fast(moe_u, 402u); fill_q4_blocks_fast(moe_d, 403u);

    uint32_t expert_ids[6] = {0u, 1u, 2u, 3u, 4u, 5u};
    float expert_wts[6] = {0.35f, 0.25f, 0.15f, 0.10f, 0.08f, 0.07f};
    uint32_t active_k_val = active_k;

    id<MTLBuffer> bShG   = [device newBufferWithBytes:sh_g.data()  length:sh_g.size()  * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bShU   = [device newBufferWithBytes:sh_u.data()  length:sh_u.size()  * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bShD   = [device newBufferWithBytes:sh_d.data()  length:sh_d.size()  * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMoeG  = [device newBufferWithBytes:moe_g.data() length:moe_g.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMoeU  = [device newBufferWithBytes:moe_u.data() length:moe_u.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMoeD  = [device newBufferWithBytes:moe_d.data() length:moe_d.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bIds   = [device newBufferWithBytes:expert_ids   length:sizeof(expert_ids)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bWts   = [device newBufferWithBytes:expert_wts   length:sizeof(expert_wts)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bAk    = [device newBufferWithBytes:&active_k_val length:sizeof(uint32_t)   options:MTLResourceStorageModeShared];

    id<MTLBuffer> bShGateBuf = [device newBufferWithLength:sh_inter * 2                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> bShUpBuf   = [device newBufferWithLength:sh_inter * 2                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> bShActBuf  = [device newBufferWithLength:sh_inter * 2                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> bShOut     = [device newBufferWithLength:D * 2                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMoeH      = [device newBufferWithLength:static_cast<size_t>(max_k) * moe_inter * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMoeDn     = [device newBufferWithLength:static_cast<size_t>(max_k) * D * 2         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMoeOut    = [device newBufferWithLength:D * 2                           options:MTLResourceStorageModeShared];

    // LM Head buffers (#10a / #10b / dense Q4)
    std::vector<Q4G64Block> lm_w_q4(static_cast<size_t>(V) * nb_d);
    fill_q4_blocks_fast(lm_w_q4, 501u);
    id<MTLBuffer> bLmW = [device newBufferWithBytes:lm_w_q4.data() length:lm_w_q4.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bLmU = nil, bLmV = nil, bLmTp = nil, bLmTs = nil;
    id<MTLBuffer> bLmH = [device newBufferWithLength:lm_r * 4                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bLmZ = [device newBufferWithLength:static_cast<size_t>(V) * 4            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCandVals = [device newBufferWithLength:static_cast<size_t>(num_tiles) * tile_k * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCandIds  = [device newBufferWithLength:static_cast<size_t>(num_tiles) * tile_k * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bLmS2     = [device newBufferWithLength:static_cast<size_t>(lm_M) * 4    options:MTLResourceStorageModeShared];
    id<MTLBuffer> bLmDenseY = [device newBufferWithLength:static_cast<size_t>(V) * 2       options:MTLResourceStorageModeShared];

    const uint32_t k_pad = ((D + 159u) / 160u) * 160u;
    const uint32_t groups_per_row = k_pad / 160u;
    if (cfg.lm_mode == "10a") {
        std::vector<Q4G64Block> lm_u(static_cast<size_t>(lm_r) * nb_d);
        std::vector<Q4G64Block> lm_v(static_cast<size_t>(V) * nb_r);
        fill_q4_blocks_fast(lm_u, 502u); fill_q4_blocks_fast(lm_v, 503u);
        bLmU = [device newBufferWithBytes:lm_u.data() length:lm_u.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
        bLmV = [device newBufferWithBytes:lm_v.data() length:lm_v.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
    } else if (cfg.lm_mode == "10b") {
        std::vector<uint8_t> tp(static_cast<size_t>(V) * (k_pad / 5u), 121u);
        std::vector<uint16_t> ts(static_cast<size_t>(V) * groups_per_row, f32_to_f16(0.05f));
        bLmTp = [device newBufferWithBytes:tp.data() length:tp.size()     options:MTLResourceStorageModeShared];
        bLmTs = [device newBufferWithBytes:ts.data() length:ts.size() * 2 options:MTLResourceStorageModeShared];
    }

    // Kernel parameter structs
    RmsNormParams rms_no_res{D, 1e-6f, 0u, 0u};
    RmsNormParams rms_with_res{D, 1e-6f, 1u, 0u};
    GemvParams gp_d_d{D, D, nb_d, 0u};
    GemvParams gp_sh_up{sh_inter, D, nb_d, 0u};
    GemvParams gp_sh_dn{D, sh_inter, nb_sh, 0u};
    GemvParams gp_lm_dense{V, D, nb_d, 0u};
    MlaParams mla_p{H, dc, dr, dn, dv, T, T, S, 1.0f / std::sqrt(192.0f), 0u, 0u, 0u};
    MLALatentQuantParams mla11_p{T, S, 1.0f / std::sqrt(192.0f), 0u};
    MoeGemvParams moe_gu_p{moe_inter, D, nb_d, max_k, 0u, 0u, 0u, 0u};
    MoeGemvParams moe_dn_p{D, moe_inter, nb_moe, max_k, 1u, 0u, 0u, 0u};
    MoeReduceParams moe_red_p{D, max_k, 1u, 0u};
    LmHeadQ4Params lm_pu{lm_r, D, nb_d, 0u};
    LmHeadQ4Params lm_pv{V, lm_r, nb_r, 0u};
    LmHeadTernaryParams lm_pt{V, D, k_pad, groups_per_row};
    LmHeadTopKTileParams lm_tk{V, tile_k, 0u, 0u};
    LmHeadStage2Params lm_ps2{lm_M, D, nb_d, 0u};

    // Exact byte accounting for 1 layer + LM head
    const uint64_t attn_weight_bytes = 2ull * static_cast<uint64_t>(D) * nb_d * sizeof(Q4G64Block)
                                     + 2ull * static_cast<uint64_t>(H) * dn * dc * 2ull;
    const uint64_t sh_weight_bytes   = (2ull * sh_inter * nb_d + static_cast<uint64_t>(D) * nb_sh) * sizeof(Q4G64Block);
    const uint64_t moe_weight_bytes  = static_cast<uint64_t>(active_k) *
                                       (2ull * moe_inter * nb_d + static_cast<uint64_t>(D) * nb_moe) * sizeof(Q4G64Block);
    const uint64_t layer_bytes       = attn_weight_bytes + kv_bytes_per_layer + sh_weight_bytes + moe_weight_bytes;
    const LmHeadByteSummary lm_bs    = compute_lm_head_byte_summary(V, D, lm_M, lm_r);
    const uint64_t lm_bytes          = (cfg.lm_mode == "10a") ? lm_bs.v10a_total_bytes
                                     : (cfg.lm_mode == "10b") ? lm_bs.v10b_total_bytes
                                     : (static_cast<uint64_t>(V) * nb_d * sizeof(Q4G64Block));
    const uint64_t bytes_per_step    = layer_bytes + lm_bytes;

    uint32_t dispatches_per_cb = 0u;
    auto encode_step = [&](id<MTLComputeCommandEncoder> e) {
        uint32_t dc_cnt = 0u;
        // 1. Pre-attention RMSNorm
        [e setComputePipelineState:psoRms];
        [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
        [e setBuffer:bRmsW offset:0 atIndex:2]; [e setBuffer:bNorm1 offset:0 atIndex:3];
        [e setBytes:&rms_no_res length:sizeof(rms_no_res) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++dc_cnt;

        // 2. #9/#11 Absorbed Quantized-Latent MLA
        [e setComputePipelineState:psoGemvQ4];
        [e setBuffer:bWq offset:0 atIndex:0]; [e setBuffer:bNorm1 offset:0 atIndex:1];
        [e setBuffer:bQn offset:0 atIndex:2]; [e setBytes:&gp_d_d length:sizeof(gp_d_d) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((D + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ++dc_cnt;

        [e setComputePipelineState:psoMlaAbsorb];
        [e setBuffer:bQn offset:0 atIndex:0]; [e setBuffer:bWuk offset:0 atIndex:1];
        [e setBuffer:bQa offset:0 atIndex:2]; [e setBytes:&mla_p length:sizeof(mla_p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((dc + 3u) / 4u, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++dc_cnt;

        if (cfg.kv_fmt == "fp16") {
            [e setComputePipelineState:psoMla9Split];
            [e setBuffer:bQa offset:0 atIndex:0];  [e setBuffer:bQr offset:0 atIndex:1];
            [e setBuffer:bCkv offset:0 atIndex:2]; [e setBuffer:bKpe offset:0 atIndex:3];
            [e setBuffer:bPm offset:0 atIndex:4];  [e setBuffer:bPl offset:0 atIndex:5];
            [e setBuffer:bPo offset:0 atIndex:6];  [e setBytes:&mla_p length:sizeof(mla_p) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(H, S, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;

            [e setComputePipelineState:psoMla9Red];
            [e setBuffer:bPm offset:0 atIndex:0]; [e setBuffer:bPl offset:0 atIndex:1];
            [e setBuffer:bPo offset:0 atIndex:2]; [e setBuffer:bOl offset:0 atIndex:3];
            [e setBytes:&mla_p length:sizeof(mla_p) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;
        } else {
            id<MTLComputePipelineState> psoSplit = (cfg.kv_fmt == "q4") ? psoMla11Q4
                                                 : (cfg.kv_fmt == "mxfp4") ? psoMla11Mx : psoMla11Q8;
            [e setComputePipelineState:psoSplit];
            [e setBuffer:bQa offset:0 atIndex:0];  [e setBuffer:bQr offset:0 atIndex:1];
            [e setBuffer:bCkv offset:0 atIndex:2]; [e setBuffer:bKpe offset:0 atIndex:3];
            [e setBuffer:bPm offset:0 atIndex:4];  [e setBuffer:bPl offset:0 atIndex:5];
            [e setBuffer:bPo offset:0 atIndex:6];  [e setBytes:&mla11_p length:sizeof(mla11_p) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            ++dc_cnt;

            [e setComputePipelineState:psoMla11Red];
            [e setBuffer:bPm offset:0 atIndex:0]; [e setBuffer:bPl offset:0 atIndex:1];
            [e setBuffer:bPo offset:0 atIndex:2]; [e setBuffer:bOl offset:0 atIndex:3];
            [e setBytes:&mla11_p length:sizeof(mla11_p) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            ++dc_cnt;
        }

        [e setComputePipelineState:psoMlaProjV];
        [e setBuffer:bOl offset:0 atIndex:0];    [e setBuffer:bWuv offset:0 atIndex:1];
        [e setBuffer:bAttnV offset:0 atIndex:2]; [e setBytes:&mla_p length:sizeof(mla_p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((dv + 3u) / 4u, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++dc_cnt;

        [e setComputePipelineState:psoGemvQ4];
        [e setBuffer:bWo offset:0 atIndex:0];      [e setBuffer:bAttnV offset:0 atIndex:1];
        [e setBuffer:bAttnOut offset:0 atIndex:2]; [e setBytes:&gp_d_d length:sizeof(gp_d_d) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((D + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ++dc_cnt;

        // 3. Post-attention RMSNorm + Residual
        [e setComputePipelineState:psoRms];
        [e setBuffer:bX offset:0 atIndex:0];     [e setBuffer:bAttnOut offset:0 atIndex:1];
        [e setBuffer:bRmsW offset:0 atIndex:2];  [e setBuffer:bNorm2 offset:0 atIndex:3];
        [e setBytes:&rms_with_res length:sizeof(rms_with_res) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++dc_cnt;

        // 4. #5 Clamped Adaptive Top-K MoE (Shared Expert + Routed Experts)
        [e setComputePipelineState:psoGemvQ4];
        [e setBuffer:bShG offset:0 atIndex:0];       [e setBuffer:bNorm2 offset:0 atIndex:1];
        [e setBuffer:bShGateBuf offset:0 atIndex:2]; [e setBytes:&gp_sh_up length:sizeof(gp_sh_up) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((sh_inter + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ++dc_cnt;

        [e setComputePipelineState:psoGemvQ4];
        [e setBuffer:bShU offset:0 atIndex:0];     [e setBuffer:bNorm2 offset:0 atIndex:1];
        [e setBuffer:bShUpBuf offset:0 atIndex:2]; [e setBytes:&gp_sh_up length:sizeof(gp_sh_up) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((sh_inter + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ++dc_cnt;

        [e setComputePipelineState:psoSilu];
        [e setBuffer:bShGateBuf offset:0 atIndex:0]; [e setBuffer:bShUpBuf offset:0 atIndex:1];
        [e setBuffer:bShActBuf offset:0 atIndex:2];  [e setBytes:&sh_inter length:sizeof(sh_inter) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((sh_inter + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++dc_cnt;

        [e setComputePipelineState:psoGemvQ4];
        [e setBuffer:bShD offset:0 atIndex:0];   [e setBuffer:bShActBuf offset:0 atIndex:1];
        [e setBuffer:bShOut offset:0 atIndex:2]; [e setBytes:&gp_sh_dn length:sizeof(gp_sh_dn) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((D + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ++dc_cnt;

        [e setComputePipelineState:psoMoeGateUp];
        [e setBuffer:bMoeG offset:0 atIndex:0]; [e setBuffer:bMoeU offset:0 atIndex:1];
        [e setBuffer:bNorm2 offset:0 atIndex:2]; [e setBuffer:bIds offset:0 atIndex:3];
        [e setBuffer:bMoeH offset:0 atIndex:4]; [e setBytes:&moe_gu_p length:sizeof(moe_gu_p) atIndex:5];
        [e setBuffer:bAk offset:0 atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((moe_inter + 15u) / 16u, max_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ++dc_cnt;

        [e setComputePipelineState:psoMoeDown];
        [e setBuffer:bMoeD offset:0 atIndex:0]; [e setBuffer:bMoeH offset:0 atIndex:1];
        [e setBuffer:bIds offset:0 atIndex:2];  [e setBuffer:bWts offset:0 atIndex:3];
        [e setBuffer:bMoeDn offset:0 atIndex:4]; [e setBytes:&moe_dn_p length:sizeof(moe_dn_p) atIndex:5];
        [e setBuffer:bAk offset:0 atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((D + 15u) / 16u, max_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ++dc_cnt;

        [e setComputePipelineState:psoMoeReduce];
        [e setBuffer:bMoeDn offset:0 atIndex:0]; [e setBuffer:bWts offset:0 atIndex:1];
        [e setBuffer:bShOut offset:0 atIndex:2]; [e setBuffer:bMoeOut offset:0 atIndex:3];
        [e setBytes:&moe_red_p length:sizeof(moe_red_p) atIndex:4];
        [e setBuffer:bAk offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++dc_cnt;

        // 5. Final RMSNorm + Residual + LM Head (#10a / #10b / Q4)
        [e setComputePipelineState:psoRms];
        [e setBuffer:bX offset:0 atIndex:0];      [e setBuffer:bMoeOut offset:0 atIndex:1];
        [e setBuffer:bRmsW offset:0 atIndex:2];   [e setBuffer:bNorm3 offset:0 atIndex:3];
        [e setBytes:&rms_with_res length:sizeof(rms_with_res) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++dc_cnt;

        if (cfg.lm_mode == "10a") {
            [e setComputePipelineState:pso10aU];
            [e setBuffer:bLmU offset:0 atIndex:0]; [e setBuffer:bXLm offset:0 atIndex:1];
            [e setBuffer:bLmH offset:0 atIndex:2]; [e setBytes:&lm_pu length:sizeof(lm_pu) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((lm_r + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;

            [e setComputePipelineState:pso10aV];
            [e setBuffer:bLmV offset:0 atIndex:0]; [e setBuffer:bLmH offset:0 atIndex:1];
            [e setBuffer:bLmZ offset:0 atIndex:2]; [e setBytes:&lm_pv length:sizeof(lm_pv) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((V + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;

            [e setComputePipelineState:psoTopK];
            [e setBuffer:bLmZ offset:0 atIndex:0];      [e setBuffer:bCandVals offset:0 atIndex:1];
            [e setBuffer:bCandIds offset:0 atIndex:2];  [e setBytes:&lm_tk length:sizeof(lm_tk) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;

            [e setComputePipelineState:psoStage2];
            [e setBuffer:bLmW offset:0 atIndex:0];     [e setBuffer:bXLm offset:0 atIndex:1];
            [e setBuffer:bCandIds offset:0 atIndex:2]; [e setBuffer:bLmS2 offset:0 atIndex:3];
            [e setBytes:&lm_ps2 length:sizeof(lm_ps2) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((lm_M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;
        } else if (cfg.lm_mode == "10b") {
            [e setComputePipelineState:pso10b];
            [e setBuffer:bLmTp offset:0 atIndex:0]; [e setBuffer:bLmTs offset:0 atIndex:1];
            [e setBuffer:bXLm offset:0 atIndex:2];  [e setBuffer:bLmZ offset:0 atIndex:3];
            [e setBytes:&lm_pt length:sizeof(lm_pt) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((V + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;

            [e setComputePipelineState:psoTopK];
            [e setBuffer:bLmZ offset:0 atIndex:0];      [e setBuffer:bCandVals offset:0 atIndex:1];
            [e setBuffer:bCandIds offset:0 atIndex:2];  [e setBytes:&lm_tk length:sizeof(lm_tk) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;

            [e setComputePipelineState:psoStage2];
            [e setBuffer:bLmW offset:0 atIndex:0];     [e setBuffer:bXLm offset:0 atIndex:1];
            [e setBuffer:bCandIds offset:0 atIndex:2]; [e setBuffer:bLmS2 offset:0 atIndex:3];
            [e setBytes:&lm_ps2 length:sizeof(lm_ps2) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((lm_M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++dc_cnt;
        } else {
            [e setComputePipelineState:psoGemvQ4];
            [e setBuffer:bLmW offset:0 atIndex:0];      [e setBuffer:bNorm3 offset:0 atIndex:1];
            [e setBuffer:bLmDenseY offset:0 atIndex:2]; [e setBytes:&gp_lm_dense length:sizeof(gp_lm_dense) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((V + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            ++dc_cnt;
        }
        dispatches_per_cb = dc_cnt;
    };

    id<MTLSharedEvent> stepEvent = [device newSharedEvent];
    uint64_t eventVal = 0u;

    for (int w = 0; w < cfg.warmup; ++w) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_step(enc);
            [enc endEncoding];
            [cb encodeSignalEvent:stepEvent value:++eventVal];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    std::vector<double> gpu_samples;
    std::vector<double> wall_samples;
    gpu_samples.reserve(static_cast<size_t>(cfg.iters));
    wall_samples.reserve(static_cast<size_t>(cfg.iters));

    for (int it = 0; it < cfg.iters; ++it) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (it > 0) {
                [cb encodeWaitForEvent:stepEvent value:eventVal];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_step(enc);
            [enc endEncoding];
            [cb encodeSignalEvent:stepEvent value:++eventVal];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();

            const double w_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            wall_samples.push_back(w_us);
            const double gs = cb.GPUStartTime;
            const double ge = cb.GPUEndTime;
            gpu_samples.push_back((gs > 0.0 && ge > gs) ? ((ge - gs) * 1e6) : 0.0);
        }
    }

    const double gpu_us_med  = compute_median(gpu_samples);
    const double wall_us_med = compute_median(wall_samples);
    const double eff_us      = (gpu_us_med > 0.0) ? gpu_us_med : wall_us_med;
    const double eff_gbs     = (eff_us > 0.0) ? ((static_cast<double>(bytes_per_step) / 1e9) / (eff_us * 1e-6)) : 0.0;
    const uint64_t full_27l_bytes = 27ull * layer_bytes + lm_bytes;
    const double projected_27l_tok_s = (eff_gbs > 0.0)
        ? ((eff_gbs * 1e9) / static_cast<double>(full_27l_bytes))
        : 0.0;
    const std::string dev_name([[device name] UTF8String]);

    if (cfg.json) {
        std::printf("{\n"
                    "  \"status\": \"MEASURED_METAL\",\n"
                    "  \"device\": \"%s\",\n"
                    "  \"ctx\": %u,\n"
                    "  \"kv_fmt\": \"%s\",\n"
                    "  \"lm_mode\": \"%s\",\n"
                    "  \"active_k\": %u,\n"
                    "  \"dispatches_per_cb\": %u,\n"
                    "  \"bytes_per_step\": %llu,\n"
                    "  \"gpu_us_median\": %.3f,\n"
                    "  \"wall_us_median\": %.3f,\n"
                    "  \"effective_gbs\": %.3f,\n"
                    "  \"projected_27l_tok_s\": %.3f\n"
                    "}\n",
                    json_escape(dev_name).c_str(), T, cfg.kv_fmt.c_str(), cfg.lm_mode.c_str(),
                    active_k, dispatches_per_cb, static_cast<unsigned long long>(bytes_per_step),
                    gpu_us_med, wall_us_med, eff_gbs, projected_27l_tok_s);
    } else {
        std::printf("M1_BENCH_LAYER|device=%s|ctx=%u|kv_fmt=%s|lm_mode=%s|active_k=%u|dispatches=%u|"
                    "bytes=%llu|gpu_us=%.2f|wall_us=%.2f|gbs=%.2f|proj_27l_tok_s=%.2f\n",
                    dev_name.c_str(), T, cfg.kv_fmt.c_str(), cfg.lm_mode.c_str(), active_k,
                    dispatches_per_cb, static_cast<unsigned long long>(bytes_per_step),
                    gpu_us_med, wall_us_med, eff_gbs, projected_27l_tok_s);
    }
    return 0;
}

// =============================================================================
// Real MLX .safetensors Weight-Slice GPU Parity & Timing (--load-safetensors)
// =============================================================================
int run_load_safetensors_gpu(id<MTLDevice> device, id<MTLCommandQueue> queue,
                             const std::string& path, const std::string& requested_prefix,
                             bool emit_json) {
    ModelConfigInfo mcfg;
    std::string cfg_err;
    const bool has_cfg = load_model_config(path, mcfg, cfg_err);

    SafetensorsArchive archive;
    std::string err;
    if (!archive.open(path, err)) {
        std::fprintf(stderr, "ERROR: safetensors open failed: %s\n", err.c_str());
        return 1;
    }

    std::string prefix = requested_prefix;
    if (prefix.empty()) {
        if (!archive.find_first_mlx_q4_prefix(prefix)) {
            std::fprintf(stderr, "ERROR: no MLX Q4_G64 linear layer found in %s\n", path.c_str());
            return 1;
        }
    }

    MlxQ4Layer layer;
    if (!load_mlx_q4_g64_layer(archive, prefix, layer, err)) {
        std::fprintf(stderr, "ERROR: failed to load MLX Q4_G64 layer '%s': %s\n", prefix.c_str(), err.c_str());
        return 1;
    }

    std::mt19937 rng(20261223u);
    auto xf = rand_normal(rng, layer.K, 0.25f);
    auto xh = vec_f32_to_f16(xf);

    std::vector<uint16_t> y_cpu(layer.N, 0u);
    sim_q4_g64_gemv_f16(layer.blocks.data(), xh.data(), y_cpu.data(), layer.N, layer.K);

    id<MTLLibrary> libQ4 = compile_library(device, "q4_gemv_apple7.metal");
    id<MTLComputePipelineState> psoQ4 = make_pipeline(device, libQ4, "q4_g64_gemv_f16");

    id<MTLBuffer> bW = [device newBufferWithBytes:layer.blocks.data()
                                           length:layer.blocks.size() * sizeof(Q4G64Block)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bX = [device newBufferWithBytes:xh.data() length:xh.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY = [device newBufferWithLength:layer.N * 2 options:MTLResourceStorageModeShared];

    GemvParams gp{layer.N, layer.K, layer.K / 64u, 0u};
    TimingPair tm = benchmark_dispatches_timed(queue, 3, 20, ^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:psoQ4];
        [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
        [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((layer.N + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    });

    const uint16_t* y_gpu = static_cast<const uint16_t*>([bY contents]);
    double max_abs = 0.0, dot = 0.0, n_cpu = 0.0, n_gpu = 0.0;
    for (uint32_t i = 0; i < layer.N; ++i) {
        const double c = static_cast<double>(f16_to_f32(y_cpu[i]));
        const double g = static_cast<double>(f16_to_f32(y_gpu[i]));
        max_abs = std::max(max_abs, std::fabs(c - g));
        dot   += c * g;
        n_cpu += c * c;
        n_gpu += g * g;
    }
    const double cos_sim = (n_cpu > 0.0 && n_gpu > 0.0) ? (dot / (std::sqrt(n_cpu) * std::sqrt(n_gpu))) : 1.0;
    const double eff_us  = tm.effective_us();
    const uint64_t bytes = layer.blocks.size() * sizeof(Q4G64Block);
    const double gbs     = (eff_us > 0.0) ? ((static_cast<double>(bytes) / 1e9) / (eff_us * 1e-6)) : 0.0;
    const bool pass      = (max_abs <= 1e-2 && cos_sim >= 0.9999);
    const std::string dev_name([[device name] UTF8String]);

    if (emit_json) {
        std::printf("{\n"
                    "  \"status\": \"%s\",\n"
                    "  \"device\": \"%s\",\n"
                    "  \"path\": \"%s\",\n"
                    "  \"model_type\": \"%s\",\n"
                    "  \"tensors\": %zu,\n"
                    "  \"shards\": %zu,\n"
                    "  \"layer_prefix\": \"%s\",\n"
                    "  \"N\": %u,\n"
                    "  \"K\": %u,\n"
                    "  \"packed_bytes\": %llu,\n"
                    "  \"max_abs_err\": %.6g,\n"
                    "  \"cos_sim\": %.8f,\n"
                    "  \"gpu_us\": %.3f,\n"
                    "  \"wall_us\": %.3f,\n"
                    "  \"effective_gbs\": %.3f\n"
                    "}\n",
                    pass ? "PASS" : "FAIL",
                    json_escape(dev_name).c_str(), json_escape(path).c_str(),
                    json_escape(has_cfg ? mcfg.model_type : "unknown").c_str(),
                    archive.tensor_count(), archive.shard_count(),
                    json_escape(layer.prefix).c_str(), layer.N, layer.K,
                    static_cast<unsigned long long>(bytes), max_abs, cos_sim,
                    tm.gpu_us, tm.wall_us, gbs);
    } else {
        std::printf("M1_SAFETENSORS|status=%s|device=%s|prefix=%s|shape=%ux%u|packed_bytes=%llu|"
                    "max_abs_err=%.3e|cos_sim=%.6f|gpu_us=%.2f|wall_us=%.2f|gbs=%.2f\n",
                    pass ? "PASS" : "FAIL", dev_name.c_str(), layer.prefix.c_str(),
                    layer.N, layer.K, static_cast<unsigned long long>(bytes),
                    max_abs, cos_sim, tm.gpu_us, tm.wall_us, gbs);
    }
    return pass ? 0 : 1;
}


// =============================================================================
// Real-Weight End-to-End Multi-Layer Q4_G64 Forward + Greedy Decode on Metal
// Uses FP32 KV cache baseline (avoids Q8 K-bias outlier scaling in Qwen2.5).
// Encodes all 24 layers (+ final RMSNorm + tied lm_head) into ONE
// MTLCommandBuffer per decode token and reports CI_MEASURED_M1 GPU & wall speed.
// =============================================================================
struct MetalLayerBuffers {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_attn_ln = nil;
    id<MTLBuffer> q_w = nil, k_w = nil, v_w = nil, o_w = nil;
    id<MTLBuffer> q_b = nil, k_b = nil, v_b = nil;
    id<MTLBuffer> q_norm = nil, k_norm = nil;
    id<MTLBuffer> gate_w = nil, up_w = nil, down_w = nil;
    id<MTLBuffer> k_cache = nil, v_cache = nil;
};

int run_e2e_q4_metal(id<MTLDevice> device,
                     id<MTLCommandQueue> queue,
                     const std::string& checkpoint_dir,
                     const std::string& prompt_ids_csv,
                     const std::string& prompt_ids_file,
                     uint32_t max_new_tokens,
                     uint32_t prefill_len,
                     bool prefill_len_set,
                     const std::string& kv_dtype_str,
                     int32_t split_kv_mode,
                     const std::string& split_kv_label,
                     PrefillMode prefill_mode_req,
                     uint32_t prefill_chunk_req,
                     const SafetensorsLoadOptions& load_opts,
                     bool emit_json,
                     const std::string& dump_logits_path,
                     bool eos_stop,
                     uint32_t warmup_runs,
                     const std::string& teacher_force_csv,
                     const std::string& teacher_force_file,
                     const std::string& dump_step_logits_path,
                     bool profile_kernels) {
    E2eKvFormat kv_fmt = E2eKvFormat::FP32;
    if (kv_dtype_str == "fp32" || kv_dtype_str == "FP32" || kv_dtype_str.empty()) {
        kv_fmt = E2eKvFormat::FP32;
    } else if (kv_dtype_str == "fp16" || kv_dtype_str == "FP16") {
        kv_fmt = E2eKvFormat::FP16;
    } else {
        std::fprintf(stderr, "[ERROR] --kv-dtype must be fp32 or fp16 for Metal E2E (got '%s')\n", kv_dtype_str.c_str());
        return 1;
    }

    std::vector<uint32_t> prompt_ids;
    std::string prompt_source;
    {
        std::string perr;
        if (!resolve_e2e_prompt_ids(prompt_ids_csv, prompt_ids_file, prefill_len_set, prefill_len,
                                    prompt_ids, prompt_source, perr)) {
            std::fprintf(stderr, "[ERROR] %s\n", perr.c_str());
            return 1;
        }
    }
    const std::string prompt_ids_hash = fnv1a64_prompt_ids_hex(prompt_ids);

    // Resolve teacher-forced IDs BEFORE sizing the KV cache so that
    // --max-new-tokens 1 with N_tf = 50 cannot under-allocate max_seq.
    std::vector<uint32_t> tf_ids_early;
    if (!teacher_force_csv.empty() || !teacher_force_file.empty()) {
        std::string tferr;
        if (!resolve_teacher_forced_ids(teacher_force_csv, teacher_force_file, tf_ids_early, tferr)) {
            std::fprintf(stderr, "[ERROR] %s\n", tferr.c_str());
            return 1;
        }
    }
    const uint32_t max_seq = static_cast<uint32_t>(
        compute_kv_max_seq(prompt_ids.size(), max_new_tokens, tf_ids_early.size()));
    E2eQ4Model model;
    std::string err;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!model.load(checkpoint_dir, max_seq, kv_fmt, err, load_opts, split_kv_mode)) {
        std::fprintf(stderr, "[ERROR] Metal E2E model load failed: %s\n", err.c_str());
        return 1;
    }
    if (!model.lm_head_is_q4) {
        std::fprintf(stderr, "[ERROR] Metal E2E currently requires Q4_G64 lm_head / tied embed_tokens\n");
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    id<MTLLibrary> gemvLib    = compile_library(device, "q4_gemv_apple7.metal");
    id<MTLLibrary> opsLib     = compile_library(device, "decode_ops_apple7.metal");
    id<MTLLibrary> prefillLib = compile_library(device, "prefill_ops_apple7.metal");

    id<MTLComputePipelineState> psoGemv         = make_pipeline(device, gemvLib, "q4_g64_gemv_f16");
    id<MTLComputePipelineState> psoGemvBias     = make_pipeline(device, gemvLib, "q4_g64_gemv_bias_f16");
    id<MTLComputePipelineState> psoGemvF32      = make_pipeline(device, gemvLib, "q4_g64_gemv_f32");
    id<MTLComputePipelineState> psoRmsNorm      = make_pipeline(device, opsLib,  "rmsnorm_f16_f32");
    id<MTLComputePipelineState> psoSiluMul      = make_pipeline(device, opsLib,  "silu_mul_f16");
    id<MTLComputePipelineState> psoAddRes       = make_pipeline(device, opsLib,  "add_residual_f16");
    id<MTLComputePipelineState> psoRopeF32      = make_pipeline(device, opsLib,  "rope_kv_append_f32");
    id<MTLComputePipelineState> psoRopeF16      = make_pipeline(device, opsLib,  "rope_kv_append_f16");
    id<MTLComputePipelineState> psoAttnF32      = make_pipeline(device, opsLib,  "decode_attn_f32");
    id<MTLComputePipelineState> psoAttnF16      = make_pipeline(device, opsLib,  "decode_attn_f16");
    id<MTLComputePipelineState> psoAttnF32Split = make_pipeline(device, opsLib,  "decode_attn_f32_split");
    id<MTLComputePipelineState> psoAttnF16Split = make_pipeline(device, opsLib,  "decode_attn_f16_split");
    id<MTLComputePipelineState> psoAttnReduce   = make_pipeline(device, opsLib,  "decode_attn_reduce");
    id<MTLComputePipelineState> psoQkNorm       = make_pipeline(device, opsLib,  "qk_rmsnorm_f16");
    id<MTLComputePipelineState> psoGemmF16      = make_pipeline(device, prefillLib, "q4_g64_gemm_f16");
    id<MTLComputePipelineState> psoEmbedBatchQ4 = make_pipeline(device, prefillLib, "embed_gather_batch_q4_f16");
    id<MTLComputePipelineState> psoEmbedBatch16 = make_pipeline(device, prefillLib, "embed_gather_batch_f16");
    id<MTLComputePipelineState> psoRmsBatch     = make_pipeline(device, prefillLib, "rmsnorm_batch_f16_f32");
    id<MTLComputePipelineState> psoQkNormBatch  = make_pipeline(device, prefillLib, "qk_norm_batch_f16");
    id<MTLComputePipelineState> psoRopeBatchF32 = make_pipeline(device, prefillLib, "rope_kv_append_batch_f32");
    id<MTLComputePipelineState> psoRopeBatchF16 = make_pipeline(device, prefillLib, "rope_kv_append_batch_f16");
    id<MTLComputePipelineState> psoAttnBatchF32 = make_pipeline(device, prefillLib, "prefill_causal_attn_f32");
    id<MTLComputePipelineState> psoAttnBatchF16 = make_pipeline(device, prefillLib, "prefill_causal_attn_f16");
    id<MTLComputePipelineState> psoSwigluBatch  = make_pipeline(device, prefillLib, "swiglu_batch_f16");
    id<MTLComputePipelineState> psoAddResBatch  = make_pipeline(device, prefillLib, "residual_add_batch_f16");

    const uint32_t D      = model.cfg.hidden_size;
    const uint32_t n_L    = model.cfg.num_hidden_layers;
    const uint32_t n_h    = model.cfg.num_attention_heads;
    const uint32_t n_kv   = model.cfg.num_key_value_heads;
    const uint32_t hd     = model.cfg.head_dim;
    const uint32_t q_dim  = n_h * hd;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t inter  = model.cfg.intermediate_size;
    const uint32_t V      = model.cfg.vocab_size;
    const float    eps    = static_cast<float>(model.cfg.rms_norm_eps);
    const float    theta  = static_cast<float>(model.cfg.rope_theta);
    const float    attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    auto mkBuf = [&](const void* ptr, size_t bytes) -> id<MTLBuffer> {
        return [device newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
    };
    auto mkEmpty = [&](size_t bytes) -> id<MTLBuffer> {
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        std::memset([b contents], 0, bytes);
        return b;
    };

    const size_t kv_elem_bytes = (kv_fmt == E2eKvFormat::FP16) ? sizeof(uint16_t) : sizeof(float);
    const size_t kv_bytes = static_cast<size_t>(n_kv) * max_seq * hd * kv_elem_bytes;
    const size_t total_kv_bytes = 2u * static_cast<size_t>(n_L) * kv_bytes;
    std::vector<MetalLayerBuffers> mlayers(n_L);
    for (uint32_t l = 0; l < n_L; ++l) {
        const E2eLayerWeights& lw = model.layers[l];
        MetalLayerBuffers& ml = mlayers[l];
        ml.input_ln     = mkBuf(lw.input_ln.data(),     lw.input_ln.size() * 2u);
        ml.post_attn_ln = mkBuf(lw.post_attn_ln.data(), lw.post_attn_ln.size() * 2u);
        ml.q_w    = mkBuf(lw.q_proj.blocks.data(),    lw.q_proj.blocks.size() * sizeof(Q4G64Block));
        ml.k_w    = mkBuf(lw.k_proj.blocks.data(),    lw.k_proj.blocks.size() * sizeof(Q4G64Block));
        ml.v_w    = mkBuf(lw.v_proj.blocks.data(),    lw.v_proj.blocks.size() * sizeof(Q4G64Block));
        ml.o_w    = mkBuf(lw.o_proj.blocks.data(),    lw.o_proj.blocks.size() * sizeof(Q4G64Block));
        ml.gate_w = mkBuf(lw.gate_proj.blocks.data(), lw.gate_proj.blocks.size() * sizeof(Q4G64Block));
        ml.up_w   = mkBuf(lw.up_proj.blocks.data(),   lw.up_proj.blocks.size() * sizeof(Q4G64Block));
        ml.down_w = mkBuf(lw.down_proj.blocks.data(), lw.down_proj.blocks.size() * sizeof(Q4G64Block));
        if (!lw.q_bias.empty()) { auto b = vec_f32_to_f16(lw.q_bias); ml.q_b = mkBuf(b.data(), b.size() * 2u); }
        if (!lw.k_bias.empty()) { auto b = vec_f32_to_f16(lw.k_bias); ml.k_b = mkBuf(b.data(), b.size() * 2u); }
        if (!lw.v_bias.empty()) { auto b = vec_f32_to_f16(lw.v_bias); ml.v_b = mkBuf(b.data(), b.size() * 2u); }
        if (!lw.q_norm.empty()) ml.q_norm = mkBuf(lw.q_norm.data(), lw.q_norm.size() * 2u);
        if (!lw.k_norm.empty()) ml.k_norm = mkBuf(lw.k_norm.data(), lw.k_norm.size() * 2u);
        ml.k_cache = mkEmpty(kv_bytes);
        ml.v_cache = mkEmpty(kv_bytes);
    }

    id<MTLBuffer> bFinalLn = mkBuf(model.final_norm.data(), model.final_norm.size() * 2u);
    const MlxQ4Layer& lm_src = model.tied_lm_head ? model.embed_q4 : model.lm_head_q4;
    id<MTLBuffer> bLmW = mkBuf(lm_src.blocks.data(), lm_src.blocks.size() * sizeof(Q4G64Block));

    // Reusable activation scratch buffers
    id<MTLBuffer> bH       = mkEmpty(D * 2u);
    id<MTLBuffer> bNorm    = mkEmpty(D * 2u);
    id<MTLBuffer> bQ       = mkEmpty(q_dim * 2u);
    id<MTLBuffer> bK       = mkEmpty(kv_dim * 2u);
    id<MTLBuffer> bV       = mkEmpty(kv_dim * 2u);
    id<MTLBuffer> bQRot    = mkEmpty(q_dim * sizeof(float));
    id<MTLBuffer> bAttnPm  = mkEmpty(static_cast<size_t>(n_h) * A7_ATTN_MAX_SPLITS * sizeof(float));
    id<MTLBuffer> bAttnPl  = mkEmpty(static_cast<size_t>(n_h) * A7_ATTN_MAX_SPLITS * sizeof(float));
    id<MTLBuffer> bAttnPo  = mkEmpty(static_cast<size_t>(n_h) * A7_ATTN_MAX_SPLITS * hd * sizeof(float));
    id<MTLBuffer> bAttnCtx = mkEmpty(q_dim * 2u);
    id<MTLBuffer> bOOut    = mkEmpty(D * 2u);
    id<MTLBuffer> bGate    = mkEmpty(inter * 2u);
    id<MTLBuffer> bUp      = mkEmpty(inter * 2u);
    id<MTLBuffer> bSilu    = mkEmpty(inter * 2u);
    id<MTLBuffer> bMlpOut  = mkEmpty(D * 2u);
    id<MTLBuffer> bLogits  = mkEmpty(V * sizeof(float));

    const bool use_batched_prefill =
        (prefill_mode_req == PrefillMode::BATCHED_CHUNKED) &&
        (prompt_ids.size() > 1u);
    const PrefillMode eff_prefill_mode = use_batched_prefill
        ? PrefillMode::BATCHED_CHUNKED
        : PrefillMode::SEQUENTIAL_TOKEN_BY_TOKEN;
    const uint32_t eff_prefill_chunk = use_batched_prefill ? prefill_chunk_req : 1u;
    const uint32_t max_chunk = use_batched_prefill
        ? std::min<uint32_t>(static_cast<uint32_t>(prompt_ids.size()), prefill_chunk_req)
        : 1u;

    id<MTLBuffer> bEmbedQ4 = nil;
    id<MTLBuffer> bEmbedF16 = nil;
    id<MTLBuffer> bTokIds = nil;
    id<MTLBuffer> bH_c = nil, bNorm_c = nil, bQ_c = nil, bK_c = nil, bV_c = nil;
    id<MTLBuffer> bQRot_c = nil, bAttnCtx_c = nil, bOOut_c = nil;
    id<MTLBuffer> bGate_c = nil, bUp_c = nil, bSilu_c = nil, bMlpOut_c = nil;
    if (use_batched_prefill) {
        if (model.embed_is_q4) {
            bEmbedQ4 = model.tied_lm_head
                ? bLmW
                : mkBuf(model.embed_q4.blocks.data(), model.embed_q4.blocks.size() * sizeof(Q4G64Block));
        } else {
            bEmbedF16 = mkBuf(model.embed_f16.data(), model.embed_f16.size() * 2u);
        }
        bTokIds    = mkEmpty(static_cast<size_t>(max_chunk) * sizeof(uint32_t));
        bH_c       = mkEmpty(static_cast<size_t>(max_chunk) * D * 2u);
        bNorm_c    = mkEmpty(static_cast<size_t>(max_chunk) * D * 2u);
        bQ_c       = mkEmpty(static_cast<size_t>(max_chunk) * q_dim * 2u);
        bK_c       = mkEmpty(static_cast<size_t>(max_chunk) * kv_dim * 2u);
        bV_c       = mkEmpty(static_cast<size_t>(max_chunk) * kv_dim * 2u);
        bQRot_c    = mkEmpty(static_cast<size_t>(max_chunk) * q_dim * sizeof(float));
        bAttnCtx_c = mkEmpty(static_cast<size_t>(max_chunk) * q_dim * 2u);
        bOOut_c    = mkEmpty(static_cast<size_t>(max_chunk) * D * 2u);
        bGate_c    = mkEmpty(static_cast<size_t>(max_chunk) * inter * 2u);
        bUp_c      = mkEmpty(static_cast<size_t>(max_chunk) * inter * 2u);
        bSilu_c    = mkEmpty(static_cast<size_t>(max_chunk) * inter * 2u);
        bMlpOut_c  = mkEmpty(static_cast<size_t>(max_chunk) * D * 2u);
    }

    std::printf("====================================================================================================\n");
    std::printf(" Apple7 M1 Metal Decode Engine — Real-Weight E2E Forward & Greedy Decode (CI_MEASURED_M1, %s KV, split_kv=%s)\n",
                e2e_kv_format_name(kv_fmt), split_kv_label.c_str());
    std::printf("====================================================================================================\n");
    std::printf(" GPU Device   : %s\n", [[device name] UTF8String]);
    std::printf(" Checkpoint   : %s\n", checkpoint_dir.c_str());
    std::printf(" Architecture : model_type=%s | L=%u | d=%u | inter=%u | heads=%u/%u (hd=%u) | vocab=%u\n",
                model.cfg.model_type.c_str(), n_L, D, inter, n_h, n_kv, hd, V);
    std::printf(" Quant & KV   : Q%u_G%u | packed_Q4=%.2f MiB | kv_dtype=%s | split_kv=%s | kv_bytes=%.2f MiB | tied_lm_head=%s | load=%.1f ms\n",
                model.cfg.quant_bits, model.cfg.quant_group_size,
                static_cast<double>(model.total_packed_q4_bytes) / (1024.0 * 1024.0),
                e2e_kv_format_name(kv_fmt), split_kv_label.c_str(),
                static_cast<double>(total_kv_bytes) / (1024.0 * 1024.0),
                model.tied_lm_head ? "true" : "false", load_ms);
    std::printf(" Loader I/O   : no_cache=%s (min=%llu B) | cached=%llu (%llu B) | nocache=%llu (%llu B) | peak_rss=%.2f MiB\n",
                load_opts.no_cache ? "true" : "false",
                static_cast<unsigned long long>(load_opts.nocache_min_bytes),
                static_cast<unsigned long long>(model.load_io_stats.cached_reads),
                static_cast<unsigned long long>(model.load_io_stats.cached_bytes),
                static_cast<unsigned long long>(model.load_io_stats.nocache_reads),
                static_cast<unsigned long long>(model.load_io_stats.nocache_bytes),
                static_cast<double>(model.load_io_stats.peak_rss_bytes) / (1024.0 * 1024.0));

    auto forward_token_gpu = [&](uint32_t tok_id, uint32_t pos, bool compute_logits,
                                 double& out_gpu_ms, double& out_wall_ms) -> bool {
        if (tok_id >= V || pos >= max_seq) return false;
        std::vector<uint16_t> h0;
        model.embed_lookup(tok_id, h0);
        std::memcpy([bH contents], h0.data(), D * 2u);

        const auto tw0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            auto encGemv = [&](id<MTLBuffer> bW, id<MTLBuffer> bX, id<MTLBuffer> bY,
                               id<MTLBuffer> bBias, uint32_t M_out, uint32_t K_in) {
                const GemvParams gp{M_out, K_in, K_in / A7_Q4_GROUP_SIZE, 0u};
                if (bBias != nil) {
                    [enc setComputePipelineState:psoGemvBias];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:bX offset:0 atIndex:1];
                    [enc setBuffer:bY offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc setBuffer:bBias offset:0 atIndex:4];
                } else {
                    [enc setComputePipelineState:psoGemv];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:bX offset:0 atIndex:1];
                    [enc setBuffer:bY offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake((M_out + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            };

            for (uint32_t l = 0; l < n_L; ++l) {
                const MetalLayerBuffers& ml = mlayers[l];

                // 1. Pre-attention RMSNorm
                const RmsNormParams rn_in{D, eps, 0u, 0u};
                [enc setComputePipelineState:psoRmsNorm];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bH offset:0 atIndex:1];
                [enc setBuffer:ml.input_ln offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBytes:&rn_in length:sizeof(rn_in) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 2. Q, K, V projections (+ optional Qwen2 F16 biases)
                encGemv(ml.q_w, bNorm, bQ, ml.q_b, q_dim, D);
                encGemv(ml.k_w, bNorm, bK, ml.k_b, kv_dim, D);
                encGemv(ml.v_w, bNorm, bV, ml.v_b, kv_dim, D);

                // 2b. Optional per-head QK-norm (Qwen3, applied before RoPE)
                if (ml.q_norm != nil) {
                    const RmsNormParams rn_q{hd, eps, n_h, 0u};
                    [enc setComputePipelineState:psoQkNorm];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:ml.q_norm offset:0 atIndex:1];
                    [enc setBytes:&rn_q length:sizeof(rn_q) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                if (ml.k_norm != nil) {
                    const RmsNormParams rn_k{hd, eps, n_kv, 0u};
                    [enc setComputePipelineState:psoQkNorm];
                    [enc setBuffer:bK offset:0 atIndex:0];
                    [enc setBuffer:ml.k_norm offset:0 atIndex:1];
                    [enc setBytes:&rn_k length:sizeof(rn_k) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 3. RoPE + KV append (FP32 or plain FP16)
                const RopeKvParams rp{n_h, n_kv, hd, pos, max_seq, theta, 1.0f, 0u};
                [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoRopeF16 : psoRopeF32];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bK offset:0 atIndex:1];
                [enc setBuffer:bV offset:0 atIndex:2];
                [enc setBuffer:bQRot offset:0 atIndex:3];
                [enc setBuffer:ml.k_cache offset:0 atIndex:4];
                [enc setBuffer:ml.v_cache offset:0 atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_h + n_kv, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 4. GQA decode attention (serial or 2-stage Flash-Decoding Split-KV)
                const uint32_t seq_len_now = pos + 1u;
                const uint32_t eff_splits = resolve_split_kv_count(split_kv_mode, seq_len_now);
                const DecodeAttnParams ap{n_h, n_kv, hd, seq_len_now, max_seq, eff_splits, attn_scale, 0u};
                if (eff_splits > 1u) {
                    [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoAttnF16Split : psoAttnF32Split];
                    [enc setBuffer:bQRot offset:0 atIndex:0];
                    [enc setBuffer:ml.k_cache offset:0 atIndex:1];
                    [enc setBuffer:ml.v_cache offset:0 atIndex:2];
                    [enc setBuffer:bAttnPm offset:0 atIndex:3];
                    [enc setBuffer:bAttnPl offset:0 atIndex:4];
                    [enc setBuffer:bAttnPo offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, eff_splits, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:psoAttnReduce];
                    [enc setBuffer:bAttnPm offset:0 atIndex:0];
                    [enc setBuffer:bAttnPl offset:0 atIndex:1];
                    [enc setBuffer:bAttnPo offset:0 atIndex:2];
                    [enc setBuffer:bAttnCtx offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                } else {
                    [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoAttnF16 : psoAttnF32];
                    [enc setBuffer:bQRot offset:0 atIndex:0];
                    [enc setBuffer:ml.k_cache offset:0 atIndex:1];
                    [enc setBuffer:ml.v_cache offset:0 atIndex:2];
                    [enc setBuffer:bAttnCtx offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 5. Output projection
                encGemv(ml.o_w, bAttnCtx, bOOut, nil, D, q_dim);

                // 6. Fused residual add (h += o_out) + post-attention RMSNorm
                const RmsNormParams rn_post{D, eps, 1u, 0u};
                [enc setComputePipelineState:psoRmsNorm];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bOOut offset:0 atIndex:1];
                [enc setBuffer:ml.post_attn_ln offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBytes:&rn_post length:sizeof(rn_post) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 7. SwiGLU MLP: gate, up, SiLU-mul, down
                encGemv(ml.gate_w, bNorm, bGate, nil, inter, D);
                encGemv(ml.up_w,   bNorm, bUp,   nil, inter, D);

                const SiluMulParams sp{inter, 0u, 0u, 0u};
                [enc setComputePipelineState:psoSiluMul];
                [enc setBuffer:bGate offset:0 atIndex:0];
                [enc setBuffer:bUp offset:0 atIndex:1];
                [enc setBuffer:bSilu offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encGemv(ml.down_w, bSilu, bMlpOut, nil, D, inter);

                // 8. MLP residual add (h += mlp_out)
                const SiluMulParams rp_add{D, 0u, 0u, 0u};
                [enc setComputePipelineState:psoAddRes];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bMlpOut offset:0 atIndex:1];
                [enc setBytes:&rp_add length:sizeof(rp_add) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (compute_logits) {
                // 9. Final RMSNorm
                const RmsNormParams rn_fin{D, eps, 0u, 0u};
                [enc setComputePipelineState:psoRmsNorm];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bH offset:0 atIndex:1];
                [enc setBuffer:bFinalLn offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBytes:&rn_fin length:sizeof(rn_fin) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 10. Tied/untied Q4 LM Head -> FP32 logits[V]
                const GemvParams gp_lm{V, D, D / A7_Q4_GROUP_SIZE, 0u};
                [enc setComputePipelineState:psoGemvF32];
                [enc setBuffer:bLmW offset:0 atIndex:0];
                [enc setBuffer:bNorm offset:0 atIndex:1];
                [enc setBuffer:bLogits offset:0 atIndex:2];
                [enc setBytes:&gp_lm length:sizeof(gp_lm) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((V + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const double g0 = [cb GPUStartTime];
            const double g1 = [cb GPUEndTime];
            out_gpu_ms = (g1 > g0) ? ((g1 - g0) * 1000.0) : 0.0;
        }
        const auto tw1 = std::chrono::steady_clock::now();
        out_wall_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        if (out_gpu_ms <= 0.0) out_gpu_ms = out_wall_ms;
        return true;
    };

    auto forward_prefill_chunk_gpu = [&](const uint32_t* tok_ptr, uint32_t C, uint32_t pos0,
                                         bool compute_last_logits,
                                         double& out_gpu_ms, double& out_wall_ms) -> bool {
        if (C == 0u || C > max_chunk || pos0 + C > max_seq) return false;
        for (uint32_t t = 0; t < C; ++t) {
            if (tok_ptr[t] >= V) return false;
        }
        std::memcpy([bTokIds contents], tok_ptr, static_cast<size_t>(C) * sizeof(uint32_t));

        const auto tw0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 0. Batched embedding gather on GPU
            const PrefillEmbedParams ep{C, D, D / A7_Q4_GROUP_SIZE, V};
            if (model.embed_is_q4) {
                [enc setComputePipelineState:psoEmbedBatchQ4];
                [enc setBuffer:bEmbedQ4 offset:0 atIndex:0];
                [enc setBuffer:bTokIds offset:0 atIndex:1];
                [enc setBuffer:bH_c offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(D / A7_Q4_GROUP_SIZE, C, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:psoEmbedBatch16];
                [enc setBuffer:bEmbedF16 offset:0 atIndex:0];
                [enc setBuffer:bTokIds offset:0 atIndex:1];
                [enc setBuffer:bH_c offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, C, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            auto encGemm = [&](id<MTLBuffer> bW, id<MTLBuffer> bX, id<MTLBuffer> bY,
                               id<MTLBuffer> bBias, uint32_t N_out, uint32_t K_in) {
                const Q4GemmParams gp{C, N_out, K_in, K_in / A7_Q4_GROUP_SIZE,
                                      (bBias != nil) ? 1u : 0u, 0u, 0u, 0u};
                [enc setComputePipelineState:psoGemmF16];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc setBuffer:(bBias != nil ? bBias : bY) offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N_out + 31u) / 32u, (C + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            };

            for (uint32_t l = 0; l < n_L; ++l) {
                const MetalLayerBuffers& ml = mlayers[l];

                // 1. Pre-attention batched RMSNorm
                const PrefillRmsNormParams rn_in{D, eps, 0u, C};
                [enc setComputePipelineState:psoRmsBatch];
                [enc setBuffer:bH_c offset:0 atIndex:0];
                [enc setBuffer:bH_c offset:0 atIndex:1];
                [enc setBuffer:ml.input_ln offset:0 atIndex:2];
                [enc setBuffer:bNorm_c offset:0 atIndex:3];
                [enc setBytes:&rn_in length:sizeof(rn_in) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 2. Q, K, V batched Q4 GEMM (+ optional Qwen2 biases)
                encGemm(ml.q_w, bNorm_c, bQ_c, ml.q_b, q_dim, D);
                encGemm(ml.k_w, bNorm_c, bK_c, ml.k_b, kv_dim, D);
                encGemm(ml.v_w, bNorm_c, bV_c, ml.v_b, kv_dim, D);

                // 2b. Optional per-head QK-norm (Qwen3)
                if (ml.q_norm != nil) {
                    const PrefillQkNormParams qkn{hd, eps, n_h, C};
                    [enc setComputePipelineState:psoQkNormBatch];
                    [enc setBuffer:bQ_c offset:0 atIndex:0];
                    [enc setBuffer:ml.q_norm offset:0 atIndex:1];
                    [enc setBytes:&qkn length:sizeof(qkn) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, C, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                if (ml.k_norm != nil) {
                    const PrefillQkNormParams qkn{hd, eps, n_kv, C};
                    [enc setComputePipelineState:psoQkNormBatch];
                    [enc setBuffer:bK_c offset:0 atIndex:0];
                    [enc setBuffer:ml.k_norm offset:0 atIndex:1];
                    [enc setBytes:&qkn length:sizeof(qkn) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_kv, C, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 3. Batched RoPE + KV cache append (FP32 or FP16)
                const PrefillRopeKvParams rp{n_h, n_kv, hd, pos0, max_seq, C, theta, 1.0f};
                [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoRopeBatchF16 : psoRopeBatchF32];
                [enc setBuffer:bQ_c offset:0 atIndex:0];
                [enc setBuffer:bK_c offset:0 atIndex:1];
                [enc setBuffer:bV_c offset:0 atIndex:2];
                [enc setBuffer:bQRot_c offset:0 atIndex:3];
                [enc setBuffer:ml.k_cache offset:0 atIndex:4];
                [enc setBuffer:ml.v_cache offset:0 atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_h + n_kv, C, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 4. Batched Causal GQA Attention (FlashAttention 2D KV-tiled, BQ=16, FP32 online softmax)
                const PrefillAttnParams ap{n_h, n_kv, hd, pos0, C, max_seq, attn_scale, 0u};
                [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoAttnBatchF16 : psoAttnBatchF32];
                [enc setBuffer:bQRot_c offset:0 atIndex:0];
                [enc setBuffer:ml.k_cache offset:0 atIndex:1];
                [enc setBuffer:ml.v_cache offset:0 atIndex:2];
                [enc setBuffer:bAttnCtx_c offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((C + 15u) / 16u, n_h, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 5. Output projection GEMM
                encGemm(ml.o_w, bAttnCtx_c, bOOut_c, nil, D, q_dim);

                // 6. Fused residual add (h += o_out) + post-attention RMSNorm
                const PrefillRmsNormParams rn_post{D, eps, 1u, C};
                [enc setComputePipelineState:psoRmsBatch];
                [enc setBuffer:bH_c offset:0 atIndex:0];
                [enc setBuffer:bOOut_c offset:0 atIndex:1];
                [enc setBuffer:ml.post_attn_ln offset:0 atIndex:2];
                [enc setBuffer:bNorm_c offset:0 atIndex:3];
                [enc setBytes:&rn_post length:sizeof(rn_post) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 7. Batched SwiGLU MLP
                encGemm(ml.gate_w, bNorm_c, bGate_c, nil, inter, D);
                encGemm(ml.up_w,   bNorm_c, bUp_c,   nil, inter, D);

                const SiluMulParams sp{C * inter, 0u, 0u, 0u};
                [enc setComputePipelineState:psoSwigluBatch];
                [enc setBuffer:bGate_c offset:0 atIndex:0];
                [enc setBuffer:bUp_c offset:0 atIndex:1];
                [enc setBuffer:bSilu_c offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((C * inter + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encGemm(ml.down_w, bSilu_c, bMlpOut_c, nil, D, inter);

                // 8. Batched MLP residual add (h += mlp_out)
                const SiluMulParams rp_add{C * D, 0u, 0u, 0u};
                [enc setComputePipelineState:psoAddResBatch];
                [enc setBuffer:bH_c offset:0 atIndex:0];
                [enc setBuffer:bMlpOut_c offset:0 atIndex:1];
                [enc setBytes:&rp_add length:sizeof(rp_add) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((C * D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (compute_last_logits) {
                // 9. Final RMSNorm ONLY on the LAST prompt token (t = C - 1)
                const NSUInteger last_off = static_cast<NSUInteger>(C - 1u) * static_cast<NSUInteger>(D) * 2u;
                const RmsNormParams rn_fin{D, eps, 0u, 0u};
                [enc setComputePipelineState:psoRmsNorm];
                [enc setBuffer:bH_c offset:last_off atIndex:0];
                [enc setBuffer:bH_c offset:last_off atIndex:1];
                [enc setBuffer:bFinalLn offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBytes:&rn_fin length:sizeof(rn_fin) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 10. Tied/untied Q4 LM Head -> FP32 logits[V] (single last token)
                const GemvParams gp_lm{V, D, D / A7_Q4_GROUP_SIZE, 0u};
                [enc setComputePipelineState:psoGemvF32];
                [enc setBuffer:bLmW offset:0 atIndex:0];
                [enc setBuffer:bNorm offset:0 atIndex:1];
                [enc setBuffer:bLogits offset:0 atIndex:2];
                [enc setBytes:&gp_lm length:sizeof(gp_lm) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((V + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const double g0 = [cb GPUStartTime];
            const double g1 = [cb GPUEndTime];
            out_gpu_ms = (g1 > g0) ? ((g1 - g0) * 1000.0) : 0.0;
        }
        const auto tw1 = std::chrono::steady_clock::now();
        out_wall_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        if (out_gpu_ms <= 0.0) out_gpu_ms = out_wall_ms;
        return true;
    };

    // -------------------------------------------------------------------------
    // Opt-in --profile-kernels: per-kernel-family GPU timestamps.
    // GPUStartTime/GPUEndTime are command-buffer level, so the profiled path
    // submits one command buffer per (layer, bucket) and waits for it. The
    // unprofiled fast path (1 command buffer per token / per prefill chunk) is
    // left byte-for-byte unchanged and is used whenever profile_kernels == false.
    // -------------------------------------------------------------------------
    enum KProfBucket : int {
        KP_EMBED = 0, KP_RMSNORM_RESID, KP_QKV, KP_QK_ROPE_KV, KP_ATTN, KP_OPROJ,
        KP_MLP_GATE_UP, KP_SWIGLU, KP_MLP_DOWN, KP_LM_HEAD, KP_COUNT
    };
    struct KProfBucketAcc {
        double gpu_ms = 0.0;
        double wall_ms = 0.0;
        uint64_t calls = 0u; // kernel dispatches attributed to this bucket
    };
    struct KernelProfile {
        KProfBucketAcc prefill[KP_COUNT];
        KProfBucketAcc decode[KP_COUNT];
        uint64_t command_buffers = 0u;
        uint64_t prefill_units = 0u; // batched chunks or sequential prompt tokens
        uint64_t decode_steps = 0u;  // decode forwards (greedy or teacher-forced)
    };
    KernelProfile kprof;
    const bool kprof_prefill_is_batched = use_batched_prefill;
    auto kprof_name = [&](bool prefill_phase, int b) -> const char* {
        const bool gemm = prefill_phase && kprof_prefill_is_batched;
        switch (b) {
            case KP_EMBED:         return "embed";
            case KP_RMSNORM_RESID: return "rmsnorm_resid";
            case KP_QKV:           return gemm ? "qkv_gemm" : "qkv_gemv";
            case KP_QK_ROPE_KV:    return "qk_rope_kv";
            case KP_ATTN:          return gemm ? "prefill_causal_attn" : "decode_attn";
            case KP_OPROJ:         return gemm ? "o_proj_gemm" : "o_proj_gemv";
            case KP_MLP_GATE_UP:   return gemm ? "mlp_gate_up_gemm" : "mlp_gate_up_gemv";
            case KP_SWIGLU:        return "swiglu";
            case KP_MLP_DOWN:      return gemm ? "mlp_down_gemm" : "mlp_down_gemv";
            case KP_LM_HEAD:       return "lm_head";
            default:               return "?";
        }
    };

    // Runs one bucket in its own command buffer, inside its own autorelease pool
    // (so finished command buffers are released immediately, not accumulated).
    auto kprof_run_bucket = [&](KProfBucketAcc& acc, uint64_t dispatches,
                                void (^encode_bucket)(id<MTLComputeCommandEncoder>)) -> double {
        double gpu_ms = 0.0;
        const auto tb0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_bucket(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const double g0 = [cb GPUStartTime];
            const double g1 = [cb GPUEndTime];
            gpu_ms = (g1 > g0) ? ((g1 - g0) * 1000.0) : 0.0;
        }
        const auto tb1 = std::chrono::steady_clock::now();
        acc.gpu_ms  += gpu_ms;
        acc.wall_ms += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
        acc.calls   += dispatches;
        ++kprof.command_buffers;
        return gpu_ms;
    };

    // Profiled token forward (sequential prefill token or decode token).
    // Same kernels, buffers, params and dispatch sizes as forward_token_gpu.
    auto forward_token_gpu_profiled = [&](uint32_t tok_id, uint32_t pos, bool compute_logits,
                                          bool prefill_phase,
                                          double& out_gpu_ms, double& out_wall_ms) -> bool {
        if (tok_id >= V || pos >= max_seq) return false;
        KProfBucketAcc* P = prefill_phase ? kprof.prefill : kprof.decode;
        double gpu_sum = 0.0;
        const auto tw0 = std::chrono::steady_clock::now();

        // 0. CPU embedding lookup + upload (no GPU dispatch on the token path)
        {
            const auto te0 = std::chrono::steady_clock::now();
            std::vector<uint16_t> h0;
            model.embed_lookup(tok_id, h0);
            std::memcpy([bH contents], h0.data(), D * 2u);
            const auto te1 = std::chrono::steady_clock::now();
            P[KP_EMBED].wall_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();
            P[KP_EMBED].calls   += 1u;
        }

        auto encGemvP = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bW, id<MTLBuffer> bX, id<MTLBuffer> bY,
                            id<MTLBuffer> bBias, uint32_t M_out, uint32_t K_in) {
            const GemvParams gp{M_out, K_in, K_in / A7_Q4_GROUP_SIZE, 0u};
            if (bBias != nil) {
                [enc setComputePipelineState:psoGemvBias];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc setBuffer:bBias offset:0 atIndex:4];
            } else {
                [enc setComputePipelineState:psoGemv];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake((M_out + 15u) / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        };

        for (uint32_t l = 0; l < n_L; ++l) {
            const MetalLayerBuffers& ml = mlayers[l];

            gpu_sum += kprof_run_bucket(P[KP_RMSNORM_RESID], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const RmsNormParams rn_in{D, eps, 0u, 0u};
                [enc setComputePipelineState:psoRmsNorm];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bH offset:0 atIndex:1];
                [enc setBuffer:ml.input_ln offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBytes:&rn_in length:sizeof(rn_in) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });

            gpu_sum += kprof_run_bucket(P[KP_QKV], 3u, ^(id<MTLComputeCommandEncoder> enc) {
                encGemvP(enc, ml.q_w, bNorm, bQ, ml.q_b, q_dim, D);
                encGemvP(enc, ml.k_w, bNorm, bK, ml.k_b, kv_dim, D);
                encGemvP(enc, ml.v_w, bNorm, bV, ml.v_b, kv_dim, D);
            });

            const uint64_t rope_disp = 1u + (ml.q_norm != nil ? 1u : 0u) + (ml.k_norm != nil ? 1u : 0u);
            gpu_sum += kprof_run_bucket(P[KP_QK_ROPE_KV], rope_disp, ^(id<MTLComputeCommandEncoder> enc) {
                if (ml.q_norm != nil) {
                    const RmsNormParams rn_q{hd, eps, n_h, 0u};
                    [enc setComputePipelineState:psoQkNorm];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:ml.q_norm offset:0 atIndex:1];
                    [enc setBytes:&rn_q length:sizeof(rn_q) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                if (ml.k_norm != nil) {
                    const RmsNormParams rn_k{hd, eps, n_kv, 0u};
                    [enc setComputePipelineState:psoQkNorm];
                    [enc setBuffer:bK offset:0 atIndex:0];
                    [enc setBuffer:ml.k_norm offset:0 atIndex:1];
                    [enc setBytes:&rn_k length:sizeof(rn_k) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                const RopeKvParams rp{n_h, n_kv, hd, pos, max_seq, theta, 1.0f, 0u};
                [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoRopeF16 : psoRopeF32];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bK offset:0 atIndex:1];
                [enc setBuffer:bV offset:0 atIndex:2];
                [enc setBuffer:bQRot offset:0 atIndex:3];
                [enc setBuffer:ml.k_cache offset:0 atIndex:4];
                [enc setBuffer:ml.v_cache offset:0 atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_h + n_kv, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });

            const uint32_t seq_len_now = pos + 1u;
            const uint32_t eff_splits = resolve_split_kv_count(split_kv_mode, seq_len_now);
            gpu_sum += kprof_run_bucket(P[KP_ATTN], (eff_splits > 1u) ? 2u : 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const DecodeAttnParams ap{n_h, n_kv, hd, seq_len_now, max_seq, eff_splits, attn_scale, 0u};
                if (eff_splits > 1u) {
                    [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoAttnF16Split : psoAttnF32Split];
                    [enc setBuffer:bQRot offset:0 atIndex:0];
                    [enc setBuffer:ml.k_cache offset:0 atIndex:1];
                    [enc setBuffer:ml.v_cache offset:0 atIndex:2];
                    [enc setBuffer:bAttnPm offset:0 atIndex:3];
                    [enc setBuffer:bAttnPl offset:0 atIndex:4];
                    [enc setBuffer:bAttnPo offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, eff_splits, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:psoAttnReduce];
                    [enc setBuffer:bAttnPm offset:0 atIndex:0];
                    [enc setBuffer:bAttnPl offset:0 atIndex:1];
                    [enc setBuffer:bAttnPo offset:0 atIndex:2];
                    [enc setBuffer:bAttnCtx offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                } else {
                    [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoAttnF16 : psoAttnF32];
                    [enc setBuffer:bQRot offset:0 atIndex:0];
                    [enc setBuffer:ml.k_cache offset:0 atIndex:1];
                    [enc setBuffer:ml.v_cache offset:0 atIndex:2];
                    [enc setBuffer:bAttnCtx offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            });

            gpu_sum += kprof_run_bucket(P[KP_OPROJ], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                encGemvP(enc, ml.o_w, bAttnCtx, bOOut, nil, D, q_dim);
            });

            gpu_sum += kprof_run_bucket(P[KP_RMSNORM_RESID], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const RmsNormParams rn_post{D, eps, 1u, 0u};
                [enc setComputePipelineState:psoRmsNorm];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bOOut offset:0 atIndex:1];
                [enc setBuffer:ml.post_attn_ln offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBytes:&rn_post length:sizeof(rn_post) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });

            gpu_sum += kprof_run_bucket(P[KP_MLP_GATE_UP], 2u, ^(id<MTLComputeCommandEncoder> enc) {
                encGemvP(enc, ml.gate_w, bNorm, bGate, nil, inter, D);
                encGemvP(enc, ml.up_w,   bNorm, bUp,   nil, inter, D);
            });

            gpu_sum += kprof_run_bucket(P[KP_SWIGLU], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const SiluMulParams sp{inter, 0u, 0u, 0u};
                [enc setComputePipelineState:psoSiluMul];
                [enc setBuffer:bGate offset:0 atIndex:0];
                [enc setBuffer:bUp offset:0 atIndex:1];
                [enc setBuffer:bSilu offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });

            gpu_sum += kprof_run_bucket(P[KP_MLP_DOWN], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                encGemvP(enc, ml.down_w, bSilu, bMlpOut, nil, D, inter);
            });

            gpu_sum += kprof_run_bucket(P[KP_RMSNORM_RESID], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const SiluMulParams rp_add{D, 0u, 0u, 0u};
                [enc setComputePipelineState:psoAddRes];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bMlpOut offset:0 atIndex:1];
                [enc setBytes:&rp_add length:sizeof(rp_add) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
        }

        if (compute_logits) {
            gpu_sum += kprof_run_bucket(P[KP_RMSNORM_RESID], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const RmsNormParams rn_fin{D, eps, 0u, 0u};
                [enc setComputePipelineState:psoRmsNorm];
                [enc setBuffer:bH offset:0 atIndex:0];
                [enc setBuffer:bH offset:0 atIndex:1];
                [enc setBuffer:bFinalLn offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBytes:&rn_fin length:sizeof(rn_fin) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            gpu_sum += kprof_run_bucket(P[KP_LM_HEAD], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const GemvParams gp_lm{V, D, D / A7_Q4_GROUP_SIZE, 0u};
                [enc setComputePipelineState:psoGemvF32];
                [enc setBuffer:bLmW offset:0 atIndex:0];
                [enc setBuffer:bNorm offset:0 atIndex:1];
                [enc setBuffer:bLogits offset:0 atIndex:2];
                [enc setBytes:&gp_lm length:sizeof(gp_lm) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((V + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            });
        }
        const auto tw1 = std::chrono::steady_clock::now();
        out_wall_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        out_gpu_ms = gpu_sum;
        if (prefill_phase) ++kprof.prefill_units; else ++kprof.decode_steps;
        return true;
    };

    // Profiled batched prefill chunk. Same kernels/dispatch sizes as forward_prefill_chunk_gpu.
    auto forward_prefill_chunk_gpu_profiled = [&](const uint32_t* tok_ptr, uint32_t C, uint32_t pos0,
                                                  bool compute_last_logits,
                                                  double& out_gpu_ms, double& out_wall_ms) -> bool {
        if (C == 0u || C > max_chunk || pos0 + C > max_seq) return false;
        for (uint32_t t = 0; t < C; ++t) {
            if (tok_ptr[t] >= V) return false;
        }
        KProfBucketAcc* P = kprof.prefill;
        double gpu_sum = 0.0;
        const auto tw0 = std::chrono::steady_clock::now();
        std::memcpy([bTokIds contents], tok_ptr, static_cast<size_t>(C) * sizeof(uint32_t));

        gpu_sum += kprof_run_bucket(P[KP_EMBED], 1u, ^(id<MTLComputeCommandEncoder> enc) {
            const PrefillEmbedParams ep{C, D, D / A7_Q4_GROUP_SIZE, V};
            if (model.embed_is_q4) {
                [enc setComputePipelineState:psoEmbedBatchQ4];
                [enc setBuffer:bEmbedQ4 offset:0 atIndex:0];
                [enc setBuffer:bTokIds offset:0 atIndex:1];
                [enc setBuffer:bH_c offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(D / A7_Q4_GROUP_SIZE, C, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:psoEmbedBatch16];
                [enc setBuffer:bEmbedF16 offset:0 atIndex:0];
                [enc setBuffer:bTokIds offset:0 atIndex:1];
                [enc setBuffer:bH_c offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, C, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });

        auto encGemmP = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bW, id<MTLBuffer> bX, id<MTLBuffer> bY,
                            id<MTLBuffer> bBias, uint32_t N_out, uint32_t K_in) {
            const Q4GemmParams gp{C, N_out, K_in, K_in / A7_Q4_GROUP_SIZE,
                                  (bBias != nil) ? 1u : 0u, 0u, 0u, 0u};
            [enc setComputePipelineState:psoGemmF16];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bX offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc setBuffer:(bBias != nil ? bBias : bY) offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N_out + 31u) / 32u, (C + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        };

        for (uint32_t l = 0; l < n_L; ++l) {
            const MetalLayerBuffers& ml = mlayers[l];

            gpu_sum += kprof_run_bucket(P[KP_RMSNORM_RESID], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const PrefillRmsNormParams rn_in{D, eps, 0u, C};
                [enc setComputePipelineState:psoRmsBatch];
                [enc setBuffer:bH_c offset:0 atIndex:0];
                [enc setBuffer:bH_c offset:0 atIndex:1];
                [enc setBuffer:ml.input_ln offset:0 atIndex:2];
                [enc setBuffer:bNorm_c offset:0 atIndex:3];
                [enc setBytes:&rn_in length:sizeof(rn_in) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });

            gpu_sum += kprof_run_bucket(P[KP_QKV], 3u, ^(id<MTLComputeCommandEncoder> enc) {
                encGemmP(enc, ml.q_w, bNorm_c, bQ_c, ml.q_b, q_dim, D);
                encGemmP(enc, ml.k_w, bNorm_c, bK_c, ml.k_b, kv_dim, D);
                encGemmP(enc, ml.v_w, bNorm_c, bV_c, ml.v_b, kv_dim, D);
            });

            const uint64_t rope_disp = 1u + (ml.q_norm != nil ? 1u : 0u) + (ml.k_norm != nil ? 1u : 0u);
            gpu_sum += kprof_run_bucket(P[KP_QK_ROPE_KV], rope_disp, ^(id<MTLComputeCommandEncoder> enc) {
                if (ml.q_norm != nil) {
                    const PrefillQkNormParams qkn{hd, eps, n_h, C};
                    [enc setComputePipelineState:psoQkNormBatch];
                    [enc setBuffer:bQ_c offset:0 atIndex:0];
                    [enc setBuffer:ml.q_norm offset:0 atIndex:1];
                    [enc setBytes:&qkn length:sizeof(qkn) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_h, C, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                if (ml.k_norm != nil) {
                    const PrefillQkNormParams qkn{hd, eps, n_kv, C};
                    [enc setComputePipelineState:psoQkNormBatch];
                    [enc setBuffer:bK_c offset:0 atIndex:0];
                    [enc setBuffer:ml.k_norm offset:0 atIndex:1];
                    [enc setBytes:&qkn length:sizeof(qkn) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_kv, C, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                const PrefillRopeKvParams rp{n_h, n_kv, hd, pos0, max_seq, C, theta, 1.0f};
                [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoRopeBatchF16 : psoRopeBatchF32];
                [enc setBuffer:bQ_c offset:0 atIndex:0];
                [enc setBuffer:bK_c offset:0 atIndex:1];
                [enc setBuffer:bV_c offset:0 atIndex:2];
                [enc setBuffer:bQRot_c offset:0 atIndex:3];
                [enc setBuffer:ml.k_cache offset:0 atIndex:4];
                [enc setBuffer:ml.v_cache offset:0 atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_h + n_kv, C, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });

            gpu_sum += kprof_run_bucket(P[KP_ATTN], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const PrefillAttnParams ap{n_h, n_kv, hd, pos0, C, max_seq, attn_scale, 0u};
                [enc setComputePipelineState:(kv_fmt == E2eKvFormat::FP16) ? psoAttnBatchF16 : psoAttnBatchF32];
                [enc setBuffer:bQRot_c offset:0 atIndex:0];
                [enc setBuffer:ml.k_cache offset:0 atIndex:1];
                [enc setBuffer:ml.v_cache offset:0 atIndex:2];
                [enc setBuffer:bAttnCtx_c offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((C + 15u) / 16u, n_h, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });

            gpu_sum += kprof_run_bucket(P[KP_OPROJ], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                encGemmP(enc, ml.o_w, bAttnCtx_c, bOOut_c, nil, D, q_dim);
            });

            gpu_sum += kprof_run_bucket(P[KP_RMSNORM_RESID], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const PrefillRmsNormParams rn_post{D, eps, 1u, C};
                [enc setComputePipelineState:psoRmsBatch];
                [enc setBuffer:bH_c offset:0 atIndex:0];
                [enc setBuffer:bOOut_c offset:0 atIndex:1];
                [enc setBuffer:ml.post_attn_ln offset:0 atIndex:2];
                [enc setBuffer:bNorm_c offset:0 atIndex:3];
                [enc setBytes:&rn_post length:sizeof(rn_post) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });

            gpu_sum += kprof_run_bucket(P[KP_MLP_GATE_UP], 2u, ^(id<MTLComputeCommandEncoder> enc) {
                encGemmP(enc, ml.gate_w, bNorm_c, bGate_c, nil, inter, D);
                encGemmP(enc, ml.up_w,   bNorm_c, bUp_c,   nil, inter, D);
            });

            gpu_sum += kprof_run_bucket(P[KP_SWIGLU], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const SiluMulParams sp{C * inter, 0u, 0u, 0u};
                [enc setComputePipelineState:psoSwigluBatch];
                [enc setBuffer:bGate_c offset:0 atIndex:0];
                [enc setBuffer:bUp_c offset:0 atIndex:1];
                [enc setBuffer:bSilu_c offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((C * inter + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });

            gpu_sum += kprof_run_bucket(P[KP_MLP_DOWN], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                encGemmP(enc, ml.down_w, bSilu_c, bMlpOut_c, nil, D, inter);
            });

            gpu_sum += kprof_run_bucket(P[KP_RMSNORM_RESID], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const SiluMulParams rp_add{C * D, 0u, 0u, 0u};
                [enc setComputePipelineState:psoAddResBatch];
                [enc setBuffer:bH_c offset:0 atIndex:0];
                [enc setBuffer:bMlpOut_c offset:0 atIndex:1];
                [enc setBytes:&rp_add length:sizeof(rp_add) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((C * D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
        }

        if (compute_last_logits) {
            gpu_sum += kprof_run_bucket(P[KP_RMSNORM_RESID], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const NSUInteger last_off = static_cast<NSUInteger>(C - 1u) * static_cast<NSUInteger>(D) * 2u;
                const RmsNormParams rn_fin{D, eps, 0u, 0u};
                [enc setComputePipelineState:psoRmsNorm];
                [enc setBuffer:bH_c offset:last_off atIndex:0];
                [enc setBuffer:bH_c offset:last_off atIndex:1];
                [enc setBuffer:bFinalLn offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBytes:&rn_fin length:sizeof(rn_fin) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            gpu_sum += kprof_run_bucket(P[KP_LM_HEAD], 1u, ^(id<MTLComputeCommandEncoder> enc) {
                const GemvParams gp_lm{V, D, D / A7_Q4_GROUP_SIZE, 0u};
                [enc setComputePipelineState:psoGemvF32];
                [enc setBuffer:bLmW offset:0 atIndex:0];
                [enc setBuffer:bNorm offset:0 atIndex:1];
                [enc setBuffer:bLogits offset:0 atIndex:2];
                [enc setBytes:&gp_lm length:sizeof(gp_lm) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((V + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            });
        }
        const auto tw1 = std::chrono::steady_clock::now();
        out_wall_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        out_gpu_ms = gpu_sum;
        ++kprof.prefill_units;
        return true;
    };

    auto kprof_print = [&](bool tf_mode) {
        auto totals = [&](const KProfBucketAcc* P, double& g, double& w, uint64_t& c) {
            g = 0.0; w = 0.0; c = 0u;
            for (int b = 0; b < KP_COUNT; ++b) { g += P[b].gpu_ms; w += P[b].wall_ms; c += P[b].calls; }
        };
        auto print_phase = [&](const char* phase, bool prefill_phase, const KProfBucketAcc* P, uint64_t units) {
            double tg = 0.0, tw = 0.0; uint64_t tc = 0u;
            totals(P, tg, tw, tc);
            std::printf("----------------------------------------------------------------------------------------------------\n");
            std::printf(" KERNEL_PROFILE %s | units=%llu | sum_bucket_gpu_ms=%.3f | sum_bucket_wall_ms=%.3f | dispatches=%llu\n",
                        phase, static_cast<unsigned long long>(units), tg, tw, static_cast<unsigned long long>(tc));
            std::printf("   %-20s %12s %10s %12s %10s\n", "bucket", "gpu_ms", "% of phase", "wall_ms", "calls");
            for (int b = 0; b < KP_COUNT; ++b) {
                const double pct = (tg > 0.0) ? (100.0 * P[b].gpu_ms / tg) : 0.0;
                std::printf("   %-20s %12.3f %9.2f%% %12.3f %10llu\n", kprof_name(prefill_phase, b),
                            P[b].gpu_ms, pct, P[b].wall_ms, static_cast<unsigned long long>(P[b].calls));
            }
            std::printf("   %-20s %12.3f %9.2f%% %12.3f %10llu\n", "total", tg, (tg > 0.0) ? 100.0 : 0.0, tw,
                        static_cast<unsigned long long>(tc));
        };
        std::printf("====================================================================================================\n");
        std::printf(" KERNEL_PROFILE (--profile-kernels) | timer=cb.GPUStartTime/GPUEndTime | prefill_mode=%s | kv_dtype=%s | split_kv=%s | profiled_command_buffers=%llu\n",
                    prefill_mode_name(eff_prefill_mode), e2e_kv_format_name(kv_fmt), split_kv_label.c_str(),
                    static_cast<unsigned long long>(kprof.command_buffers));
        std::printf(" NOTE: profiled path uses 1 command buffer per (layer, bucket); timings include per-CB submit/wait overhead. Profiled-run totals are NOT benchmark numbers. Hardware: CI_MEASURED_M1 only from macos-15.\n");
        if (!kprof_prefill_is_batched) {
            std::printf(" NOTE: sequential prefill runs the token-by-token decode kernels, so prefill buckets use GEMV/decode_attn names.\n");
        }
        std::printf(" NOTE: decode-path 'embed' is a CPU lookup + upload (gpu_ms=0, wall_ms only).\n");
        print_phase("PREFILL", true, kprof.prefill, kprof.prefill_units);
        print_phase(tf_mode ? "DECODE (teacher-forced forwards)" : "DECODE", false, kprof.decode, kprof.decode_steps);
        std::printf("====================================================================================================\n");
    };

    auto kprof_json = [&](bool tf_mode) -> std::string {
        auto phase_json = [&](bool prefill_phase, const KProfBucketAcc* P, uint64_t units) -> std::string {
            double tg = 0.0, tw = 0.0; uint64_t tc = 0u;
            for (int b = 0; b < KP_COUNT; ++b) { tg += P[b].gpu_ms; tw += P[b].wall_ms; tc += P[b].calls; }
            char buf[512];
            std::string out = "{";
            std::snprintf(buf, sizeof(buf), "\"units\":%llu,", static_cast<unsigned long long>(units));
            out += buf;
            for (int b = 0; b < KP_COUNT; ++b) {
                const double pct = (tg > 0.0) ? (100.0 * P[b].gpu_ms / tg) : 0.0;
                std::snprintf(buf, sizeof(buf), "\"%s\":{\"gpu_ms\":%.3f,\"pct\":%.2f,\"wall_ms\":%.3f,\"calls\":%llu},",
                              kprof_name(prefill_phase, b), P[b].gpu_ms, pct, P[b].wall_ms,
                              static_cast<unsigned long long>(P[b].calls));
                out += buf;
            }
            std::snprintf(buf, sizeof(buf), "\"total\":{\"gpu_ms\":%.3f,\"pct\":%.2f,\"wall_ms\":%.3f,\"calls\":%llu}}",
                          tg, (tg > 0.0) ? 100.0 : 0.0, tw, static_cast<unsigned long long>(tc));
            out += buf;
            return out;
        };
        std::string out = ",\"kernel_profile\":{\"timer\":\"GPUStartTime/GPUEndTime\",\"profiled_command_buffers\":";
        out += std::to_string(static_cast<unsigned long long>(kprof.command_buffers));
        out += ",\"prefill\":" + phase_json(true, kprof.prefill, kprof.prefill_units);
        out += tf_mode ? ",\"decode_teacher_forced\":" : ",\"decode\":";
        out += phase_json(false, kprof.decode, kprof.decode_steps);
        out += "}";
        return out;
    };

    // Optional untimed warm-up runs (for warm-to-warm alternating speed trials)
    for (uint32_t w = 0; w < warmup_runs; ++w) {
        uint32_t wpos = 0u;
        double dg = 0.0, dw = 0.0;
        if (use_batched_prefill) {
            while (wpos < static_cast<uint32_t>(prompt_ids.size())) {
                const uint32_t rem = static_cast<uint32_t>(prompt_ids.size()) - wpos;
                const uint32_t c_len = std::min(rem, prefill_chunk_req);
                const bool is_last = (wpos + c_len == static_cast<uint32_t>(prompt_ids.size()));
                forward_prefill_chunk_gpu(prompt_ids.data() + wpos, c_len, wpos, is_last, dg, dw);
                wpos += c_len;
            }
        } else {
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                forward_token_gpu(prompt_ids[i], wpos++, (i + 1u == prompt_ids.size()), dg, dw);
            }
        }
        std::vector<float> wlog(V, 0.0f);
        std::memcpy(wlog.data(), [bLogits contents], V * sizeof(float));
        const uint32_t w_steps = std::min(max_new_tokens, 8u);
        for (uint32_t s = 0; s + 1u < w_steps; ++s) {
            float dummy_max = 0.0f;
            const uint32_t ntok = argmax_f32(wlog, dummy_max);
            forward_token_gpu(ntok, wpos++, true, dg, dw);
            std::memcpy(wlog.data(), [bLogits contents], V * sizeof(float));
        }
    }

    uint32_t pos = 0u;
    double prefill_gpu_ms = 0.0, prefill_wall_ms = 0.0;
    if (use_batched_prefill) {
        while (pos < static_cast<uint32_t>(prompt_ids.size())) {
            const uint32_t rem = static_cast<uint32_t>(prompt_ids.size()) - pos;
            const uint32_t c_len = std::min(rem, prefill_chunk_req);
            const bool is_last = (pos + c_len == static_cast<uint32_t>(prompt_ids.size()));
            double g_ms = 0.0, w_ms = 0.0;
            const bool pf_ok = profile_kernels
                ? forward_prefill_chunk_gpu_profiled(prompt_ids.data() + pos, c_len, pos, is_last, g_ms, w_ms)
                : forward_prefill_chunk_gpu(prompt_ids.data() + pos, c_len, pos, is_last, g_ms, w_ms);
            if (!pf_ok) {
                std::fprintf(stderr, "[ERROR] Metal forward_prefill_chunk_gpu failed at pos0=%u len=%u\n", pos, c_len);
                return 1;
            }
            prefill_gpu_ms  += g_ms;
            prefill_wall_ms += w_ms;
            pos += c_len;
        }
    } else {
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            const bool need_logits = (i + 1u == prompt_ids.size());
            double g_ms = 0.0, w_ms = 0.0;
            const bool sq_ok = profile_kernels
                ? forward_token_gpu_profiled(prompt_ids[i], pos++, need_logits, true, g_ms, w_ms)
                : forward_token_gpu(prompt_ids[i], pos++, need_logits, g_ms, w_ms);
            if (!sq_ok) {
                std::fprintf(stderr, "[ERROR] Metal forward_token_gpu failed during prefill at pos=%u\n", pos - 1u);
                return 1;
            }
            prefill_gpu_ms  += g_ms;
            prefill_wall_ms += w_ms;
        }
    }

    std::vector<float> logits(V, 0.0f);
    std::memcpy(logits.data(), [bLogits contents], V * sizeof(float));
    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "[ERROR] failed to open --dump-logits path: %s\n", dump_logits_path.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(logits.data()),
                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }

    // Teacher-forced mode: feed the exact provided token IDs at each step
    // (instead of our own argmax) and dump every step's full FP32 logit vector.
    if (!teacher_force_csv.empty() || !teacher_force_file.empty()) {
        std::vector<uint32_t> tf_ids = tf_ids_early; // resolved before KV-cache sizing
        const std::string tf_ids_hash = fnv1a64_prompt_ids_hex(tf_ids);
        std::ofstream tfofs;
        if (!dump_step_logits_path.empty()) {
            tfofs.open(dump_step_logits_path, std::ios::binary);
            if (!tfofs) {
                std::fprintf(stderr, "[ERROR] failed to open --dump-tf-logits/--dump-step-logits path: %s\n",
                             dump_step_logits_path.c_str());
                return 1;
            }
        }
        std::vector<uint32_t> tf_top1;
        std::vector<float> tf_top1_val;
        tf_top1.reserve(tf_ids.size());
        tf_top1_val.reserve(tf_ids.size());
        for (size_t s = 0; s < tf_ids.size(); ++s) {
            if (tfofs.is_open()) {
                tfofs.write(reinterpret_cast<const char*>(logits.data()),
                            static_cast<std::streamsize>(logits.size() * sizeof(float)));
            }
            float top1_val = 0.0f;
            const uint32_t top1 = argmax_f32(logits, top1_val);
            if (!std::isfinite(top1_val)) {
                std::fprintf(stderr, "[ERROR] Non-finite logit at teacher-forced step %zu!\n", s);
                return 1;
            }
            tf_top1.push_back(top1);
            tf_top1_val.push_back(top1_val);
            if (s + 1u < tf_ids.size()) {
                double g_ms = 0.0, w_ms = 0.0;
                const bool tf_ok = profile_kernels
                    ? forward_token_gpu_profiled(tf_ids[s], pos++, true, false, g_ms, w_ms)
                    : forward_token_gpu(tf_ids[s], pos++, true, g_ms, w_ms);
                if (!tf_ok) {
                    std::fprintf(stderr, "[ERROR] Metal forward failed at teacher-forced step %zu\n", s);
                    return 1;
                }
                std::memcpy(logits.data(), [bLogits contents], V * sizeof(float));
            }
        }
        if (tfofs.is_open()) tfofs.close();
        std::printf(" TEACHER_FORCED: tf_steps=%zu | tf_ids_hash=%s | vocab=%u | kv_dtype=%s | prefill_mode=%s | prefill_chunk_size=%u | tf_logits=%s\n",
                    tf_ids.size(), tf_ids_hash.c_str(), V, e2e_kv_format_name(kv_fmt),
                    prefill_mode_name(eff_prefill_mode), eff_prefill_chunk,
                    dump_step_logits_path.empty() ? "(none)" : dump_step_logits_path.c_str());
        std::printf(" TF_TOP1=");
        for (size_t i = 0; i < tf_top1.size(); ++i) std::printf("%s%u", (i == 0u) ? "" : ",", tf_top1[i]);
        std::printf("\n");
        std::printf(" M1_E2E_TF|provenance=CI_MEASURED_M1|kv_fmt=%s|kv_dtype=%s|split_kv=%s|prompt_tokens=%zu|prompt_len=%zu|prompt_ids_hash=%s|prompt_source=%s|prefill_mode=%s|prefill_chunk_size=%u|tf_steps=%zu|tf_ids_hash=%s|vocab=%u\n",
                    e2e_kv_format_name(kv_fmt), e2e_kv_format_name(kv_fmt), split_kv_label.c_str(),
                    prompt_ids.size(), prompt_ids.size(), prompt_ids_hash.c_str(), prompt_source.c_str(),
                    prefill_mode_name(eff_prefill_mode), eff_prefill_chunk,
                    tf_ids.size(), tf_ids_hash.c_str(), V);
        if (profile_kernels) kprof_print(true);
        if (emit_json) {
            const std::string kp_json = profile_kernels ? kprof_json(true) : std::string();
            std::printf("{\"provenance\":\"CI_MEASURED_M1\",\"mode\":\"teacher_forced\",\"checkpoint\":\"%s\",\"model_type\":\"%s\",\"kv_dtype\":\"%s\",\"split_kv\":\"%s\",\"prompt_len\":%zu,\"prompt_ids_hash\":\"%s\",\"prompt_source\":\"%s\",\"prefill_mode\":\"%s\",\"prefill_chunk_size\":%u,\"prefill_gpu_ms\":%.3f,\"prefill_wall_ms\":%.3f,\"tf_steps\":%zu,\"tf_ids_hash\":\"%s\",\"vocab\":%u%s}\n",
                        checkpoint_dir.c_str(), model.cfg.model_type.c_str(),
                        e2e_kv_format_name(kv_fmt), split_kv_label.c_str(),
                        prompt_ids.size(), prompt_ids_hash.c_str(), prompt_source.c_str(),
                        prefill_mode_name(eff_prefill_mode), eff_prefill_chunk,
                        prefill_gpu_ms, prefill_wall_ms,
                        tf_ids.size(), tf_ids_hash.c_str(), V, kp_json.c_str());
        }
        return 0;
    }

    std::vector<uint32_t> gen_ids;
    std::vector<float> gen_top1_logits;
    gen_ids.reserve(max_new_tokens);
    gen_top1_logits.reserve(max_new_tokens);

    double decode_gpu_ms = 0.0, decode_wall_ms = 0.0;
    uint32_t decode_steps = 0u;
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        float top1_val = 0.0f;
        const uint32_t next_tok = argmax_f32(logits, top1_val);
        if (!std::isfinite(top1_val)) {
            std::fprintf(stderr, "[ERROR] Non-finite logit encountered at decode step %u!\n", step);
            return 1;
        }
        gen_ids.push_back(next_tok);
        gen_top1_logits.push_back(top1_val);

        if (eos_stop && model.cfg.eos_token_id != 0u && next_tok == model.cfg.eos_token_id) {
            break;
        }
        if (step + 1u < max_new_tokens) {
            double g_ms = 0.0, w_ms = 0.0;
            const bool dc_ok = profile_kernels
                ? forward_token_gpu_profiled(next_tok, pos++, true, false, g_ms, w_ms)
                : forward_token_gpu(next_tok, pos++, true, g_ms, w_ms);
            if (!dc_ok) {
                std::fprintf(stderr, "[ERROR] Metal forward_token_gpu failed during decode at pos=%u\n", pos - 1u);
                return 1;
            }
            decode_gpu_ms  += g_ms;
            decode_wall_ms += w_ms;
            ++decode_steps;
            std::memcpy(logits.data(), [bLogits contents], V * sizeof(float));
        }
    }

    const double prefill_gpu_tok_s  = (!prompt_ids.empty() && prefill_gpu_ms  > 0.0) ? (static_cast<double>(prompt_ids.size()) * 1000.0 / prefill_gpu_ms)  : 0.0;
    const double prefill_wall_tok_s = (!prompt_ids.empty() && prefill_wall_ms > 0.0) ? (static_cast<double>(prompt_ids.size()) * 1000.0 / prefill_wall_ms) : 0.0;
    const double gpu_tok_s  = (decode_steps > 0u && decode_gpu_ms  > 0.0) ? (static_cast<double>(decode_steps) * 1000.0 / decode_gpu_ms)  : 0.0;
    const double wall_tok_s = (decode_steps > 0u && decode_wall_ms > 0.0) ? (static_cast<double>(decode_steps) * 1000.0 / decode_wall_ms) : 0.0;
    const double gpu_ms_tok = (decode_steps > 0u) ? (decode_gpu_ms / static_cast<double>(decode_steps)) : 0.0;
    const double wall_ms_tok = (decode_steps > 0u) ? (decode_wall_ms / static_cast<double>(decode_steps)) : 0.0;
    const uint32_t eff_splits_end = resolve_split_kv_count(split_kv_mode, pos);

    std::printf(" Prefill      : %zu prompt tokens in %.2f ms GPU (%.2f tok/s) / %.2f ms wall (%.2f tok/s) (CI_MEASURED_M1)\n",
                prompt_ids.size(), prefill_gpu_ms, prefill_gpu_tok_s, prefill_wall_ms, prefill_wall_tok_s);
    std::printf(" Prompt IDs   : prompt_len=%zu | prompt_ids_hash=%s | prompt_source=%s | prefill_mode=%s | prefill_chunk_size=%u | kv_dtype=%s\n",
                prompt_ids.size(), prompt_ids_hash.c_str(), prompt_source.c_str(),
                prefill_mode_name(eff_prefill_mode), eff_prefill_chunk, e2e_kv_format_name(kv_fmt));
    std::printf(" Decode       : %zu generated tokens (%u forward steps: %.2f ms/tok GPU = %.2f tok/s | %.2f ms/tok wall = %.2f tok/s, CI_MEASURED_M1)\n",
                gen_ids.size(), decode_steps, gpu_ms_tok, gpu_tok_s, wall_ms_tok, wall_tok_s);
    std::printf(" First Top-1  : token_id=%u | logit=%.6f\n", gen_ids[0], gen_top1_logits[0]);
    std::printf(" GEN_IDS=");
    for (size_t i = 0; i < gen_ids.size(); ++i) {
        std::printf("%s%u", (i == 0u) ? "" : ",", gen_ids[i]);
    }
    std::printf("\n");
    std::printf(" GEN_LOGITS=");
    for (size_t i = 0; i < gen_top1_logits.size(); ++i) {
        std::printf("%s%.4f", (i == 0u) ? "" : ",", gen_top1_logits[i]);
    }
    std::printf("\n");
    std::printf(" M1_E2E_METAL|provenance=CI_MEASURED_M1|kv_fmt=%s|kv_dtype=%s|split_kv=%s|split_kv_eff=%u|kv_bytes=%zu|no_cache=%u|load_ms=%.2f|peak_rss_bytes=%llu|prompt_len=%zu|prompt_ids_hash=%s|prompt_source=%s|prefill_mode=%s|prefill_chunk_size=%u|prompt_tokens=%zu|gen_tokens=%zu|decode_steps=%u|prefill_gpu_ms=%.2f|prefill_wall_ms=%.2f|prefill_gpu_tok_s=%.3f|prefill_wall_tok_s=%.3f|decode_gpu_ms=%.2f|decode_wall_ms=%.2f|gpu_ms_tok=%.3f|wall_ms_tok=%.3f|gpu_tok_s=%.3f|wall_tok_s=%.3f|first_tok=%u|first_logit=%.6f\n",
                e2e_kv_format_name(kv_fmt), e2e_kv_format_name(kv_fmt), split_kv_label.c_str(), eff_splits_end, total_kv_bytes,
                load_opts.no_cache ? 1u : 0u, load_ms, static_cast<unsigned long long>(model.load_io_stats.peak_rss_bytes),
                prompt_ids.size(), prompt_ids_hash.c_str(), prompt_source.c_str(),
                prefill_mode_name(eff_prefill_mode), eff_prefill_chunk,
                prompt_ids.size(), gen_ids.size(), decode_steps,
                prefill_gpu_ms, prefill_wall_ms, prefill_gpu_tok_s, prefill_wall_tok_s,
                decode_gpu_ms, decode_wall_ms,
                gpu_ms_tok, wall_ms_tok, gpu_tok_s, wall_tok_s,
                gen_ids[0], gen_top1_logits[0]);
    const std::string kp_json = profile_kernels ? kprof_json(false) : std::string();
    if (profile_kernels) kprof_print(false);
    if (emit_json) {
        std::printf("{\"provenance\":\"CI_MEASURED_M1\",\"checkpoint\":\"%s\",\"model_type\":\"%s\",\"kv_dtype\":\"%s\",\"split_kv\":\"%s\",\"split_kv_eff\":%u,\"kv_bytes\":%zu,\"no_cache\":%s,\"no_cache_min_bytes\":%llu,\"load_ms\":%.3f,\"peak_rss_bytes\":%llu,\"cached_reads\":%llu,\"cached_bytes\":%llu,\"nocache_reads\":%llu,\"nocache_bytes\":%llu,\"prompt_len\":%zu,\"prompt_ids_hash\":\"%s\",\"prompt_source\":\"%s\",\"prefill_mode\":\"%s\",\"prefill_chunk_size\":%u,\"prefill_tokens\":%zu,\"prefill_gpu_ms\":%.3f,\"prefill_wall_ms\":%.3f,\"prefill_gpu_tok_s\":%.3f,\"prefill_wall_tok_s\":%.3f,\"decode_tokens\":%zu,\"decode_steps\":%u,\"decode_gpu_ms\":%.3f,\"decode_wall_ms\":%.3f,\"decode_gpu_ms_tok\":%.3f,\"decode_wall_ms_tok\":%.3f,\"decode_gpu_tok_s\":%.3f,\"decode_wall_tok_s\":%.3f,\"first_tok\":%u,\"first_logit\":%.6f%s}\n",
                    checkpoint_dir.c_str(), model.cfg.model_type.c_str(),
                    e2e_kv_format_name(kv_fmt), split_kv_label.c_str(), eff_splits_end, total_kv_bytes,
                    load_opts.no_cache ? "true" : "false",
                    static_cast<unsigned long long>(load_opts.nocache_min_bytes),
                    load_ms,
                    static_cast<unsigned long long>(model.load_io_stats.peak_rss_bytes),
                    static_cast<unsigned long long>(model.load_io_stats.cached_reads),
                    static_cast<unsigned long long>(model.load_io_stats.cached_bytes),
                    static_cast<unsigned long long>(model.load_io_stats.nocache_reads),
                    static_cast<unsigned long long>(model.load_io_stats.nocache_bytes),
                    prompt_ids.size(), prompt_ids_hash.c_str(), prompt_source.c_str(),
                    prefill_mode_name(eff_prefill_mode), eff_prefill_chunk,
                    prompt_ids.size(), prefill_gpu_ms, prefill_wall_ms, prefill_gpu_tok_s, prefill_wall_tok_s,
                    gen_ids.size(), decode_steps, decode_gpu_ms, decode_wall_ms, gpu_ms_tok, wall_ms_tok, gpu_tok_s, wall_tok_s,
                    gen_ids[0], gen_top1_logits[0], kp_json.c_str());
    }
    return 0;
}

} // namespace

int main(int argc, const char* argv[]) {
    bool ab_ternary = false, ab_mla = false, ab_lm = false;
    bool bench_layer = false;
    bool emit_json = false;
    BenchLayerConfig bl_cfg{};
    std::string safetensors_path;
    std::string layer_prefix;
    std::string e2e_dir;
    std::string prompt_ids_csv;
    std::string prompt_ids_file;
    std::string dump_logits_path;
    uint32_t max_new_tokens = 32u;
    uint32_t prefill_len = 0u;
    bool prefill_len_set = false;
    uint32_t warmup_runs = 0u;
    std::string e2e_kv_dtype = "fp32";
    int32_t split_kv_mode = 0;
    std::string split_kv_label = "0";
    PrefillMode prefill_mode_req = PrefillMode::BATCHED_CHUNKED;
    uint32_t prefill_chunk_req = 128u;
    SafetensorsLoadOptions load_opts = default_safetensors_load_options();
    std::string teacher_force_csv;
    std::string teacher_force_file;
    std::string dump_step_logits_path;
    bool eos_stop = false;
    bool profile_kernels = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--ab-ternary-vs-q4")      ab_ternary = true;
        else if (arg == "--ab-mla-kv")        ab_mla = true;
        else if (arg == "--ab-lm-head-gate")  ab_lm = true;
        else if (arg == "--m1-ci-ab")         ab_ternary = ab_mla = ab_lm = true;
        else if (arg == "--bench-layer")      bench_layer = true;
        else if (arg == "--json")             emit_json = true;
        else if (arg == "--ctx" && i + 1 < argc)          bl_cfg.ctx = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (arg == "--kv-fmt" && i + 1 < argc)       bl_cfg.kv_fmt = argv[++i];
        else if (arg == "--lm-mode" && i + 1 < argc)      bl_cfg.lm_mode = argv[++i];
        else if (arg == "--active-k" && i + 1 < argc)     bl_cfg.active_k = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (arg == "--iters" && i + 1 < argc)        bl_cfg.iters = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc)       bl_cfg.warmup = std::atoi(argv[++i]);
        else if (arg == "--load-safetensors" && i + 1 < argc) safetensors_path = argv[++i];
        else if (arg == "--layer-prefix" && i + 1 < argc)     layer_prefix = argv[++i];
        else if (arg == "--e2e-dir" && i + 1 < argc)          e2e_dir = argv[++i];
        else if (arg == "--prompt-ids" && i + 1 < argc)       prompt_ids_csv = argv[++i];
        else if (arg == "--prompt-ids-file" && i + 1 < argc)  prompt_ids_file = argv[++i];
        else if (arg == "--max-new-tokens" && i + 1 < argc)   max_new_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (arg == "--dump-logits" && i + 1 < argc)      dump_logits_path = argv[++i];
        else if (arg == "--warmup-runs" && i + 1 < argc)      warmup_runs = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (arg == "--eos-stop")                         eos_stop = true;
        else if ((arg == "--teacher-force-ids" || arg == "--teacher-forced-ids") && i + 1 < argc) teacher_force_csv = argv[++i];
        else if ((arg == "--teacher-force-ids-file" || arg == "--teacher-forced-ids-file") && i + 1 < argc) teacher_force_file = argv[++i];
        else if ((arg == "--dump-step-logits" || arg == "--dump-tf-logits") && i + 1 < argc) dump_step_logits_path = argv[++i];
        else if (arg == "--prefill-mode" && i + 1 < argc) {
            const std::string pm = argv[++i];
            if (!parse_prefill_mode_arg(pm, prefill_mode_req)) {
                std::fprintf(stderr, "ERROR: invalid --prefill-mode '%s' (expected batched|sequential)\n", pm.c_str());
                return 1;
            }
        }
        else if (arg == "--prefill-chunk" && i + 1 < argc) {
            const std::string pc = argv[++i];
            if (!parse_prefill_chunk_arg(pc, prefill_chunk_req)) {
                std::fprintf(stderr, "ERROR: invalid --prefill-chunk '%s' (expected integer 1..4096)\n", pc.c_str());
                return 1;
            }
        }
        else if (arg == "--kv-dtype" && i + 1 < argc)          e2e_kv_dtype = argv[++i];
        else if (arg == "--prefill-len" && i + 1 < argc) {
            prefill_len = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            prefill_len_set = true;
        }
        else if (arg == "--split-kv" && i + 1 < argc) {
            split_kv_label = argv[++i];
            if (!parse_split_kv_arg(split_kv_label, split_kv_mode)) {
                std::fprintf(stderr, "ERROR: invalid --split-kv '%s' (expected 0|1|auto|2..%u)\n",
                             split_kv_label.c_str(), static_cast<unsigned>(A7_ATTN_MAX_SPLITS));
                return 1;
            }
        }
        else if (arg == "--no-cache")                          load_opts.no_cache = true;
        else if (arg == "--profile-kernels")                   profile_kernels = true;
        else if (arg == "--no-cache-min-bytes" && i + 1 < argc) load_opts.nocache_min_bytes = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: ./engine_host [options]\n"
                "  (no args)                          GPU-vs-CPU kernel correctness suite (incl. prefill q4_g64_gemm_f16)\n"
                "  --m1-ci-ab [--json]                Cycle 1 M1 CI A/B hooks\n"
                "  --bench-layer [--ctx N] [--json]   single-command-buffer fused 1-layer decode bench\n"
                "  --load-safetensors <path> [--json] real MLX weight-slice GPU parity\n"
                "  --e2e-dir <checkpoint_dir>         real-weight E2E forward + greedy decode\n"
                "    --prompt-ids <csv> | --prompt-ids-file <path> | --prefill-len <N>\n"
                "    --max-new-tokens <N>  --warmup-runs <N>  --eos-stop  --dump-logits <path>\n"
                "    --kv-dtype fp32|fp16  --split-kv 0|1|auto|2..N\n"
                "    --prefill-mode batched|sequential  --prefill-chunk <1..4096>\n"
                "    --teacher-forced-ids <csv> | --teacher-forced-ids-file <path>  [--dump-tf-logits <path>]\n"
                "    --no-cache [--no-cache-min-bytes <B>]\n"
                "    --profile-kernels                opt-in per-kernel-family GPU timestamps (cb GPUStartTime/GPUEndTime)\n"
                "                                     for prefill and decode; prints a table and adds \"kernel_profile\" to --json.\n"
                "                                     Off by default (zero overhead). Profiled runs split command buffers per\n"
                "                                     (layer, bucket), so use unprofiled runs for benchmark numbers.\n"
                "    --json\n");
            return 0;
        }
    }

    bl_cfg.json = emit_json;

    if (!e2e_dir.empty()) {
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device) {
                std::fprintf(stderr, "ERROR: No Metal device available.\n");
                return 1;
            }
            id<MTLCommandQueue> queue = [device newCommandQueue];
            return run_e2e_q4_metal(device, queue, e2e_dir, prompt_ids_csv, prompt_ids_file, max_new_tokens, prefill_len, prefill_len_set, e2e_kv_dtype, split_kv_mode, split_kv_label, prefill_mode_req, prefill_chunk_req, load_opts, emit_json, dump_logits_path, eos_stop, warmup_runs, teacher_force_csv, teacher_force_file, dump_step_logits_path, profile_kernels);
        }
    }

    if (bench_layer) {
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device) {
                std::fprintf(stderr, "ERROR: No Metal device available.\n");
                return 1;
            }
            id<MTLCommandQueue> queue = [device newCommandQueue];
            return run_bench_layer(device, queue, bl_cfg);
        }
    }

    if (!safetensors_path.empty()) {
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device) {
                std::fprintf(stderr, "ERROR: No Metal device available.\n");
                return 1;
            }
            id<MTLCommandQueue> queue = [device newCommandQueue];
            return run_load_safetensors_gpu(device, queue, safetensors_path, layer_prefix, emit_json);
        }
    }

    if (ab_ternary || ab_mla || ab_lm) {
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device) {
                std::fprintf(stderr, "ERROR: No Metal device available.\n");
                return 1;
            }
            id<MTLCommandQueue> queue = [device newCommandQueue];
            std::mt19937 rng(20261223u);
            std::vector<AbEntry> all_entries;
            if (ab_ternary) {
                auto v = run_ab_ternary_vs_q4(device, queue, rng, !emit_json);
                all_entries.insert(all_entries.end(), v.begin(), v.end());
            }
            if (ab_mla) {
                auto v = run_ab_mla_kv(device, queue, rng, !emit_json);
                all_entries.insert(all_entries.end(), v.begin(), v.end());
            }
            if (ab_lm) {
                auto v = run_ab_lm_head_gate(device, queue, rng, !emit_json);
                all_entries.insert(all_entries.end(), v.begin(), v.end());
            }
            if (emit_json) {
                print_ab_json(std::string([[device name] UTF8String]), all_entries);
            }
            bool ab_ok = true;
            for (const auto& e : all_entries) {
                if (e.has_verification && !e.verified) {
                    ab_ok = false;
                }
            }
            if (!ab_ok) {
                std::fprintf(stderr, "ERROR: One or more A/B variants failed CPU parity verification!\n");
                return 1;
            }
        }
        return 0;
    }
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
        id<MTLLibrary> prefillLib = compile_library(device, "prefill_ops_apple7.metal");

        id<MTLComputePipelineState> psoGemv       = make_pipeline(device, gemvLib, "q4_g64_gemv_f16");
        id<MTLComputePipelineState> psoMoeId      = make_pipeline(device, gemvLib, "q4_g64_moe_gemv_id_f16");
        id<MTLComputePipelineState> psoMoeGateUp  = make_pipeline(device, gemvLib, "q4_g64_moe_gate_up_silu_f16");
        id<MTLComputePipelineState> psoRmsNorm    = make_pipeline(device, opsLib,  "rmsnorm_f16_f32");
        id<MTLComputePipelineState> psoSiluMul    = make_pipeline(device, opsLib,  "silu_mul_f16");
        id<MTLComputePipelineState> psoMoeReduce  = make_pipeline(device, opsLib,  "moe_weighted_reduce_f16");
        id<MTLComputePipelineState> psoRopeKv     = make_pipeline(device, opsLib,  "rope_kv_quant_append_q8");
        id<MTLComputePipelineState> psoAttnSplit  = make_pipeline(device, opsLib,  "decode_attn_q8_split");
        id<MTLComputePipelineState> psoAttnReduce    = make_pipeline(device, opsLib,  "decode_attn_reduce");
        id<MTLComputePipelineState> psoRopeF16       = make_pipeline(device, opsLib,  "rope_kv_append_f16");
        id<MTLComputePipelineState> psoAttnF16       = make_pipeline(device, opsLib,  "decode_attn_f16");
        id<MTLComputePipelineState> psoAttnF32Split  = make_pipeline(device, opsLib,  "decode_attn_f32_split");
        id<MTLComputePipelineState> psoAttnF16Split  = make_pipeline(device, opsLib,  "decode_attn_f16_split");
        id<MTLComputePipelineState> psoMlaAbsorb  = make_pipeline(device, mlaLib,     "mla_absorb_q_f16");
        id<MTLComputePipelineState> psoMlaSplit   = make_pipeline(device, mlaLib,     "mla_latent_attn_split_f16");
        id<MTLComputePipelineState> psoMlaReduce  = make_pipeline(device, mlaLib,     "mla_latent_attn_reduce_f16");
        id<MTLComputePipelineState> psoMlaProjV   = make_pipeline(device, mlaLib,     "mla_project_v_f16");
        id<MTLComputePipelineState> psoTernGemv   = make_pipeline(device, ternaryLib, "ternary_160_gemv_f16");
        id<MTLComputePipelineState> psoTernMoeId  = make_pipeline(device, ternaryLib, "ternary_160_moe_gemv_id_f16");
        id<MTLComputePipelineState> psoTernMoeGU  = make_pipeline(device, ternaryLib, "ternary_160_moe_gate_up_silu_f16");
        id<MTLComputePipelineState> psoMxfp4Gemv  = make_pipeline(device, mxfp4Lib,   "mxfp4_g32_gemv_f16");
        id<MTLComputePipelineState> psoMxfp4MoeId = make_pipeline(device, mxfp4Lib,   "mxfp4_g32_moe_gemv_id_f16");
        id<MTLComputePipelineState> psoPfGemmF32  = make_pipeline(device, prefillLib, "q4_g64_gemm_f32");
        id<MTLComputePipelineState> psoPfGemmF16  = make_pipeline(device, prefillLib, "q4_g64_gemm_f16");
        id<MTLComputePipelineState> psoPfRms      = make_pipeline(device, prefillLib, "rmsnorm_batch_f16_f32");
        id<MTLComputePipelineState> psoPfQkNorm   = make_pipeline(device, prefillLib, "qk_norm_batch_f16");
        id<MTLComputePipelineState> psoPfRopeF16  = make_pipeline(device, prefillLib, "rope_kv_append_batch_f16");
        id<MTLComputePipelineState> psoPfAttnF16  = make_pipeline(device, prefillLib, "prefill_causal_attn_f16");
        id<MTLComputePipelineState> psoPfAttnF32  = make_pipeline(device, prefillLib, "prefill_causal_attn_f32");
        id<MTLComputePipelineState> psoPfSwiglu   = make_pipeline(device, prefillLib, "swiglu_batch_f16");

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
        // 4b. Verify & Benchmark Plain FP16 KV & Split-KV (FP32 + FP16, L=4096)
        // ---------------------------------------------------------------------
        {
            const uint32_t nh = 16, nkv = 8, hd = 128, seq = 4096, num_splits = 16;
            const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
            const RopeKvParams rp{nh, nkv, hd, seq - 1u, seq, 1000000.0f, 1.0f, 0u};
            const DecodeAttnParams ap{nh, nkv, hd, seq, seq, num_splits, scale, 0u};

            auto q_in  = vec_f32_to_f16(rand_normal(rng, nh * hd, 0.4f));
            auto k_in  = vec_f32_to_f16(rand_normal(rng, nkv * hd, 0.4f));
            auto v_in  = vec_f32_to_f16(rand_normal(rng, nkv * hd, 0.4f));
            auto k_f32 = rand_normal(rng, static_cast<size_t>(nkv) * seq * hd, 0.4f);
            auto v_f32 = rand_normal(rng, static_cast<size_t>(nkv) * seq * hd, 0.4f);
            auto k_f16 = vec_f32_to_f16(k_f32);
            auto v_f16 = vec_f32_to_f16(v_f32);

            id<MTLBuffer> bQin   = [device newBufferWithBytes:q_in.data()  length:q_in.size() * 2  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKin   = [device newBufferWithBytes:k_in.data()  length:k_in.size() * 2  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVin   = [device newBufferWithBytes:v_in.data()  length:v_in.size() * 2  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQrot  = [device newBufferWithLength:nh * hd * sizeof(float)             options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKf32  = [device newBufferWithBytes:k_f32.data() length:k_f32.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVf32  = [device newBufferWithBytes:v_f32.data() length:v_f32.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKf16  = [device newBufferWithBytes:k_f16.data() length:k_f16.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVf16  = [device newBufferWithBytes:v_f16.data() length:v_f16.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPm    = [device newBufferWithLength:nh * num_splits * sizeof(float)      options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPl    = [device newBufferWithLength:nh * num_splits * sizeof(float)      options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPo    = [device newBufferWithLength:nh * num_splits * hd * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut1  = [device newBufferWithLength:nh * hd * 2                          options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut2  = [device newBufferWithLength:nh * hd * 2                          options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut3  = [device newBufferWithLength:nh * hd * 2                          options:MTLResourceStorageModeShared];

            // Run rope_kv_append_f16 + decode_attn_f16 (serial) + decode_attn_f16_split + decode_attn_f32_split
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:psoRopeF16];
            [enc setBuffer:bQin  offset:0 atIndex:0];
            [enc setBuffer:bKin  offset:0 atIndex:1];
            [enc setBuffer:bVin  offset:0 atIndex:2];
            [enc setBuffer:bQrot offset:0 atIndex:3];
            [enc setBuffer:bKf16 offset:0 atIndex:4];
            [enc setBuffer:bVf16 offset:0 atIndex:5];
            [enc setBytes:&rp length:sizeof(rp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(nh + nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoAttnF16];
            [enc setBuffer:bQrot offset:0 atIndex:0];
            [enc setBuffer:bKf16 offset:0 atIndex:1];
            [enc setBuffer:bVf16 offset:0 atIndex:2];
            [enc setBuffer:bOut1 offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:psoAttnF16Split];
            [enc setBuffer:bQrot offset:0 atIndex:0];
            [enc setBuffer:bKf16 offset:0 atIndex:1];
            [enc setBuffer:bVf16 offset:0 atIndex:2];
            [enc setBuffer:bPm   offset:0 atIndex:3];
            [enc setBuffer:bPl   offset:0 atIndex:4];
            [enc setBuffer:bPo   offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(nh, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoAttnReduce];
            [enc setBuffer:bPm   offset:0 atIndex:0];
            [enc setBuffer:bPl   offset:0 atIndex:1];
            [enc setBuffer:bPo   offset:0 atIndex:2];
            [enc setBuffer:bOut2 offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];

            [enc setComputePipelineState:psoAttnF32Split];
            [enc setBuffer:bQrot offset:0 atIndex:0];
            [enc setBuffer:bKf32 offset:0 atIndex:1];
            [enc setBuffer:bVf32 offset:0 atIndex:2];
            [enc setBuffer:bPm   offset:0 atIndex:3];
            [enc setBuffer:bPl   offset:0 atIndex:4];
            [enc setBuffer:bPo   offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(nh, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoAttnReduce];
            [enc setBuffer:bPm   offset:0 atIndex:0];
            [enc setBuffer:bPl   offset:0 atIndex:1];
            [enc setBuffer:bPo   offset:0 atIndex:2];
            [enc setBuffer:bOut3 offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::vector<float> q_rot_cpu(nh * hd);
            auto k_f16_cpu = k_f16;
            auto v_f16_cpu = v_f16;
            sim_rope_kv_append_f16(q_in.data(), k_in.data(), v_in.data(), q_rot_cpu.data(), k_f16_cpu.data(), v_f16_cpu.data(), rp);

            std::vector<uint16_t> ref_f16(nh * hd), ref_f32(nh * hd);
            ref_decode_attn_f16_serial(q_rot_cpu.data(), k_f16_cpu.data(), v_f16_cpu.data(), ref_f16.data(), ap);
            ref_decode_attn_f32_serial(q_rot_cpu.data(), k_f32.data(), v_f32.data(), ref_f32.data(), ap);

            std::vector<uint16_t> gpu_f16_ser(nh * hd), gpu_f16_spl(nh * hd), gpu_f32_spl(nh * hd);
            std::memcpy(gpu_f16_ser.data(), [bOut1 contents], nh * hd * 2);
            std::memcpy(gpu_f16_spl.data(), [bOut2 contents], nh * hd * 2);
            std::memcpy(gpu_f32_spl.data(), [bOut3 contents], nh * hd * 2);

            auto e1 = compute_error(vec_f16_to_f32(gpu_f16_ser).data(), vec_f16_to_f32(ref_f16).data(), nh * hd);
            auto e2 = compute_error(vec_f16_to_f32(gpu_f16_spl).data(), vec_f16_to_f32(ref_f16).data(), nh * hd);
            auto e3 = compute_error(vec_f16_to_f32(gpu_f32_spl).data(), vec_f16_to_f32(ref_f32).data(), nh * hd);
            bool ok1 = (e1.max_abs < 1e-3 && e1.rel_l2 < 1e-3);
            bool ok2 = (e2.max_abs < 1e-3 && e2.rel_l2 < 1e-3);
            bool ok3 = (e3.max_abs < 1e-3 && e3.rel_l2 < 1e-3);
            all_ok &= (ok1 && ok2 && ok3);

            double us_f16_spl = benchmark_dispatches(queue, 10, 50, ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:psoAttnF16Split];
                [e setBuffer:bQrot offset:0 atIndex:0];
                [e setBuffer:bKf16 offset:0 atIndex:1];
                [e setBuffer:bVf16 offset:0 atIndex:2];
                [e setBuffer:bPm   offset:0 atIndex:3];
                [e setBuffer:bPl   offset:0 atIndex:4];
                [e setBuffer:bPo   offset:0 atIndex:5];
                [e setBytes:&ap length:sizeof(ap) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(nh, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e setComputePipelineState:psoAttnReduce];
                [e setBuffer:bPm   offset:0 atIndex:0];
                [e setBuffer:bPl   offset:0 atIndex:1];
                [e setBuffer:bPo   offset:0 atIndex:2];
                [e setBuffer:bOut2 offset:0 atIndex:3];
                [e setBytes:&ap length:sizeof(ap) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
            });
            double kv_f16_bytes = 2.0 * static_cast<double>(k_f16.size() * sizeof(uint16_t));
            std::printf("[%s] Serial FP16 KV Attn (%uh/%ukv, L=%u)         | max=%.2e relL2=%.2e\n",
                        ok1 ? "PASS" : "FAIL", nh, nkv, seq, e1.max_abs, e1.rel_l2);
            std::printf("[%s] Split-KV FP16 Attn (%uh/%ukv, L=%u, S=%u)   | max=%.2e relL2=%.2e | %.1f us/call | %.2f GB/s\n",
                        ok2 ? "PASS" : "FAIL", nh, nkv, seq, num_splits, e2.max_abs, e2.rel_l2,
                        us_f16_spl, (kv_f16_bytes / 1e9) / (us_f16_spl / 1e6));
            std::printf("[%s] Split-KV FP32 Attn (%uh/%ukv, L=%u, S=%u)   | max=%.2e relL2=%.2e\n",
                        ok3 ? "PASS" : "FAIL", nh, nkv, seq, num_splits, e3.max_abs, e3.rel_l2);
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

        auto fill_random = [](std::vector<float>& v, std::mt19937& g, float scale) {
            std::uniform_real_distribution<float> dist(-scale, scale);
            for (float& x : v) x = dist(g);
        };
        // Batched Prefill GPU-vs-CPU Self-Tests (q4_g64_gemm_f32, rmsnorm_batch, qk_norm_batch,
        // rope_kv_append_batch_f16, prefill_causal_attn_f16, swiglu_batch_f16)
        {
            const uint32_t C = 37u, N = 128u, K = 256u, nb = K / A7_Q4_GROUP_SIZE;
            std::vector<float> W_f(N * K), X_f(C * K), b_f(N);
            fill_random(W_f, rng, 0.4f); fill_random(X_f, rng, 0.8f); fill_random(b_f, rng, 0.2f);
            std::vector<Q4G64Block> W_q(N * nb);
            for (uint32_t r = 0; r < N; ++r) quantize_q4_g64(W_f.data() + r * K, K, W_q.data() + r * nb);
            auto X_h = vec_f32_to_f16(X_f);
            auto b_h = vec_f32_to_f16(b_f);

            const Q4GemmParams gp{C, N, K, nb, 1u, 0u, 0u, 0u};
            id<MTLBuffer> bW = [device newBufferWithBytes:W_q.data() length:W_q.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX = [device newBufferWithBytes:X_h.data() length:X_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [device newBufferWithBytes:b_h.data() length:b_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [device newBufferWithLength:C * N * sizeof(float) options:MTLResourceStorageModeShared];
            double us = benchmark_dispatches(queue, 5, 50, ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:psoPfGemmF32];
                [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
                [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
                [e setBuffer:bB offset:0 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (C + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            });
            std::vector<float> gpu_y(C * N), cpu_y(C * N);
            std::memcpy(gpu_y.data(), [bY contents], C * N * sizeof(float));
            sim_q4_g64_gemm_f32(W_q.data(), X_h.data(), cpu_y.data(), gp, b_h.data());
            auto err = compute_error(gpu_y.data(), cpu_y.data(), C * N);
            bool ok = (err.max_abs < 1e-4 && err.rel_l2 < 1e-5);
            all_ok &= ok;
            std::printf("[%s] Prefill q4_g64_gemm_f32 (%ux%ux%u + bias) | max=%.2e relL2=%.2e | %.1f us/call\n",
                        ok ? "PASS" : "FAIL", C, N, K, err.max_abs, err.rel_l2, us);
        }
        // Isolated kernel-level self-test for the batched-prefill path's q4_g64_gemm_f16.
        // Covers has_bias=0 and has_bias=1 with non-tile-multiple M and N tails
        // (BM = BN = 32), plus M = 1 (decode-sized) and an exact-tile shape.
        // GPU FP16 output is compared against sim_q4_g64_gemm_f16 (FP32 accumulate,
        // FP16-rounded store); tolerance allows for FP32 accumulation-order differences.
        {
            struct GemmF16Case { uint32_t M, N, K; };
            const GemmF16Case cases[] = {{37u, 64u, 128u}, {37u, 50u, 128u}, {1u, 64u, 128u}, {64u, 96u, 256u}};
            for (const GemmF16Case& gc : cases) {
                for (uint32_t hb = 0u; hb < 2u; ++hb) {
                    const uint32_t M = gc.M, N = gc.N, K = gc.K, nb = K / A7_Q4_GROUP_SIZE;
                    std::vector<float> W_f(static_cast<size_t>(N) * K), X_f(static_cast<size_t>(M) * K), b_f(N);
                    fill_random(W_f, rng, 0.4f); fill_random(X_f, rng, 0.8f); fill_random(b_f, rng, 0.2f);
                    std::vector<Q4G64Block> W_q(static_cast<size_t>(N) * nb);
                    for (uint32_t r = 0; r < N; ++r) quantize_q4_g64(W_f.data() + r * K, K, W_q.data() + r * nb);
                    auto X_h = vec_f32_to_f16(X_f);
                    auto b_h = vec_f32_to_f16(b_f);
                    const size_t yn = static_cast<size_t>(M) * N;
                    // Sentinel-fill output so any element the kernel fails to write is detected.
                    const std::vector<uint16_t> sentinel(yn, static_cast<uint16_t>(0x7E55u));

                    const Q4GemmParams gp{M, N, K, nb, hb, 0u, 0u, 0u};
                    id<MTLBuffer> bW = [device newBufferWithBytes:W_q.data() length:W_q.size() * sizeof(Q4G64Block) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bX = [device newBufferWithBytes:X_h.data() length:X_h.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bB = [device newBufferWithBytes:b_h.data() length:b_h.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bY = [device newBufferWithBytes:sentinel.data() length:yn * 2u options:MTLResourceStorageModeShared];
                    double us = 0.0;
                    @autoreleasepool {
                        us = benchmark_dispatches(queue, 2, 10, ^(id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:psoPfGemmF16];
                            [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
                            [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
                            [e setBuffer:(hb != 0u ? bB : bY) offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
                        });
                    }
                    std::vector<uint16_t> gpu_y(yn), cpu_y(yn);
                    std::memcpy(gpu_y.data(), [bY contents], yn * 2u);
                    sim_q4_g64_gemm_f16(W_q.data(), X_h.data(), cpu_y.data(), gp,
                                        (hb != 0u) ? b_h.data() : nullptr, nullptr);
                    size_t unwritten = 0u, nonfinite = 0u, exact = 0u;
                    for (size_t i = 0; i < yn; ++i) {
                        if (gpu_y[i] == sentinel[i] && cpu_y[i] != sentinel[i]) ++unwritten;
                        if (!std::isfinite(f16_to_f32(gpu_y[i]))) ++nonfinite;
                        if (gpu_y[i] == cpu_y[i]) ++exact;
                    }
                    auto err = compute_error(vec_f16_to_f32(gpu_y).data(), vec_f16_to_f32(cpu_y).data(), yn);
                    bool ok = (unwritten == 0u) && (nonfinite == 0u) && (err.rel_l2 < 2e-3);
                    all_ok &= ok;
                    std::printf("[%s] Prefill q4_g64_gemm_f16 (M=%u, N=%u, K=%u, has_bias=%u%s) | max=%.2e relL2=%.2e | bitexact=%zu/%zu unwritten=%zu | %.1f us/call\n",
                                ok ? "PASS" : "FAIL", M, N, K, hb,
                                ((M % 32u) != 0u || (N % 32u) != 0u) ? ", tail" : "",
                                err.max_abs, err.rel_l2, exact, yn, unwritten, us);
                }
            }
        }
        {
            const uint32_t C = 16u, D = 256u;
            std::vector<float> x_f(C * D), r_f(C * D), w_f(D);
            fill_random(x_f, rng, 1.0f); fill_random(r_f, rng, 0.5f); fill_random(w_f, rng, 1.0f);
            auto x_h = vec_f32_to_f16(x_f), r_h = vec_f32_to_f16(r_f), w_h = vec_f32_to_f16(w_f);
            auto x_cpu = x_h;
            const PrefillRmsNormParams rp{D, 1e-6f, 1u, C};
            id<MTLBuffer> bX = [device newBufferWithBytes:x_h.data() length:x_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bR = [device newBufferWithBytes:r_h.data() length:r_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [device newBufferWithBytes:w_h.data() length:w_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO = [device newBufferWithLength:C * D * 2u options:MTLResourceStorageModeShared];
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:psoPfRms];
                [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bR offset:0 atIndex:1];
                [e setBuffer:bW offset:0 atIndex:2]; [e setBuffer:bO offset:0 atIndex:3];
                [e setBytes:&rp length:sizeof(rp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            std::vector<uint16_t> gpu_o(C * D), cpu_o(C * D);
            std::memcpy(gpu_o.data(), [bO contents], C * D * 2u);
            sim_rmsnorm_batch_f16_f32(x_cpu.data(), r_h.data(), w_h.data(), cpu_o.data(), rp);
            auto err = compute_error(vec_f16_to_f32(gpu_o).data(), vec_f16_to_f32(cpu_o).data(), C * D);
            bool ok = (err.rel_l2 < 1e-3);
            all_ok &= ok;
            std::printf("[%s] Prefill rmsnorm_batch_f16_f32 (C=%u, D=%u, res=1) | max=%.2e relL2=%.2e\n",
                        ok ? "PASS" : "FAIL", C, D, err.max_abs, err.rel_l2);
        }
        {
            const uint32_t C = 16u, nh = 8u, nkv = 2u, hd = 64u, pos0 = 12u, max_seq = 64u;
            const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
            std::vector<float> q_f(C * nh * hd), k_f(C * nkv * hd), v_f(C * nkv * hd), qnw_f(hd);
            fill_random(q_f, rng, 0.8f); fill_random(k_f, rng, 0.8f); fill_random(v_f, rng, 0.8f); fill_random(qnw_f, rng, 1.0f);
            auto q_h = vec_f32_to_f16(q_f), k_h = vec_f32_to_f16(k_f), v_h = vec_f32_to_f16(v_f), qnw_h = vec_f32_to_f16(qnw_f);

            // Seed prefix positions 0..pos0-1 in KV cache
            std::vector<float> kpre_f(nkv * max_seq * hd), vpre_f(nkv * max_seq * hd);
            fill_random(kpre_f, rng, 0.5f); fill_random(vpre_f, rng, 0.5f);
            auto kc_h = vec_f32_to_f16(kpre_f), vc_h = vec_f32_to_f16(vpre_f);
            auto q_cpu = q_h, kc_cpu = kc_h, vc_cpu = vc_h;

            const PrefillQkNormParams qkn{hd, 1e-6f, nh, C};
            const PrefillRopeKvParams rp{nh, nkv, hd, pos0, max_seq, C, 1000000.0f, 1.0f};
            const PrefillAttnParams   ap{nh, nkv, hd, pos0, C, max_seq, scale, 0u};

            id<MTLBuffer> bQ   = [device newBufferWithBytes:q_h.data() length:q_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bK   = [device newBufferWithBytes:k_h.data() length:k_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bV   = [device newBufferWithBytes:v_h.data() length:v_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQnw = [device newBufferWithBytes:qnw_h.data() length:qnw_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQr  = [device newBufferWithLength:C * nh * hd * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKc  = [device newBufferWithBytes:kc_h.data() length:kc_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVc  = [device newBufferWithBytes:vc_h.data() length:vc_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut = [device newBufferWithLength:C * nh * hd * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bG   = [device newBufferWithBytes:q_h.data() length:q_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bU   = [device newBufferWithBytes:q_h.data() length:q_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSw  = [device newBufferWithLength:C * nh * hd * 2u options:MTLResourceStorageModeShared];
            const SiluMulParams swp{C * nh * hd, 0u, 0u, 0u};

            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:psoPfQkNorm];
                [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bQnw offset:0 atIndex:1];
                [e setBytes:&qkn length:sizeof(qkn) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(nh, C, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [e setComputePipelineState:psoPfRopeF16];
                [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK offset:0 atIndex:1];
                [e setBuffer:bV offset:0 atIndex:2]; [e setBuffer:bQr offset:0 atIndex:3];
                [e setBuffer:bKc offset:0 atIndex:4]; [e setBuffer:bVc offset:0 atIndex:5];
                [e setBytes:&rp length:sizeof(rp) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(nh + nkv, C, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e setComputePipelineState:psoPfAttnF16];
                [e setBuffer:bQr offset:0 atIndex:0]; [e setBuffer:bKc offset:0 atIndex:1];
                [e setBuffer:bVc offset:0 atIndex:2]; [e setBuffer:bOut offset:0 atIndex:3];
                [e setBytes:&ap length:sizeof(ap) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((C + 15u) / 16u, nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e setComputePipelineState:psoPfSwiglu];
                [e setBuffer:bG offset:0 atIndex:0]; [e setBuffer:bU offset:0 atIndex:1];
                [e setBuffer:bSw offset:0 atIndex:2]; [e setBytes:&swp length:sizeof(swp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((C * nh * hd + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            std::vector<float> qr_cpu(C * nh * hd);
            std::vector<uint16_t> out_cpu(C * nh * hd), out_gpu(C * nh * hd), sw_cpu(C * nh * hd), sw_gpu(C * nh * hd);
            sim_qk_norm_batch_f16(q_cpu.data(), qnw_h.data(), qkn);
            sim_rope_kv_append_batch_f16(q_cpu.data(), k_h.data(), v_h.data(), qr_cpu.data(), kc_cpu.data(), vc_cpu.data(), rp);
            sim_prefill_causal_attn_f16(qr_cpu.data(), kc_cpu.data(), vc_cpu.data(), out_cpu.data(), ap);
            sim_swiglu_batch_f16(q_h.data(), q_h.data(), sw_cpu.data(), C * nh * hd);

            std::memcpy(out_gpu.data(), [bOut contents], C * nh * hd * 2u);
            std::memcpy(sw_gpu.data(), [bSw contents], C * nh * hd * 2u);
            auto e_attn = compute_error(vec_f16_to_f32(out_gpu).data(), vec_f16_to_f32(out_cpu).data(), C * nh * hd);
            auto e_sw   = compute_error(vec_f16_to_f32(sw_gpu).data(), vec_f16_to_f32(sw_cpu).data(), C * nh * hd);
            bool ok = (e_attn.rel_l2 < 1e-3 && e_sw.rel_l2 < 1e-3);
            all_ok &= ok;
            std::printf("[%s] Prefill qk_norm+rope_f16+causal_attn_f16+swiglu (C=%u, pos0=%u, GQA %u/%u, hd=%u) | attn relL2=%.2e | swiglu relL2=%.2e\n",
                        ok ? "PASS" : "FAIL", C, pos0, nh, nkv, hd, e_attn.rel_l2, e_sw.rel_l2);
        }

        // Isolated kernel-level self-test for FlashAttention 2D KV-tiled prefill_causal_attn_f16
        // Covers Qwen2.5-0.5B (14/2, hd=64) and Qwen3-0.6B (16/8, hd=128) GQA geometries,
        // non-tile-multiple C=37 and tile-multiple C=64, pos0=0 and pos0=137,
        // with sentinel + guard tail verification against sim_prefill_causal_attn_f16.
        {
            struct AttnCase { uint32_t nh, nkv, hd, C, pos0; };
            const AttnCase f16_cases[] = {
                {14u, 2u,  64u, 37u,   0u},
                {14u, 2u,  64u, 37u, 137u},
                {14u, 2u,  64u, 64u,   0u},
                {14u, 2u,  64u, 64u, 137u},
                {16u, 8u, 128u, 37u,   0u},
                {16u, 8u, 128u, 37u, 137u},
                {16u, 8u, 128u, 64u,   0u},
                {16u, 8u, 128u, 64u, 137u},
            };
            const uint32_t guard_elems = 256u;
            const uint16_t kSentinel   = static_cast<uint16_t>(0x7E55u);
            for (const AttnCase& ac : f16_cases) {
                const uint32_t max_seq = ac.pos0 + ac.C + 16u;
                const float scale = 1.0f / std::sqrt(static_cast<float>(ac.hd));
                const size_t q_elems   = static_cast<size_t>(ac.C) * ac.nh * ac.hd;
                const size_t kv_elems  = static_cast<size_t>(ac.nkv) * max_seq * ac.hd;
                const size_t out_elems = q_elems;

                std::vector<float> q_rot(q_elems), k_f32(kv_elems), v_f32(kv_elems);
                fill_random(q_rot, rng, 0.7f);
                fill_random(k_f32, rng, 0.7f);
                fill_random(v_f32, rng, 0.7f);
                auto k_h = vec_f32_to_f16(k_f32);
                auto v_h = vec_f32_to_f16(v_f32);
                std::vector<uint16_t> out_init(out_elems + guard_elems, kSentinel);

                const PrefillAttnParams ap{ac.nh, ac.nkv, ac.hd, ac.pos0, ac.C, max_seq, scale, 0u};
                id<MTLBuffer> bQr  = [device newBufferWithBytes:q_rot.data() length:q_elems * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bKc  = [device newBufferWithBytes:k_h.data() length:kv_elems * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bVc  = [device newBufferWithBytes:v_h.data() length:kv_elems * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOut = [device newBufferWithBytes:out_init.data() length:(out_elems + guard_elems) * 2u options:MTLResourceStorageModeShared];

                double us = 0.0;
                @autoreleasepool {
                    us = benchmark_dispatches(queue, 1, 5, ^(id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:psoPfAttnF16];
                        [e setBuffer:bQr offset:0 atIndex:0];
                        [e setBuffer:bKc offset:0 atIndex:1];
                        [e setBuffer:bVc offset:0 atIndex:2];
                        [e setBuffer:bOut offset:0 atIndex:3];
                        [e setBytes:&ap length:sizeof(ap) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((ac.C + 15u) / 16u, ac.nh, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                }

                std::vector<uint16_t> out_gpu_full(out_elems + guard_elems), out_cpu(out_elems);
                std::memcpy(out_gpu_full.data(), [bOut contents], (out_elems + guard_elems) * 2u);
                sim_prefill_causal_attn_f16(q_rot.data(), k_h.data(), v_h.data(), out_cpu.data(), ap);

                size_t unwritten = 0u, nonfinite = 0u, oob_writes = 0u;
                for (size_t i = 0; i < out_elems; ++i) {
                    if (out_gpu_full[i] == kSentinel && out_cpu[i] != kSentinel) ++unwritten;
                    if (!std::isfinite(f16_to_f32(out_gpu_full[i]))) ++nonfinite;
                }
                for (size_t i = out_elems; i < out_elems + guard_elems; ++i) {
                    if (out_gpu_full[i] != kSentinel) ++oob_writes;
                }
                std::vector<uint16_t> out_gpu(out_gpu_full.begin(), out_gpu_full.begin() + static_cast<ptrdiff_t>(out_elems));
                auto err = compute_error(vec_f16_to_f32(out_gpu).data(), vec_f16_to_f32(out_cpu).data(), out_elems);
                bool ok = (unwritten == 0u) && (oob_writes == 0u) && (nonfinite == 0u) && (err.rel_l2 < 1e-3);
                all_ok &= ok;
                std::printf("[%s] Prefill FlashAttn f16 (GQA %u/%u, hd=%u, C=%u, pos0=%u) | max=%.2e relL2=%.2e | unwritten=%zu oob=%zu nonfin=%zu | %.1f us/call\n",
                            ok ? "PASS" : "FAIL", ac.nh, ac.nkv, ac.hd, ac.C, ac.pos0,
                            err.max_abs, err.rel_l2, unwritten, oob_writes, nonfinite, us);
            }

            // Isolated self-test for FlashAttention 2D KV-tiled prefill_causal_attn_f32
            const AttnCase f32_cases[] = {
                {14u, 2u,  64u, 37u,   0u},
                {14u, 2u,  64u, 64u, 137u},
                {16u, 8u, 128u, 37u,   0u},
                {16u, 8u, 128u, 64u, 137u},
            };
            for (const AttnCase& ac : f32_cases) {
                const uint32_t max_seq = ac.pos0 + ac.C + 16u;
                const float scale = 1.0f / std::sqrt(static_cast<float>(ac.hd));
                const size_t q_elems   = static_cast<size_t>(ac.C) * ac.nh * ac.hd;
                const size_t kv_elems  = static_cast<size_t>(ac.nkv) * max_seq * ac.hd;
                const size_t out_elems = q_elems;

                std::vector<float> q_rot(q_elems), k_f32(kv_elems), v_f32(kv_elems);
                fill_random(q_rot, rng, 0.7f);
                fill_random(k_f32, rng, 0.7f);
                fill_random(v_f32, rng, 0.7f);
                std::vector<uint16_t> out_init(out_elems + guard_elems, kSentinel);

                const PrefillAttnParams ap{ac.nh, ac.nkv, ac.hd, ac.pos0, ac.C, max_seq, scale, 0u};
                id<MTLBuffer> bQr  = [device newBufferWithBytes:q_rot.data() length:q_elems * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bKc  = [device newBufferWithBytes:k_f32.data() length:kv_elems * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bVc  = [device newBufferWithBytes:v_f32.data() length:kv_elems * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOut = [device newBufferWithBytes:out_init.data() length:(out_elems + guard_elems) * 2u options:MTLResourceStorageModeShared];

                double us = 0.0;
                @autoreleasepool {
                    us = benchmark_dispatches(queue, 1, 5, ^(id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:psoPfAttnF32];
                        [e setBuffer:bQr offset:0 atIndex:0];
                        [e setBuffer:bKc offset:0 atIndex:1];
                        [e setBuffer:bVc offset:0 atIndex:2];
                        [e setBuffer:bOut offset:0 atIndex:3];
                        [e setBytes:&ap length:sizeof(ap) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((ac.C + 15u) / 16u, ac.nh, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                }

                std::vector<uint16_t> out_gpu_full(out_elems + guard_elems), out_cpu(out_elems);
                std::memcpy(out_gpu_full.data(), [bOut contents], (out_elems + guard_elems) * 2u);
                sim_prefill_causal_attn_f32(q_rot.data(), k_f32.data(), v_f32.data(), out_cpu.data(), ap);

                size_t unwritten = 0u, nonfinite = 0u, oob_writes = 0u;
                for (size_t i = 0; i < out_elems; ++i) {
                    if (out_gpu_full[i] == kSentinel && out_cpu[i] != kSentinel) ++unwritten;
                    if (!std::isfinite(f16_to_f32(out_gpu_full[i]))) ++nonfinite;
                }
                for (size_t i = out_elems; i < out_elems + guard_elems; ++i) {
                    if (out_gpu_full[i] != kSentinel) ++oob_writes;
                }
                std::vector<uint16_t> out_gpu(out_gpu_full.begin(), out_gpu_full.begin() + static_cast<ptrdiff_t>(out_elems));
                auto err = compute_error(vec_f16_to_f32(out_gpu).data(), vec_f16_to_f32(out_cpu).data(), out_elems);
                bool ok = (unwritten == 0u) && (oob_writes == 0u) && (nonfinite == 0u) && (err.rel_l2 < 1e-3);
                all_ok &= ok;
                std::printf("[%s] Prefill FlashAttn f32 (GQA %u/%u, hd=%u, C=%u, pos0=%u) | max=%.2e relL2=%.2e | unwritten=%zu oob=%zu nonfin=%zu | %.1f us/call\n",
                            ok ? "PASS" : "FAIL", ac.nh, ac.nkv, ac.hd, ac.C, ac.pos0,
                            err.max_abs, err.rel_l2, unwritten, oob_writes, nonfinite, us);
            }
        }

        std::printf("\nOverall GPU-vs-CPU Verification: %s\n", all_ok ? "ALL PASSED" : "FAILED");
        return all_ok ? 0 : 1;
    }
}
