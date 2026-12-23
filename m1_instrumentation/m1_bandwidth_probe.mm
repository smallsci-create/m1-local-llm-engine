// m1_bandwidth_probe.mm
// Wave 2 Syllabus (W2-EBE) - M1 gate instrumentation: sustained unified-memory
// streaming-read bandwidth probe for Apple Silicon (target: Apple M1 16 GB).
//
// Self-contained Objective-C++. The MSL compute shader is embedded below and
// compiled at runtime with newLibraryWithSource:options:error:.
//
// Build (stock macOS + Xcode Command Line Tools):
//   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation m1_bandwidth_probe.mm -o m1_bandwidth_probe
// Run:
//   ./m1_bandwidth_probe   (defaults: 1024 MiB buffer, >= 3 s warm-up, >= 30 s timed)
//
// Method:
//   * One MTLBuffer of 1024 MiB (1,073,741,824 bytes, MTLResourceStorageModeShared),
//     filled from the CPU with deterministic non-zero float values so every page is
//     faulted in and physically backed before any GPU work.
//   * Grid-stride loop, unrolled 4x: thread t reads float4 elements t, t+G, t+2G,
//     t+3G (G = threads_per_grid), so consecutive threads read consecutive 16-byte
//     elements (coalesced). The accumulator is reduced with simd_sum plus a
//     threadgroup reduction; one float per threadgroup is written to a tiny output
//     buffer, so the reads cannot be dead-code eliminated. Output is
//     num_threadgroups * 4 bytes per pass (KiB) versus 1 GiB read.
//   * One sample = one command buffer containing PASSES_PER_SAMPLE (4) full passes
//     = 4 GiB of reads. Per-sample GB/s uses host wall clock around
//     commit..waitUntilCompleted; GPU time (GPUEndTime - GPUStartTime) is recorded too.
//   * Sustained GB/s = total_bytes_read / 1e9 / total_wall_seconds (decimal GB, the
//     unit of Apple's 68.25 GB/s M1 memory-bandwidth spec).
//   * After timing, the GPU reduction output is checked against a CPU reference sum.
//   * Before the bandwidth benchmark, a capped GPU-wireable memory probe reports
//     recommendedMaxWorkingSetSize and the highest successfully allocated, page-faulted
//     and GPU-touched amount of shared memory (M1_GATE|MEMORY line).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/sysctl.h>
#include <vector>

// ---------------------------------------------------------------------------
// Embedded MSL source
// ---------------------------------------------------------------------------
static const char* kShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void stream_read_f4(device const float4* in       [[buffer(0)]],
                           device float*        out      [[buffer(1)]],
                           constant uint&       n4       [[buffer(2)]],
                           uint gid        [[thread_position_in_grid]],
                           uint gsize      [[threads_per_grid]],
                           uint lid        [[thread_index_in_threadgroup]],
                           uint tg_size    [[threads_per_threadgroup]],
                           uint tg_id      [[threadgroup_position_in_grid]],
                           uint lane       [[thread_index_in_simdgroup]],
                           uint simd_id    [[simdgroup_index_in_threadgroup]],
                           uint simd_width [[thread_execution_width]]) {
    float4 acc = float4(0.0f);
    const uint step = gsize * 4u;
    uint i = gid;
    // 4x unrolled grid-stride reads.
    for (; i + 3u * gsize < n4; i += step) {
        acc += in[i];
        acc += in[i + gsize];
        acc += in[i + 2u * gsize];
        acc += in[i + 3u * gsize];
    }
    // Remainder (never taken when n4 is a multiple of 4 * gsize, as with defaults).
    for (; i < n4; i += gsize) {
        acc += in[i];
    }

    float s = (acc.x + acc.y) + (acc.z + acc.w);
    s = simd_sum(s);

    threadgroup float partial[32];          // Apple GPUs: SIMD width 32, <= 1024 threads/TG
    if (simd_id == 0u && lane < 32u) {
        partial[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        partial[simd_id] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint n_sg = (tg_size + simd_width - 1u) / simd_width;
        float total = 0.0f;
        for (uint k = 0u; k < n_sg; ++k) {
            total += partial[k];
        }
        out[tg_id] = total;
    }
}

// GPU-touch kernel for the wireable-memory probe: reads one uint per 4 KiB page of a
// probe chunk and accumulates it, writing a single uint so the reads cannot be removed.
kernel void touch_pages_u32(device const uint* in   [[buffer(0)]],
                            device uint*       out  [[buffer(1)]],
                            constant uint&     n    [[buffer(2)]],
                            constant uint&     stride_words [[buffer(3)]],
                            uint gid   [[thread_position_in_grid]],
                            uint gsize [[threads_per_grid]]) {
    uint acc = 0u;
    for (uint i = gid; i < n; i += gsize) {
        acc += in[i * stride_words];
    }
    acc = simd_sum(acc);
    if (gid == 0u) {
        out[0] = acc;
    }
}
)MSL";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

static std::string sysctl_string(const char* name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "unknown";
    std::string s(len, '\0');
    if (sysctlbyname(name, &s[0], &len, nullptr, 0) != 0) return "unknown";
    if (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

static uint64_t sysctl_u64(const char* name) {
    uint64_t v = 0;
    size_t len = sizeof(v);
    if (sysctlbyname(name, &v, &len, nullptr, 0) != 0) return 0;
    return v;
}

static const char* thermal_name(NSProcessInfoThermalState s) {
    switch (s) {
        case NSProcessInfoThermalStateNominal:  return "Nominal";
        case NSProcessInfoThermalStateFair:     return "Fair";
        case NSProcessInfoThermalStateSerious:  return "Serious";
        case NSProcessInfoThermalStateCritical: return "Critical";
    }
    return "Unknown";
}

struct Stats {
    double mean = 0, stdev = 0, min = 0, max = 0, cv_pct = 0;
    size_t n = 0;
};

static Stats compute_stats(const std::vector<double>& v) {
    Stats st;
    st.n = v.size();
    if (v.empty()) return st;
    double sum = 0;
    st.min = v[0];
    st.max = v[0];
    for (double x : v) {
        sum += x;
        st.min = std::min(st.min, x);
        st.max = std::max(st.max, x);
    }
    st.mean = sum / static_cast<double>(v.size());
    if (v.size() > 1) {
        double ss = 0;
        for (double x : v) ss += (x - st.mean) * (x - st.mean);
        st.stdev = std::sqrt(ss / static_cast<double>(v.size() - 1));  // sample stdev
    }
    st.cv_pct = st.mean != 0 ? 100.0 * st.stdev / st.mean : 0;
    return st;
}

static void usage(const char* prog) {
    std::printf("Usage: %s [--mib N] [--warmup SEC] [--seconds SEC] [--passes-per-sample K] [--tg N] [--threads N]\n", prog);
    std::printf("Defaults: --mib 1024 --warmup 3 --seconds 30 --passes-per-sample 4 --tg 1024 --threads 256\n");
    std::printf("The M1 gate requires the defaults (buffer >= 1 GiB, warm-up >= 3 s, timed >= 30 s).\n");
}

[[noreturn]] static void die(const std::string& msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::printf("M1_GATE|BANDWIDTH|status=ERROR|reason=%s\n", msg.c_str());
    std::exit(1);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, const char* argv[]) {
    @autoreleasepool {
        size_t mib = 1024;
        double warmup_s = 3.0;
        double timed_s = 30.0;
        uint32_t passes_per_sample = 4;
        uint32_t num_tg = 1024;
        uint32_t threads_per_tg = 256;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char* name) -> const char* {
                if (i + 1 >= argc) die(std::string("missing value for ") + name);
                return argv[++i];
            };
            if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
            else if (a == "--mib") mib = static_cast<size_t>(std::strtoull(need("--mib"), nullptr, 10));
            else if (a == "--warmup") warmup_s = std::strtod(need("--warmup"), nullptr);
            else if (a == "--seconds") timed_s = std::strtod(need("--seconds"), nullptr);
            else if (a == "--passes-per-sample") passes_per_sample = static_cast<uint32_t>(std::strtoul(need("--passes-per-sample"), nullptr, 10));
            else if (a == "--tg") num_tg = static_cast<uint32_t>(std::strtoul(need("--tg"), nullptr, 10));
            else if (a == "--threads") threads_per_tg = static_cast<uint32_t>(std::strtoul(need("--threads"), nullptr, 10));
            else die("unknown argument: " + a);
        }
        if (mib == 0 || passes_per_sample == 0 || num_tg == 0 || threads_per_tg == 0) die("zero-valued option");
        if (threads_per_tg % 32 != 0 || threads_per_tg > 1024) die("--threads must be a multiple of 32 and <= 1024");

        const uint64_t buf_bytes = static_cast<uint64_t>(mib) * 1024ull * 1024ull;
        if (buf_bytes % 16 != 0) die("buffer size must be a multiple of 16 bytes");
        if (buf_bytes / 16ull > 0xFFFFFFFFull) die("buffer too large for 32-bit element indexing");
        const uint32_t n4 = static_cast<uint32_t>(buf_bytes / 16ull);

        NSProcessInfo* pi = [NSProcessInfo processInfo];
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) die("no Metal device found (MTLCreateSystemDefaultDevice returned nil)");

        // ---- metadata ----
        std::string dev_name = std::string([[device name] UTF8String]);
        std::string os_ver = std::string([[pi operatingSystemVersionString] UTF8String]);
        std::string hw_model = sysctl_string("hw.model");
        uint64_t mem_bytes = sysctl_u64("hw.memsize");
        NSProcessInfoThermalState thermal_start = [pi thermalState];

        std::printf("=== m1_bandwidth_probe (W2-EBE M1 gate instrumentation) ===\n");
        std::printf("device.name                    : %s\n", dev_name.c_str());
        std::printf("hw.model                       : %s\n", hw_model.c_str());
        std::printf("hw.memsize                     : %.2f GiB\n", static_cast<double>(mem_bytes) / 1073741824.0);
        std::printf("macOS                          : %s\n", os_ver.c_str());
        std::printf("hasUnifiedMemory               : %s\n", [device hasUnifiedMemory] ? "YES" : "NO");
        std::printf("recommendedMaxWorkingSetSize   : %llu bytes (%.2f GiB)\n",
                    static_cast<unsigned long long>([device recommendedMaxWorkingSetSize]),
                    static_cast<double>([device recommendedMaxWorkingSetSize]) / 1073741824.0);
        std::printf("maxBufferLength                : %llu bytes (%.2f GiB)\n",
                    static_cast<unsigned long long>([device maxBufferLength]),
                    static_cast<double>([device maxBufferLength]) / 1073741824.0);
        std::printf("maxThreadsPerThreadgroup       : %llu\n",
                    static_cast<unsigned long long>([device maxThreadsPerThreadgroup].width));
        std::printf("thermalState (initial)         : %s\n", thermal_name(thermal_start));
        std::printf("lowPowerModeEnabled            : %s\n", [pi isLowPowerModeEnabled] ? "YES" : "NO");

        if (buf_bytes > static_cast<uint64_t>([device maxBufferLength])) {
            die("requested buffer of " + std::to_string(buf_bytes) + " bytes exceeds device.maxBufferLength (" +
                std::to_string(static_cast<uint64_t>([device maxBufferLength])) + " bytes)");
        }
        if (threads_per_tg > [device maxThreadsPerThreadgroup].width) die("--threads exceeds maxThreadsPerThreadgroup");
        if (![device hasUnifiedMemory]) {
            std::printf("WARNING: device does not report unified memory; this probe targets Apple Silicon.\n");
        }

        // ---- GPU-wireable memory probe (runs BEFORE the bandwidth benchmark) ----
        // Allocates MTLResourceStorageModeShared chunks of 256 MiB, writes a non-zero
        // uint32 to every 4 KiB page from the CPU (faults in / backs physical pages),
        // then has the GPU read one uint per page. Stops at the cap
        // min(recommendedMaxWorkingSetSize, 12 GiB), when an allocation returns nil,
        // when the GPU touch fails, or when thermalState reaches Serious/Critical.
        // Never allocates past recommendedMaxWorkingSetSize. All probe buffers are
        // released before the 1 GiB bandwidth buffer is allocated.
        double recommended_max_ws_gib = static_cast<double>([device recommendedMaxWorkingSetSize]) / 1073741824.0;
        double wireable_probed_gib = 0.0;
        uint64_t probed_bytes = 0;
        uint32_t probe_chunks_ok = 0;
        std::string probe_stop_reason = "not_run";
        bool probe_gpu_touch = false;
        const uint64_t kChunkBytes = 256ull * 1024ull * 1024ull;
        const uint64_t kHardCapBytes = 12ull * 1024ull * 1024ull * 1024ull;
        uint64_t probe_cap = kHardCapBytes;
        {
            uint64_t rec = static_cast<uint64_t>([device recommendedMaxWorkingSetSize]);
            if (rec > 0 && rec < probe_cap) probe_cap = rec;
        }
        @autoreleasepool {
            NSError* perr = nil;
            id<MTLLibrary> plib = [device newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                                                      options:[[MTLCompileOptions alloc] init]
                                                        error:&perr];
            id<MTLFunction> pfn = plib ? [plib newFunctionWithName:@"touch_pages_u32"] : nil;
            id<MTLComputePipelineState> ppso = pfn ? [device newComputePipelineStateWithFunction:pfn error:&perr] : nil;
            id<MTLCommandQueue> pqueue = ppso ? [device newCommandQueue] : nil;
            id<MTLBuffer> pout = pqueue ? [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared] : nil;
            probe_gpu_touch = (pout != nil);
            if (!probe_gpu_touch) {
                std::printf("WARNING: GPU-touch kernel unavailable (%s); probe will count CPU page-faulting only.\n",
                            perr ? [[perr localizedDescription] UTF8String] : "unknown");
            }
            NSMutableArray<id<MTLBuffer>>* chunks = [NSMutableArray array];
            probe_stop_reason = "cap_reached";
            std::printf("\n--- GPU-wireable memory probe ---\n");
            std::printf("probe cap                      : %.2f GiB (min of recommendedMaxWorkingSetSize and 12 GiB)\n",
                        static_cast<double>(probe_cap) / 1073741824.0);
            while (true) {
                if (probed_bytes + kChunkBytes > probe_cap) { probe_stop_reason = "cap_reached"; break; }
                if (kChunkBytes > static_cast<uint64_t>([device maxBufferLength])) { probe_stop_reason = "chunk_exceeds_maxBufferLength"; break; }
                NSProcessInfoThermalState ts = [pi thermalState];
                if (ts == NSProcessInfoThermalStateSerious || ts == NSProcessInfoThermalStateCritical) {
                    probe_stop_reason = std::string("thermal_") + thermal_name(ts);
                    break;
                }
                id<MTLBuffer> c = [device newBufferWithLength:static_cast<NSUInteger>(kChunkBytes)
                                                     options:MTLResourceStorageModeShared];
                if (c == nil) { probe_stop_reason = "allocation_returned_nil"; break; }
                // CPU page touch: non-zero uint32 at the start of every 4 KiB page.
                volatile uint32_t* w = static_cast<volatile uint32_t*>([c contents]);
                const uint64_t n_pages = kChunkBytes / 4096ull;
                for (uint64_t pg = 0; pg < n_pages; ++pg) {
                    w[pg * (4096ull / 4ull)] = 0x9E3779B9u ^ static_cast<uint32_t>(pg + probe_chunks_ok);
                }
                bool gpu_ok = true;
                if (probe_gpu_touch) {
                    uint32_t n = static_cast<uint32_t>(n_pages);
                    uint32_t stride_words = 4096u / 4u;
                    id<MTLCommandBuffer> cb = [pqueue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ppso];
                    [enc setBuffer:c offset:0 atIndex:0];
                    [enc setBuffer:pout offset:0 atIndex:1];
                    [enc setBytes:&n length:sizeof(n) atIndex:2];
                    [enc setBytes:&stride_words length:sizeof(stride_words) atIndex:3];
                    NSUInteger tpg = std::min<NSUInteger>(256, [ppso maxTotalThreadsPerThreadgroup]);
                    NSUInteger groups = 16;
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    gpu_ok = ([cb status] != MTLCommandBufferStatusError);
                    if (gpu_ok) {
                        // Verify the touched pattern: every page holds a non-zero value.
                        const uint32_t* r = static_cast<const uint32_t*>([c contents]);
                        for (uint64_t pg = 0; pg < n_pages; ++pg) {
                            if (r[pg * (4096ull / 4ull)] == 0u) { gpu_ok = false; break; }
                        }
                    }
                }
                if (!gpu_ok) {
                    probe_stop_reason = "gpu_touch_failed";
                    c = nil;
                    break;
                }
                [chunks addObject:c];
                ++probe_chunks_ok;
                probed_bytes += kChunkBytes;
                std::printf("  chunk %2u OK: cumulative %.2f GiB, device.currentAllocatedSize %.2f GiB\n",
                            probe_chunks_ok, static_cast<double>(probed_bytes) / 1073741824.0,
                            static_cast<double>([device currentAllocatedSize]) / 1073741824.0);
                std::fflush(stdout);
            }
            wireable_probed_gib = static_cast<double>(probed_bytes) / 1073741824.0;
            [chunks removeAllObjects];
            pout = nil;
            pqueue = nil;
            ppso = nil;
            plib = nil;
        }
        NSProcessInfoThermalState thermal_after_probe = [pi thermalState];
        std::printf("recommendedMaxWorkingSetSize   : %.3f GiB\n", recommended_max_ws_gib);
        std::printf("wireable probed                : %.3f GiB (%u x 256 MiB chunks allocated, page-faulted%s)\n",
                    wireable_probed_gib, probe_chunks_ok, probe_gpu_touch ? ", GPU-touched" : "");
        std::printf("probe stop reason              : %s\n", probe_stop_reason.c_str());
        std::printf("device.currentAllocatedSize    : %.3f GiB (after releasing probe buffers)\n",
                    static_cast<double>([device currentAllocatedSize]) / 1073741824.0);
        std::printf("thermalState (after probe)     : %s\n", thermal_name(thermal_after_probe));
        std::printf("\nM1_GATE|MEMORY|status=%s|device=%s|model=%s|recommended_max_ws_gib=%.3f|wireable_probed_gib=%.3f|"
                    "chunk_mib=256|chunks_ok=%u|probe_cap_gib=%.3f|stop_reason=%s|gpu_touch=%s|thermal_after_probe=%s\n\n",
                    probe_chunks_ok > 0 ? "OK" : "FAIL", dev_name.c_str(), hw_model.c_str(),
                    recommended_max_ws_gib, wireable_probed_gib, probe_chunks_ok,
                    static_cast<double>(probe_cap) / 1073741824.0, probe_stop_reason.c_str(),
                    probe_gpu_touch ? "YES" : "NO", thermal_name(thermal_after_probe));
        std::fflush(stdout);

        // ---- buffers ----
        id<MTLBuffer> in_buf = [device newBufferWithLength:static_cast<NSUInteger>(buf_bytes)
                                                  options:MTLResourceStorageModeShared];
        if (in_buf == nil) die("failed to allocate input MTLBuffer of " + std::to_string(buf_bytes) + " bytes");
        const uint64_t out_bytes = static_cast<uint64_t>(num_tg) * sizeof(float);
        id<MTLBuffer> out_buf = [device newBufferWithLength:static_cast<NSUInteger>(out_bytes)
                                                   options:MTLResourceStorageModeShared];
        if (out_buf == nil) die("failed to allocate output MTLBuffer");

        // Deterministic non-zero fill. Writing every element from the CPU faults in and
        // physically backs every page (no lazy zero-page / compressed-zero artifacts).
        {
            Clock::time_point t0 = Clock::now();
            float* p = static_cast<float*>([in_buf contents]);
            const uint64_t n_f = buf_bytes / 4ull;
            for (uint64_t i = 0; i < n_f; ++i) {
                // values in [0.5, 1.5), never zero
                p[i] = 0.5f + static_cast<float>(i % 4096ull) * (1.0f / 4096.0f);
            }
            std::memset([out_buf contents], 0, static_cast<size_t>(out_bytes));
            std::printf("buffer init (CPU fill)         : %.2f s\n", seconds_since(t0));
        }
        // CPU reference sum in double precision.
        double cpu_ref = 0.0;
        {
            const float* p = static_cast<const float*>([in_buf contents]);
            const uint64_t n_f = buf_bytes / 4ull;
            for (uint64_t i = 0; i < n_f; ++i) cpu_ref += static_cast<double>(p[i]);
        }

        // ---- pipeline ----
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                                                 options:opts
                                                   error:&err];
        if (lib == nil) {
            die(std::string("MSL runtime compilation failed: ") +
                (err ? std::string([[err localizedDescription] UTF8String]) : std::string("unknown error")));
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"stream_read_f4"];
        if (fn == nil) die("kernel stream_read_f4 not found in compiled library");
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            die(std::string("pipeline creation failed: ") +
                (err ? std::string([[err localizedDescription] UTF8String]) : std::string("unknown error")));
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) die("failed to create command queue");

        std::printf("pipeline threadExecutionWidth  : %llu\n", static_cast<unsigned long long>([pso threadExecutionWidth]));
        std::printf("buffer size                    : %llu bytes (%zu MiB, %.4f GB decimal)\n",
                    static_cast<unsigned long long>(buf_bytes), mib, static_cast<double>(buf_bytes) / 1e9);
        std::printf("float4 elements                : %u\n", n4);
        std::printf("grid                           : %u threadgroups x %u threads = %u threads\n",
                    num_tg, threads_per_tg, num_tg * threads_per_tg);
        std::printf("passes per sample              : %u (%.3f GiB read per sample)\n",
                    passes_per_sample, static_cast<double>(buf_bytes) * passes_per_sample / 1073741824.0);
        std::printf("output bytes per pass          : %llu (%.5f%% of bytes read)\n",
                    static_cast<unsigned long long>(out_bytes), 100.0 * static_cast<double>(out_bytes) / static_cast<double>(buf_bytes));

        MTLSize grid = MTLSizeMake(num_tg, 1, 1);
        MTLSize tg = MTLSizeMake(threads_per_tg, 1, 1);

        // Runs one command buffer with the given number of dispatches (passes).
        auto run_sample = [&](uint32_t passes, double& wall_s, double& gpu_s) -> bool {
            Clock::time_point t0 = Clock::now();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:in_buf offset:0 atIndex:0];
            [enc setBuffer:out_buf offset:0 atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            for (uint32_t k = 0; k < passes; ++k) {
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            wall_s = seconds_since(t0);
            if ([cb status] == MTLCommandBufferStatusError) {
                NSError* e = [cb error];
                std::fprintf(stderr, "ERROR: command buffer failed: %s\n",
                             e ? [[e localizedDescription] UTF8String] : "unknown");
                return false;
            }
            CFTimeInterval t_gs = [cb GPUStartTime];
            CFTimeInterval t_ge = [cb GPUEndTime];
            gpu_s = (t_ge > t_gs && t_gs > 0) ? static_cast<double>(t_ge - t_gs) : -1.0;
            return true;
        };

        // ---- warm-up ----
        double warm_done = 0;
        uint64_t warm_samples = 0;
        {
            Clock::time_point t0 = Clock::now();
            do {
                double w = 0, g = 0;
                if (!run_sample(passes_per_sample, w, g)) die("GPU error during warm-up");
                ++warm_samples;
            } while (seconds_since(t0) < warmup_s);
            warm_done = seconds_since(t0);
        }
        NSProcessInfoThermalState thermal_after_warmup = [pi thermalState];
        std::printf("warm-up                        : %.2f s (%llu samples), thermalState=%s\n",
                    warm_done, static_cast<unsigned long long>(warm_samples), thermal_name(thermal_after_warmup));
        std::fflush(stdout);

        // ---- timed phase ----
        std::vector<double> wall_gbps, gpu_gbps;
        wall_gbps.reserve(4096);
        gpu_gbps.reserve(4096);
        uint64_t gpu_time_missing = 0;
        const double bytes_per_sample = static_cast<double>(buf_bytes) * passes_per_sample;
        double total_wall = 0;
        double total_gpu = 0;
        uint64_t samples = 0;
        {
            Clock::time_point t_begin = Clock::now();
            double next_progress = 5.0;
            do {
                double w = 0, g = 0;
                if (!run_sample(passes_per_sample, w, g)) die("GPU error during timed phase");
                ++samples;
                wall_gbps.push_back(bytes_per_sample / 1e9 / w);
                if (g > 0) {
                    gpu_gbps.push_back(bytes_per_sample / 1e9 / g);
                    total_gpu += g;
                } else {
                    ++gpu_time_missing;
                }
                double el = seconds_since(t_begin);
                if (el >= next_progress) {
                    std::fprintf(stderr, "[progress] %.1f s elapsed, %llu samples\n", el,
                                 static_cast<unsigned long long>(samples));
                    next_progress += 5.0;
                }
            } while (seconds_since(t_begin) < timed_s);
            total_wall = seconds_since(t_begin);
        }
        NSProcessInfoThermalState thermal_end = [pi thermalState];

        const uint64_t passes_total = samples * passes_per_sample;
        const double total_bytes_read = static_cast<double>(buf_bytes) * static_cast<double>(passes_total);
        const double sustained_wall = total_bytes_read / 1e9 / total_wall;
        const double sustained_gpu = (gpu_time_missing == 0 && total_gpu > 0)
                                         ? total_bytes_read / 1e9 / total_gpu : -1.0;

        Stats ws = compute_stats(wall_gbps);
        Stats gs = compute_stats(gpu_gbps);

        // ---- correctness check of the last pass output ----
        double gpu_sum = 0.0;
        {
            const float* o = static_cast<const float*>([out_buf contents]);
            for (uint32_t i = 0; i < num_tg; ++i) gpu_sum += static_cast<double>(o[i]);
        }
        double rel_err = cpu_ref != 0 ? std::fabs(gpu_sum - cpu_ref) / std::fabs(cpu_ref) : std::fabs(gpu_sum - cpu_ref);
        bool checksum_ok = std::isfinite(gpu_sum) && gpu_sum != 0.0 && rel_err < 1e-3;

        std::printf("\n--- results ---\n");
        std::printf("timed samples                  : %llu (x %u passes = %llu passes)\n",
                    static_cast<unsigned long long>(samples), passes_per_sample,
                    static_cast<unsigned long long>(passes_total));
        std::printf("timed elapsed (wall)           : %.3f s\n", total_wall);
        std::printf("total bytes read               : %.0f (%.3f GiB)\n", total_bytes_read, total_bytes_read / 1073741824.0);
        std::printf("sustained wall-clock           : %.2f GB/s (decimal, bytes/1e9/s) = %.2f GiB/s\n",
                    sustained_wall, total_bytes_read / 1073741824.0 / total_wall);
        if (sustained_gpu > 0) {
            std::printf("sustained GPU-timestamp        : %.2f GB/s (sum of GPUEndTime-GPUStartTime = %.3f s)\n",
                        sustained_gpu, total_gpu);
        } else {
            std::printf("sustained GPU-timestamp        : n/a (%llu samples without valid GPU timestamps)\n",
                        static_cast<unsigned long long>(gpu_time_missing));
        }
        std::printf("per-sample wall GB/s           : mean %.2f  stdev %.2f  min %.2f  max %.2f  CV %.2f%%  (n=%zu)\n",
                    ws.mean, ws.stdev, ws.min, ws.max, ws.cv_pct, ws.n);
        if (!gpu_gbps.empty()) {
            std::printf("per-sample GPU  GB/s           : mean %.2f  stdev %.2f  min %.2f  max %.2f  CV %.2f%%  (n=%zu)\n",
                        gs.mean, gs.stdev, gs.min, gs.max, gs.cv_pct, gs.n);
        }
        std::printf("thermalState (final)           : %s\n", thermal_name(thermal_end));
        std::printf("checksum                       : gpu %.6e  cpu_ref %.6e  rel_err %.3e  %s\n",
                    gpu_sum, cpu_ref, rel_err, checksum_ok ? "OK" : "MISMATCH");

        bool defaults_ok = (mib >= 1024) && (warmup_s >= 3.0) && (timed_s >= 30.0) && (total_wall >= 30.0);
        const char* status = !checksum_ok ? "CHECKSUM_FAIL" : (defaults_ok ? "OK" : "NON_DEFAULT_CONFIG");

        std::printf("\nM1_GATE|BANDWIDTH|status=%s|device=%s|model=%s|os=%s|buf_mib=%zu|warmup_s=%.2f|timed_s=%.3f|"
                    "samples=%llu|passes=%llu|sustained_gbps=%.2f|gpu_sustained_gbps=%.2f|mean_gbps=%.2f|stdev_gbps=%.2f|"
                    "min_gbps=%.2f|max_gbps=%.2f|cv_pct=%.2f|thermal_start=%s|thermal_end=%s|checksum=%s\n",
                    status, dev_name.c_str(), hw_model.c_str(), os_ver.c_str(), mib, warm_done, total_wall,
                    static_cast<unsigned long long>(samples), static_cast<unsigned long long>(passes_total),
                    sustained_wall, sustained_gpu, ws.mean, ws.stdev, ws.min, ws.max, ws.cv_pct,
                    thermal_name(thermal_start), thermal_name(thermal_end), checksum_ok ? "OK" : "MISMATCH");
        return checksum_ok ? 0 : 2;
    }
}
