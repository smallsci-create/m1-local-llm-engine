#ifndef METAL_SYNTAX_STUB_H
#define METAL_SYNTAX_STUB_H

// Minimal MSL -> C++17 syntax-check stub for Linux static verification.
// Never included on macOS Metal builds (used only via clang++ -include on Linux).

#include <cmath>
#include <cstdint>

#define __METAL_VERSION__ 300
#define A7_METAL_SYNTAX_CHECK 1
#define kernel
#define device
#define constant
#define threadgroup
#define thread

#include <cstring>

namespace metal {
using uchar  = uint8_t;
using ushort = uint16_t;
using uint   = uint32_t;
using ulong  = uint64_t;

struct half {
    float v;
    half() : v(0.0f) {}
    half(float f) : v(f) {}
    operator float() const { return v; }
};

struct half2 {
    half x, y;
};

struct uint3 {
    uint x, y, z;
};

enum class mem_flags { mem_none, mem_device, mem_threadgroup };
inline void threadgroup_barrier(mem_flags) {}

template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }
template <typename T> inline T clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float fma(float a, float b, float c) { return std::fma(a, b, c); }
inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
inline float fabs(float x) { return std::fabs(x); }
inline float exp(float x) { return std::exp(x); }
inline float pow(float a, float b) { return std::pow(a, b); }
inline float cos(float x) { return std::cos(x); }
inline float sin(float x) { return std::sin(x); }
inline float rint(float x) { return std::rint(x); }
// Stub for MSL as_type<T>(x) bit cast (syntax check only).
template <typename T, typename U> inline T as_type(U u) { T t; std::memcpy(&t, &u, sizeof(T) < sizeof(U) ? sizeof(T) : sizeof(U)); return t; }
inline float simd_sum(float x) { return x; }
inline float simd_max(float x) { return x; }
} // namespace metal

#endif // METAL_SYNTAX_STUB_H
