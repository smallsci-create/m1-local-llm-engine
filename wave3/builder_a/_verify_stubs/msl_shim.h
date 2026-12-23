// msl_shim.h - Linux-only syntax-check shim for Apple MSL (NOT used on macOS).
// Used with: sed-preprocessed copy of a .metal file (see check_static.sh), via
//   clang++ -x c++ -std=c++17 -fsyntax-only -include msl_shim.h <preprocessed>.metal
// The .metal sources themselves stay pure Apple MSL.
#pragma once
#include <cstdint>
#include <cmath>
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef _Float16 half;

#define kernel
#define device
#define constant
#define thread
// "threadgroup" address-space qualifier is renamed to ADDR_TG by the preprocessor
// sed step, because a macro named threadgroup would also rewrite the
// [[threadgroup(n)]] attribute.
#define ADDR_TG

struct half2 {
    half x, y;
    half2() : x(0), y(0) {}
    half2(half a) : x(a), y(a) {}
    half2(half a, half b) : x(a), y(b) {}
};
struct half4 {
    half x, y, z, w;
    half4() : x(0), y(0), z(0), w(0) {}
    half4(half a) : x(a), y(a), z(a), w(a) {}
    half4(half a, half b, half c, half d) : x(a), y(b), z(c), w(d) {}
};
struct uchar4 {
    uchar x, y, z, w;
    uchar4() : x(0), y(0), z(0), w(0) {}
    uchar4(uchar a, uchar b, uchar c, uchar d) : x(a), y(b), z(c), w(d) {}
};
struct uint4 {
    uint x, y, z, w;
    uint4() : x(0), y(0), z(0), w(0) {}
    uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
};

template <typename T> inline T shim_ident(T v) { return v; }
inline float simd_sum(float v) { return v; }
inline half simd_sum(half v) { return v; }
inline float simd_broadcast_first(float v) { return v; }
inline uint simd_broadcast_first(uint v) { return v; }
inline float simd_max(float v) { return v; }
inline float simd_min(float v) { return v; }
enum { mem_none = 0, mem_device = 1, mem_threadgroup = 2, mem_threadgroup_imageblock = 4, mem_texture = 8 };
inline void threadgroup_barrier(int) {}
inline void simdgroup_barrier(int) {}

template <typename T> inline T select(T a, T b, bool c) { return c ? b : a; }
template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }
template <typename T> inline T clamp(T x, T lo, T hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float fabs(half v) { return std::fabs(static_cast<float>(v)); }
using std::fabs;
using std::sqrt;
using std::exp;
using std::log;
using std::floor;

namespace mem_flags { enum { mem_none = 0, mem_device = 1, mem_threadgroup = 2 }; }
