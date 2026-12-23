// msl_shim.h - Self-contained Linux-only syntax-check shim for Apple MSL 2.4
#pragma once
#include <cstdint>
#include <cmath>

typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned long ulong;
typedef _Float16 half;

#define kernel
#define device
#define constant
#define thread
#define ADDR_TG

struct uint2 {
    uint x, y;
    uint2() : x(0), y(0) {}
    uint2(uint a, uint b) : x(a), y(b) {}
};

inline float simd_sum(float v) { return v; }
inline half simd_sum(half v) { return v; }
inline float simd_shuffle_xor(float v, uint) { return v; }
inline float fma(float a, float b, float c) { return a * b + c; }

namespace mem_flags { enum { mem_none = 0, mem_device = 1, mem_threadgroup = 2 }; }
inline void threadgroup_barrier(int) {}
inline void simdgroup_barrier(int) {}

template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }
