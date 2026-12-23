// Local Linux-only syntax-check shim extension. Includes Builder A's msl_shim.h
// (read-only, /workspace/wave3/builder_a/_verify_stubs) and adds the MSL vector
// types it lacks (float4, uint3). Never used on macOS.
#pragma once
#include "msl_shim.h"
struct float4 {
    float x, y, z, w;
    float4() : x(0), y(0), z(0), w(0) {}
    float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
struct uint3 {
    uint x, y, z;
    uint3() : x(0), y(0), z(0) {}
};
inline float fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
