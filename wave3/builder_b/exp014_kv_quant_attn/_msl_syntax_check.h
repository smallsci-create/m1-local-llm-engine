// _msl_syntax_check.h - minimal C++ stand-ins for Metal Shading Language constructs so
// that fused_kv_quant_decode.metal can be parsed by host clang on Linux:
//
//   clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Wno-unknown-attributes \
//       -DEXP014_MSL_SYNTAX_CHECK -include _msl_syntax_check.h -x c++ fused_kv_quant_decode.metal
//
// This is a SYNTAX check only. It does not reproduce Metal's type rules exactly and says
// nothing about runtime correctness or performance on an Apple GPU.
#pragma once
#include <cmath>
#include <cstdint>

using uint = unsigned int;
using ushort = unsigned short;
using uchar = unsigned char;
using ulong = unsigned long;
using half = _Float16;

struct uint3 {
  uint x, y, z;
  constexpr uint3() : x(0), y(0), z(0) {}
  constexpr uint3(uint a, uint b, uint c) : x(a), y(b), z(c) {}
};
using ushort3 = uint3;

// Address-space qualifiers.
#define device
#define threadgroup
#define constant
#define thread

namespace metal {
inline float exp(float x) { return std::exp(x); }
inline float log(float x) { return std::log(x); }
inline float fabs(float x) { return std::fabs(x); }
template <typename T> constexpr T max(T a, T b) { return a > b ? a : b; }
template <typename T> constexpr T min(T a, T b) { return a < b ? a : b; }
namespace fast {
inline float exp(float x) { return std::exp(x); }
}
}  // namespace metal

enum class mem_flags { mem_none, mem_device, mem_threadgroup, mem_texture, mem_threadgroup_imageblock };
inline void threadgroup_barrier(mem_flags) {}

inline float simd_sum(float x) { return x; }
inline float simd_max(float x) { return x; }
inline float simd_min(float x) { return x; }
