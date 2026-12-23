// _msl_syntax_check.h - minimal MSL stand-ins so moe_spec_router.metal can be
// syntax-checked on non-Apple hosts with: clang++ -std=c++17 -fsyntax-only -x c++
// It declares types/attributes only; it does NOT execute or emulate the GPU.
#pragma once
#include <cstdint>
#include <cmath>

typedef unsigned int uint;
typedef unsigned char uchar;

namespace metal {
using std::exp;
using std::max;
namespace mem_flags { enum mem_flags_t { mem_none = 0, mem_device = 1, mem_threadgroup = 2, mem_texture = 4 }; }
inline void threadgroup_barrier(mem_flags::mem_flags_t) {}
template <typename T> inline T simd_max(T x) { return x; }
template <typename T> inline T simd_sum(T x) { return x; }
}
using namespace metal;

#define kernel
#define device
#define threadgroup
#define constant
#define thread
