// sparse_2to4_q4.h -- Custom 2:4 Structured Sparse Q4G64 (3.50 bpw) -- Wave 5 A2, AL-2 Priority #2
//
// Shared C++17 header (CPU reference, packer, M1 host harness). Header-only.
//
// BLOCK LAYOUT (per 64 ORIGINAL weights = 16 groups of 4):
//   offset  0..1   FP16 scale          (MLX Q4G64 affine semantics, engine/q4_types.h)
//   offset  2..3   FP16 bias
//   offset  4..11  idx[8]  : 16 groups x 4 bits. group g -> nibble g of idx[] (low nibble of
//                          idx[g/2] for even g, high nibble for odd g).
//                          nibble = idx0 | (idx1 << 2), with 0 <= idx0 < idx1 <= 3 (canonical,
//                          ascending positions). idx0/idx1 are the 2 KEPT positions of the 4.
//   offset 12..27  qs[16]  : 32 kept 4-bit values. kept slot j (j = 2*g for the idx0 value of
//                          group g, j = 2*g+1 for idx1) -> low nibble of qs[j/2] (even j),
//                          high nibble (odd j).  => qs[g] holds BOTH kept values of group g
//                          (low nibble = value at idx0, high nibble = value at idx1).
//   Total 28 bytes / 64 original weights = 3.50 bpw exactly
//     = 2.0 (kept Q4) + 1.0 (2-bit indices) + 0.5 (scale+bias per 64 original weights).
//
// DEQUANT:  kept weight  w = scale * q + bias   (q in [0..15]);  pruned weight = 0 exactly.
// FACTORED: sum_kept (scale*q + bias) * x = scale * sum_kept(q*x) + bias * sum_kept(x).
//
// origin = CUSTOM ; mechanism_novel = YES ; hardware_timings = PENDING_M1
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace s24 {

static constexpr uint32_t GROUP = 64;          // original weights per affine group
static constexpr uint32_t GROUPS4 = 16;        // 2:4 groups of 4 per block
static constexpr uint32_t KEPT_PER_BLOCK = 32; // kept values per block
static constexpr size_t   SPARSE_BLOCK_BYTES = 28;
static constexpr size_t   DENSE_Q4_BLOCK_BYTES = 36;  // MLX Q4G64Block

#pragma pack(push, 1)
struct Sparse2to4Q4G64Block {
    uint16_t scale;   // FP16 bits
    uint16_t bias;    // FP16 bits
    uint8_t  idx[8];  // 16 x 4-bit 2:4 index pairs
    uint8_t  qs[16];  // 32 x 4-bit kept values
};
#pragma pack(pop)
static_assert(sizeof(Sparse2to4Q4G64Block) == 28, "Sparse2to4Q4G64Block must be 28 bytes (3.50 bpw)");
static_assert(offsetof(Sparse2to4Q4G64Block, idx) == 4, "idx offset");
static_assert(offsetof(Sparse2to4Q4G64Block, qs) == 12, "qs offset");

// ---------------------------------------------------------------- FP16 bits
inline uint16_t f32_to_f16_bits(float f) {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t b; std::memcpy(&b, &h, 2); return b;
}
inline float f16_bits_to_f32(uint16_t b) {
    _Float16 h; std::memcpy(&h, &b, 2); return static_cast<float>(h);
}
inline float round_f16(float f) { return static_cast<float>(static_cast<_Float16>(f)); }

// ---------------------------------------------------------------- field access
inline uint32_t get_meta(const Sparse2to4Q4G64Block& b, uint32_t g) {
    return (b.idx[g >> 1] >> ((g & 1u) * 4u)) & 0x0Fu;
}
inline void set_meta(Sparse2to4Q4G64Block& b, uint32_t g, uint32_t meta) {
    const uint32_t sh = (g & 1u) * 4u;
    b.idx[g >> 1] = static_cast<uint8_t>((b.idx[g >> 1] & ~(0x0Fu << sh)) | ((meta & 0x0Fu) << sh));
}
inline uint32_t get_q(const Sparse2to4Q4G64Block& b, uint32_t j) {
    return (b.qs[j >> 1] >> ((j & 1u) * 4u)) & 0x0Fu;
}
inline void set_q(Sparse2to4Q4G64Block& b, uint32_t j, uint32_t q) {
    const uint32_t sh = (j & 1u) * 4u;
    b.qs[j >> 1] = static_cast<uint8_t>((b.qs[j >> 1] & ~(0x0Fu << sh)) | ((q & 0x0Fu) << sh));
}
// Branchless 2-bit index extraction (same expression as the Metal kernel).
inline uint32_t meta_idx0(uint32_t meta) { return meta & 3u; }
inline uint32_t meta_idx1(uint32_t meta) { return (meta >> 2) & 3u; }

inline uint32_t pad64(uint32_t K) { return (K + GROUP - 1u) / GROUP * GROUP; }

// ---------------------------------------------------------------- packed matrix
struct SparseMatrix {
    uint32_t M = 0;    // rows
    uint32_t K = 0;    // logical input dim
    uint32_t Kp = 0;   // padded to multiple of 64 (padding weights = 0, padding x = 0)
    uint32_t nb = 0;   // Kp / 64 blocks per row
    std::vector<Sparse2to4Q4G64Block> blocks;  // row-major [M][nb]
    size_t bytes() const { return blocks.size() * sizeof(Sparse2to4Q4G64Block); }
};

// 2:4 selection inside one group of 4: keep the 2 largest |w| (ties -> lower index kept).
// Output sorted ascending: i0 < i1.
inline void select_2of4(const float* w4, uint32_t& i0, uint32_t& i1) {
    uint32_t order[4] = {0, 1, 2, 3};
    std::stable_sort(order, order + 4, [&](uint32_t a, uint32_t b) {
        return std::fabs(w4[a]) > std::fabs(w4[b]);
    });
    i0 = std::min(order[0], order[1]);
    i1 = std::max(order[0], order[1]);
}

// MLX-style affine Q4 over the 32 kept values: scale=(max-min)/15, bias=min, q=round((w-bias)/scale).
inline void affine_q4_params(const float* kept, uint32_t n, float& scale, float& bias) {
    float mn = kept[0], mx = kept[0];
    for (uint32_t i = 1; i < n; ++i) { mn = std::min(mn, kept[i]); mx = std::max(mx, kept[i]); }
    scale = (mx - mn) / 15.0f;
    bias = mn;
}

// Pack a dense row-major FP32 matrix W[M, K] into 2:4 sparse Q4 blocks.
// scale/bias are stored as FP16 (as MLX does).
inline SparseMatrix pack_2to4_q4(const float* W, uint32_t M, uint32_t K) {
    SparseMatrix S;
    S.M = M; S.K = K; S.Kp = pad64(K); S.nb = S.Kp / GROUP;
    S.blocks.assign(static_cast<size_t>(M) * S.nb, Sparse2to4Q4G64Block{});
    std::vector<float> row(S.Kp, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        std::fill(row.begin(), row.end(), 0.0f);
        for (uint32_t k = 0; k < K; ++k) row[k] = W[static_cast<size_t>(r) * K + k];
        for (uint32_t b = 0; b < S.nb; ++b) {
            Sparse2to4Q4G64Block& blk = S.blocks[static_cast<size_t>(r) * S.nb + b];
            std::memset(&blk, 0, sizeof(blk));
            float kept[KEPT_PER_BLOCK];
            uint32_t ii0[GROUPS4], ii1[GROUPS4];
            for (uint32_t g = 0; g < GROUPS4; ++g) {
                const float* w4 = &row[b * GROUP + g * 4];
                select_2of4(w4, ii0[g], ii1[g]);
                kept[2 * g] = w4[ii0[g]];
                kept[2 * g + 1] = w4[ii1[g]];
                set_meta(blk, g, ii0[g] | (ii1[g] << 2));
            }
            float scale, bias;
            affine_q4_params(kept, KEPT_PER_BLOCK, scale, bias);
            const float s16 = round_f16(scale), b16 = round_f16(bias);
            blk.scale = f32_to_f16_bits(scale);
            blk.bias = f32_to_f16_bits(bias);
            for (uint32_t j = 0; j < KEPT_PER_BLOCK; ++j) {
                int q = 0;
                if (s16 != 0.0f) q = static_cast<int>(std::lrint((kept[j] - b16) / s16));
                q = std::max(0, std::min(15, q));
                set_q(blk, j, static_cast<uint32_t>(q));
            }
        }
    }
    return S;
}

// Overwrite scale/bias of every block (edge-case testing: negative scales etc.).
inline void set_block_affine(Sparse2to4Q4G64Block& b, float scale, float bias) {
    b.scale = f32_to_f16_bits(scale);
    b.bias = f32_to_f16_bits(bias);
}

// Dense dequantizer: writes W_hat[M, K] (row-major), pruned positions = 0.
inline void dequantize_dense(const SparseMatrix& S, std::vector<float>& W) {
    W.assign(static_cast<size_t>(S.M) * S.K, 0.0f);
    for (uint32_t r = 0; r < S.M; ++r) {
        for (uint32_t b = 0; b < S.nb; ++b) {
            const Sparse2to4Q4G64Block& blk = S.blocks[static_cast<size_t>(r) * S.nb + b];
            const float s = f16_bits_to_f32(blk.scale), z = f16_bits_to_f32(blk.bias);
            for (uint32_t g = 0; g < GROUPS4; ++g) {
                const uint32_t meta = get_meta(blk, g);
                const uint32_t pos[2] = {meta_idx0(meta), meta_idx1(meta)};
                for (uint32_t t = 0; t < 2; ++t) {
                    const uint32_t k = b * GROUP + g * 4 + pos[t];
                    if (k < S.K) {
                        const float q = static_cast<float>(get_q(blk, 2 * g + t));
                        W[static_cast<size_t>(r) * S.K + k] = s * q + z;
                    }
                }
            }
        }
    }
}

// Dense reference GEMV on dequantized weights, FP64 accumulation: y = W_hat * x.
inline void dense_reference_gemv(const SparseMatrix& S, const float* x, std::vector<double>& y) {
    std::vector<float> W;
    dequantize_dense(S, W);
    y.assign(S.M, 0.0);
    for (uint32_t r = 0; r < S.M; ++r) {
        double acc = 0.0;
        for (uint32_t k = 0; k < S.K; ++k)
            acc += static_cast<double>(W[static_cast<size_t>(r) * S.K + k]) * static_cast<double>(x[k]);
        y[r] = acc;
    }
}

// Naive sparse GEMV: per kept weight, dequantize then multiply (no factoring), FP32/FP64 mix.
inline void naive_sparse_gemv(const SparseMatrix& S, const float* x, std::vector<double>& y) {
    y.assign(S.M, 0.0);
    std::vector<double> xp(S.Kp, 0.0);
    for (uint32_t k = 0; k < S.K; ++k) xp[k] = x[k];
    for (uint32_t r = 0; r < S.M; ++r) {
        double acc = 0.0;
        for (uint32_t b = 0; b < S.nb; ++b) {
            const Sparse2to4Q4G64Block& blk = S.blocks[static_cast<size_t>(r) * S.nb + b];
            const double s = f16_bits_to_f32(blk.scale), z = f16_bits_to_f32(blk.bias);
            for (uint32_t g = 0; g < GROUPS4; ++g) {
                const uint32_t meta = get_meta(blk, g);
                const uint32_t i0 = meta_idx0(meta), i1 = meta_idx1(meta);
                const double w0 = s * get_q(blk, 2 * g) + z;
                const double w1 = s * get_q(blk, 2 * g + 1) + z;
                acc += w0 * xp[b * GROUP + g * 4 + i0];
                acc += w1 * xp[b * GROUP + g * 4 + i1];
            }
        }
        y[r] = acc;
    }
}

// Branchless select from a 4-float tile (mirrors the Metal kernel exactly).
inline float sel4(float a, float b, float c, float d, uint32_t i) {
    const float lo = (i & 1u) ? b : a;
    const float hi = (i & 1u) ? d : c;
    return (i & 2u) ? hi : lo;
}

// Exact factored-FMA CPU reference GEMV (algorithm identical to the Metal kernel):
//   per block: acc_q = sum q*x_kept, acc_x = sum x_kept; row += scale*acc_q + bias*acc_x.
// x is FP32 here; pass FP16-rounded x for the FP16 activation path.
inline void factored_gemv(const SparseMatrix& S, const float* x, std::vector<float>& y) {
    y.assign(S.M, 0.0f);
    std::vector<float> xp(S.Kp, 0.0f);
    for (uint32_t k = 0; k < S.K; ++k) xp[k] = x[k];
    for (uint32_t r = 0; r < S.M; ++r) {
        float row_acc = 0.0f;
        for (uint32_t b = 0; b < S.nb; ++b) {
            const Sparse2to4Q4G64Block& blk = S.blocks[static_cast<size_t>(r) * S.nb + b];
            const float s = f16_bits_to_f32(blk.scale), z = f16_bits_to_f32(blk.bias);
            float acc_q = 0.0f, acc_x = 0.0f;
            for (uint32_t g = 0; g < GROUPS4; ++g) {
                const uint32_t meta = get_meta(blk, g);
                const uint32_t i0 = meta_idx0(meta), i1 = meta_idx1(meta);
                const float* x4 = &xp[b * GROUP + g * 4];
                const float xa = sel4(x4[0], x4[1], x4[2], x4[3], i0);
                const float xb = sel4(x4[0], x4[1], x4[2], x4[3], i1);
                const uint32_t qb = blk.qs[g];
                acc_q += static_cast<float>(qb & 0x0Fu) * xa + static_cast<float>(qb >> 4) * xb;
                acc_x += xa + xb;
            }
            row_acc += s * acc_q + z * acc_x;
        }
        y[r] = row_acc;
    }
}

// Small-batch factored GEMM: X[Mb, K], Y[Mb, M].
inline void factored_gemm(const SparseMatrix& S, const float* X, uint32_t Mb, std::vector<float>& Y) {
    Y.assign(static_cast<size_t>(Mb) * S.M, 0.0f);
    std::vector<float> y;
    for (uint32_t m = 0; m < Mb; ++m) {
        factored_gemv(S, X + static_cast<size_t>(m) * S.K, y);
        std::copy(y.begin(), y.end(), Y.begin() + static_cast<size_t>(m) * S.M);
    }
}

// Validate the structural invariants of every block.
struct InvariantReport {
    size_t blocks = 0;
    size_t bad_index_range_or_dup = 0;   // not (0 <= i0 < i1 <= 3)
    size_t groups_checked = 0;
};
inline InvariantReport check_invariants(const SparseMatrix& S) {
    InvariantReport R;
    for (const auto& blk : S.blocks) {
        ++R.blocks;
        for (uint32_t g = 0; g < GROUPS4; ++g) {
            ++R.groups_checked;
            const uint32_t meta = get_meta(blk, g);
            const uint32_t i0 = meta_idx0(meta), i1 = meta_idx1(meta);
            // exactly 2 kept per 4 <=> exactly one index pair; valid+distinct+canonical <=> i0 < i1 <= 3
            if (!(i0 < i1 && i1 <= 3)) ++R.bad_index_range_or_dup;
        }
    }
    return R;
}

// Theoretical byte traffic of the weight matrix.
inline double bpw_sparse() { return 28.0 * 8.0 / 64.0; }
inline double bpw_dense_q4() { return 36.0 * 8.0 / 64.0; }

}  // namespace s24
