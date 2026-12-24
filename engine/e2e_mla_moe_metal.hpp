#ifndef APPLE7_E2E_MLA_MOE_METAL_HPP
#define APPLE7_E2E_MLA_MOE_METAL_HPP

// =============================================================================
// e2e_mla_moe_metal.hpp
// Objective-C++ Metal dispatch scaffolding for DeepSeek-V2-Lite (deepseek_v2):
//   - Absorbed Latent MLA-576 (mla_absorbed_apple7.metal)
//   - Dense MLP + Sparse MoE (q4_gemv_apple7.metal + decode_ops_apple7.metal)
//
// Compiles cleanly on macOS Apple Silicon (Metal.framework) AND passes Linux
// static ObjC++ syntax checks against /workspace/mke4_objc_stub/Metal/Metal.h.
// =============================================================================

#include "e2e_mla_moe_model.hpp"
#include "q4_types.h"

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace a7 {

// -----------------------------------------------------------------------------
// Per-layer Metal device buffer bundle (Q4_G64 weights + FP16 W_UK/W_UV/norms)
// -----------------------------------------------------------------------------
struct MlaMoeMetalLayerBuffers {
    bool is_moe = false;
    bool has_shared_experts = false;

    // RMSNorm weights (FP16)
    id<MTLBuffer> input_ln = nil;     // [hidden_size]
    id<MTLBuffer> post_attn_ln = nil; // [hidden_size]

    // Absorbed MLA-576 weights & compressed latent KV cache
    id<MTLBuffer> q_proj = nil;       // Q4G64 [n_heads * (d_nope + d_r), hidden]
    id<MTLBuffer> kv_a_proj = nil;    // Q4G64 [d_c + d_r, hidden]
    id<MTLBuffer> kv_a_ln = nil;      // FP16  [d_c]
    id<MTLBuffer> W_UK_f16 = nil;     // FP16  [n_heads, d_nope, d_c] (dequantized from Q4/FP32, NEVER ternary)
    id<MTLBuffer> W_UV_f16 = nil;     // FP16  [n_heads, d_v,    d_c] (dequantized from Q4/FP32, NEVER ternary)
    id<MTLBuffer> o_proj = nil;       // Q4G64 [hidden, n_heads * d_v]

    id<MTLBuffer> c_kv_cache = nil;   // FP16  [max_seq_len, d_c]
    id<MTLBuffer> k_r_cache = nil;    // FP16  [max_seq_len, d_r]

    // Dense MLP weights (used when is_moe == false)
    id<MTLBuffer> dense_gate = nil;   // Q4G64 [intermediate_size, hidden]
    id<MTLBuffer> dense_up = nil;     // Q4G64 [intermediate_size, hidden]
    id<MTLBuffer> dense_down = nil;   // Q4G64 [hidden, intermediate_size]

    // Sparse MoE weights (used when is_moe == true)
    id<MTLBuffer> moe_router_f16 = nil; // FP16  [n_routed_experts, hidden] (matches real DeepSeek-V2-Lite mlp.gate.weight F16)
    id<MTLBuffer> shared_gate = nil;  // Q4G64 [n_shared * moe_inter, hidden]
    id<MTLBuffer> shared_up = nil;    // Q4G64 [n_shared * moe_inter, hidden]
    id<MTLBuffer> shared_down = nil;  // Q4G64 [hidden, n_shared * moe_inter]
    id<MTLBuffer> experts_gate = nil; // Q4G64 [n_routed_experts, moe_inter, hidden]
    id<MTLBuffer> experts_up = nil;   // Q4G64 [n_routed_experts, moe_inter, hidden]
    id<MTLBuffer> experts_down = nil; // Q4G64 [n_routed_experts, hidden, moe_inter]
};

// -----------------------------------------------------------------------------
// Reusable per-step activation & split-KV scratch buffers
// -----------------------------------------------------------------------------
struct MlaMoeMetalScratchBuffers {
    // Residual stream & norms (FP16)
    id<MTLBuffer> x = nil;            // [hidden_size]
    id<MTLBuffer> x_norm = nil;       // [hidden_size]

    // Absorbed MLA-576 intermediates (FP16 / FP32 partials)
    id<MTLBuffer> q_nope = nil;       // FP16 [n_heads, d_nope]
    id<MTLBuffer> q_rope = nil;       // FP16 [n_heads, d_r]
    id<MTLBuffer> q_abs = nil;        // FP16 [n_heads, d_c]
    id<MTLBuffer> partial_m = nil;    // FP32 [n_heads, num_splits]
    id<MTLBuffer> partial_l = nil;    // FP32 [n_heads, num_splits]
    id<MTLBuffer> partial_o = nil;    // FP32 [n_heads, num_splits, d_c]
    id<MTLBuffer> o_latent = nil;     // FP16 [n_heads, d_c]
    id<MTLBuffer> attn_heads = nil;   // FP16 [n_heads, d_v]
    id<MTLBuffer> attn_out = nil;     // FP16 [hidden_size]

    // Dense MLP / Shared Expert intermediates (FP16)
    id<MTLBuffer> dense_gate_out = nil;  // FP16 [max(intermediate_size, shared_inter)]
    id<MTLBuffer> dense_up_out = nil;    // FP16 [max(intermediate_size, shared_inter)]
    id<MTLBuffer> dense_silu_out = nil;  // FP16 [max(intermediate_size, shared_inter)]
    id<MTLBuffer> shared_out = nil;      // FP16 [hidden_size]

    // Sparse MoE intermediates
    id<MTLBuffer> expert_ids = nil;      // uint32 [max_k]
    id<MTLBuffer> expert_weights = nil;  // float  [max_k]
    id<MTLBuffer> active_k = nil;        // uint32 [1]
    id<MTLBuffer> moe_inter = nil;       // FP16   [max_k, moe_intermediate_size]
    id<MTLBuffer> moe_expert_out = nil;  // FP16   [max_k, hidden_size]
    id<MTLBuffer> mlp_out = nil;         // FP16   [hidden_size]
};

// -----------------------------------------------------------------------------
// MlaMoeMetalContext: Pipeline states + single-command-buffer layer encoder
// -----------------------------------------------------------------------------
class MlaMoeMetalContext {
public:
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary>      library = nil;

    // Pipelines bound to existing Apple7 shaders (0 new kernels required)
    id<MTLComputePipelineState> pso_rmsnorm = nil;          // rmsnorm_f16_f32
    id<MTLComputePipelineState> pso_q4_gemv = nil;          // q4_g64_gemv_f16
    id<MTLComputePipelineState> pso_silu_mul = nil;         // silu_mul_f16
    id<MTLComputePipelineState> pso_mla_absorb_q = nil;     // mla_absorb_q_f16
    id<MTLComputePipelineState> pso_mla_attn_split = nil;   // mla_latent_attn_split_f16
    id<MTLComputePipelineState> pso_mla_attn_reduce = nil;  // mla_latent_attn_reduce_f16
    id<MTLComputePipelineState> pso_mla_project_v = nil;    // mla_project_v_f16
    id<MTLComputePipelineState> pso_moe_gate_up_silu = nil; // q4_g64_moe_gate_up_silu_f16
    id<MTLComputePipelineState> pso_moe_gemv_id = nil;      // q4_g64_moe_gemv_id_f16
    id<MTLComputePipelineState> pso_moe_reduce = nil;       // moe_weighted_reduce_f16

    inline bool init_pipelines(id<MTLDevice> dev,
                               id<MTLCommandQueue> cmd_queue,
                               id<MTLLibrary> lib,
                               std::string& err) {
        device = dev;
        queue = cmd_queue;
        library = lib;
        if (device == nil || queue == nil || library == nil) {
            err = "MlaMoeMetalContext: null device, queue, or library";
            return false;
        }

        auto make_pso = [&](NSString* fn_name, id<MTLComputePipelineState>& dst) -> bool {
            id<MTLFunction> fn = [library newFunctionWithName:fn_name];
            if (fn == nil) {
                err = std::string("missing Metal function: ") + [fn_name UTF8String];
                return false;
            }
            NSError* ns_err = nil;
            dst = [device newComputePipelineStateWithFunction:fn error:&ns_err];
            if (dst == nil) {
                err = std::string("pipeline creation failed for: ") + [fn_name UTF8String];
                return false;
            }
            return true;
        };

        if (!make_pso(@"rmsnorm_f16_f32",             pso_rmsnorm)) return false;
        if (!make_pso(@"q4_g64_gemv_f16",             pso_q4_gemv)) return false;
        if (!make_pso(@"silu_mul_f16",                pso_silu_mul)) return false;
        if (!make_pso(@"mla_absorb_q_f16",            pso_mla_absorb_q)) return false;
        if (!make_pso(@"mla_latent_attn_split_f16",   pso_mla_attn_split)) return false;
        if (!make_pso(@"mla_latent_attn_reduce_f16",  pso_mla_attn_reduce)) return false;
        if (!make_pso(@"mla_project_v_f16",           pso_mla_project_v)) return false;
        if (!make_pso(@"q4_g64_moe_gate_up_silu_f16", pso_moe_gate_up_silu)) return false;
        if (!make_pso(@"q4_g64_moe_gemv_id_f16",      pso_moe_gemv_id)) return false;
        if (!make_pso(@"moe_weighted_reduce_f16",     pso_moe_reduce)) return false;
        return true;
    }

    inline bool allocate_scratch(const MlaMoeConfig& cfg,
                                 uint32_t num_splits,
                                 MlaMoeMetalScratchBuffers& s,
                                 std::string& err) const {
        if (device == nil) {
            err = "allocate_scratch: device not initialized";
            return false;
        }
        const uint32_t splits = std::max(1u, std::min(num_splits, A7_ATTN_MAX_SPLITS));
        const uint32_t max_k  = std::max(1u, cfg.effective_max_k());
        const uint32_t max_dense_inter = std::max(cfg.intermediate_size, cfg.shared_intermediate_size());

        auto alloc = [&](size_t bytes) -> id<MTLBuffer> {
            const size_t nbytes = std::max<size_t>(bytes, 16u);
            return [device newBufferWithLength:static_cast<NSUInteger>(nbytes)
                                       options:MTLResourceStorageModeShared];
        };

        s.x              = alloc(static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t));
        s.x_norm         = alloc(static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t));
        s.q_nope         = alloc(static_cast<size_t>(cfg.num_attention_heads) * cfg.qk_nope_head_dim * sizeof(uint16_t));
        s.q_rope         = alloc(static_cast<size_t>(cfg.num_attention_heads) * cfg.qk_rope_head_dim * sizeof(uint16_t));
        s.q_abs          = alloc(static_cast<size_t>(cfg.num_attention_heads) * cfg.kv_lora_rank * sizeof(uint16_t));
        s.partial_m      = alloc(static_cast<size_t>(cfg.num_attention_heads) * splits * sizeof(float));
        s.partial_l      = alloc(static_cast<size_t>(cfg.num_attention_heads) * splits * sizeof(float));
        s.partial_o      = alloc(static_cast<size_t>(cfg.num_attention_heads) * splits * cfg.kv_lora_rank * sizeof(float));
        s.o_latent       = alloc(static_cast<size_t>(cfg.num_attention_heads) * cfg.kv_lora_rank * sizeof(uint16_t));
        s.attn_heads     = alloc(static_cast<size_t>(cfg.num_attention_heads) * cfg.v_head_dim * sizeof(uint16_t));
        s.attn_out       = alloc(static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t));
        s.dense_gate_out = alloc(static_cast<size_t>(max_dense_inter) * sizeof(uint16_t));
        s.dense_up_out   = alloc(static_cast<size_t>(max_dense_inter) * sizeof(uint16_t));
        s.dense_silu_out = alloc(static_cast<size_t>(max_dense_inter) * sizeof(uint16_t));
        s.shared_out     = alloc(static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t));
        s.expert_ids     = alloc(static_cast<size_t>(max_k) * sizeof(uint32_t));
        s.expert_weights = alloc(static_cast<size_t>(max_k) * sizeof(float));
        s.active_k       = alloc(sizeof(uint32_t));
        s.moe_inter      = alloc(static_cast<size_t>(max_k) * cfg.moe_intermediate_size * sizeof(uint16_t));
        s.moe_expert_out = alloc(static_cast<size_t>(max_k) * cfg.hidden_size * sizeof(uint16_t));
        s.mlp_out        = alloc(static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t));

        if (s.x == nil || s.mlp_out == nil || s.partial_o == nil) {
            err = "allocate_scratch: Metal buffer allocation failed";
            return false;
        }
        return true;
    }

    // Encode RMSNorm (optionally fusing residual addition: x += residual)
    inline void encode_rmsnorm(id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> x_buf,
                               id<MTLBuffer> residual_buf,
                               id<MTLBuffer> weight_buf,
                               id<MTLBuffer> out_buf,
                               uint32_t dim,
                               float eps,
                               bool has_residual) const {
        RmsNormParams p{};
        p.dim = dim;
        p.eps = eps;
        p.has_residual = has_residual ? 1u : 0u;
        p._pad = 0u;

        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:x_buf        offset:0 atIndex:0];
        [enc setBuffer:(has_residual ? residual_buf : x_buf) offset:0 atIndex:1];
        [enc setBuffer:weight_buf   offset:0 atIndex:2];
        [enc setBuffer:out_buf      offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Encode Q4_G64 GEMV (16 rows/TG, 4 simdgroups of 32)
    inline void encode_q4_gemv(id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> w_buf,
                               id<MTLBuffer> x_buf,
                               id<MTLBuffer> y_buf,
                               uint32_t M,
                               uint32_t K) const {
        GemvParams p{};
        p.M = M;
        p.K = K;
        p.num_blocks_per_row = K / A7_Q4_GROUP_SIZE;
        p._pad = 0u;

        const NSUInteger tg_x = static_cast<NSUInteger>((M + 15u) / 16u);
        [enc setComputePipelineState:pso_q4_gemv];
        [enc setBuffer:w_buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:y_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }

    // Encode 4-stage Absorbed MLA-576 attention + o_proj
    inline void encode_mla_absorbed_attn(id<MTLComputeCommandEncoder> enc,
                                         const MlaMoeConfig& cfg,
                                         const MlaMoeMetalLayerBuffers& layer,
                                         const MlaMoeMetalScratchBuffers& s,
                                         uint32_t seq_len,
                                         uint32_t num_splits) const {
        const uint32_t splits = std::max(1u, std::min(num_splits, A7_ATTN_MAX_SPLITS));
        MlaParams mp{};
        mp.n_heads     = cfg.num_attention_heads;
        mp.d_c         = cfg.kv_lora_rank;
        mp.d_r         = cfg.qk_rope_head_dim;
        mp.d_nope      = cfg.qk_nope_head_dim;
        mp.d_v         = cfg.v_head_dim;
        mp.seq_len     = seq_len;
        mp.max_seq_len = cfg.max_seq_len;
        mp.num_splits  = splits;
        mp.scale       = cfg.effective_attn_scale();
        mp._pad0 = mp._pad1 = mp._pad2 = 0u;

        // 1. mla_absorb_q_f16: q_abs[h, d_c] = W_UK[h]^T * q_nope[h, d_nope]
        [enc setComputePipelineState:pso_mla_absorb_q];
        [enc setBuffer:s.q_nope       offset:0 atIndex:0];
        [enc setBuffer:layer.W_UK_f16 offset:0 atIndex:1];
        [enc setBuffer:s.q_abs        offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.kv_lora_rank + 3u) / 4u, cfg.num_attention_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 2. mla_latent_attn_split_f16: Split-KV online softmax in 576-dim latent space
        [enc setComputePipelineState:pso_mla_attn_split];
        [enc setBuffer:s.q_abs          offset:0 atIndex:0];
        [enc setBuffer:s.q_rope         offset:0 atIndex:1];
        [enc setBuffer:layer.c_kv_cache offset:0 atIndex:2];
        [enc setBuffer:layer.k_r_cache  offset:0 atIndex:3];
        [enc setBuffer:s.partial_m      offset:0 atIndex:4];
        [enc setBuffer:s.partial_l      offset:0 atIndex:5];
        [enc setBuffer:s.partial_o      offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, splits, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 3. mla_latent_attn_reduce_f16: combine splits -> o_latent[h, d_c]
        [enc setComputePipelineState:pso_mla_attn_reduce];
        [enc setBuffer:s.partial_m offset:0 atIndex:0];
        [enc setBuffer:s.partial_l offset:0 atIndex:1];
        [enc setBuffer:s.partial_o offset:0 atIndex:2];
        [enc setBuffer:s.o_latent  offset:0 atIndex:3];
        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 4. mla_project_v_f16: attn_heads[h, d_v] = W_UV[h] * o_latent[h, d_c]
        [enc setComputePipelineState:pso_mla_project_v];
        [enc setBuffer:s.o_latent     offset:0 atIndex:0];
        [enc setBuffer:layer.W_UV_f16 offset:0 atIndex:1];
        [enc setBuffer:s.attn_heads   offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.v_head_dim + 3u) / 4u, cfg.num_attention_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 5. o_proj: attn_out[hidden] = W_o * attn_heads[n_heads * d_v]
        encode_q4_gemv(enc, layer.o_proj, s.attn_heads, s.attn_out,
                       cfg.hidden_size, cfg.num_attention_heads * cfg.v_head_dim);
    }

    // Encode Dense SwiGLU MLP (for layers l < first_k_dense_replace)
    inline void encode_dense_mlp(id<MTLComputeCommandEncoder> enc,
                                 const MlaMoeConfig& cfg,
                                 const MlaMoeMetalLayerBuffers& layer,
                                 const MlaMoeMetalScratchBuffers& s) const {
        encode_q4_gemv(enc, layer.dense_gate, s.x_norm, s.dense_gate_out,
                       cfg.intermediate_size, cfg.hidden_size);
        encode_q4_gemv(enc, layer.dense_up, s.x_norm, s.dense_up_out,
                       cfg.intermediate_size, cfg.hidden_size);

        SiluMulParams sp{};
        sp.n = cfg.intermediate_size;
        [enc setComputePipelineState:pso_silu_mul];
        [enc setBuffer:s.dense_gate_out offset:0 atIndex:0];
        [enc setBuffer:s.dense_up_out   offset:0 atIndex:1];
        [enc setBuffer:s.dense_silu_out offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.intermediate_size + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_q4_gemv(enc, layer.dense_down, s.dense_silu_out, s.mlp_out,
                       cfg.hidden_size, cfg.intermediate_size);
    }

    // Encode Sparse MoE (fused gate+up+SiLU, routed down_proj, shared expert, weighted reduce)
    inline void encode_sparse_moe(id<MTLComputeCommandEncoder> enc,
                                  const MlaMoeConfig& cfg,
                                  const MlaMoeMetalLayerBuffers& layer,
                                  const MlaMoeMetalScratchBuffers& s,
                                  uint32_t max_k) const {
        // 1. Fused routed gate + up + SiLU: moe_inter[max_k, moe_inter]
        MoeGemvParams gp{};
        gp.N = cfg.moe_intermediate_size;
        gp.K = cfg.hidden_size;
        gp.num_blocks_per_row = cfg.hidden_size / A7_Q4_GROUP_SIZE;
        gp.max_k = max_k;
        gp.x_is_per_expert = 0u;
        gp.apply_weights = 0u;
        gp._pad0 = gp._pad1 = 0u;

        [enc setComputePipelineState:pso_moe_gate_up_silu];
        [enc setBuffer:layer.experts_gate offset:0 atIndex:0];
        [enc setBuffer:layer.experts_up   offset:0 atIndex:1];
        [enc setBuffer:s.x_norm           offset:0 atIndex:2];
        [enc setBuffer:s.expert_ids       offset:0 atIndex:3];
        [enc setBuffer:s.moe_inter        offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc setBuffer:s.active_k         offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.moe_intermediate_size + 15u) / 16u, max_k, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        // 2. Routed down_proj: moe_expert_out[max_k, hidden]
        MoeGemvParams dp{};
        dp.N = cfg.hidden_size;
        dp.K = cfg.moe_intermediate_size;
        dp.num_blocks_per_row = cfg.moe_intermediate_size / A7_Q4_GROUP_SIZE;
        dp.max_k = max_k;
        dp.x_is_per_expert = 1u;
        dp.apply_weights = 0u; // weighting performed in moe_weighted_reduce_f16
        dp._pad0 = dp._pad1 = 0u;

        [enc setComputePipelineState:pso_moe_gemv_id];
        [enc setBuffer:layer.experts_down offset:0 atIndex:0];
        [enc setBuffer:s.moe_inter        offset:0 atIndex:1];
        [enc setBuffer:s.expert_ids       offset:0 atIndex:2];
        [enc setBuffer:s.expert_weights   offset:0 atIndex:3];
        [enc setBuffer:s.moe_expert_out   offset:0 atIndex:4];
        [enc setBytes:&dp length:sizeof(dp) atIndex:5];
        [enc setBuffer:s.active_k         offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.hidden_size + 15u) / 16u, max_k, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        // 3. Optional shared expert(s) SwiGLU MLP
        if (layer.has_shared_experts && cfg.shared_intermediate_size() > 0u) {
            const uint32_t sh_inter = cfg.shared_intermediate_size();
            encode_q4_gemv(enc, layer.shared_gate, s.x_norm, s.dense_gate_out, sh_inter, cfg.hidden_size);
            encode_q4_gemv(enc, layer.shared_up,   s.x_norm, s.dense_up_out,   sh_inter, cfg.hidden_size);

            SiluMulParams sp{};
            sp.n = sh_inter;
            [enc setComputePipelineState:pso_silu_mul];
            [enc setBuffer:s.dense_gate_out offset:0 atIndex:0];
            [enc setBuffer:s.dense_up_out   offset:0 atIndex:1];
            [enc setBuffer:s.dense_silu_out offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((sh_inter + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_q4_gemv(enc, layer.shared_down, s.dense_silu_out, s.shared_out, cfg.hidden_size, sh_inter);
        }

        // 4. Weighted MoE reduction + shared expert sum -> mlp_out[hidden]
        MoeReduceParams rp{};
        rp.dim = cfg.hidden_size;
        rp.max_k = max_k;
        rp.has_shared = layer.has_shared_experts ? 1u : 0u;
        rp._pad = 0u;

        [enc setComputePipelineState:pso_moe_reduce];
        [enc setBuffer:s.moe_expert_out offset:0 atIndex:0];
        [enc setBuffer:s.expert_weights offset:0 atIndex:1];
        [enc setBuffer:s.shared_out     offset:0 atIndex:2];
        [enc setBuffer:s.mlp_out        offset:0 atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc setBuffer:s.active_k       offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.hidden_size + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Encode one complete DeepSeek-V2-Lite layer (Absorbed MLA-576 + Dense/Sparse MoE)
    // into a single MTLCommandBuffer.
    inline void encode_mla_moe_layer_step(id<MTLCommandBuffer> cmd_buf,
                                          const MlaMoeConfig& cfg,
                                          const MlaMoeMetalLayerBuffers& layer,
                                          const MlaMoeMetalScratchBuffers& s,
                                          uint32_t seq_len,
                                          uint32_t num_splits,
                                          uint32_t max_k) const {
        id<MTLComputeCommandEncoder> enc = [cmd_buf computeCommandEncoder];

        // Pre-attention RMSNorm
        encode_rmsnorm(enc, s.x, s.x, layer.input_ln, s.x_norm,
                       cfg.hidden_size, cfg.rms_norm_eps, false);

        // Absorbed MLA-576 attention + o_proj
        encode_mla_absorbed_attn(enc, cfg, layer, s, seq_len, num_splits);

        // Fused residual add (x += attn_out) + Post-attention RMSNorm
        encode_rmsnorm(enc, s.x, s.attn_out, layer.post_attn_ln, s.x_norm,
                       cfg.hidden_size, cfg.rms_norm_eps, true);

        // Dense MLP or Sparse MoE
        if (layer.is_moe) {
            encode_sparse_moe(enc, cfg, layer, s, max_k);
        } else {
            encode_dense_mlp(enc, cfg, layer, s);
        }

        [enc endEncoding];
    }

    // Submit a single decode layer step and return GPU execution time in ms.
    inline double run_mla_moe_decode_step(const MlaMoeConfig& cfg,
                                          const MlaMoeMetalLayerBuffers& layer,
                                          const MlaMoeMetalScratchBuffers& s,
                                          uint32_t seq_len,
                                          uint32_t num_splits,
                                          uint32_t max_k) const {
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        encode_mla_moe_layer_step(cmd_buf, cfg, layer, s, seq_len, num_splits, max_k);
        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
        return (cmd_buf.GPUEndTime - cmd_buf.GPUStartTime) * 1e3;
    }
};

} // namespace a7

#endif // __OBJC__

#endif // APPLE7_E2E_MLA_MOE_METAL_HPP
