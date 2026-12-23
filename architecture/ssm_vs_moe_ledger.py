#!/usr/bin/env python3
"""
SSM / Hybrid vs MoE Transformer Byte-Ledger Comparison on Base Apple M1 (16 GB).
All M1 throughput figures are PROJECTED / PENDING_M1 (no physical M1 measured).
Zero ranges: every value is an exact deterministic calculation from verified
Hugging Face config.json tensor shapes.

Convention:
- Decimal GB (1 GB = 1,000,000,000 B; 1 MB = 1,000,000 B) for bandwidth/storage
  alignment with Apple's 68.25 GB/s memory bandwidth specification and workspace
  bounds.md. Exact integer byte counts are always reported alongside.
- MLX 4-bit (group-64, FP16 scale + FP16 bias) = 4.50 bits/weight (bpw) exact.
- Q4_0 / MLX-4bit KV cache = 4.50 bpw exact (group-64 scale+bias or GGUF Q4_0 group-32 scale).
- Mamba-2 SSM recurrent state h: FP32 (4 B/elem) primary (matches llama.cpp / mlx-lm
  numerical stability), with FP16 (2 B/elem) sensitivity also computed explicitly.
- Recurrent state traffic per decode token = 2x state bytes (read + write to unified RAM).
- KV cache traffic per decode token = context_len * kv_bytes_per_tok (read) + 1 * kv_bytes_per_tok (write).
"""

import argparse
import json
from dataclasses import dataclass
from typing import Dict, List

M1_PEAK_BW_GBS = 68.25
BW_BANDS = [
    ("67.0%", 0.670, M1_PEAK_BW_GBS * 0.670),  # 45.7275 GB/s
    ("54.0%", 0.540, M1_PEAK_BW_GBS * 0.540),  # 36.8550 GB/s
    ("43.6%", 0.436, M1_PEAK_BW_GBS * 0.436),  # 29.7570 GB/s
]
USABLE_RAM_GB = 11.50  # 16.0 GB unified RAM minus macOS + WindowServer + Metal overhead (~4.5 GB)
RUNTIME_BUFFER_BYTES = 500_000_000  # 0.500 GB fixed MLX/Metal runtime + activation scratch allowance
CONTEXTS = [2048, 4096, 8192, 16384]
BPW_Q4 = 4.50


@dataclass
class ModelSpec:
    key: str
    name: str
    hf_repo: str
    arch_class: str
    quant_label: str
    total_params: int
    active_linear_params: int       # quantized at bpw (attn/ssm/conv/ffn/shared/active-routed + LM head)
    router_params: int              # quantized at bpw
    emb_row_params: int             # 1 row lookup per token at bpw
    norm_params_fp16: int           # FP16 (2 B/param)
    bpw: float
    ssm_state_bytes: int            # O(1) SSM hidden state resident bytes (0 if no SSM)
    conv_state_bytes: int           # O(1) Conv cache resident bytes (0 if no conv)
    kv_bytes_per_tok: int           # O(N) KV cache resident bytes per context token (0 if pure SSM)
    kv_label: str
    tie_embeddings: bool
    embed_table_params: int         # for exact RAM residency accounting
    notes: str = ""

    @property
    def recurrent_state_bytes(self) -> int:
        return self.ssm_state_bytes + self.conv_state_bytes

    @property
    def weight_ram_bytes(self) -> int:
        # Quantized params = total_params - norm_params_fp16
        quant_params = self.total_params - self.norm_params_fp16
        return int(round(quant_params * self.bpw / 8.0)) + self.norm_params_fp16 * 2

    @property
    def active_weight_bytes(self) -> int:
        return int(round(self.active_linear_params * self.bpw / 8.0))

    @property
    def overhead_bytes(self) -> int:
        return (
            int(round((self.router_params + self.emb_row_params) * self.bpw / 8.0))
            + self.norm_params_fp16 * 2
        )

    @property
    def state_rw_bytes(self) -> int:
        # Each decode step reads and writes the full O(1) recurrent state
        return 2 * self.recurrent_state_bytes

    def kv_read_write_bytes(self, ctx: int) -> int:
        # Read ctx cached positions + write 1 new position
        return (ctx + 1) * self.kv_bytes_per_tok

    def kv_ram_bytes(self, ctx: int) -> int:
        return ctx * self.kv_bytes_per_tok

    def total_bytes_per_token(self, ctx: int) -> int:
        return (
            self.active_weight_bytes
            + self.state_rw_bytes
            + self.kv_read_write_bytes(ctx)
            + self.overhead_bytes
        )

    def total_ram_bytes(self, ctx: int) -> int:
        return (
            self.weight_ram_bytes
            + self.recurrent_state_bytes
            + self.kv_ram_bytes(ctx)
            + RUNTIME_BUFFER_BYTES
        )

    def projected_tok_s(self, ctx: int, bw_gbs: float) -> float:
        return (bw_gbs * 1e9) / self.total_bytes_per_token(ctx)


def build_models() -> List[ModelSpec]:
    models: List[ModelSpec] = []

    # 1. DeepSeek-V2-Lite-Chat (15.71B total / 2.45B active)
    # Verified config.json + bounds.md sec 2.2:
    ds_mla = 27 * (2048 * 3072 + 2048 * 576 + 512 * 4096 + 2048 * 2048)  # 371,589,120
    ds_dense0 = 3 * 2048 * 10944                                         # 67,239,936
    ds_shared = 26 * 2 * (3 * 2048 * 1408)                               # 449,839,104
    ds_routed_active = 26 * 6 * (3 * 2048 * 1408)                        # 1,349,517,312
    ds_routed_total = 26 * 64 * (3 * 2048 * 1408)                        # 14,394,851,328
    ds_routers = 26 * 64 * 2048                                          # 3,407,872
    ds_lm_head = 102400 * 2048                                           # 209,715,200
    ds_emb = 102400 * 2048                                               # 209,715,200
    ds_norms = 131_648                                                   # 263,296 B in FP16
    ds_total = ds_mla + ds_dense0 + ds_shared + ds_routed_total + ds_routers + ds_lm_head + ds_emb + ds_norms
    ds_active_lin = ds_mla + ds_dense0 + ds_shared + ds_routed_active + ds_lm_head

    # 1a. Decompressed KV (mlx-lm 0.32.2): 27 * 16 * (192 + 128) * 2 = 276,480 B/tok
    models.append(ModelSpec(
        key="ds_v2_lite_decomp",
        name="DeepSeek-V2-Lite 16B-A2.4B (Decompressed KV FP16)",
        hf_repo="deepseek-ai/DeepSeek-V2-Lite-Chat",
        arch_class="MoE Transformer (MLA decompressed)",
        quant_label="MLX Q4 (4.50 bpw)",
        total_params=ds_total,
        active_linear_params=ds_active_lin,
        router_params=ds_routers,
        emb_row_params=2048,
        norm_params_fp16=ds_norms,
        bpw=BPW_Q4,
        ssm_state_bytes=0,
        conv_state_bytes=0,
        kv_bytes_per_tok=27 * 16 * (192 + 128) * 2,  # 276,480
        kv_label="Decompressed FP16 (276,480 B/tok)",
        tie_embeddings=False,
        embed_table_params=ds_emb,
        notes="Baseline mlx-lm 0.32.2 layout (expands c_KV into 16 heads).",
    ))

    # 1b. #9 Absorbed Latent MLA KV (FP16): 27 * (512 + 64) * 2 = 31,104 B/tok
    models.append(ModelSpec(
        key="ds_v2_lite_mla_fp16",
        name="DeepSeek-V2-Lite 16B-A2.4B (#9 Latent MLA FP16)",
        hf_repo="deepseek-ai/DeepSeek-V2-Lite-Chat",
        arch_class="MoE Transformer (#9 Latent MLA)",
        quant_label="MLX Q4 (4.50 bpw)",
        total_params=ds_total,
        active_linear_params=ds_active_lin,
        router_params=ds_routers,
        emb_row_params=2048,
        norm_params_fp16=ds_norms,
        bpw=BPW_Q4,
        ssm_state_bytes=0,
        conv_state_bytes=0,
        kv_bytes_per_tok=27 * (512 + 64) * 2,  # 31,104
        kv_label="#9 Latent MLA FP16 (31,104 B/tok)",
        tie_embeddings=False,
        embed_table_params=ds_emb,
        notes="Candidate #9 lossless absorbed latent cache (8.8889x smaller KV).",
    ))

    # 1c. #9 Absorbed Latent MLA KV (Q4_0 / MLX-4bit): 27 * 576 * 4.5 / 8 = 8,748 B/tok
    models.append(ModelSpec(
        key="ds_v2_lite_mla_q4",
        name="DeepSeek-V2-Lite 16B-A2.4B (#9 Latent MLA Q4_0)",
        hf_repo="deepseek-ai/DeepSeek-V2-Lite-Chat",
        arch_class="MoE Transformer (#9 Latent MLA + Q4 KV)",
        quant_label="MLX Q4 (4.50 bpw)",
        total_params=ds_total,
        active_linear_params=ds_active_lin,
        router_params=ds_routers,
        emb_row_params=2048,
        norm_params_fp16=ds_norms,
        bpw=BPW_Q4,
        ssm_state_bytes=0,
        conv_state_bytes=0,
        kv_bytes_per_tok=int(round(27 * (512 + 64) * BPW_Q4 / 8.0)),  # 8,748
        kv_label="#9 Latent MLA Q4_0 (8,748 B/tok)",
        tie_embeddings=False,
        embed_table_params=ds_emb,
        notes="Candidate #9 + EXP-014 Q4_0 quantized latent KV (31.6049x smaller than decompressed).",
    ))

    # 2. Pure SSM: state-spaces/mamba2-2.7b (64 layers, d_model=2560, d_state=128, d_conv=4, expand=2, headdim=64, ngroups=1)
    m2_d_model = 2560
    m2_d_inner = 5120
    m2_d_state = 128
    m2_d_conv = 4
    m2_headdim = 64
    m2_nheads = m2_d_inner // m2_headdim  # 80
    m2_ngroups = 1
    m2_conv_dim = m2_d_inner + 2 * m2_ngroups * m2_d_state  # 5376
    m2_in_proj = m2_d_model * (2 * m2_d_inner + 2 * m2_ngroups * m2_d_state + m2_nheads)  # 27,074,560
    m2_conv1d = m2_conv_dim * m2_d_conv + m2_conv_dim                                     # 26,880
    m2_out_proj = m2_d_inner * m2_d_model                                                 # 13,107,200
    m2_layer_norms_scalars = m2_nheads * 3 + m2_d_inner + m2_d_model                      # 7,920
    m2_layers = 64
    m2_emb = 50288 * m2_d_model  # 128,737,280 (vocab 50277 padded to mult of 16, tied with LM head)
    m2_norms_total = m2_layers * m2_layer_norms_scalars + m2_d_model                      # 509,440
    m2_active_lin = m2_layers * (m2_in_proj + m2_conv1d + m2_out_proj) + m2_emb
    m2_total = m2_active_lin + m2_norms_total  # 2,702,599,680

    # Mamba-2 2.7B with FP32 SSM state (primary) and FP16 SSM state (sensitivity)
    m2_ssm_fp32 = m2_layers * m2_nheads * m2_headdim * m2_d_state * 4  # 167,772,160 B
    m2_ssm_fp16 = m2_layers * m2_nheads * m2_headdim * m2_d_state * 2  # 83,886,080 B
    m2_conv_fp16 = m2_layers * m2_conv_dim * (m2_d_conv - 1) * 2       # 2,064,384 B

    models.append(ModelSpec(
        key="mamba2_2.7b_fp32state",
        name="Mamba-2 2.7B (Pure SSM, FP32 h-state)",
        hf_repo="state-spaces/mamba2-2.7b",
        arch_class="Pure SSM (Mamba-2)",
        quant_label="Q4 (4.50 bpw)",
        total_params=m2_total,
        active_linear_params=m2_active_lin,
        router_params=0,
        emb_row_params=m2_d_model,
        norm_params_fp16=m2_norms_total,
        bpw=BPW_Q4,
        ssm_state_bytes=m2_ssm_fp32,
        conv_state_bytes=m2_conv_fp16,
        kv_bytes_per_tok=0,
        kv_label="None (O(1) SSM state only)",
        tie_embeddings=True,
        embed_table_params=m2_emb,
        notes="Pure SSM: 0 KV bytes; 169.84 MB O(1) state read+written per token (339.67 MB DRAM traffic).",
    ))

    models.append(ModelSpec(
        key="mamba2_2.7b_fp16state",
        name="Mamba-2 2.7B (Pure SSM, FP16 h-state)",
        hf_repo="state-spaces/mamba2-2.7b",
        arch_class="Pure SSM (Mamba-2, FP16 state)",
        quant_label="Q4 (4.50 bpw)",
        total_params=m2_total,
        active_linear_params=m2_active_lin,
        router_params=0,
        emb_row_params=m2_d_model,
        norm_params_fp16=m2_norms_total,
        bpw=BPW_Q4,
        ssm_state_bytes=m2_ssm_fp16,
        conv_state_bytes=m2_conv_fp16,
        kv_bytes_per_tok=0,
        kv_label="None (O(1) SSM state only)",
        tie_embeddings=True,
        embed_table_params=m2_emb,
        notes="FP16 state sensitivity: 85.95 MB O(1) state (171.90 MB DRAM traffic/tok).",
    ))

    # 3. Hybrid Conv-Attention MoE: LiquidAI/LFM2-8B-A1B (8.34B total / 1.56B active)
    # 18 LIV-conv + 6 full GQA attention, 2 dense FFN + 22 MoE (32 experts top-4)
    lfm_h = 2048
    lfm_emb = 65536 * lfm_h                                           # 134,217,728 (tied)
    lfm_conv = 18 * (lfm_h * (3 * lfm_h) + lfm_h * 3 + lfm_h * lfm_h) # 302,100,480
    lfm_attn = 6 * (lfm_h * lfm_h + 2 * 512 * lfm_h + lfm_h * lfm_h)  # 62,914,560
    lfm_dense_ffn = 2 * (3 * lfm_h * 7168)                            # 88,080,384
    lfm_moe_total = 22 * 32 * (3 * lfm_h * 1792)                      # 7,751,073,792
    lfm_moe_active = 22 * 4 * (3 * lfm_h * 1792)                      # 968,884,224
    lfm_routers = 22 * (32 * lfm_h + 32)                              # 1,442,496
    lfm_norms = 24 * 2 * lfm_h + lfm_h + 6 * 2 * 64                   # 101,120
    lfm_total = lfm_emb + lfm_conv + lfm_attn + lfm_dense_ffn + lfm_moe_total + lfm_routers + lfm_norms
    lfm_active_lin = lfm_emb + lfm_conv + lfm_attn + lfm_dense_ffn + lfm_moe_active
    lfm_conv_state = 18 * lfm_h * 3 * 2                               # 221,184 B (FP16)
    lfm_kv_per_tok = 6 * 2 * 8 * 64 * 2                               # 12,288 B/tok (FP16)

    models.append(ModelSpec(
        key="lfm2_8b_a1b",
        name="LFM2-8B-A1B (Hybrid Conv-MoE, 8.3B/1.56B)",
        hf_repo="LiquidAI/LFM2-8B-A1B",
        arch_class="Hybrid Short-Conv + GQA MoE",
        quant_label="MLX Q4 (4.50 bpw)",
        total_params=lfm_total,
        active_linear_params=lfm_active_lin,
        router_params=lfm_routers,
        emb_row_params=lfm_h,
        norm_params_fp16=lfm_norms,
        bpw=BPW_Q4,
        ssm_state_bytes=0,
        conv_state_bytes=lfm_conv_state,
        kv_bytes_per_tok=lfm_kv_per_tok,
        kv_label="6 GQA layers FP16 (12,288 B/tok)",
        tie_embeddings=True,
        embed_table_params=lfm_emb,
        notes="18 short-conv layers (0.221 MB state) + 6 GQA layers. Meets 8B-20B class floor.",
    ))

    # 4. Hybrid Mamba2-Attention MoE: ibm-granite/granite-4.0-h-tiny (6.94B total / 1.47B active)
    # 36 Mamba-2 + 4 GQA attention, 40 MoE (64 experts top-6 + shared MLP)
    gr_h = 1536
    gr_emb = 100352 * gr_h                                            # 154,140,672 (tied)
    gr_mamba_in = 36 * (gr_h * (2 * 3072 + 2 * 128 + 48))             # 356,548,608
    gr_mamba_conv = 36 * (3328 * 4 + 3328)                            # 599,040
    gr_mamba_out = 36 * (3072 * gr_h)                                 # 169,869,312
    gr_mamba_scalars_norms = 36 * (48 * 3 + 3072)                     # 115,776
    gr_attn = 4 * (gr_h * gr_h + 2 * 512 * gr_h + gr_h * gr_h)        # 25,165,824
    gr_shared = 40 * (3 * gr_h * 1024)                                # 188,743,680
    gr_moe_total = 40 * 64 * (3 * gr_h * 512)                         # 6,039,797,760
    gr_moe_active = 40 * 6 * (3 * gr_h * 512)                         # 566,231,040
    gr_routers = 40 * 64 * gr_h                                       # 3,932,160
    gr_norms = (40 * 2 + 1) * gr_h + gr_mamba_scalars_norms           # 240,192
    gr_total = (
        gr_emb + gr_mamba_in + gr_mamba_conv + gr_mamba_out + gr_attn
        + gr_shared + gr_moe_total + gr_routers + gr_norms
    )  # Exact 6,939,037,248 == HF safetensors.total!
    gr_active_lin = (
        gr_emb + gr_mamba_in + gr_mamba_conv + gr_mamba_out + gr_attn
        + gr_shared + gr_moe_active
    )
    gr_ssm_fp32 = 36 * 48 * 64 * 128 * 4                              # 56,623,104 B
    gr_conv_fp16 = 36 * 3328 * 3 * 2                                  # 718,848 B
    gr_kv_per_tok = 4 * 2 * 4 * 128 * 2                               # 8,192 B/tok (FP16)

    models.append(ModelSpec(
        key="granite_4_h_tiny",
        name="Granite-4.0-H-Tiny (Hybrid Mamba2-MoE, 6.9B/1.47B)",
        hf_repo="ibm-granite/granite-4.0-h-tiny",
        arch_class="Hybrid Mamba-2 + GQA MoE",
        quant_label="MLX Q4 (4.50 bpw)",
        total_params=gr_total,
        active_linear_params=gr_active_lin,
        router_params=gr_routers,
        emb_row_params=gr_h,
        norm_params_fp16=gr_norms,
        bpw=BPW_Q4,
        ssm_state_bytes=gr_ssm_fp32,
        conv_state_bytes=gr_conv_fp16,
        kv_bytes_per_tok=gr_kv_per_tok,
        kv_label="4 GQA layers FP16 (8,192 B/tok)",
        tie_embeddings=True,
        embed_table_params=gr_emb,
        notes="36 Mamba-2 layers (57.34 MB FP32+FP16 state) + 4 GQA layers. Speed reference (6.94B < 8B floor).",
    ))

    # 5. Dense 8B Ruler Reference: Qwen/Qwen3-8B (8.19B total / 7.57B active excl. emb table)
    qw_attn = 36 * (4096 * 4096 + 2 * 1024 * 4096 + 4096 * 4096)      # 1,509,949,440
    qw_ffn = 36 * (3 * 4096 * 12288)                                  # 5,435,817,984
    qw_lm_head = 151936 * 4096                                        # 622,329,856
    qw_emb = 151936 * 4096                                            # 622,329,856
    qw_norms = 308_224                                                # 616,448 B in FP16
    qw_total = qw_attn + qw_ffn + qw_lm_head + qw_emb + qw_norms      # 8,190,735,360
    qw_active_lin = qw_attn + qw_ffn + qw_lm_head                     # 7,568,097,280
    qw_kv_per_tok = 36 * 2 * 8 * 128 * 2                              # 147,456 B/tok (FP16)

    models.append(ModelSpec(
        key="qwen3_8b_dense",
        name="Qwen3-8B (Dense GQA Ruler, 8.19B/7.57B)",
        hf_repo="Qwen/Qwen3-8B",
        arch_class="Dense Transformer (GQA)",
        quant_label="MLX Q4 (4.50 bpw)",
        total_params=qw_total,
        active_linear_params=qw_active_lin,
        router_params=0,
        emb_row_params=4096,
        norm_params_fp16=qw_norms,
        bpw=BPW_Q4,
        ssm_state_bytes=0,
        conv_state_bytes=0,
        kv_bytes_per_tok=qw_kv_per_tok,
        kv_label="36 GQA layers FP16 (147,456 B/tok)",
        tie_embeddings=False,
        embed_table_params=qw_emb,
        notes="Workspace dense 8B ruler (bounds.md sec 2.1).",
    ))

    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="SSM/Hybrid vs MoE Transformer Byte-Ledger (PROJECTED / PENDING_M1)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    models = build_models()

    if args.json:
        out = {
            "status": "PROJECTED / PENDING_M1",
            "m1_peak_bw_gbs": M1_PEAK_BW_GBS,
            "bw_bands": [{"label": l, "util": u, "gbs": g} for l, u, g in BW_BANDS],
            "usable_ram_gb": USABLE_RAM_GB,
            "runtime_buffer_bytes": RUNTIME_BUFFER_BYTES,
            "models": [],
        }
        for m in models:
            m_rec: Dict = {
                "key": m.key,
                "name": m.name,
                "hf_repo": m.hf_repo,
                "total_params": m.total_params,
                "active_linear_params": m.active_linear_params,
                "weight_ram_bytes": m.weight_ram_bytes,
                "active_weight_bytes": m.active_weight_bytes,
                "recurrent_state_bytes": m.recurrent_state_bytes,
                "state_rw_bytes": m.state_rw_bytes,
                "kv_bytes_per_tok": m.kv_bytes_per_tok,
                "overhead_bytes": m.overhead_bytes,
                "contexts": {},
            }
            for ctx in CONTEXTS:
                tot_b = m.total_bytes_per_token(ctx)
                ram_b = m.total_ram_bytes(ctx)
                m_rec["contexts"][str(ctx)] = {
                    "kv_rw_bytes": m.kv_read_write_bytes(ctx),
                    "total_bytes_per_tok": tot_b,
                    "total_gb_per_tok": tot_b / 1e9,
                    "ram_bytes": ram_b,
                    "ram_gb": ram_b / 1e9,
                    "fits_11_5gb": ram_b <= USABLE_RAM_GB * 1e9,
                    "projected_tok_s": {l: m.projected_tok_s(ctx, g) for l, _, g in BW_BANDS},
                }
            out["models"].append(m_rec)
        print(json.dumps(out, indent=2))
        return

    print("=== VERIFIED MODEL PARAMETER & BASELINE TRAFFIC CHECK ===")
    for m in models:
        print(
            f"{m.key:22s} | total={m.total_params:14,d} | active_lin={m.active_linear_params:13,d} "
            f"| wt_RAM={m.weight_ram_bytes/1e9:6.4f} GB | act_wt={m.active_weight_bytes/1e6:8.3f} MB "
            f"| state_RAM={m.recurrent_state_bytes/1e6:7.3f} MB | state_RW={m.state_rw_bytes/1e6:7.3f} MB "
            f"| kv/tok={m.kv_bytes_per_tok:7,d} B | ovh={m.overhead_bytes/1e6:6.3f} MB"
        )

    print("\n=== PER-TOKEN BYTE LEDGER & PROJECTED DECODE TOK/S (PROJECTED / PENDING_M1) ===")
    for ctx in CONTEXTS:
        print(f"\n--- Context = {ctx:,d} tokens ---")
        header = (
            f"{'Model':22s} | {'ActWt(MB)':>10s} | {'StateRW(MB)':>11s} | {'KV_RW(MB)':>10s} "
            f"| {'Ovh(MB)':>8s} | {'Total(B)':>13s} | {'Total(GB)':>9s} "
            f"| {'67.0% t/s':>9s} | {'54.0% t/s':>9s} | {'43.6% t/s':>9s}"
        )
        print(header)
        print("-" * len(header))
        for m in models:
            tot = m.total_bytes_per_token(ctx)
            t67 = m.projected_tok_s(ctx, BW_BANDS[0][2])
            t54 = m.projected_tok_s(ctx, BW_BANDS[1][2])
            t43 = m.projected_tok_s(ctx, BW_BANDS[2][2])
            print(
                f"{m.key:22s} | {m.active_weight_bytes/1e6:10.3f} | {m.state_rw_bytes/1e6:11.3f} "
                f"| {m.kv_read_write_bytes(ctx)/1e6:10.3f} | {m.overhead_bytes/1e6:8.3f} "
                f"| {tot:13,d} | {tot/1e9:9.4f} "
                f"| {t67:9.2f} | {t54:9.2f} | {t43:9.2f}"
            )

    print("\n=== 16 GB UNIFIED RAM RESIDENCY LEDGER (Ceiling = 11.5000 GB usable; +0.5000 GB runtime buf) ===")
    header_r = (
        f"{'Model':22s} | {'WtRAM(GB)':>9s} | {'State(GB)':>9s} | {'2K Tot(GB)':>10s} "
        f"| {'4K Tot(GB)':>10s} | {'8K Tot(GB)':>10s} | {'16K Tot(GB)':>11s} | {'16K Margin(GB)':>14s}"
    )
    print(header_r)
    print("-" * len(header_r))
    for m in models:
        r2 = m.total_ram_bytes(2048) / 1e9
        r4 = m.total_ram_bytes(4096) / 1e9
        r8 = m.total_ram_bytes(8192) / 1e9
        r16 = m.total_ram_bytes(16384) / 1e9
        margin16 = USABLE_RAM_GB - r16
        print(
            f"{m.key:22s} | {m.weight_ram_bytes/1e9:9.4f} | {m.recurrent_state_bytes/1e9:9.4f} "
            f"| {r2:10.4f} | {r4:10.4f} | {r8:10.4f} | {r16:11.4f} | {margin16:+14.4f}"
        )

    print("\n=== O(1) vs O(N) EXACT CROSSOVER CONTEXT LENGTHS (N_cross) ===")
    # 1. Within-hybrid: context N where KV_RW == State_RW: (N+1)*kv = state_rw => N = state_rw/kv - 1
    for m in models:
        if m.state_rw_bytes > 0 and m.kv_bytes_per_tok > 0:
            n_self = m.state_rw_bytes / m.kv_bytes_per_tok - 1.0
            print(f"Within {m.key}: KV_RW overtakes State_RW at N = {n_self:,.2f} tokens")

    # 2. Pairwise total bytes/token crossover between models
    by_key = {m.key: m for m in models}
    pairs = [
        ("mamba2_2.7b_fp32state", "ds_v2_lite_decomp"),
        ("mamba2_2.7b_fp32state", "ds_v2_lite_mla_fp16"),
        ("granite_4_h_tiny", "lfm2_8b_a1b"),
        ("granite_4_h_tiny", "ds_v2_lite_mla_fp16"),
        ("lfm2_8b_a1b", "ds_v2_lite_mla_fp16"),
        ("mamba2_2.7b_fp32state", "lfm2_8b_a1b"),
        ("mamba2_2.7b_fp32state", "granite_4_h_tiny"),
    ]
    for k1, k2 in pairs:
        m1, m2 = by_key[k1], by_key[k2]
        # m1_base + (N+1)*kv1 == m2_base + (N+1)*kv2
        b1 = m1.active_weight_bytes + m1.state_rw_bytes + m1.overhead_bytes
        b2 = m2.active_weight_bytes + m2.state_rw_bytes + m2.overhead_bytes
        dkv = m2.kv_bytes_per_tok - m1.kv_bytes_per_tok
        if dkv == 0:
            print(f"{k1} vs {k2}: parallel (equal KV/tok)")
        else:
            n_cross = (b1 - b2) / dkv - 1.0
            print(f"{k1} vs {k2}: equal total bytes/tok at N = {n_cross:,.2f} tokens (b1-b2={b1-b2:+,d} B, dkv={dkv:+,d} B/tok)")


if __name__ == "__main__":
    main()
