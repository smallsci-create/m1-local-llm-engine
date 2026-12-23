import math

# === 1. Apple M1 Hardware Constants ===
BW_THEORETICAL_GBS = 68.25
BW_SUSTAINED_LOW_GBS = 50.0   # ~73.3% utilization
BW_SUSTAINED_TYP_GBS = 55.0   # ~80.6% utilization
M1_FP16_TFLOPS = 5.2          # Apple M1 8-core GPU FP16 (~2.6 TFLOPS FP32)
M1_FP32_TFLOPS = 2.6
RAM_TOTAL_GB = 16.0
RAM_USABLE_LOW_GB = 10.0
RAM_USABLE_HIGH_GB = 11.5
SSD_SEQ_GBS = 2.8             # M1 1TB SSD sequential read ~2.6-3.0 GB/s

print('=== 1. ACTIVE BYTES/TOKEN CEILING (NO SPECULATIVE DECODING) ===')
for bw in [50.0, 55.0, 68.25]:
    for tps in [60, 80, 100]:
        gb_per_tok = bw / tps
        print(f'BW={bw:5.2f} GB/s | target={tps:3d} tok/s -> ceiling = {gb_per_tok:.4f} GB/tok ({gb_per_tok*1024:.1f} MB/tok)')

print('\n=== 2. ACTIVE PARAMS x BPW MATRIX (WEIGHT BYTES/TOK + 0.08 GB OVERHEAD) ===')
# Effective bpw includes block scales / metadata overhead (e.g. IQ2_XXS ~2.38 bpw whole-model, IQ2_XS ~2.59, IQ3_XXS ~3.06, Q4_K_M ~4.85)
bpw_formats = [('BitNet 1.58b (eff 1.75b)', 1.75), ('IQ2_XXS (eff 2.38b)', 2.38), ('IQ2_XS/MLX-2b (eff 2.59b)', 2.59), ('IQ3_XXS/MLX-3b (eff 3.15b)', 3.15), ('Q4_K_M/MLX-4b (eff 4.50b)', 4.50)]
active_params_B = [0.76, 1.0, 1.4, 1.5, 2.4, 2.7, 3.0, 3.6]
for ap in active_params_B:
    row = [f'Active={ap:4.2f}B:']
    for name, bpw in bpw_formats:
        gb = (ap * 1e9 * bpw / 8.0) / 1e9  # decimal GB to match GB/s
        tps55 = 55.0 / (gb + 0.04)  # +40 MB KV+norm+router overhead at 4K-8K
        row.append(f'{bpw:.2f}b->{gb:.2f}GB ({tps55:.0f} t/s)')
    print(' | '.join(row))

print('\n=== 3. TOTAL RAM FOOTPRINT (8B-21B TOTAL PARAMS, GB) ===')
for tp in [7.0, 8.3, 8.4, 14.3, 15.7, 16.0, 20.0, 21.0]:
    vals = [f'{bpw:.2f}b:{tp*bpw/8.0:.2f}GB' for _, bpw in bpw_formats]
    print(f'Total={tp:4.1f}B -> ' + ' | '.join(vals))

print('\n=== 4. COMPUTE-BOUND VS MEMORY-BOUND CROSSOVER (ROOFLINE) ===')
# Arithmetic intensity = FLOPs / Bytes. Ridge point = Peak_FLOPS / Sustained_BW.
# For FP16 matmul: 2 FLOPs per MAC (1 weight).
# At bpw bits/weight, 1 weight = bpw/8 bytes. For batch size B tokens, 1 weight does 2*B FLOPs.
# So AI(B) = (2 * B) / (bpw / 8) = 16 * B / bpw FLOPs/byte.
ridge_fp16 = (M1_FP16_TFLOPS * 1e12) / (BW_SUSTAINED_TYP_GBS * 1e9)
ridge_fp32 = (M1_FP32_TFLOPS * 1e12) / (BW_SUSTAINED_TYP_GBS * 1e9)
print(f'M1 Ridge Point (55 GB/s): FP16 = {ridge_fp16:.1f} FLOPs/byte | FP32 = {ridge_fp32:.1f} FLOPs/byte')
for bpw in [1.75, 2.38, 3.15, 4.50]:
    b_crit_fp16 = ridge_fp16 * bpw / 16.0
    b_crit_fp32 = ridge_fp32 * bpw / 16.0
    print(f'  bpw={bpw:.2f}: compute-bound crossover batch K_crit = {b_crit_fp16:.1f} tokens (FP16) / {b_crit_fp32:.1f} tokens (FP32)')

print('\n=== 5. MOE EXPERT-UNION PENALTY DURING SPECULATIVE VERIFICATION ===')
# Verifying K tokens in parallel (1 current + (K-1) drafted, or K tree nodes):
# Under uniform routing, E[unique experts activated] = E * (1 - (1 - k/E)^K).
# In practice, token-to-token routing has temporal locality (overlap rho ~ 0.15-0.30); we show both uniform (worst-case) and 25% locality-adjusted.
moe_configs = [
    ('ZAYA1-8B (E=16, k=1)', 16, 1, 0.76, 0.25),
    ('LFM2.5-8B-A1B (E=32, k=4)', 32, 4, 1.50, 0.55),
    ('Ling-mini-2.0 (E=256, k=8)', 256, 8, 1.40, 0.45),
    ('DeepSeek-V2-Lite (E=64, k=6)', 64, 6, 2.40, 0.65),
    ('Moonlight-16B-A3B (E=64, k=6)', 64, 6, 3.00, 0.75),
]
# Note: active_params = non_routed (attn+shared+embed/lm_head) + routed_k_experts.
for name, E, k, ap, non_routed in moe_configs:
    routed_1 = ap - non_routed
    print(f'\nModel: {name} (active={ap:.2f}B: {non_routed:.2f}B shared/attn + {routed_1:.2f}B routed)')
    for K in [1, 2, 4, 6, 8]:
        u_unif = E * (1.0 - (1.0 - k / E) ** K)
        # With 25% locality (effective K_eff = 1 + 0.75*(K-1)):
        K_eff = 1.0 + 0.75 * (K - 1)
        u_loc = E * (1.0 - (1.0 - k / E) ** K_eff)
        mult_unif = (non_routed + routed_1 * (u_unif / k)) / ap
        mult_loc = (non_routed + routed_1 * (u_loc / k)) / ap
        # Net speedup for draft length gamma = K-1, acceptance alpha=0.75 (expected accepted tokens tau = (1 - alpha^K)/(1 - alpha)):
        alpha = 0.75
        tau = (1.0 - alpha ** K) / (1.0 - alpha)  # includes bonus token
        # Assume draft cost = 0.08 * (K-1) of 1 target step (tiny EAGLE-3 head)
        draft_overhead = 0.08 * (K - 1)
        net_dense = tau / (1.0 + draft_overhead)
        net_moe_unif = tau / (mult_unif + draft_overhead)
        net_moe_loc = tau / (mult_loc + draft_overhead)
        print(f'  K={K} (gamma={K-1}): E[U_unif]={u_unif:5.1f} ({mult_unif:.2f}x bytes) | E[U_loc]={u_loc:5.1f} ({mult_loc:.2f}x bytes) | tau={tau:.2f} | Net speedup: Dense={net_dense:.2f}x, MoE-loc={net_moe_loc:.2f}x, MoE-unif={net_moe_unif:.2f}x')

print('\n=== 6. KV-CACHE MEMORY & BANDWIDTH COST (4K, 8K, 32K CONTEXT) ===')
# Formula: bytes_per_tok = layers_attn * (2 * n_kv_heads * head_dim) * bytes_per_elem  (for GQA)
# For MLA (DeepSeek-V2-Lite / Moonlight): compressed latent (kv_lora_rank + qk_rope_head_dim) per layer per tok!
kv_models = [
    ('Dense 8B GQA (32L, 8KV, d=128)', 32, 2 * 8 * 128),
    ('Qwen1.5-MoE (24L, 16KV, d=128)', 24, 2 * 16 * 128),
    ('Ling-mini-2.0 GQA (20L, 4KV, d=128)', 20, 2 * 4 * 128),
    ('Moonlight/DS-V2-Lite MLA (27L, 512+64)', 27, 512 + 64),
    ('LFM2.5-8B-A1B Hybrid (6 attn L, 8KV, d=64)', 6, 2 * 8 * 64),
    ('Granite-4.0-H-Tiny Hybrid (4 attn L, 4KV, d=128)', 4, 2 * 4 * 128),
    ('ZAYA1-8B CCA-GQA (40L, 2KV, d=128)', 40, 2 * 2 * 128),
]
for name, L, elems_per_layer in kv_models:
    fp16_b_tok = L * elems_per_layer * 2
    q4_b_tok = L * elems_per_layer * 0.5625  # Q4_0 = 18 bytes per 32 elems = 4.5 bits
    row = [f'{name:48s}']
    for ctx in [4096, 8192, 32768]:
        mb16 = fp16_b_tok * ctx / 1e6
        mb4 = q4_b_tok * ctx / 1e6
        row.append(f'{ctx//1024}K: FP16={mb16:6.1f}MB / Q4={mb4:5.1f}MB')
    print(' | '.join(row))

print('\n=== 7. CANDIDATE END-TO-END ARCHITECTURES (AT 55 GB/s SUSTAINED, 8K CONTEXT Q4 KV) ===')
# (name, total_B, active_B, eff_bpw, kv_8k_q4_GB, overhead_GB, spec_mult, label)
candidates = [
    ('A. Primary: Ling-mini-2.0 (16B/1.4B) @ IQ3_XXS/MLX-3b + MoE-Spec', 16.0, 1.40, 3.15, 0.094, 0.04, 1.35),
    ('A0. Primary (No Spec): Ling-mini-2.0 @ IQ3_XXS/MLX-3b',            16.0, 1.40, 3.15, 0.094, 0.04, 1.00),
    ('B. Max-Speed 100+ tok/s: LFM2.5-8B-A1B (8.3B/1.5B) @ IQ2_XS + Spec', 8.3, 1.50, 2.59, 0.028, 0.03, 1.40),
    ('B2. Max-Speed Native 4-bit: ZAYA1-8B (8.4B/0.76B) @ Q4_K_M',     8.4, 0.76, 4.50, 0.094, 0.03, 1.00),
    ('C. Quality-First 16B: Moonlight-16B-A3B (16B/3.0B) @ IQ2_XS + MoE-Spec', 16.0, 3.00, 2.59, 0.072, 0.04, 1.45),
    ('C2. Quality-First 16B (No Spec): Moonlight-16B-A3B @ IQ2_XS',    16.0, 3.00, 2.59, 0.072, 0.04, 1.00),
    ('D. Reference Baseline: Dense 8B @ Q4_K_M (No Spec)',             8.0, 8.00, 4.85, 0.302, 0.05, 1.00),
]
for name, tot, act, bpw, kv_gb, ov_gb, spec in candidates:
    ram_weights = tot * bpw / 8.0
    ram_total = ram_weights + kv_gb + 0.6  # +0.6 GB runtime buffers/activations/draft head
    act_bytes = act * bpw / 8.0 + kv_gb + ov_gb
    tps_base_50 = 50.0 / act_bytes
    tps_base_55 = 55.0 / act_bytes
    tps_spec_50 = tps_base_50 * spec
    tps_spec_55 = tps_base_55 * spec
    print(f'{name}')
    print(f'   RAM: {ram_weights:.2f} GB weights + {kv_gb:.2f} GB KV + 0.60 GB runtime = {ram_total:.2f} GB (usable ceiling 11.5 GB)')
    print(f'   Read/tok: {act_bytes:.3f} GB | Base: {tps_base_50:.1f}-{tps_base_55:.1f} tok/s | With Spec ({spec:.2f}x): {tps_spec_50:.1f}-{tps_spec_55:.1f} tok/s')

print('\n=== 8. RAM RESIDENCY VS SSD STREAMING (WHY 2-3 BIT RESIDENT BEATS SSD OFFLOAD) ===')
# Suppose 16B model at FP16/Q8 doesn't fit in 11.5 GB RAM, so 50% of routed experts are streamed from M1 1TB SSD (~2.8 GB/s seq, ~1.2 GB/s random chunk).
for active_gb, miss_rate in [(0.55, 0.25), (0.55, 0.50), (1.0, 0.50)]:
    ssd_bytes = active_gb * miss_rate
    ram_bytes = active_gb * (1 - miss_rate)
    t_ram = ram_bytes / 55.0
    t_ssd_seq = ssd_bytes / SSD_SEQ_GBS
    t_ssd_rand = ssd_bytes / 1.2
    print(f'Active={active_gb:.2f}GB, SSD miss={miss_rate*100:.0f}%: RAM-only={55/active_gb:.1f} t/s | SSD-seq={1/(t_ram+t_ssd_seq):.1f} t/s | SSD-rand={1/(t_ram+t_ssd_rand):.1f} t/s')