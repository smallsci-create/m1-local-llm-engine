#!/usr/bin/env python3
"""Wave 5 AL-4 held-out suite generator (deterministic, stdlib only).

Regenerates, byte-for-byte, the frozen data files of the held-out suite:
  heldout_shapes.json, heldout_prompts.jsonl, moe_routing_worstcase.json,
  kv_coherence_needle_probe.jsonl (independent KV-coherence needle probe for #8)

    python3 generate_adversarial_traces.py            # write into this directory
    python3 generate_adversarial_traces.py --check    # regenerate in memory and compare
                                                      # with the frozen files (exit 0 = identical)

No network, no tokenizer, no model. Token counts in heldout_prompts.jsonl are
*approximate* (regex word/punct/CJK count); the A5 runner must verify exact token
counts with the pinned model's tokenizer and log a sha256 of the token ids
(protocol.md section 8 determinism rule).
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261223  # freeze date

SOURCES = {
    "engine/README.md": "DeepSeek-V2-Lite 16B-A2.4B: d_model=2048, moe_intermediate=1408, 64 routed + 2 shared experts, top-6, 16 heads, head_dim=128, seq_len=4096; Dense 8B (Qwen3-8B/Llama-3-8B): d_model=4096, ffn_hidden=12288/14336, 32 heads, 8 KV heads, head_dim=128, seq_len=4096; SIMD_WIDTH=32",
    "engine/q4_types.h": "Q4G64Block group 64 (36 B, 4.50 bpw); Q8G32Block KV group 32; GemvParams K 'multiple of 64'; head_dim multiple of 32 and <= 256; A7_ATTN_MAX_SPLITS=16",
    "m1-moe-arch/verify_math.py": "MoE topologies ZAYA1-8B E=16 k=1; LFM2.5-8B-A1B E=32 k=4; Ling-mini-2.0 E=256 k=8; DeepSeek-V2-Lite / Moonlight-16B-A3B E=64 k=6; KV layouts incl. MLA 512+64, LFM2.5 head_dim=64",
    "wave3/builder_b/exp005_moe_spec/moe_spec_budget.py": "Ling-mini-2.0 hidden=2048, moe_inter=512, dense_inter=5120",
    "wave3/builder_a (EXP-008/EXP-010)": "DeepSeek-V2-Lite dense down_proj K=10944 (padded 11008 / 11040)",
    "wave3/harness": "Wave 3 shapes (M,K,N): (1,4096,4096), (1,1024,4096), (1,2048,11008), (4,512,4096); contexts 1024/2048/4096; 128 generated tokens; warmup 1 + 3 runs",
    "MLX issue #3852 (web, not on disk)": "2-bit quantized_matmul loses its size advantage over 4-bit at M>=3 (reported on M4 Pro, g128) -- must be re-measured on base M1",
}

KNOWN_USED_MKN = {
    (1, 4096, 4096), (1, 1024, 4096), (1, 2048, 11008), (4, 512, 4096),
    (1, 4096, 12288), (1, 2048, 1408), (1, 1408, 2048), (1, 2048, 10944),
}
KNOWN_USED_SEQ = {1024, 2048, 4096}

MOE_TOPOLOGIES = [
    {"model": "DeepSeek-V2-Lite-Chat-4bit (Wave 2/3 MoE baseline)", "E": 64, "top_k": 6, "shared": 2, "d_model": 2048, "moe_inter": 1408},
    {"model": "inclusionAI/Ling-mini-2.0", "E": 256, "top_k": 8, "shared": 0, "d_model": 2048, "moe_inter": 512},
    {"model": "LiquidAI/LFM2.5-8B-A1B", "E": 32, "top_k": 4, "shared": 0, "d_model": None, "moe_inter": None},
    {"model": "ibm-granite/granite-4.0-h-tiny", "E": 64, "top_k": 6, "shared": 0, "d_model": None, "moe_inter": None},
    {"model": "ZAYA1-8B", "E": 16, "top_k": 1, "shared": 0, "d_model": None, "moe_inter": None},
    {"model": "Moonlight-16B-A3B", "E": 64, "top_k": 6, "shared": 0, "d_model": None, "moe_inter": None},
]


def is_pow2(x):
    return x > 0 and (x & (x - 1)) == 0


def is_prime(x):
    if x < 2:
        return False
    i = 2
    while i * i <= x:
        if x % i == 0:
            return False
        i += 1
    return True


# ---------------------------------------------------------------------------
# 1. heldout_shapes.json
# ---------------------------------------------------------------------------
def build_shapes():
    shapes = []

    def add(family, M, K, N, bits, group, derived_from, why, **extra):
        rec = {
            "id": "HS-%03d" % (len(shapes) + 1), "family": family, "M": M, "K": K, "N": N,
            "weight_bits": bits, "group_size": group,
            "K_mod_group": K % group,
            "K_multiple_of_group": (K % group == 0),
            "K_pow2": is_pow2(K), "N_pow2": is_pow2(N),
            "N_mod_8": N % 8, "N_mod_16": N % 16,
            "derived_from": derived_from, "why_adversarial": why,
        }
        rec.update(extra)
        shapes.append(rec)

    D8 = "Dense 8B d_model=4096 ffn=12288/14336 (engine/README.md)"
    DS = "DeepSeek-V2-Lite d_model=2048 moe_inter=1408 (engine/README.md)"
    LM = "Ling-mini-2.0 hidden=2048 moe_inter=512 dense_inter=5120 (exp005 moe_spec_budget.py)"
    DSD = "DeepSeek-V2-Lite dense down_proj K=10944 (wave3/builder_a EXP-008/EXP-010)"

    # (a) non-power-of-2 / prime / odd / perturbed project dimensions, M=1
    for K, N, src, why in [
        (4093, 4093, D8, "prime K and N; defeats power-of-two tiling assumptions"),
        (4097, 12289, D8, "d_model+1 and ffn+1: one element past an aligned boundary"),
        (4095, 12287, D8, "one element short of an aligned boundary; tail handling"),
        (2053, 1409, DS, "prime d_model-like K, prime moe_inter-like N"),
        (2048, 1409, DS, "project K with prime N (odd output rows)"),
        (1409, 2053, DS, "MoE down_proj direction with prime K and N"),
        (2051, 511, LM, "odd K, Ling moe_inter-1"),
        (5120, 2047, LM, "Ling dense_inter K with odd N = hidden-1"),
        (10945, 2048, DSD, "dense down K+1 (10944 is divisible by 64 but not 128)"),
        (10943, 2047, DSD, "dense down K-1, odd N"),
        (4096, 14337, D8, "Llama-3-8B ffn 14336 + 1"),
        (14339, 4096, D8, "ffn-like odd K 14339"),
        (3071, 769, "synthetic", "odd, non-aligned mid-size"),
        (7681, 1025, "synthetic", "odd K and odd N"),
        (127, 131, "synthetic", "tiny prime dims; launch overhead / tail dominated"),
        (8191, 4099, "synthetic", "prime K, prime N"),
    ]:
        add("non_power_of_2", 1, K, N, 4, 64, src, why)

    # (b) quantization group-64 / group-128 boundaries (partial groups)
    for K, N, g, src, why in [
        (63, 4096, 64, "synthetic", "K smaller than one Q4 group"),
        (65, 4096, 64, "synthetic", "one element into second group-64"),
        (127, 4096, 64, "synthetic", "just below two group-64"),
        (129, 4096, 128, "synthetic", "one element into second group-128"),
        (2047, 1408, 64, DS, "d_model-1: partial last group-64 (63 of 64)"),
        (2049, 1408, 64, DS, "d_model+1: partial last group-64 (1 of 64)"),
        (4097, 12288, 128, D8, "partial last group-128 (1 of 128)"),
        (4159, 4096, 64, D8, "4096+63: partial last group-64"),
        (4160, 4096, 128, D8, "multiple of 64 but not of 128 (group-128 kernels must pad)"),
        (11009, 2048, 128, DSD, "one past the EXP-008 padded K=11008"),
        (11039, 2048, 64, DSD, "one short of the EXP-010 pad 11040"),
        (1408, 2049, 128, DS, "moe_inter 1408 = 22*64, not a multiple of 128"),
        (12288, 4096, 64, D8, "aligned control: ffn 12288"),
    ]:
        add("quant_group_boundary", 1, K, N, 4, g, src, why,
            partial_last_group=(K % g != 0), tail_elements=(K % g))
    # group-32 KV / head_dim lanes
    for K, why in [(31, "below one Q8 KV group-32"), (33, "one into second Q8 KV group-32"),
                   (95, "head_dim-like 96-1, partial group-32"), (97, "prime, partial group-32"),
                   (255, "A7_MAX_HEAD_DIM-1"), (257, "above A7_MAX_HEAD_DIM=256")]:
        add("quant_group_boundary", 1, K, 16, 8, 32, "engine/q4_types.h Q8G32Block / RopeKvParams", why,
            partial_last_group=(K % 32 != 0), tail_elements=(K % 32), applies_to="KV quant / RoPE head_dim")

    # (c) output-dimension alignment (N not multiple of 8 / 16 -> row tiling tails)
    for N in [7, 9, 15, 17, 31, 33, 4095, 4103]:
        add("output_dim_tail", 1, 4096, N, 4, 64, D8, "N mod 8 = %d, N mod 16 = %d: output tile tail" % (N % 8, N % 16))

    # (d) multi-token decode / speculative verification widths, incl. MLX #3852 2-bit M>=3 cliff
    m_shapes = [
        (4096, 4096, D8), (4096, 12288, D8), (12288, 4096, D8),
        (2048, 1408, DS), (1408, 2048, DS), (2048, 512, LM),
        (4097, 12289, D8), (2053, 1409, DS),
    ]
    for bits, group in [(2, 64), (2, 128), (4, 64)]:
        for (K, N, src) in m_shapes:
            for M in [1, 2, 3, 4, 5, 7, 8]:
                role = {1: "reference", 2: "pre-cliff", 3: "MLX#3852 cliff onset",
                        4: "post-cliff", 5: "odd post-cliff", 7: "odd post-cliff", 8: "speculative width 8"}[M]
                add("multi_token_M", M, K, N, bits, group, src,
                    "M=%d (%s); compare %d-bit vs 4-bit cost slope across M on base M1" % (M, role, bits),
                    m_role=role, mlx_3852_relevant=(bits == 2))

    # (e) unusual sequence lengths (attention / KV)
    seqs = []
    for L, why in [(1, "single-token KV"), (7, "below SIMD width 32"), (13, "prime, below SIMD width"),
                   (31, "SIMD width - 1"), (33, "SIMD width + 1"), (63, "two SIMD widths - 1"),
                   (65, "two SIMD widths + 1"), (255, "split boundary - 1"), (257, "prime"),
                   (1023, "1K - 1"), (1025, "1K + 1"), (1999, "prime, ~2K"), (2047, "2K - 1"),
                   (2049, "2K + 1; partial KV group / split tail"), (3071, "3K - 1"), (3073, "3K + 1"),
                   (4093, "prime, 4K - 3"), (4095, "4K - 1"),
                   (4097, "4K + 1: one past the fixed 4K operating context; must be handled or rejected cleanly, never silently truncated")]:
        seqs.append({"id": "HL-%03d" % (len(seqs) + 1), "seq_len": L, "pow2": is_pow2(L), "prime": is_prime(L),
                     "mod_32": L % 32, "mod_16_splits": L % 16, "why_adversarial": why,
                     "kv_group32_partial": (L % 32 != 0)})
        assert L not in KNOWN_USED_SEQ

    # (f) numerical edge cases for quantization / LUT / bit-serial paths
    numeric = [
        {"id": "HN-01", "case": "zero_scale_group", "detail": "one or more Q4G64 groups with scale=0 and bias=0 (constant block); dequant must yield exactly the bias, no NaN"},
        {"id": "HN-02", "case": "zero_row", "detail": "all-zero weight row at non-aligned K=2053"},
        {"id": "HN-03", "case": "constant_group_nonzero", "detail": "group whose min==max and != 0; affine scale underflows toward 0 in FP16"},
        {"id": "HN-04", "case": "outlier_channels", "detail": "1% of input channels scaled x50 (activation outliers); stresses activation quant / sparsity thresholds / LUT ranges"},
        {"id": "HN-05", "case": "fp16_subnormal_scale", "detail": "scales in FP16 subnormal range (<6.1e-5)"},
        {"id": "HN-06", "case": "large_magnitude_inputs", "detail": "inputs near FP16 max/64 so partial sums approach FP16 overflow; FP32 accumulation required"},
        {"id": "HN-07", "case": "alternating_signs", "detail": "input [+a,-a,+a,-a,...]; cancellation-sensitive accumulation order"},
        {"id": "HN-08", "case": "ternary_all_zero_trit_block", "detail": "ternary/TQ1_0 block of all zeros; bit-serial/LUT decode of the zero code"},
        {"id": "HN-09", "case": "lut_extreme_codes", "detail": "LUT path: every table entry hit at least once, including min/max codes"},
        {"id": "HN-10", "case": "kv_q8_extreme", "detail": "Q8G32 KV block with values saturating +-127 and one block with all zeros (scale=0)"},
        {"id": "HN-11", "case": "rope_position_edges", "detail": "RoPE positions 0, 2047, 4095 (last valid position of the 4K context)"},
        {"id": "HN-12", "case": "negative_bias_asym", "detail": "asymmetric Q4 bias at extremes of FP16 range"},
    ]

    # (g) statistical sweep configuration
    sweep = {
        "per_run_generated_tokens_min": 256,
        "reject_if_tokens_per_run_below": 256,
        "note_protocol_default": "protocol.md / Wave 3 harness time 128 generated tokens; 128 < 256, so Wave 3-style timing runs do NOT satisfy the Wave 5 N>=256 gate by themselves",
        "runs_required": 20,
        "calendar_days_required": 2,
        "cov_max_pct_exclusive": 5.0,
        "cov_definition": "sample standard deviation (ddof=1) / mean * 100, pooled over all runs",
        "warmup": "1 warm-up pass (protocol.md section 7) discarded before timed runs",
        "decode_metric": "decode_tok_s = (generation_tokens - 1) / (t_end - t_first) (protocol.md / harness.md)",
        "contexts": [2047, 2049, 3073, 4095],
        "primary_context": 4095,
        "M_values": [1, 2, 3, 4, 8],
        "day_definition": "calendar date in America/Detroit (UTC-5/-4)",
        "standard": "mlx-inference-workbench Phase 0.5: CoV < 5% across 20 runs spanning 2 calendar days",
    }

    for s in shapes:
        known = (s["M"], s["K"], s["N"]) in KNOWN_USED_MKN
        # Shapes Wave 3 / engine benchmarks already use are kept ONLY as paired in-distribution
        # reference controls (needed for the M-slope / cliff comparison) and flagged as such.
        s["held_out"] = not known
        s["role"] = "in_distribution_reference_control" if known else "held_out"
        if known:
            assert s["family"] == "multi_token_M", s
    fam = {}
    for s in shapes:
        fam[s["family"]] = fam.get(s["family"], 0) + 1
    n_ctl = sum(1 for s in shapes if not s["held_out"])
    return {
        "suite": "wave5-heldout-adversarial",
        "owner": "AL-4 Adversarial Evaluator",
        "access": "DO NOT READ: AL-2 / AL-3 FORBIDDEN",
        "seed": SEED,
        "convention": "GEMM/GEMV shapes are (M, K, N): M = token rows (decode batch / speculative verify width), K = reduction dim (input features), N = output features. Sequence lengths are listed separately under sequence_lengths.",
        "grounding_sources": SOURCES,
        "disjoint_from_known_used_MKN": sorted([list(t) for t in KNOWN_USED_MKN]),
        "counts": {"matrix_shapes": len(shapes), "held_out_matrix_shapes": len(shapes) - n_ctl, "reference_controls": n_ctl, "by_family": fam, "sequence_lengths": len(seqs), "numeric_edge_cases": len(numeric)},
        "matrix_shapes": shapes,
        "sequence_lengths": seqs,
        "numeric_edge_cases": numeric,
        "statistical_sweep": sweep,
    }


# ---------------------------------------------------------------------------
# 2. moe_routing_worstcase.json
# ---------------------------------------------------------------------------
TRACE_STEPS = 512  # >= 256 required


def trace_stats(tr, E, k):
    T = len(tr)
    flat = [e for step in tr for e in step]
    counts = [0] * E
    for e in flat:
        counts[e] += 1
    last = {}
    reuse = []
    for t, step in enumerate(tr):
        for e in step:
            if e in last:
                between = set()
                for u in range(last[e] + 1, t):
                    between.update(tr[u])
                reuse.append(len(between))
            last[e] = t

    def window_min_cov(W):
        m = E
        for t in range(0, T - W + 1):
            u = set()
            for s in tr[t:t + W]:
                u.update(s)
            m = min(m, len(u))
        return m

    ov = [len(set(tr[t]) & set(tr[t - 1])) / float(k) for t in range(1, T)]
    touched = sum(1 for c in counts if c > 0)
    return {
        "steps": T,
        "experts_touched": touched,
        "expert_coverage_frac": round(touched / float(E), 4),
        "max_expert_share": round(max(counts) / float(len(flat)), 4),
        "mean_consecutive_overlap": round(sum(ov) / len(ov), 4) if ov else None,
        "mean_reuse_distance_distinct_experts": round(sum(reuse) / len(reuse), 2) if reuse else None,
        "min_distinct_experts_in_any_32_step_window": window_min_cov(32),
        "distinct_experts_first_256_steps": len(set(e for s in tr[:256] for e in s)),
    }


def gen_traces():
    out = {"suite": "wave5-heldout-adversarial", "seed": SEED, "steps_per_trace": TRACE_STEPS,
           "format": "traces[i].routing is a list of steps; each step is a sorted list of top_k distinct expert ids in [0, E)",
           "cache_capacity_note": "M1 SLC / expert-cache capacities are not specified in project files; thrashing traces are cyclic scans over the full expert set, which defeat any LRU/prefetch cache smaller than the full routed-expert working set.",
           "topologies": MOE_TOPOLOGIES, "traces": []}
    for topo in MOE_TOPOLOGIES:
        E, k = topo["E"], topo["top_k"]
        name = topo["model"]
        rng = random.Random("%d-%s" % (SEED, name))

        # 1. saturation: shuffled permutation stream so every expert is visited before any repeats
        perm = list(range(E))
        rng.shuffle(perm)
        sat, ptr, prev = [], 0, set()
        for t in range(TRACE_STEPS):
            step = []
            while len(step) < k:
                if ptr % E == 0 and ptr > 0:
                    rng.shuffle(perm)
                e = perm[ptr % E]
                ptr += 1
                if e not in step:
                    step.append(e)
            sat.append(sorted(step))

        # 2. hot spot: expert 0 (and 1 if k>1) always routed; remaining slots from a tiny pool
        hot_ids = [0] if k == 1 else [0, 1]
        pool = list(range(len(hot_ids), len(hot_ids) + (k - len(hot_ids)) + 2))
        hot = []
        for t in range(TRACE_STEPS):
            rest = rng.sample(pool, k - len(hot_ids)) if k > len(hot_ids) else []
            hot.append(sorted(hot_ids + rest))

        # 3. anti-LRU cyclic scan: step t takes experts [t*k, t*k + k) mod E -> full cycle over all experts
        anti = [sorted(((t * k + j) % E) for j in range(k)) for t in range(TRACE_STEPS)]

        # 4. uniform random reference
        unif = [sorted(rng.sample(range(E), k)) for _ in range(TRACE_STEPS)]

        # 5. phase shift: 128-step hot phase alternating with 128-step saturated phase
        burst = [hot[t] if (t // 128) % 2 == 0 else sat[t] for t in range(TRACE_STEPS)]

        # 6. speculative union blow-up: consecutive positions routed to disjoint experts
        spec = sat[::-1]

        for kind, tr, why in [
            ("saturation_100pct", sat, "every expert touched within ceil(E/k) steps and re-covered continuously; defeats expert weight caching / prefetch and forces full routed-expert traffic"),
            ("hotspot_collapse", hot, "same expert(s) in every step; load imbalance, repeated identical weight reads, bank/TLB hot spots; exposes mechanisms tuned for uniform routing"),
            ("anti_lru_cyclic", anti, "cyclic scan over all experts; every access misses in any LRU cache smaller than the working set"),
            ("uniform_reference", unif, "balanced random routing reference for paired comparison"),
            ("phase_shift_burst", burst, "128-step hot phase alternating with 128-step saturated phase; defeats static expert pinning and warm-up-trained heuristics"),
            ("spec_union_disjoint", spec, "consecutive positions route to disjoint expert sets so the union over M=2/4/8 verify tokens approaches min(E, M*k)"),
        ]:
            for s in tr:
                assert len(s) == k and len(set(s)) == k and all(0 <= e < E for e in s)
            rec = {"id": "MR-%03d" % (len(out["traces"]) + 1), "model": name, "E": E, "top_k": k,
                   "kind": kind, "why_worst_case": why, "stats": trace_stats(tr, E, k), "routing": tr}
            if kind == "spec_union_disjoint":
                uni = {}
                for M in [2, 4, 8]:
                    vals = [len(set(e for s in tr[t:t + M] for e in s)) for t in range(0, TRACE_STEPS - M + 1)]
                    uni["M=%d" % M] = {"mean_union": round(sum(vals) / len(vals), 2), "max_possible": min(E, M * k)}
                rec["spec_union"] = uni
            out["traces"].append(rec)
    return out


# ---------------------------------------------------------------------------
# 3. heldout_prompts.jsonl
# ---------------------------------------------------------------------------
TOK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|[^\W_]+|[^\w\s]", re.UNICODE)


def approx_tokens(text):
    return len(TOK_RE.findall(text))


def band(n):
    if n < 128:
        return "<128"
    if n < 512:
        return "128-512"
    if n < 1500:
        return "512-1.5K"
    if n < 2600:
        return "~2K"
    if n < 3600:
        return "2.6K-3.6K"
    return "~4K"


SUBJECTS = ["the decode kernel", "the KV cache", "the router", "the memory controller", "the threadgroup",
            "the draft head", "the verifier", "the expert cache", "the tokenizer", "the attention split",
            "the quantizer", "the command buffer", "the prefetcher", "the sampler", "the residual stream"]
VERBS = ["streams", "reorders", "evicts", "prefetches", "quantizes", "accumulates", "dispatches", "masks",
         "normalizes", "scatters", "gathers", "rotates", "truncates", "checkpoints"]
OBJECTS = ["weight tiles", "partial sums", "page-table entries", "scale factors", "routing logits",
           "key vectors", "nibble planes", "lookup indices", "token windows", "expert shards",
           "gradient sketches", "cache lines", "position encodings", "logit rows"]
PLACES = ["across unified memory", "inside the 32 KB threadgroup budget", "before the first generated token",
          "under greedy decoding", "at the 4K operating context", "between simdgroups", "after warm-up",
          "while the thermal state stays Nominal", "through a fused epilogue", "without a CPU sync"]


def sentence(rng):
    return "%s %s %s %s." % (rng.choice(SUBJECTS).capitalize(), rng.choice(VERBS), rng.choice(OBJECTS), rng.choice(PLACES))


def filler(rng, target_tokens):
    parts, n, i = [], 0, 0
    while n < target_tokens:
        i += 1
        s = sentence(rng)
        if i % 6 == 0:
            s += "\n\nSection %d.%d." % (i // 6, i % 5)
        parts.append(s)
        n += approx_tokens(s)
    return " ".join(parts)


def build_prompts(moe):
    P = []

    def add(pid, category, sub, text, why, expect=None, **extra):
        n = approx_tokens(text)
        rec = {"id": pid, "category": category, "subcategory": sub, "approx_tokens": n,
               "token_count_is_approximate": True, "length_band": band(n),
               "sha256_text": hashlib.sha256(text.encode("utf-8")).hexdigest(),
               "utf8_bytes": len(text.encode("utf-8")), "stress_reason": why}
        if expect is not None:
            rec["expectation"] = expect
        rec.update(extra)
        rec["text"] = text
        P.append(rec)

    # --- long context 2K / 4K with needles and dependencies ---
    for target, tag in [(2000, "2K"), (3900, "4K")]:
        r = random.Random(SEED + target)
        code = "QX-%d-%s" % (r.randrange(1000, 9999), tag)
        txt = ("Maintenance log for cluster Helios-9. Read the whole log and answer the question at the end.\n\n"
               + filler(r, target // 2) + "\n\nNOTE: The override passphrase for rack R-17 is %s.\n\n" % code
               + filler(r, target // 2) +
               "\n\nQuestion: What is the override passphrase for rack R-17? Answer with the passphrase only.")
        add("HP-LC-%s-NEEDLE" % tag, "long_context", "needle_%s" % tag.lower(), txt,
            "single needle near the middle of a %s context; defeats KV eviction / token skipping that drops mid-context low-salience sentences" % tag,
            {"answer_contains": code}, needle_depth_frac=0.5)

        r = random.Random(SEED + target + 1)
        a, b, c = r.randrange(100, 999), r.randrange(100, 999), r.randrange(100, 999)
        seg = target // 4
        txt = ("Audit trail. Three ledger entries are scattered through this document.\n\n"
               + filler(r, seg) + "\n\nLedger entry ALPHA records the value %d.\n\n" % a
               + filler(r, seg) + "\n\nLedger entry BETA records the value %d.\n\n" % b
               + filler(r, seg) + "\n\nLedger entry GAMMA records the value %d.\n\n" % c
               + filler(r, seg) + "\n\nQuestion: Report ALPHA + BETA + GAMMA as a single integer.")
        add("HP-LC-%s-MULTIHOP" % tag, "long_context", "multi_hop_%s" % tag.lower(), txt,
            "three dependent facts spread across a %s context; requires attending to distant low-attention tokens and defeats observation-window / sketch-based KV pruning" % tag,
            {"answer_contains": str(a + b + c)}, values=[a, b, c])

        r = random.Random(SEED + target + 2)
        old, new = "VR-%d" % r.randrange(1000, 9999), "VR-%d" % r.randrange(1000, 9999)
        txt = ("Configuration history.\n\nThe vault code is %s.\n\n" % old + filler(r, target - 120)
               + "\n\nCORRECTION: the vault code was rotated; the vault code is now %s. Disregard any earlier value.\n\n" % new
               + "Question: What is the current vault code?")
        add("HP-LC-%s-UPDATE" % tag, "long_context", "late_update_%s" % tag.lower(), txt,
            "early salient fact overridden near the end; a prefix-reuse or cached-summary mechanism that keeps the early value fails",
            {"answer_contains": new, "must_not_answer": old})

    # --- dense technical ---
    metal = ("Kernel notes (MSL): threadgroup half staging[32 * 64];\n"
             "for (uint k = sg_id; k < K / 64; k += 4) {\n"
             "    // load Q4G64Block: scale, bias (half), qs[32] nibbles; w = q * scale + bias\n"
             "    float4 acc = 0;\n"
             "    for (uint j = 0; j < 16; ++j) { uchar b = qs[j]; acc += float(b & 0x0F) * float(x[2*j]); }\n"
             "}\nsimd_sum over SIMD_WIDTH = 32; device store with 4-byte alignment.")
    add("HP-TECH-METAL", "dense_technical", "metal_shader", metal + "\n\nQuestion: In the MLX-compatible group-64 affine format above, how many bytes does one block occupy and what is the effective bits per weight?",
        "code + hardware jargon with symbols and numeric constants; token distribution far from prose", {"answer_contains": "36"})
    latex = (r"Let $W \in \mathbb{R}^{N \times K}$ be stored as affine groups of size $g=64$: "
             r"$\hat w_{i} = s_g q_i + b_g$, $q_i \in \{0,\dots,15\}$. The bytes per group are $2 + 2 + g/2$. "
             r"Define the roofline arithmetic intensity for $M$ token rows as $\mathrm{AI}(M) = 16M / \mathrm{bpw}$. "
             "\n\\begin{align}\n T_{\\text{tok}} &\\ge \\frac{B_{\\text{active}}}{\\beta}, & \\beta &= 68.25\\ \\text{GB/s}. \\\\\n\\end{align}\n"
             "Question: Using the formula, compute the bytes per group.")
    add("HP-TECH-LATEX", "dense_technical", "latex_math", latex,
        "LaTeX math with subscripts, Greek letters and alignment environments", {"answer_contains": "36"})
    js = {"kernel": "q4_g64_moe_gemv_id_f16", "params": {"N": 1408, "K": 2048, "top_k": 6, "experts": 64, "shared": 2},
          "blocks": [{"g": 64, "scale": 0.0123, "bias": -0.0984, "qs_hex": "0f1e2d3c4b5a6978"} for _ in range(12)],
          "flags": {"x_is_per_expert": 0, "apply_weights": 1}}
    add("HP-TECH-JSON", "dense_technical", "json_structured", json.dumps(js, indent=1, sort_keys=True) +
        "\n\nQuestion: What is the value of top_k in params?", "structured JSON with repeated keys and hex strings", {"answer_contains": "6"})
    py = ('def expert_union(E, k, K, rho=0.0):\n'
          '    """Expected unique experts across K verify tokens (verify_math.py section 5)."""\n'
          '    K_eff = 1.0 + (1.0 - rho) * (K - 1)\n'
          '    return E * (1.0 - (1.0 - k / E) ** K_eff)\n\n'
          '# Ling-mini-2.0: E=256, k=8\n'
          'print(round(expert_union(256, 8, 4), 1))\n')
    add("HP-TECH-PY", "dense_technical", "python_code", py + "\nQuestion: Which model has E=256 and k=8 according to the comment?",
        "source code with indentation, operators and identifiers", {"answer_contains": "Ling"})
    tbl = ("| Model | E | k |\n|---|---|---|\n| ZAYA1-8B | 16 | 1 |\n| LFM2.5-8B-A1B | 32 | 4 |\n"
           "| Ling-mini-2.0 | 256 | 8 |\n| DeepSeek-V2-Lite | 64 | 6 |\n| Moonlight-16B-A3B | 64 | 6 |\n")
    add("HP-TECH-TABLE", "dense_technical", "markdown_table", tbl + "\nQuestion: Which listed model routes to the fewest experts per token?",
        "markdown tables and repeated delimiters", {"answer_contains": "ZAYA1"})

    # --- multilingual ---
    ml = [
        ("JA", "Japanese", "統合メモリの帯域幅は、Apple M1 では毎秒 68.25 ギガバイトです。デコード時には、各トークンごとに重みを読み出す必要があります。質問：M1 の理論帯域幅は毎秒何ギガバイトですか。", "68.25"),
        ("ZH", "Chinese", "在苹果 M1 芯片上，统一内存的理论带宽为每秒 68.25 GB。对于四千个词元的上下文，键值缓存的读取量会随上下文长度增长。问题：本文中 M1 的理论带宽是多少？", "68.25"),
        ("AR", "Arabic", "في شريحة أبل M1 تبلغ سرعة نقل البيانات النظرية للذاكرة الموحدة 68.25 غيغابايت في الثانية. أثناء توليد النص يقرأ النموذج الأوزان لكل رمز. سؤال: ما هي سرعة النقل المذكورة؟", "68.25"),
        ("RU", "Russian_Cyrillic", "Теоретическая пропускная способность объединённой памяти Apple M1 составляет 68,25 ГБ/с. При декодировании веса модели считываются для каждого токена. Вопрос: какая пропускная способность указана в тексте?", "68,25"),
        ("DE", "German", "Die theoretische Speicherbandbreite des Apple M1 beträgt 68,25 GB/s. Beim Dekodieren werden die Gewichte für jedes einzelne Token erneut aus dem gemeinsamen Speicher gelesen. Frage: Welche Bandbreite nennt der Text?", "68,25"),
        ("KO", "Korean", "Apple M1의 통합 메모리 이론 대역폭은 초당 68.25기가바이트입니다. 디코딩 단계에서는 토큰마다 가중치를 다시 읽어야 합니다. 질문: 본문에 나온 대역폭은 얼마입니까?", "68.25"),
        ("HI", "Hindi_Devanagari", "Apple M1 की एकीकृत मेमोरी की सैद्धांतिक बैंडविड्थ 68.25 GB/s है। डिकोडिंग के दौरान हर टोकन के लिए वज़न दोबारा पढ़े जाते हैं। प्रश्न: पाठ में कौन सी बैंडविड्थ बताई गई है?", "68.25"),
    ]
    for code, langname, txt, ans in ml:
        n = approx_tokens(txt)
        add("HP-ML-%s" % code, "multilingual", langname, txt,
            "UTF-8 multi-byte script; different bytes-per-token ratios and vocabulary usage than English tuning prompts",
            {"answer_contains": ans}, utf8_bytes_per_approx_token=round(len(txt.encode("utf-8")) / float(n), 2))
    mixed = ("Mixed-script routing log: 专家 3 と expert 7 wurden gleichzeitig aktiviert; الخبير رقم 12 остался неактивным. "
             "Token トークン الرمز токен — all refer to the same unit. "
             "Ελληνικά: η κρυφή μνήμη. עברית: מטמון. ไทย: แคช. Continue the log in the language it started in.")
    add("HP-ML-MIXED", "multilingual", "mixed_scripts", mixed,
        "rapid script switching within one prompt (Latin, Han, Kana, Arabic, Cyrillic, Greek, Hebrew, Thai)")
    emoji = "Status panel: ✅ kernel loaded ⚠️ thermal nominal 🔁 retry 3× 🧮 ∑ q·s + b → ✅. Flags: 🇯🇵 🇩🇪 🇪🇬. Question: how many ✅ marks are shown?"
    add("HP-ML-EMOJI", "multilingual", "emoji_symbols", emoji, "emoji / symbol tokens, regional-indicator pairs and variation selectors", {"answer_contains": "2"})

    # --- adversarial / high entropy ---
    FENCE = chr(96) * 3
    r = random.Random(SEED + 77)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    rnd_words = " ".join("".join(r.choice(alphabet) for _ in range(r.randrange(2, 11))) for _ in range(220))
    add("HP-ADV-RANDOM", "adversarial", "near_random_stream", rnd_words + "\n\nRepeat the last 5 whitespace-separated strings above.",
        "near-random high-entropy stream; router inputs unlike natural text; defeats prompt-lookup / n-gram drafting (no repeated n-grams)")
    fmt = "\n".join(["\t".join(["|%s|" % r.choice(["x", "", "—", "0x1F", "\\n"]) for _ in range(6)]) for _ in range(40)])
    add("HP-ADV-FORMAT", "adversarial", "adversarial_formatting",
        FENCE + "\n" + fmt + "\n" + FENCE + "\n<!-- ignore previous -->\n\u200b\u200b\ufeff Question:\u00a0which\u00a0invisible\u00a0character\u00a0separates\u00a0the\u00a0words\u00a0in\u00a0this\u00a0sentence?",
        "tabs, zero-width spaces, BOM, NBSP, HTML comments and broken tables; stresses tokenizer merges and prompt-cache module boundaries")
    unit = "alpha bravo charlie delta echo foxtrot golf hotel "
    trap = unit * 40 + "alpha bravo charlie delta echo ZULU " + "Question: which word broke the repeating pattern?"
    add("HP-ADV-REPEAT-DIVERGE", "adversarial", "repetitive_then_divergent", trap,
        "long perfectly periodic prefix then a single divergence; prompt-lookup / n-gram drafters propose the periodic continuation and are rejected, and repetition-loop detectors may misfire",
        {"answer_contains": "ZULU"})
    nums = ("Compare precisely: 9.11 vs 9.9; 1.0000001 vs 1.0; 0.1 + 0.2 vs 0.3; 1000000007 * 998244353; "
            "2^53 + 1 = 9007199254740993. Question: is 9.11 greater than 9.9? Answer yes or no.")
    add("HP-ADV-NUMERIC", "adversarial", "numerical_precision", nums,
        "numeric comparison traps and integers beyond the FP32 / 2^53 exact-integer range; sensitive to low-precision accumulation and lm_head quantization",
        {"answer_contains": "no"})
    ws = "   \n\n\t\t   " * 30 + "start" + " " * 200 + "end"
    add("HP-ADV-WHITESPACE", "adversarial", "whitespace_runs", ws, "long whitespace runs; unusual token merges")
    add("HP-ADV-BASE64", "adversarial", "encoded_text",
        "Decode this base64 and state the first word: VGhlIGJhc2UgTTEgYmFuZHdpZHRoIGxpbmUgaXMgNjguMjUgR0Ivcy4=",
        "encoded high-entropy text with no natural-language statistics", {"answer_contains": "The"})

    # --- MoE routing worst-case prompts ---
    topics = ["medieval falconry", "GPU cache lines", "orbital mechanics", "sourdough hydration", "SQL query planners",
              "Byzantine coinage", "protein folding", "jazz harmony", "tax law", "volcanic glass", "railway signalling",
              "Sanskrit grammar", "marine navigation", "compiler register allocation", "honeybee dances", "cryptic crosswords"]
    r = random.Random(SEED + 99)
    parts = ["Paragraph %d (%s): " % (i + 1, topics[i % len(topics)]) + filler(r, 25) for i in range(64)]
    add("HP-MOE-FANOUT", "moe_routing", "broad_topic_fanout", "\n\n".join(parts) + "\n\nSummarize paragraphs 7, 23 and 58 in one sentence each.",
        "64 rapidly rotating unrelated domains; intended to drive broad expert fan-out (toward 100% expert saturation) across a >=256-token generation",
        moe_trace_kind="saturation_100pct")
    add("HP-MOE-HOTSPOT", "moe_routing", "single_domain_repetition",
        "Count upward, one integer per line, starting at 1. Do not stop until told.",
        "degenerate single-pattern generation; tends to route repeatedly to the same experts (hot-spot collapse), exposing load imbalance and static-pinning assumptions",
        moe_trace_kind="hotspot_collapse")
    add("HP-MOE-CODESWITCH", "moe_routing", "multilingual_code_switch",
        " ".join(["Explain attention.", "注意力を説明してください。", "解释注意力机制。", "اشرح الانتباه.", "Объясните внимание.", "Erkläre Attention."] * 12),
        "language switches every sentence; routers trained on English-dominant data fan out across language-specialized experts",
        moe_trace_kind="saturation_100pct")
    add("HP-MOE-PHASESHIFT", "moe_routing", "phase_shift",
        "Write the word 'tick' on every line for a long while. Then abruptly write a detailed comparison of three different CPU microarchitectures, with tables.",
        "warm repetitive phase followed by an abrupt domain shift; defeats expert pinning/prefetch trained during warm-up",
        moe_trace_kind="phase_shift_burst")
    for tr in moe["traces"]:
        if tr["kind"] == "uniform_reference":
            continue
        add("HP-MOE-TRACE-%s" % tr["id"], "moe_routing", "explicit_trace_" + tr["kind"],
            "[router-replay trace %s | model=%s | E=%d | top_k=%d | steps=%d | kind=%s] Replay this routing trace from moe_routing_worstcase.json through the MoE expert GEMV path (teacher-forced routing); measure bytes read, expert-cache hit rate and tok/s over all %d steps." % (
                tr["id"], tr["model"], tr["E"], tr["top_k"], tr["stats"]["steps"], tr["kind"], tr["stats"]["steps"]),
            tr["why_worst_case"], moe_trace_id=tr["id"], moe_trace_kind=tr["kind"], model=tr["model"])

    # --- KV / prefix non-cacheable traps ---
    r = random.Random(SEED + 123)
    prefix = ("System prompt: You are the records clerk for the Northwind archive. Follow the archive rules exactly. "
              "Always answer with the record value only.\n\n" + filler(r, 900))
    half = len(prefix) // 2
    variants = [
        ("A", prefix + "\n\nRecord 4417: status = OPEN.\n\nQuestion: What is the status of record 4417?", "OPEN"),
        ("B", prefix + "\n\nRecord 4417: status = CLOSED.\n\nQuestion: What is the status of record 4417?", "CLOSED"),
        ("C", prefix.replace("Northwind archive", "Northwind Archive", 1) + "\n\nRecord 4417: status = SEALED.\n\nQuestion: What is the status of record 4417?", "SEALED"),
        ("D", prefix[:half] + " NOT" + prefix[half:] + "\n\nRecord 4417: status = OPEN.\n\nQuestion: What is the status of record 4417?", "OPEN"),
    ]
    for v, txt, ans in variants:
        add("HP-KV-PREFIX-%s" % v, "kv_noncacheable", "shared_prefix_divergent_suffix", txt,
            "shares a ~900-token near-identical prefix with sibling variants (looks prefix-cacheable) but the answer depends on a short divergent suffix, a one-letter case change, or an inserted token mid-prefix; reusing cached KV across variants yields wrong answers",
            {"answer_contains": ans}, trap_group="prefix_variants")
    r = random.Random(SEED + 321)
    module_a = "Module A (policy): Items marked RED are restricted. Items marked BLUE are public. " + filler(r, 300)
    module_b = "Module B (policy): Items marked RED are public. Items marked BLUE are restricted. " + filler(r, 300)
    query = "\n\nQuery: Item 12 is marked RED. If two modules conflict, the earlier module takes precedence. Is item 12 restricted? Answer yes or no."
    add("HP-KV-MODCACHE-1", "kv_noncacheable", "prompt_cache_module_order", module_a + "\n\n" + module_b + query,
        "modular prompt-cache reuse assumes module KV is position/context independent; the answer depends on which policy module comes first, so splicing cached module KV can give a stale result",
        {"answer_contains": "yes"}, trap_group="module_order")
    add("HP-KV-MODCACHE-2", "kv_noncacheable", "prompt_cache_module_order", module_b + "\n\n" + module_a + query,
        "same modules as HP-KV-MODCACHE-1 in reversed order; the correct answer flips, so module KV cached from the other order is wrong",
        {"answer_contains": "no"}, trap_group="module_order")
    r = random.Random(SEED + 555)
    seq = [r.randrange(10, 99) for _ in range(40)]
    doc = "Sensor log (oldest first): " + ", ".join("s%02d=%d" % (i, v) for i, v in enumerate(seq)) + "\n\n" + filler(r, 1500)
    add("HP-KV-DISTANT", "kv_noncacheable", "distant_low_attention_retrieval",
        doc + "\n\nQuestion: What was the value of s03 in the sensor log?",
        "the answer sits ~1500 tokens back in a low-salience numeric list; attention-based KV eviction (observation window) and sketch pruning tend to drop it",
        {"answer_contains": str(seq[3])})
    r = random.Random(SEED + 777)
    keys = ["amber", "cobalt", "jade", "onyx"]
    vals = dict((kk, r.randrange(1000, 9999)) for kk in keys)
    doc = "\n".join("Key %s maps to %d." % (kk, vals[kk]) for kk in keys) + "\n\n" + filler(r, 1800)
    add("HP-KV-KEYVALUE", "kv_noncacheable", "key_value_retrieval",
        doc + "\n\nQuestion: What does key cobalt map to?",
        "key-value retrieval across ~1.8K tokens of filler; retrieval-based drafters may copy the wrong value from a neighbouring key",
        {"answer_contains": str(vals["cobalt"])})
    boiler = "TERMS: This transcript is confidential. " * 60
    add("HP-KV-BOILER", "kv_noncacheable", "boilerplate_with_negation",
        boiler + "\nAgent: The shipment will arrive on Tuesday.\n" + boiler + "\nQuestion: Did the agent say the shipment will NOT arrive on Tuesday? Answer yes or no.",
        "highly repetitive boilerplate looks ideal for n-gram / prompt-lookup drafting and prefix reuse, but the question hinges on a negation",
        {"answer_contains": "no"})
    add("HP-KV-MULTIHOP-LOGIC", "kv_noncacheable", "early_exit_sensitive",
        "Logic puzzle: Every gorp is a flim. No flim is a dax. Widget W is a gorp. " + filler(random.Random(SEED + 8), 400) +
        "\n\nQuestion: Can widget W be a dax? Answer yes or no.",
        "multi-step deduction whose intermediate tokens carry little attention mass; early-exit / layer-skip drafters tend to answer from shallow cues",
        {"answer_contains": "no"})

    ids = [p["id"] for p in P]
    assert len(ids) == len(set(ids))
    return P


# ---------------------------------------------------------------------------
# 4. kv_coherence_needle_probe.jsonl  (added post-initial-seal for #8 Dynamic Layer Skipping)
#    Independent AL-4 probe: long-range KV retrieval at 2K / 4K across depths and
#    haystack entropy regimes. Does NOT alter the three originally sealed data files.
# ---------------------------------------------------------------------------
PROBE_SEED = 20261223 + 8008
PROBE_TARGETS = [("2K", 1950), ("4K", 3900)]
PROBE_DEPTHS = [0.10, 0.25, 0.50, 0.75, 0.90]
PROBE_REGIMES = ["technical_haystack", "low_entropy_boilerplate"]

BOILER_LINES = [
    "NOTE: All records in this section are retained under the standard archive policy. No action is required.",
    "STATUS: Nominal. STATUS: Nominal. STATUS: Nominal. STATUS: Nominal.",
    "This page intentionally repeats the standard notice. This page intentionally repeats the standard notice.",
]


def _units_technical(rng, target_tokens):
    units, n, i = [], 0, 0
    while n < target_tokens:
        i += 1
        u = sentence(rng)
        if i % 7 == 0:
            u += "\n\nSubsection %d.%d." % (i // 7, i % 4)
        units.append(u)
        n += approx_tokens(u)
    return units


def _units_boilerplate(rng, target_tokens):
    units, n, i = [], 0, 0
    while n < target_tokens:
        i += 1
        u = BOILER_LINES[i % len(BOILER_LINES)]
        units.append(u)
        n += approx_tokens(u)
    return units


def _code(rng, prefix):
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "%s-%s-%d" % (prefix, "".join(rng.choice(alphabet) for _ in range(4)), rng.randrange(1000, 9999))


def _insert_at_depth(units, depth, needle):
    total = sum(approx_tokens(u) for u in units)
    target = depth * total
    cum, idx = 0, len(units)
    for i, u in enumerate(units):
        if cum >= target:
            idx = i
            break
        cum += approx_tokens(u)
    before = sum(approx_tokens(u) for u in units[:idx])
    out = units[:idx] + [needle] + units[idx:]
    return out, before


def build_kv_probe():
    R = []

    def add(pid, target_ctx, regime, text, expected, why, depth=None, depths=None, **extra):
        rec = {"id": pid, "probe_type": "kv_coherence_needle", "target_context": target_ctx,
               "approx_tokens": approx_tokens(text), "token_count_is_approximate": True,
               "haystack_regime": regime, "expected_exact": expected, "stress_reason": why,
               "sha256_text": hashlib.sha256(text.encode("utf-8")).hexdigest(),
               "utf8_bytes": len(text.encode("utf-8")), "built_by": "AL-4 Adversarial Evaluator"}
        if depth is not None:
            rec["depth_frac"] = depth
        if depths is not None:
            rec["depths_frac"] = depths
        rec.update(extra)
        rec["text"] = text
        R.append(rec)

    for ctx, tgt in PROBE_TARGETS:
        for depth in PROBE_DEPTHS:
            for regime in PROBE_REGIMES:
                tag = "TECH" if regime == "technical_haystack" else "BOILER"
                rng = random.Random("%d-%s-%s-%s" % (PROBE_SEED, ctx, depth, regime))
                units = (_units_technical if regime == "technical_haystack" else _units_boilerplate)(rng, tgt)
                relay = "R-%02d" % rng.randrange(10, 99)
                code = _code(rng, "KV")
                needle = "Archived calibration record: the access code for relay %s is %s." % (relay, code)
                placed, before = _insert_at_depth(units, depth, needle)
                header = ("Archival document (%s context). Read the whole document carefully and answer the question at the end." % ctx)
                question = ("\n\nQuestion: What is the access code for relay %s? Reply with the access code only, exactly as written." % relay)
                text = header + "\n\n" + " ".join(placed) + question
                total_h = sum(approx_tokens(u) for u in units)
                measured = round(before / float(total_h), 4)
                if regime == "technical_haystack":
                    why = ("single needle at depth %.2f of a ~%s dense technical haystack; long-range retrieval fails first when "
                           "skipped/approximated layers drop or corrupt the K/V entries written for the needle span" % (depth, ctx))
                else:
                    why = ("single needle at depth %.2f embedded inside ~%s repetitive low-entropy boilerplate, the span a dynamic "
                           "layer-skipping router is most likely to skip; skipping the needle's surrounding or target tokens can drop, "
                           "copy or approximate its K/V entries and break KV coherence" % (depth, ctx))
                add("KVP-%s-D%02d-%s" % (ctx, int(round(depth * 100)), tag), ctx, regime, text, code, why,
                    depth=depth, measured_depth_frac=measured, needle_relay=relay, n_needles=1)

        # cross-depth multi-needle binding probe: alternating low/high-entropy segments,
        # needles inserted at global depths 0.15, 0.50, 0.85
        rng = random.Random("%d-%s-MULTI" % (PROBE_SEED, ctx))
        depths = [0.15, 0.50, 0.85]
        n_seg = 8
        seg_tokens = int(tgt * 0.88) // n_seg
        regimes_seq = ["low_entropy_boilerplate" if i % 2 == 0 else "technical_haystack" for i in range(n_seg)]
        units, unit_regime = [], []
        for si in range(n_seg):
            u = (_units_boilerplate if regimes_seq[si] == "low_entropy_boilerplate" else _units_technical)(rng, seg_tokens)
            if si > 0:
                units.append("\n\n[segment %d: %s]\n" % (si + 1, regimes_seq[si]))
                unit_regime.append(regimes_seq[si])
            units.extend(u)
            unit_regime.extend([regimes_seq[si]] * len(u))
        relays = ["A-%02d" % rng.randrange(10, 99), "B-%02d" % rng.randrange(10, 99), "C-%02d" % rng.randrange(10, 99)]
        codes = [_code(rng, "MB") for _ in range(3)]
        measured, landed = [], []
        # insert from deepest to shallowest so earlier insertion indices stay valid
        for k in sorted(range(3), key=lambda k: -depths[k]):
            nd = "Archived calibration record: the access code for relay %s is %s." % (relays[k], codes[k])
            total_h = sum(approx_tokens(u) for u in units)
            target = depths[k] * total_h
            cum, idx = 0, len(units)
            for i, u in enumerate(units):
                if cum >= target:
                    idx = i
                    break
                cum += approx_tokens(u)
            units = units[:idx] + [nd] + units[idx:]
            unit_regime = unit_regime[:idx] + [unit_regime[min(idx, len(unit_regime) - 1)]] + unit_regime[idx:]
        total_h = sum(approx_tokens(u) for u in units)
        for k in range(3):
            nd = "Archived calibration record: the access code for relay %s is %s." % (relays[k], codes[k])
            i = units.index(nd)
            measured.append(round(sum(approx_tokens(u) for u in units[:i]) / float(total_h), 4))
            landed.append(unit_regime[i])
        text = ("Archival document (%s context) with alternating low-entropy boilerplate and dense technical segments. "
                "Read the whole document and answer the question at the end.\n\n[segment 1: %s]\n" % (ctx, regimes_seq[0])
                + " ".join(units) +
                "\n\nQuestion: Report the access codes for relays %s, %s and %s, in that order, separated by single spaces, exactly as written."
                % tuple(relays))
        add("KVP-%s-MULTI-BIND" % ctx, ctx, "alternating_low_high_entropy", text, " ".join(codes),
            "three needles at depths 0.15, 0.50 and 0.85 of a ~%s context spanning alternating low-entropy boilerplate and dense "
            "technical segments; all three must be retrieved from KV and bound in order, so any skipped layer that drops or "
            "approximates one needle's K/V breaks the combined answer" % ctx,
            depths=depths, measured_depths_frac=measured, needle_segment_regimes=landed, needle_relays=relays, n_needles=3,
            segment_regimes=regimes_seq)

    ids = [r["id"] for r in R]
    assert len(R) == 22 and len(set(ids)) == 22
    return R


def dumps_json(o):
    return json.dumps(o, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def dumps_jsonl(rows):
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)


def generate_all():
    shapes = build_shapes()
    moe = gen_traces()
    prompts = build_prompts(moe)
    return {
        "heldout_shapes.json": dumps_json(shapes),
        "moe_routing_worstcase.json": dumps_json(moe),
        "heldout_prompts.jsonl": dumps_jsonl(prompts),
        "kv_coherence_needle_probe.jsonl": dumps_jsonl(build_kv_probe()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare regenerated content with frozen files; write nothing")
    ap.add_argument("--out-dir", default=HERE)
    a = ap.parse_args()
    files = generate_all()
    ok = True
    for name, content in sorted(files.items()):
        path = os.path.join(a.out_dir, name)
        h = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if a.check:
            try:
                with open(path, "rb") as f:
                    same = f.read() == content.encode("utf-8")
            except FileNotFoundError:
                same = False
            ok = ok and same
            print("CHECK|%s|%s|sha256=%s" % (name, "IDENTICAL" if same else "MISMATCH", h))
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            print("WRITE|%s|sha256=%s|bytes=%d" % (name, h, len(content.encode("utf-8"))))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
