"""
Unit Tests for Candidate #11 — Split-Precision Quantized Absorbed Latent MLA KV
===============================================================================
Run with: python3 test_quantized_latent_mla.py
Target runtime: < 45 seconds (zero access to heldout/ or queue.tsv).
"""

from __future__ import annotations

import os
import subprocess
import time
import unittest

import numpy as np

from quantized_latent_mla import (
    APPLE7_FP16_RIDGE,
    HARDWARE_TIMINGS,
    K_PE_BYTES_FP16,
    MECHANISM_NOVEL,
    METAL_SYNTAX,
    MXFP4_E2M1_LUT,
    ORIGIN,
    TOTAL_BYTES_BY_MODE,
    MLAWeights,
    QuantizedAbsorbedMLAAttention,
    SplitPrecisionLatentMLACache,
    AbsorbedLatentMLAAttention,
    LatentMLAKVCache,
    byte_and_roofline_accounting,
    evaluate_quantized_mla,
    pack_c_kv,
    pack_mxfp4_g32,
    pack_q4_g64,
    pack_q8_g64,
    unpack_c_kv,
    unpack_mxfp4_g32,
    unpack_q4_g64,
    unpack_q8_g64,
)

HERE = os.path.dirname(os.path.abspath(__file__))
METAL_FILE = os.path.join(HERE, "mla_quant_latent_apple7.metal")
ENGINE_DIR = "/workspace/engine"
STUB_HEADER = "/workspace/engine/metal_syntax_stub.h"


class TestCandidate11QuantizedLatentMLA(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Exact packed byte sizes & split-precision layout invariants
    # ------------------------------------------------------------------
    def test_01_exact_packed_byte_sizes(self):
        rng = np.random.default_rng(101)
        c_kv = rng.standard_normal((1, 8, 512)).astype(np.float32)
        k_pe = rng.standard_normal((1, 8, 64)).astype(np.float32)

        expected = {
            "fp16": (1024, 1152),
            "q4_g64": (288, 416),
            "mxfp4_g32": (272, 400),
            "q8_g64": (544, 672),
        }
        for mode, (exp_ckv_b, exp_total_b) in expected.items():
            packed = pack_c_kv(c_kv, mode)
            self.assertEqual(packed.dtype, np.uint8)
            self.assertEqual(packed.shape, (1, 8, exp_ckv_b))
            self.assertEqual(TOTAL_BYTES_BY_MODE[mode], exp_total_b)

            cache = SplitPrecisionLatentMLACache(mode=mode)
            cache.append(c_kv, k_pe)
            self.assertEqual(cache.bytes_per_token_per_layer(), exp_total_b)
            self.assertEqual(cache.nbytes(), 8 * exp_total_b)
            self.assertEqual(cache.k_pe_fp16.dtype, np.float16)
            self.assertEqual(cache.k_pe_fp16.nbytes, 8 * K_PE_BYTES_FP16)

    # ------------------------------------------------------------------
    # 2. Bit-level pack/unpack determinism & edge cases (Q4, MXFP4, Q8)
    # ------------------------------------------------------------------
    def test_02_q4_g64_roundtrip_and_edges(self):
        rng = np.random.default_rng(202)
        x = rng.standard_normal((4, 512)).astype(np.float32)
        p1 = pack_q4_g64(x)
        u1 = unpack_q4_g64(p1, out_dtype=np.float32)
        p2 = pack_q4_g64(u1)
        self.assertTrue(np.array_equal(p1, p2), "Q4_G64 pack should be idempotent on unpacked values")

        # Edge cases: all zeros, constant negative, constant positive
        edges = np.zeros((3, 512), dtype=np.float32)
        edges[1, :] = -3.25
        edges[2, :] = 7.5
        u_edges = unpack_q4_g64(pack_q4_g64(edges), out_dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(u_edges)))
        np.testing.assert_allclose(u_edges, edges, rtol=1e-3, atol=1e-3)

    def test_03_mxfp4_g32_exact_e2m1_and_edges(self):
        # Every exact OCP E2M1 value scaled by a power-of-two must round-trip with 0.0 error
        vals = np.tile(MXFP4_E2M1_LUT, 2).astype(np.float32)  # 32 elems: exact E2M1 lattice
        for exp in (-4, 0, 3):
            scaled = (vals * (2.0 ** exp)).reshape(1, 32)
            packed = pack_mxfp4_g32(scaled)
            self.assertEqual(packed.shape, (1, 17))
            # E8M0 must never emit reserved 0xFF
            self.assertNotEqual(int(packed[0, 0]), 255)
            unpacked = unpack_mxfp4_g32(packed, out_dtype=np.float32)
            np.testing.assert_allclose(unpacked, scaled, rtol=0.0, atol=0.0)

        # Edge cases: all zeros, negative-only, extreme outlier in one channel
        edges = np.zeros((3, 512), dtype=np.float32)
        edges[1, :] = -2.0
        edges[2, :] = 0.25
        edges[2, 0] = 48.0  # outlier: 6 * 2^3
        p = pack_mxfp4_g32(edges)
        self.assertTrue(np.all(p.reshape(-1, 17)[:, 0] != 255))
        u = unpack_mxfp4_g32(p, out_dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(u)))
        np.testing.assert_allclose(u[0], 0.0, atol=0.0)
        np.testing.assert_allclose(u[1], -2.0, atol=0.0)
        self.assertAlmostEqual(float(u[2, 0]), 48.0, places=5)

    def test_04_q8_g64_roundtrip_and_precision(self):
        rng = np.random.default_rng(404)
        x = rng.standard_normal((4, 512)).astype(np.float32)
        p = pack_q8_g64(x)
        self.assertEqual(p.shape, (4, 544))
        u = unpack_q8_g64(p, out_dtype=np.float32)
        rel_l2 = float(np.linalg.norm(u - x) / np.linalg.norm(x))
        self.assertLess(rel_l2, 0.01, f"Q8_G64 reconstruction rel_l2 too high: {rel_l2}")
        # Idempotence
        self.assertTrue(np.array_equal(p, pack_q8_g64(u)))

    # ------------------------------------------------------------------
    # 3. k_pe is bit-identical to FP16 across all quantized modes
    # ------------------------------------------------------------------
    def test_05_k_pe_strictly_fp16_bit_identical(self):
        rng = np.random.default_rng(505)
        c_kv = rng.standard_normal((1, 12, 512)).astype(np.float32)
        k_pe = rng.standard_normal((1, 12, 64)).astype(np.float32)
        k_pe_f16_ref = k_pe.astype(np.float16)

        for mode in ("fp16", "q4_g64", "mxfp4_g32", "q8_g64"):
            cache = SplitPrecisionLatentMLACache(mode=mode)
            cache.append(c_kv, k_pe)
            _, k_fetched, _ = cache.fetch(out_dtype=np.float16)
            self.assertTrue(
                np.array_equal(k_fetched.view(np.uint16), k_pe_f16_ref.view(np.uint16)),
                f"k_pe not bit-identical to FP16 in mode={mode}",
            )

    # ------------------------------------------------------------------
    # 4. Multi-step incremental decode parity vs #9 FP16 reference
    # ------------------------------------------------------------------
    def test_06_fp16_ref_and_fp16_inner_parity(self):
        rep = evaluate_quantized_mla(distribution="gaussian", seq_prefill=24, seq_decode=12, seed=42)
        # fp16__fp32 must be exact against #9 FP16 AbsorbedLatentMLAAttention
        self.assertLess(rep["fp16__fp32"]["max_abs_err"], 1e-6)
        self.assertGreater(rep["fp16__fp32"]["cosine_sim"], 0.9999999)
        self.assertEqual(rep["fp16__fp32"]["top1_agree"], 1.0)

        # fp16__fp16_inner (Apple7 FP16 inner + FP32 scalar online-softmax) must stay near-lossless
        self.assertGreater(rep["fp16__fp16_inner"]["cosine_sim"], 0.99999)
        self.assertLess(rep["fp16__fp16_inner"]["d_kl"], 1e-5)
        self.assertEqual(rep["fp16__fp16_inner"]["top1_agree"], 1.0)

    def test_07_quantized_modes_gaussian_and_heavy_tailed(self):
        for dist in ("gaussian", "heavy_tailed"):
            rep = evaluate_quantized_mla(distribution=dist, seq_prefill=24, seq_decode=12, seed=42)

            # Quality ordering: Q8_G64 > Q4_G64 > MXFP4_G32
            self.assertGreater(rep["q8_g64__fp16_inner"]["cosine_sim"], 0.9999)
            self.assertLess(rep["q8_g64__fp16_inner"]["d_kl"], 5e-5)

            self.assertGreater(rep["q4_g64__fp16_inner"]["cosine_sim"], 0.985)
            self.assertLess(rep["q4_g64__fp16_inner"]["d_kl"], 5e-3)

            self.assertGreater(rep["mxfp4_g32__fp16_inner"]["cosine_sim"], 0.975)
            self.assertLess(rep["mxfp4_g32__fp16_inner"]["d_kl"], 1e-2)

            # Q4_G64 beats MXFP4_G32 on cosine & D_KL
            self.assertGreater(
                rep["q4_g64__fp16_inner"]["cosine_sim"],
                rep["mxfp4_g32__fp16_inner"]["cosine_sim"],
            )

            # FP16-inner vs FP32-inner accumulation drift is negligible (< 5e-4 rel_l2 delta)
            for mode in ("q4_g64", "mxfp4_g32", "q8_g64"):
                delta_rel = abs(
                    rep[f"{mode}__fp16_inner"]["rel_l2_err"]
                    - rep[f"{mode}__fp32"]["rel_l2_err"]
                )
                self.assertLess(
                    delta_rel, 5e-4,
                    f"FP16-inner drift too large for {mode} ({dist}): {delta_rel}",
                )

    # ------------------------------------------------------------------
    # 5. Compatibility with #8 kv_lightweight_proj + absolute RoPE
    # ------------------------------------------------------------------
    def test_08_cand08_kv_lightweight_proj_and_absolute_rope(self):
        rng = np.random.default_rng(808)
        w = MLAWeights.random(seed=808, dtype=np.float32)
        T = 20
        x = rng.standard_normal((1, T, w.hidden_size)).astype(np.float32)
        # Skip 25% of tokens (including a needle at t=7) using #8 kv_lightweight_proj
        skip_steps = {3, 7, 11, 15, 18}
        needle_pos = 7
        # Boost needle signal so attention focuses strongly on t=7 when queried with x[:, 7:8, :]
        x[:, needle_pos, :] *= 4.0

        # Reference full-execution cache (no skips)
        ref_attn = QuantizedAbsorbedMLAAttention(w, accum_mode="fp32")
        ref_cache = SplitPrecisionLatentMLACache(mode="fp16")
        for t in range(T):
            _ = ref_attn(x[:, t : t + 1, :], cache=ref_cache, pos=np.array([t]), causal=True)
        _, ref_k_pe, ref_pos = ref_cache.fetch(out_dtype=np.float16)

        for mode in ("q4_g64", "mxfp4_g32", "q8_g64"):
            attn = QuantizedAbsorbedMLAAttention(w, accum_mode="fp16_inner")
            cache = SplitPrecisionLatentMLACache(mode=mode)
            for t in range(T):
                if t in skip_steps:
                    cache.append_lightweight_proj(w, x[:, t : t + 1, :], pos=np.array([t]))
                else:
                    _ = attn(x[:, t : t + 1, :], cache=cache, pos=np.array([t]), causal=True)

            # 0.0 RoPE position drift
            _, k_pe, positions = cache.fetch(out_dtype=np.float16)
            self.assertEqual(cache.seq_len(), T)
            self.assertEqual(int(np.max(np.abs(positions - ref_pos))), 0)
            # k_pe at skipped needle_pos is bit-identical to full-execution k_pe!
            self.assertTrue(
                np.array_equal(
                    k_pe[:, needle_pos, :].view(np.uint16),
                    ref_k_pe[:, needle_pos, :].view(np.uint16),
                ),
                f"k_pe RoPE mismatch at skipped needle_pos in mode={mode}",
            )

            # Query at t=T with needle-aligned vector -> verify needle retention vs FP16 ref
            q_probe = x[:, needle_pos : needle_pos + 1, :]
            _, attn_ref = ref_attn(q_probe, cache=ref_cache, pos=np.array([T]), causal=True, return_scores=True)
            _, attn_q = attn(q_probe, cache=cache, pos=np.array([T]), causal=True, return_scores=True)
            ref_needle_mass = float(np.mean(attn_ref[0, :, 0, needle_pos]))
            q_needle_mass = float(np.mean(attn_q[0, :, 0, needle_pos]))
            retention = q_needle_mass / (ref_needle_mass + 1e-12)
            self.assertGreater(
                retention, 0.85,
                f"Needle retention too low in mode={mode}: {retention:.4f}",
            )
            # Restore ref_cache to length T for next mode iteration
            ref_cache.c_kv_packed = ref_cache.c_kv_packed[:, :T, :]
            ref_cache.k_pe_fp16 = ref_cache.k_pe_fp16[:, :T, :]
            ref_cache.positions = ref_cache.positions[:T]
            ref_cache.offset = T

    # ------------------------------------------------------------------
    # 6. Exact 2K / 4K / 8K byte-bound caps & roofline AI (bounds.md §C1)
    # ------------------------------------------------------------------
    def test_09_exact_bounds_c1_byte_and_roofline_accounting(self):
        acct = byte_and_roofline_accounting()

        q4 = acct["q4_g64"]
        self.assertEqual(q4["bytes_per_layer_tok"], 416)
        self.assertEqual(q4["saved_bytes_safe_2k"], 30_146_560)
        self.assertEqual(q4["saved_bytes_safe_4k"], 60_293_120)
        self.assertEqual(q4["safe_4k_bytes"], 423_184_882)
        self.assertAlmostEqual(q4["cap_safe_2k_pct"], 7.4226, places=4)
        self.assertAlmostEqual(q4["cap_safe_4k_pct"], 14.2475, places=4)
        self.assertAlmostEqual(q4["cap_safe_8k_pct"], 26.3713, places=4)
        self.assertAlmostEqual(q4["kv_loop_ai"], 83.6923, places=4)
        self.assertTrue(q4["exceeds_apple7_fp16_ridge"])
        self.assertGreater(q4["kv_loop_ai"], APPLE7_FP16_RIDGE)

        mx = acct["mxfp4_g32"]
        self.assertEqual(mx["bytes_per_layer_tok"], 400)
        self.assertEqual(mx["saved_bytes_safe_2k"], 30_801_920)
        self.assertEqual(mx["saved_bytes_safe_4k"], 61_603_840)
        self.assertEqual(mx["safe_4k_bytes"], 421_874_162)
        self.assertAlmostEqual(mx["cap_safe_2k_pct"], 7.5962, places=4)
        self.assertAlmostEqual(mx["cap_safe_4k_pct"], 14.6024, places=4)
        self.assertAlmostEqual(mx["cap_safe_8k_pct"], 27.0999, places=4)
        self.assertAlmostEqual(mx["kv_loop_ai"], 87.0400, places=4)
        self.assertTrue(mx["exceeds_apple7_fp16_ridge"])

        q8 = acct["q8_g64"]
        self.assertEqual(q8["bytes_per_layer_tok"], 672)
        self.assertEqual(q8["saved_bytes_safe_2k"], 19_660_800)
        self.assertEqual(q8["saved_bytes_safe_4k"], 39_321_600)
        self.assertEqual(q8["safe_4k_bytes"], 444_156_402)
        self.assertAlmostEqual(q8["cap_safe_2k_pct"], 4.7190, places=4)
        self.assertAlmostEqual(q8["cap_safe_4k_pct"], 8.8531, places=4)
        self.assertAlmostEqual(q8["cap_safe_8k_pct"], 15.7536, places=4)
        self.assertAlmostEqual(q8["kv_loop_ai"], 51.8095, places=4)
        self.assertFalse(q8["exceeds_apple7_fp16_ridge"])

    # ------------------------------------------------------------------
    # 7. Provenance & PENDING_M1 invariants
    # ------------------------------------------------------------------
    def test_10_provenance_and_pending_m1_invariants(self):
        self.assertEqual(ORIGIN, "CUSTOM")
        self.assertEqual(MECHANISM_NOVEL, "YES")
        self.assertEqual(HARDWARE_TIMINGS, "PENDING_M1")
        self.assertEqual(METAL_SYNTAX, "CPU_VERIFIED")
        acct = byte_and_roofline_accounting()
        for r in acct.values():
            self.assertEqual(r["hardware_timings"], "PENDING_M1")

    # ------------------------------------------------------------------
    # 8. Automated Apple7 Metal MSL syntax check via metal_syntax_stub.h
    # ------------------------------------------------------------------
    def test_11_metal_shader_syntax_check_cpu_verified(self):
        self.assertTrue(os.path.isfile(METAL_FILE), f"Missing Metal shader: {METAL_FILE}")
        self.assertTrue(os.path.isfile(STUB_HEADER), f"Missing stub header: {STUB_HEADER}")

        # Verify mandatory roofline architecture markers exist in MSL source
        with open(METAL_FILE, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("threadgroup half s_c_kv[C11_DC];", src)
        self.assertIn("threadgroup_barrier(mem_flags::mem_threadgroup);", src)
        self.assertIn("mla_latent_decode_q4g64_apple7", src)
        self.assertIn("mla_latent_decode_mxfp4g32_apple7", src)
        self.assertIn("mla_latent_decode_q8g64_apple7", src)
        self.assertIn("mla_latent_kv_append_q4g64_apple7", src)
        self.assertIn("mla_latent_kv_append_mxfp4g32_apple7", src)
        self.assertIn("mla_latent_kv_append_q8g64_apple7", src)

        cmd = (
            rf"sed -e 's/#include <metal_stdlib>//' -e 's/\[\[[^]]*\]\]//g' {METAL_FILE} | "
            f"clang++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror "
            f"-Wno-sometimes-uninitialized -I{ENGINE_DIR} -include {STUB_HEADER} -"
        )
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"Metal MSL syntax check failed (rc={proc.returncode}):\n{proc.stderr}",
        )
        self.assertEqual(proc.stderr.strip(), "")


if __name__ == "__main__":
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCandidate11QuantizedLatentMLA)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    elapsed = time.perf_counter() - t0
    print(f"\nTotal runtime: {elapsed:.2f}s (target < 45s)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
