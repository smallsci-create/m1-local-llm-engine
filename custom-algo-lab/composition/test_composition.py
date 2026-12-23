#!/usr/bin/env python3
"""CPU tests for Wave 5 A4 Composition-Interference Matrix. Run: python3 test_composition.py
Never reads /workspace/custom-algo-lab/heldout/. Hardware timings: PENDING_M1."""
import json
import math
import os
import sys
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import composition_matrix as cm  # noqa: E402

RES = {}


def setUpModule():
    t0 = time.time()
    RES["all"] = cm.run_all()
    RES["t"] = time.time() - t0


class TestLedger(unittest.TestCase):
    def test_baselines_match_bounds(self):
        L = cm.ledger_check()
        self.assertEqual(L["non_kv"], 1_379_125_504)
        self.assertEqual(L["base_2k"], 1_945_356_544)
        self.assertEqual(L["base_4k"], 2_511_587_584)
        self.assertEqual(L["latent_2k"], 1_442_826_496)
        self.assertEqual(L["latent_4k"], 1_506_527_488)
        self.assertEqual(L["kv_b_q4"], 31_850_496)
        self.assertEqual(L["kv_a_per_layer_q4"], 663_552)
        self.assertAlmostEqual(L["kv_b_ternary"] / 1e6, 12.314, places=2)

    def test_quantizers(self):
        rng = np.random.default_rng(0)
        w = rng.standard_normal((64, 512)).astype(np.float32)
        tq = cm.ternary_absmean(w)
        # every group of 160 has at most 3 distinct magnitudes {0, s}
        g = tq[:, :160]
        for row in g:
            nz = np.unique(np.abs(row[row != 0]))
            self.assertLessEqual(len(nz), 1)
        self.assertTrue(np.all(np.isin(np.sign(tq), [-1, 0, 1])))
        q4 = cm.q4_affine(w)
        self.assertLess(np.linalg.norm(q4 - w), np.linalg.norm(tq - w))
        # reference check against scalar definition on one row
        row = w[0, :160]
        s = np.float16(np.mean(np.abs(row, dtype=np.float64))).astype(np.float32)
        exp = np.clip(np.rint(row / s), -1, 1) * s
        np.testing.assert_allclose(tq[0, :160], exp, rtol=1e-6, atol=1e-7)

    def test_absorbed_matches_9_reference(self):
        w = cm.mla9.MLAWeights.random(seed=5, hidden_size=256, num_heads=8, kv_lora_rank=64,
                                      qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16)
        x = np.random.default_rng(1).standard_normal((2, 40, 256)).astype(np.float32)
        y, _ = cm.absorbed_attention_seq(w, x)
        ref = cm.mla9.AbsorbedLatentMLAAttention(w)(x)
        np.testing.assert_allclose(y, ref, rtol=1e-4, atol=1e-5)
        dec = cm.mla9.DecompressedMLAAttention(w)(x)
        np.testing.assert_allclose(y, dec, rtol=1e-4, atol=1e-5)


class TestPair1(unittest.TestCase):
    def test_finite_and_reference(self):
        p = RES["all"]["pair1"]
        self.assertTrue(cm.all_finite(p))
        r = p["configs"]["ref_all_q4"]
        self.assertEqual(r["rel_l2"], 0.0)
        self.assertEqual(r["top1_agreement"], 1.0)

    def test_ternary_kv_b_worse_than_q4_weights(self):
        f = RES["all"]["pair1"]["kv_b_weight_fidelity"]
        self.assertGreater(f["q4"]["cosine"], f["ternary"]["cosine"])
        self.assertGreater(f["fp16"]["cosine"], f["q4"]["cosine"])
        c = RES["all"]["pair1"]["configs"]
        self.assertGreater(c["a2_ternary_kv_b_only"]["D_KL"], 0.035)
        self.assertLess(c["a2_ternary_kv_b_only"]["top1_agreement"], 0.88)

    def test_byte_identities(self):
        for ctx, key in ((2048, "2K"), (4096, "4K")):
            b = RES["all"]["pair1"]["bytes"][key]
            self.assertAlmostEqual(b["a_#9+#1_full_ternary"], cm.stack_bytes(ctx, True, "ternary"), places=3)
            self.assertAlmostEqual(b["b_#9+#1_kv_b_Q4"], cm.stack_bytes(ctx, True, "q4"), places=3)
            self.assertAlmostEqual(b["c_#9+#1_kv_b_FP16"], cm.stack_bytes(ctx, True, "fp16"), places=3)
            self.assertAlmostEqual(b["extra_bytes_b_vs_a"], cm.KV_B_Q4 * (1 - cm.TR), places=3)
            self.assertLess(b["a_#9+#1_full_ternary"], b["b_#9+#1_kv_b_Q4"])
            self.assertLess(b["b_#9+#1_kv_b_Q4"], b["c_#9+#1_kv_b_FP16"])
        # bounds.md #9 + #1 = 0.734287 GB at 4K
        self.assertAlmostEqual(RES["all"]["pair1"]["bytes"]["4K"]["a_#9+#1_full_ternary"] / 1e9, 0.734298, places=5)


class TestPair2(unittest.TestCase):
    def dyn(self):
        return RES["all"]["pair2"]["patterns"]["dynamic_7_of_27_per_token"]

    def test_skip_rate(self):
        for p in RES["all"]["pair2"]["patterns"].values():
            self.assertAlmostEqual(p["mean_skipped_layers_per_decode_token"], 7.0)
        self.assertTrue(cm.all_finite(RES["all"]["pair2"]))

    def test_rope_bug_detected_and_fixed(self):
        d = self.dyn()["variants"]
        self.assertGreater(d["kv_omit_rope_slot_BUG"]["rope_position_error_max"], 0)
        bug = d["rope_slot_vs_absolute__kv_omit"]
        self.assertGreater(bug["attn_dist_rel_l2_slot_vs_absolute"], 0.05)
        self.assertLess(bug["top1_agreement"], 1.0)
        fix = d["rope_slot_vs_absolute__kv_lightweight_proj"]
        self.assertEqual(fix["attn_dist_rel_l2_slot_vs_absolute"], 0.0)
        self.assertEqual(fix["rel_l2"], 0.0)
        self.assertEqual(d["kv_lightweight_proj_rope_slot"]["rope_position_error_max"], 0.0)

    def test_needle(self):
        d = self.dyn()["variants"]
        self.assertEqual(d["kv_omit_rope_absolute"]["needle_retention"], 0.0)
        self.assertGreater(d["kv_lightweight_proj_rope_absolute"]["needle_retention"], 0.9)

    def test_static_pattern_kv_mode_irrelevant_for_outputs(self):
        s = RES["all"]["pair2"]["patterns"]["static_7_layers"]["variants"]
        self.assertEqual(s["rope_slot_vs_absolute__kv_omit"]["rel_l2"], 0.0)
        self.assertEqual(s["kv_omit_rope_absolute"]["D_KL"], s["kv_lightweight_proj_rope_absolute"]["D_KL"])

    def test_bytes_match_8_notes(self):
        b4 = RES["all"]["pair2"]["bytes"]["4K"]["static_7_layers"]
        b2 = RES["all"]["pair2"]["bytes"]["2K"]["static_7_layers"]
        self.assertEqual(b2["#9+#8_kv_omit"], 1_099_106_560)     # #8 mechanism note
        self.assertEqual(b4["#9+#8_kv_omit"], 1_146_292_480)
        self.assertEqual(b4["#9+#8_kv_lightweight_proj"] - b4["#9+#8_kv_omit"], 7 * 663_552)
        self.assertAlmostEqual(cm.stack_bytes(4096, skip=True), b4["#9+#8_kv_lightweight_proj"], places=3)
        self.assertAlmostEqual(cm.stack_bytes(2048, skip=True), b2["#9+#8_kv_lightweight_proj"], places=3)


class TestPair3(unittest.TestCase):
    def test_kavg_and_finite(self):
        p = RES["all"]["pair3"]
        self.assertTrue(cm.all_finite(p))
        self.assertAlmostEqual(p["router"]["K_avg"], 3.0, places=6)
        self.assertEqual(p["configs"]["baseline_Q4_static_top6"]["rel_l2"], 0.0)

    def test_compounding_subadditive(self):
        i = RES["all"]["pair3"]["interaction"]
        self.assertLess(i["rel_l2_ratio_combined_over_sum"], 1.0)
        self.assertLess(i["D_KL_ratio_combined_over_sum"], 1.05)
        self.assertGreater(i["shared_cushion_factor_shared_Q4"], 1.5)

    def test_no_double_counting(self):
        for key in ("2K", "4K"):
            for lay in ("decompressed", "latent_#9"):
                r = RES["all"]["pair3"]["bytes"][key][lay]
                self.assertAlmostEqual(r["naive_sum_of_savings"] - r["saved_combined"],
                                       r["overlap_routed_double_count"], places=3)
                overlap_expected = cm.ROUTED6_Q4 * (1 - 3.0 / 6.0) * (1 - cm.TR)
                self.assertAlmostEqual(r["overlap_routed_double_count"], overlap_expected, places=2)
                self.assertLess(r["saved_combined"], r["naive_sum_of_savings"])
                self.assertAlmostEqual(r["routed_multiplier_combined"], 0.5 * cm.TR, places=9)
        # bounds.md: #9 + #5 at 4K = 1,126,975,744
        self.assertEqual(RES["all"]["pair3"]["bytes"]["4K"]["latent_#9"]["#5_alone_K3"], 1_126_975_744)
        self.assertAlmostEqual(cm.stack_bytes(4096, k_avg=3.0), 1_126_975_744, places=3)


class TestPair4(unittest.TestCase):
    def test_unions_and_caps(self):
        p = RES["all"]["pair4"]
        self.assertTrue(cm.all_finite(p))
        c = p["configs"]
        self.assertEqual(p["C6"], 9)
        self.assertAlmostEqual(c["b_static6_moespec_C9"]["mean_loaded_experts"], 9.0)
        self.assertLess(c["c_adaptive_naive"]["mean_loaded_experts"], c["a_static6_naive"]["mean_loaded_experts"])
        self.assertLessEqual(c["d1_adaptive_moespec_C9"]["mean_loaded_experts"], 9.0)
        self.assertLess(c["d2_adaptive_moespec_Cdyn"]["mean_loaded_experts"],
                        c["d1_adaptive_moespec_C9"]["mean_loaded_experts"])
        self.assertEqual(c["a_static6_naive"]["alpha_vs_static6_target"], 1.0)

    def test_dynamic_cap_double_budgets(self):
        c = RES["all"]["pair4"]["configs"]
        self.assertLess(c["d2_adaptive_moespec_Cdyn"]["expert_retention_vs_own_natural"],
                        c["d1_adaptive_moespec_C9"]["expert_retention_vs_own_natural"])
        self.assertLess(c["d2_adaptive_moespec_Cdyn"]["alpha_vs_static6_target"],
                        c["d1_adaptive_moespec_C9"]["alpha_vs_static6_target"])
        self.assertEqual(RES["all"]["pair4"]["verdict"], "Interferes")

    def test_builder_b_budget_reused(self):
        self.assertEqual(cm.ms5.budget_C(6), 9)
        self.assertEqual(cm.ms5.budget_C(3), 5)


class TestGovernance(unittest.TestCase):
    def test_no_heldout_access_in_sources(self):
        forbidden = "held" + "out"
        for fn in ("composition_matrix.py", "test_composition.py"):
            with open(os.path.join(HERE, fn)) as f:
                for line in f:
                    if forbidden in line:
                        # only allowed in prose (comments / docstrings), never in a path operation
                        self.assertNotRegex(line, r"(open|listdir|glob|scandir|read_text)\s*\(")
            with open(os.path.join(HERE, fn)) as f:
                for line in f:
                    if "queue" + ".tsv" in line:
                        self.assertNotRegex(line, r"(open|write)\s*\(")

    def test_results_json_pending_m1(self):
        path = os.path.join(HERE, "composition_results.json")
        with open(path) as f:
            j = json.load(f)
        self.assertEqual(j["hardware_timings"], "PENDING_M1")
        self.assertEqual(j["provenance"]["origin"], "CUSTOM")
        s = json.dumps(j)
        self.assertEqual(s.count("PENDING_M1") > 0, True)

    def test_runtime(self):
        self.assertLess(RES["t"], 60.0)

    def test_stacks_monotone(self):
        for ctx in ("2K", "4K"):
            s = RES["all"]["stacks"][ctx]
            self.assertLess(s["#9+#1(kv_b Q4)+#5+#8 lightweight"]["bytes_per_token"],
                            s["#9+#1(kv_b Q4)+#5"]["bytes_per_token"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
