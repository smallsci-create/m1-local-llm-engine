#!/usr/bin/env python3
"""CPU test suite for Candidate #5 Adaptive Top-K MoE.

Run:  python3 test_adaptive_topk_moe.py      (or python3 -m pytest test_adaptive_topk_moe.py)

All checks run on this Linux CPU box. Quality numbers are simulation proxies on a
random-weight MoE layer with synthetic router distributions; they are NOT AL-4 held-out
measurements. Hardware timings are PENDING_M1.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import adaptive_topk_moe as m  # noqa: E402

SEED = 0


class TestStaticRouter(unittest.TestCase):
    def test_static_shapes_and_raw_weights(self):
        probs = m.make_router_probs("mixed", 128, seed=SEED)
        r = m.StaticTopKRouter().route_probs(probs)
        self.assertEqual(r.inds.shape, (128, 6))
        self.assertTrue(np.all(r.k == 6))
        # V2-Lite: weights are the raw softmax probabilities (no renorm), sorted desc
        top = np.sort(probs, axis=-1)[:, ::-1][:, :6]
        np.testing.assert_allclose(r.weights, top, rtol=0, atol=1e-15)
        self.assertTrue(np.all(np.diff(r.weights, axis=-1) <= 1e-15))
        self.assertTrue(np.all(r.weights.sum(-1) < 1.0))

    def test_static_norm_topk_prob_option(self):
        probs = m.make_router_probs("mixed", 64, seed=3)
        r = m.StaticTopKRouter(norm_topk_prob=True).route_probs(probs)
        np.testing.assert_allclose(r.weights.sum(-1), 1.0, atol=1e-12)


class TestAdaptiveEdgeCases(unittest.TestCase):
    def test_pthresh_1_matches_static_exactly(self):
        static = m.StaticTopKRouter()
        for mode in ("topk", "full"):
            for renorm in ("none", "preserve_norm"):
                ad = m.AdaptiveTopKRouter(p_thresh=1.0, mass_mode=mode, renorm=renorm)
                for reg in m.REGIMES:
                    probs = m.make_router_probs(reg, 300, seed=11)
                    rs, ra = static.route_probs(probs), ad.route_probs(probs)
                    self.assertTrue(np.array_equal(rs.inds, ra.inds), (mode, renorm, reg))
                    self.assertTrue(np.array_equal(rs.weights, ra.weights), (mode, renorm, reg))
                    self.assertTrue(np.all(ra.k == 6))

    def test_pthresh_1_matches_static_norm_topk_prob(self):
        static = m.StaticTopKRouter(norm_topk_prob=True, routed_scaling_factor=2.5)
        ad = m.AdaptiveTopKRouter(p_thresh=1.0, norm_topk_prob=True, routed_scaling_factor=2.5)
        probs = m.make_router_probs("mixed", 200, seed=5)
        rs, ra = static.route_probs(probs), ad.route_probs(probs)
        self.assertTrue(np.array_equal(rs.inds, ra.inds))
        self.assertTrue(np.array_equal(rs.weights, ra.weights))

    def test_kmin_respected_for_super_peaked(self):
        logits = np.full((4, 64), -30.0)
        logits[:, 7] = 30.0  # one-hot-like
        for kmin in (1, 2, 3):
            ad = m.AdaptiveTopKRouter(k_min=kmin, p_thresh=0.01)
            r = ad.route(logits)
            self.assertTrue(np.all(r.k == kmin), (kmin, r.k))
            self.assertTrue(np.all(r.inds[:, 0] == 7))

    def test_kmax_never_exceeded_for_uniform(self):
        logits = np.zeros((5, 64))  # exactly uniform
        for thr in (0.1, 0.5, 0.9, 0.999, 1.0):
            for mode in ("topk", "full"):
                r = m.AdaptiveTopKRouter(p_thresh=thr, mass_mode=mode).route(logits)
                self.assertTrue(np.all(r.k <= 6))
                self.assertTrue(np.all(r.k >= 1))
        # uniform top-6 normalized mass: 1/6 each -> needs all 6 to reach >= 0.9
        r = m.AdaptiveTopKRouter(p_thresh=0.9, mass_mode="topk").route(logits)
        self.assertTrue(np.all(r.k == 6))
        # full mass: uniform never reaches 0.5 within 6 -> k_max
        r = m.AdaptiveTopKRouter(p_thresh=0.5, mass_mode="full").route(logits)
        self.assertTrue(np.all(r.k == 6))

    def test_inactive_slots_are_inert(self):
        probs = m.make_router_probs("peaked", 200, seed=9)
        r = m.AdaptiveTopKRouter(p_thresh=0.6).route_probs(probs)
        slot = np.arange(6)[None, :]
        inactive = slot >= r.k[:, None]
        self.assertTrue(np.all(r.weights[inactive] == 0.0))
        self.assertTrue(np.all(r.inds[inactive] == -1))
        self.assertTrue(np.any(inactive))

    def test_kept_experts_are_prefix_of_static_topk(self):
        probs = m.make_router_probs("mixed", 300, seed=4)
        rs = m.StaticTopKRouter().route_probs(probs)
        ra = m.AdaptiveTopKRouter(p_thresh=0.65).route_probs(probs)
        for t in range(len(ra.k)):
            kt = ra.k[t]
            np.testing.assert_array_equal(ra.inds[t, :kt], rs.inds[t, :kt])

    def test_weight_modes(self):
        probs = m.make_router_probs("mixed", 300, seed=6)
        rs = m.StaticTopKRouter().route_probs(probs)
        # none: kept weights equal the original static weights
        rn = m.AdaptiveTopKRouter(p_thresh=0.65, renorm="none").route_probs(probs)
        # preserve_norm: kept weights sum to static top-6 sum
        rp = m.AdaptiveTopKRouter(p_thresh=0.65, renorm="preserve_norm").route_probs(probs)
        for t in range(len(rn.k)):
            kt = rn.k[t]
            np.testing.assert_allclose(rn.weights[t, :kt], rs.weights[t, :kt], atol=1e-15)
            self.assertAlmostEqual(rp.weights[t, :kt].sum(), rs.weights[t].sum(), places=12)
        self.assertTrue(np.any(rn.k < 6))

    def test_nucleus_definition_topk_mode(self):
        probs = m.make_router_probs("mixed", 500, seed=8)
        thr = 0.7
        r = m.AdaptiveTopKRouter(p_thresh=thr, mass_mode="topk").route_probs(probs)
        top = np.sort(probs, axis=-1)[:, ::-1][:, :6]
        c = np.cumsum(top / top.sum(-1, keepdims=True), axis=-1)
        expect = np.clip(np.argmax(c >= thr, axis=-1) + 1, 1, 6)
        np.testing.assert_array_equal(r.k, expect)

    def test_nucleus_definition_full_mode(self):
        probs = m.make_router_probs("mixed", 500, seed=8)
        thr = 0.25
        r = m.AdaptiveTopKRouter(p_thresh=thr, mass_mode="full").route_probs(probs)
        top = np.sort(probs, axis=-1)[:, ::-1][:, :6]
        c = np.cumsum(top, axis=-1)
        expect = np.where((c >= thr).any(-1), np.argmax(c >= thr, axis=-1) + 1, 6)
        np.testing.assert_array_equal(r.k, expect)

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            m.AdaptiveTopKRouter(k_min=0)
        with self.assertRaises(ValueError):
            m.AdaptiveTopKRouter(k_min=4, k_max=3)
        with self.assertRaises(ValueError):
            m.AdaptiveTopKRouter(mass_mode="bogus")
        with self.assertRaises(ValueError):
            m.AdaptiveTopKRouter(renorm="bogus")


class TestMoELayerSim(unittest.TestCase):
    def test_dynamic_dispatch_equals_padded(self):
        layer = m.MoELayerSim(hidden=64, inter=44, seed=2)
        x = np.random.default_rng(0).normal(size=(100, 64))
        probs = m.make_router_probs("mixed", 100, seed=2)
        r = m.AdaptiveTopKRouter(p_thresh=0.65).route_probs(probs)
        a = layer.forward(x, r)
        b = layer.forward_padded_static_shape(x, r)
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_pthresh_1_layer_output_equals_static(self):
        layer = m.MoELayerSim(hidden=64, inter=44, seed=3)
        x = np.random.default_rng(1).normal(size=(64, 64))
        probs = m.make_router_probs("mixed", 64, seed=3)
        ys = layer.forward(x, m.StaticTopKRouter().route_probs(probs))
        ya = layer.forward(x, m.AdaptiveTopKRouter(p_thresh=1.0).route_probs(probs))
        np.testing.assert_array_equal(ys, ya)

    def test_expert_bytes_exact(self):
        self.assertEqual(m.EXPERT_PARAMS, 8_650_752)
        self.assertEqual(m.EXPERT_BYTES, 4_866_048)
        self.assertEqual(m.MoELayerSim.expert_bytes(6), 759_103_488)
        self.assertEqual(m.MoELayerSim.expert_bytes(3), 379_551_744)


class TestCalibrationAndController(unittest.TestCase):
    def test_calibration_hits_target_mixed(self):
        ad = m.AdaptiveTopKRouter()
        cal = m.make_router_probs("mixed", 2048, seed=400)
        thr, k_cal = m.calibrate_threshold(ad, cal, 3.0)
        self.assertAlmostEqual(k_cal, 3.0, delta=0.15)
        held = m.make_router_probs("mixed", 2048, seed=401)  # synthetic, not AL-4 held-out
        k_eval = float(np.mean(ad.route_probs(held, thr).k))
        self.assertAlmostEqual(k_eval, 3.0, delta=0.15)

    def test_ema_controller_tracks_target_across_regimes(self):
        ad = m.AdaptiveTopKRouter()
        for reg in m.REGIMES:
            pool = m.make_router_probs(reg, 1024, seed=50)
            c = m.EMAThresholdController(target_k=3.0)
            ks = []
            for s in range(1500):
                kt = float(ad.route_probs(pool[s % 1024][None, :], c.thr).k[0])
                ks.append(kt)
                c.update(kt)
            self.assertAlmostEqual(float(np.mean(ks[-1000:])), 3.0, delta=0.15, msg=reg)

    def test_ema_controller_shifting_stream(self):
        res = m.run_sweep(n_tokens=512, use_ema=True)
        e = res["ema_controller"]
        self.assertAlmostEqual(e["K_avg_overall"], 3.0, delta=0.15)
        self.assertAlmostEqual(e["K_avg_second_half"], 3.0, delta=0.15)


class TestQualityProxies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = m.run_sweep(n_tokens=1024, use_ema=False)
        cls.full = m.run_sweep(n_tokens=1024, mass_mode="full", use_ema=False)

    def test_pthresh_1_flag(self):
        self.assertTrue(self.res["pthresh_1_equals_static"])

    def test_high_similarity_mixed(self):
        mx = self.res["fixed_threshold"]["mixed"]
        self.assertAlmostEqual(mx["K_avg"], 3.0, delta=0.15)
        self.assertGreater(mx["moe_out_cosine_mean"], 0.99)
        self.assertLess(mx["moe_out_rel_l2_mean"], 0.10)
        self.assertLess(mx["logit_KL_proxy_mean"], 0.035)  # AL-4 D_KL threshold as proxy bar

    def test_confident_tokens_low_drift(self):
        pk = self.res["fixed_threshold"]["peaked"]
        self.assertLess(pk["K_avg"], self.res["fixed_threshold"]["mixed"]["K_avg"])
        self.assertGreater(pk["moe_out_cosine_mean"], 0.99)
        self.assertLess(pk["logit_KL_proxy_mean"], 0.035)

    def test_uncertain_tokens_keep_more_experts(self):
        ft = self.res["fixed_threshold"]
        # top-k-normalized mass: K grows with entropy but saturates near 4 (documented)
        self.assertGreater(ft["flat"]["K_avg"], ft["mixed"]["K_avg"])
        self.assertGreaterEqual(ft["flat"]["K_avg"], 3.5)
        self.assertGreater(ft["flat"]["moe_out_cosine_mean"], 0.995)
        # full-softmax mass: graceful fallback to K=5..6 on high-entropy tokens
        ff = self.full["fixed_threshold"]
        self.assertGreaterEqual(ff["flat"]["K_avg"], 5.0)
        hist = ff["flat"]["K_hist"]
        self.assertGreaterEqual(hist["K=5"] + hist["K=6"], 0.95)

    def test_shared_experts_cushion_drift(self):
        for reg, v in self.res["fixed_threshold"].items():
            self.assertLess(v["moe_out_rel_l2_mean"], v["routed_only_rel_l2_mean"], reg)
            self.assertGreater(v["moe_out_cosine_mean"], v["routed_only_cosine_mean"], reg)

    def test_k_monotone_in_threshold(self):
        ks = [s["K_avg"] for s in self.res["threshold_sweep_mixed"]]
        self.assertTrue(all(b >= a for a, b in zip(ks, ks[1:])))
        self.assertEqual(ks[-1], 6.0)


class TestByteAccounting(unittest.TestCase):
    def test_fixed_bytes(self):
        self.assertEqual(m.FIXED_BYTES, 620_022_016)
        self.assertEqual(m.ROUTED_TOPK_BYTES, 759_103_488)

    def test_baselines_match_bounds(self):
        t = m.traffic_table(3.0)
        self.assertEqual(t["DS_2K_decompressed"]["baseline_bytes_per_token"], 1_945_356_544)
        self.assertEqual(t["DS_4K_decompressed"]["baseline_bytes_per_token"], 2_511_587_584)
        self.assertEqual(t["DS_2K_latent_mla"]["baseline_bytes_per_token"], 1_442_826_496)
        self.assertEqual(t["DS_4K_latent_mla"]["baseline_bytes_per_token"], 1_506_527_488)

    def test_routed_shares(self):
        t = m.traffic_table(3.0)
        self.assertAlmostEqual(100 * t["DS_2K_decompressed"]["routed_share_of_baseline"], 39.02, places=2)
        self.assertAlmostEqual(100 * t["DS_4K_decompressed"]["routed_share_of_baseline"], 30.22, places=2)
        self.assertAlmostEqual(100 * t["DS_4K_latent_mla"]["routed_share_of_baseline"], 50.39, places=2)

    def test_caps_reproduce_bounds(self):
        t = m.traffic_table(3.0)
        self.assertEqual(t["DS_2K_decompressed"]["routed_bytes_saved"], 379_551_744)
        self.assertAlmostEqual(100 * t["DS_2K_decompressed"]["vs_decompressed_baseline"], 24.2, places=1)
        self.assertAlmostEqual(100 * t["DS_4K_decompressed"]["vs_decompressed_baseline"], 17.8, places=1)
        self.assertAlmostEqual(100 * t["DS_4K_latent_mla"]["incremental_cap"], 33.7, places=1)
        # composed #9 + #5 totals vs decompressed baseline (bounds.md addendum table)
        self.assertEqual(t["DS_4K_latent_mla"]["adaptive_bytes_per_token"], 1_126_975_744)
        self.assertAlmostEqual(100 * t["DS_4K_latent_mla"]["vs_decompressed_baseline"], 122.86, places=2)
        self.assertAlmostEqual(100 * t["DS_2K_latent_mla"]["vs_decompressed_baseline"], 82.96, places=2)

    def test_kavg_6_saves_nothing(self):
        t = m.traffic_table(6.0)
        for v in t.values():
            self.assertAlmostEqual(v["incremental_cap"], 0.0, places=12)


class TestProvenance(unittest.TestCase):
    def test_provenance_fields(self):
        self.assertEqual(m.PROVENANCE["origin"], "CUSTOM")
        self.assertEqual(m.PROVENANCE["mechanism_novel"], "NO")
        self.assertEqual(m.PROVENANCE["hardware_timings"], "PENDING_M1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
