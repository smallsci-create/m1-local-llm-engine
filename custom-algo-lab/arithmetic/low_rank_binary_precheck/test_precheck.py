#!/usr/bin/env python3
"""Fast sanity tests (<5 s) for the Candidate #3 low-rank binary pre-check.
Run:  .venv/bin/python test_precheck.py     (or  .venv/bin/python -m unittest test_precheck -v)
Never touches /workspace/custom-algo-lab/heldout/."""
import json, math, os, sys, time, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import precheck_low_rank_binary as P

RESULTS = os.path.join(HERE, "results.json")


class ByteBudget(unittest.TestCase):
    def test_nominal_1_125_bpw_per_factor_element(self):
        # dims multiples of 128 -> exactly 1 + 16/128 = 1.125 bpw per factor element
        for m, k in ((256, 256), (512, 512), (4096, 4096), (4096, 12288), (2048, 2048)):
            r = min(m, k) // 2
            fb = P.factor_bits(m, k, r, 128)
            self.assertAlmostEqual(fb["total_bits"] / (r * (m + k)), 1.125, places=12)

    def test_group64_scale_is_1_25_not_1_125(self):
        # bounds.md 4.3 text says "FP16 scale per 64" = 1.125; exact is 1 + 16/64 = 1.25
        fb = P.factor_bits(4096, 4096, 2048, 64)
        self.assertAlmostEqual(fb["total_bits"] / (2048 * 8192), 1.25, places=12)

    def test_pinned_rank_byte_ratio_matches_bounds(self):
        # bounds.md 4.3 table: factored/Q4 byte ratio at r = min/2
        expect = {("Qwen q/o", 4096, 4096): 0.25, ("Qwen k/v", 1024, 4096): 0.15625,
                  ("Qwen down", 4096, 12288): 0.1667, ("DS o", 2048, 2048): 0.25,
                  ("DS routed expert down", 2048, 1408): 0.2109}
        for (n, m, k), e in expect.items():
            row = P.budget_row(n, m, k)
            # bounds.md ratios use nominal 1.125 bpw; exact tail-group scales add <= 0.2%
            nominal = 1.125 * row["half"]["factor_elems"] / (4.5 * m * k)
            self.assertAlmostEqual(nominal, e, places=3, msg=n)
            self.assertAlmostEqual(row["half"]["bytes_over_q4g64"], e, delta=0.002, msg=n)

    def test_budget_matched_rank(self):
        for m, k in ((256, 256), (256, 176), (256, 768), (2048, 1408), (4096, 12288)):
            r = P.ranks_for(m, k)["budget"]
            self.assertLessEqual(abs(r * (m + k) - m * k), (m + k) / 2 + 1e-9)
            row = P.budget_row("x", m, k)
            self.assertAlmostEqual(row["budget"]["bytes_over_q4g64"], 0.25, delta=0.01)

    def test_q4_and_ternary_bpw(self):
        self.assertAlmostEqual(P.q4g64_bits(256, 256) / 65536, 4.5, places=12)
        self.assertAlmostEqual(P.ternary_bits(4096, 4096) / 4096 ** 2, 1.85, places=3)


class Packing(unittest.TestCase):
    def test_bit_pack_roundtrip(self):
        rng = np.random.default_rng(0)
        s = rng.choice([-1.0, 1.0], size=1003).astype(np.float32)
        self.assertTrue(np.array_equal(P.unpack_bits(P.pack_bits(s), s.size), s))
        self.assertEqual(P.pack_bits(s).size, math.ceil(1003 / 8))

    def test_binary_storage_roundtrip_with_tail_groups(self):
        rng = np.random.default_rng(1)
        for shape, axis in (((256, 88), 1), ((88, 176), 1), ((104, 176), 1), ((5, 130), 1),
                            ((130, 5), 0), ((3, 300), 1), ((256, 128), 1)):
            X = rng.standard_normal(shape).astype(np.float32)
            deq, direct = P.binary_storage_roundtrip(X, axis)
            self.assertTrue(np.array_equal(deq, direct), f"{shape} axis {axis}")

    def test_tail_groups_do_not_zero_real_elements(self):
        # regression: padding mask must only hit the LAST group
        rng = np.random.default_rng(2)
        X = rng.standard_normal((16, 176)).astype(np.float32) + 0.1
        _, S, _ = P.binarize_grouped(X, 1)
        self.assertEqual(int((S == 0).sum()), 0)
        self.assertTrue(np.array_equal(np.sign(S), np.where(X >= 0, 1, -1)))

    def test_binary_is_two_valued_per_group(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((4, 256)).astype(np.float32)
        Q, _, _ = P.binarize_grouped(X, 1)
        for row in range(4):
            for g0 in (0, 128):
                vals = np.unique(np.abs(Q[row, g0:g0 + 128]))
                self.assertEqual(vals.size, 1)


class Metrics(unittest.TestCase):
    def test_kl_zero_for_identical_and_positive_otherwise(self):
        rng = np.random.default_rng(4)
        a = rng.standard_normal((32, 50))
        self.assertAlmostEqual(P.kl_ref_approx(a, a), 0.0, places=12)
        self.assertAlmostEqual(P.kl_ref_approx(a, a + 1.0), 0.0, places=10)  # shift invariance
        self.assertGreater(P.kl_ref_approx(a, 3.0 * a), 0.0)  # temperature change is not invariant
        self.assertGreater(P.kl_ref_approx(a, rng.standard_normal((32, 50))), 0.0)

    def test_kl_manual(self):
        lr = np.log(np.array([[0.5, 0.5]]))
        la = np.log(np.array([[0.9, 0.1]]))
        expect = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
        self.assertAlmostEqual(P.kl_ref_approx(lr, la), expect, places=12)

    def test_cosine_top1_relfrob(self):
        a = np.array([[1.0, 0.0], [0.0, 2.0]])
        self.assertAlmostEqual(P.cosine_rows(a, a), 1.0, places=12)
        self.assertAlmostEqual(P.cosine_rows(a, -a), -1.0, places=12)
        lr = np.array([[0.1, 0.9], [0.7, 0.3], [0.2, 0.8], [0.6, 0.4]])
        la = np.array([[0.2, 0.8], [0.3, 0.7], [0.2, 0.8], [0.4, 0.6]])
        self.assertAlmostEqual(P.top1_agreement(lr, la), 0.5, places=12)
        W = np.ones((3, 3)); Wh = np.zeros((3, 3))
        self.assertAlmostEqual(P.rel_frob(W, Wh), 1.0, places=12)

    def test_dppl_definition_and_gates(self):
        self.assertTrue(P.gates_ok({"dkl": 0.01, "top1": 0.95, "dppl": math.exp(0.01) - 1}))
        self.assertFalse(P.gates_ok({"dkl": 0.04, "top1": 0.95, "dppl": 0.0}))
        self.assertFalse(P.gates_ok({"dkl": 0.01, "top1": 0.80, "dppl": 0.0}))
        self.assertFalse(P.gates_ok({"dkl": 0.01, "top1": 0.95, "dppl": 0.05}))


class Quantizers(unittest.TestCase):
    def test_q4g64_error_bound_and_ternary_codes(self):
        rng = np.random.default_rng(5)
        W = P.synth_weight(rng, 64, 128, "powerlaw_a0.75")
        Q = P.q4g64(W)
        G = W.reshape(64, 2, 64)
        step = (G.max(-1) - G.min(-1)) / 15.0
        err = np.abs(Q.reshape(64, 2, 64) - G).max(-1)
        self.assertTrue(np.all(err <= step / 2 + 2e-3))
        T = P.ternary(W).reshape(64, 2, 64)
        for i in range(64):
            for g in range(2):
                self.assertLessEqual(np.unique(np.abs(T[i, g])).size, 2)  # {0, alpha}

    def test_als_not_worse_than_svd_sign_init(self):
        rng = np.random.default_rng(6)
        for shape in ((64, 64), (64, 176)):
            W = P.synth_weight(rng, *shape, "powerlaw_a1.0")
            rk = P.ranks_for(*shape)
            svd = P.svd_factors(W, max(rk.values()))
            for r in set(rk.values()):
                self.assertLessEqual(P.rel_frob(W, P.als_bmf(W, r, svd)),
                                     P.rel_frob(W, P.svd_sign_binary(svd, r)) + 1e-6)

    def test_lowrank_binary_rank_bound(self):
        rng = np.random.default_rng(7)
        W = P.synth_weight(rng, 64, 96, "powerlaw_a0.5")
        Wh = P.apply_method(W, "lrb_svd_sign")
        self.assertLessEqual(np.linalg.matrix_rank(Wh, tol=1e-3), 32 + 0)


class Determinism(unittest.TestCase):
    def test_seed_42_deterministic(self):
        outs = []
        for _ in range(2):
            rng = np.random.default_rng(P.SEED)
            W = P.synth_weight(rng, 64, 176, "gauss_outlier1pct")
            outs.append([P.apply_method(W, m) for m in P.METHODS])
        for a, b in zip(*outs):
            self.assertTrue(np.array_equal(a, b))
        self.assertEqual(P.SEED, 42)


class ResultsConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(RESULTS) as f:
            cls.R = json.load(f)

    def test_q4g64_single_layer_quality(self):
        # Q4G64 is the calibrated baseline: low reconstruction error on every case
        for c in self.R["single_layer"]["per_case"]:
            q = c["methods"]["q4g64"]
            self.assertLess(q["rel_frob_err"], 0.16, c["shape"] + c["regime"])
            self.assertGreater(q["out_cosine"], 0.98, c["shape"] + c["regime"])

    def test_q4g64_gate_status_recorded(self):
        # Records whether Q4G64 clears the AL-4 logit gates on the synthetic proxy.
        # (Not asserted to pass: see README caveat about the synthetic proxy.)
        for p, dep in (("ds_27layer", "27"), ("qwen_36layer", "36")):
            a = self.R["multilayer_proxy"][p]["aggregate"][dep]["q4g64"]
            self.assertIn("passes_all_gates", a)
            self.assertEqual(a["passes_all_gates"], P.gates_ok(a))

    def test_verdict_matches_measured_numbers(self):
        aggs = {"ds27": (self.R["multilayer_proxy"]["ds_27layer"]["aggregate"], "27"),
                "qwen36": (self.R["multilayer_proxy"]["qwen_36layer"]["aggregate"], "36")}
        verdict, passing, _ = P.decide_verdict(aggs)
        self.assertEqual(verdict, self.R["verdict"])
        self.assertEqual(passing, self.R["passing_c3_variants"])
        # independent recomputation from raw per-regime numbers
        any_pass = False
        for m in P.C3:
            ok_m = True
            for p, dep in (("ds_27layer", "27"), ("qwen_36layer", "36")):
                per = self.R["multilayer_proxy"][p]["per_regime"]
                pooled = {k: float(np.mean([s["depths"][dep][m][k] for s in per]))
                          for k in ("dkl", "top1", "dppl")}
                stored = self.R["multilayer_proxy"][p]["aggregate"][dep][m]
                for k in pooled:
                    self.assertAlmostEqual(pooled[k], stored[k], places=9)
                ok_m &= P.gates_ok(pooled) and all(s["depths"][dep][m]["passes_all_gates"] for s in per)
            any_pass |= ok_m
        self.assertEqual(self.R["verdict"], "PASS TO KERNEL" if any_pass else "KILL ON QUALITY")

    def test_provenance_and_no_fabricated_timings(self):
        pv = self.R["provenance"]
        self.assertEqual(pv["origin"], "CUSTOM")
        self.assertEqual(pv["mechanism_novel"], "YES")
        self.assertIn(pv["hardware_timings"], ("PENDING_M1", "N/A (KILLED_BEFORE_KERNEL)"))
        if self.R["verdict"] == "KILL ON QUALITY":
            self.assertEqual(pv["hardware_timings"], "N/A (KILLED_BEFORE_KERNEL)")
        self.assertEqual(self.R["seed"], 42)


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = unittest.main(verbosity=2, exit=False)
    print(f"test wall time: {time.perf_counter() - t0:.2f}s")
    sys.exit(0 if res.result.wasSuccessful() else 1)
