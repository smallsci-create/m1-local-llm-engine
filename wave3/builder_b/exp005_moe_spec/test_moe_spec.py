#!/usr/bin/env python3
# =============================================================================
# EXP-005 | family: conditional/routing | builder: B | bottleneck: decode
# test_moe_spec.py - CPU/NumPy correctness suite (unittest; run:
#   python3 test_moe_spec.py). Kill criteria (queue.tsv): kill if MoE-Spec
#   speedup over the non-speculative MoE target is < 1.10x at 4K, or if budgeted
#   verification changes greedy output beyond the M4 fidelity floor
# Source ref: https://arxiv.org/abs/2602.16052 | M1 timings: PENDING_M1
# =============================================================================
import os
import shutil
import subprocess
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_spec_budget as mb  # noqa: E402

DS = mb.DEEPSEEK_V2_LITE   # E=64,  k=6, C=9
LG = mb.LING_MINI_2        # E=256, k=8, C=12
PRIORITY = ("position_priority", "position_priority_frequency")


def windows(E, K, n, seed, skew, locality, router):
    rng = np.random.default_rng(seed)
    L = mb.synthetic_router_logits(rng, K, E, skew=skew, locality=locality, n_windows=n)
    return [mb.router_probs(w, router) for w in L]


class TestBudgetConstant(unittest.TestCase):
    def test_C_values(self):
        self.assertEqual(mb.budget_C(6), 9)
        self.assertEqual(mb.budget_C(8), 12)
        self.assertEqual(DS.C, 9)
        self.assertEqual(LG.C, 12)
        self.assertEqual(mb.budget_C(5), 7)


class TestPosition0Exactness(unittest.TestCase):
    """Anchor (position 0) experts and MoE output equal unbudgeted MoE (atol 1e-5)."""

    def _check(self, shape, d_ff, n_shared, router, norm, scale, K, scoring, policy):
        layer = mb.MoELayer.random(96, d_ff, shape.E, shape.k, n_shared=n_shared, seed=K,
                                   router=router, norm_topk_prob=norm, routed_scaling=scale)
        rng = np.random.default_rng(123 + K)
        worst = 0.0
        for i in range(40):
            x = rng.normal(0, 1, (K, 96)).astype(np.float32)
            if i % 2:
                x[1:] = 0.5 * x[:-1] + 0.5 * x[1:]  # locality
            r = mb.compare_forwards(layer, x, K, scoring=scoring, policy=policy)
            b = r["budget"]
            self.assertEqual(sorted(b.ids[0][b.ids[0] >= 0].tolist()), sorted(b.natural_ids[0].tolist()),
                             (shape.name, scoring, policy, "anchor expert set differs"))
            wn = dict(zip(b.natural_ids[0].tolist(), b.natural_w[0].tolist()))
            for e, w in zip(b.ids[0].tolist(), b.w[0].tolist()):
                self.assertAlmostEqual(w, wn[e], delta=1e-6)
            worst = max(worst, r["pos0_spec_vs_naive_maxabs"])
            self.assertLessEqual(r["seq_vs_naive_maxabs"], 1e-5)
        self.assertLessEqual(worst, 1e-5, (shape.name, scoring, policy, worst))

    def test_deepseek_anchor_exact(self):
        for K in (4, 5):
            for scoring in PRIORITY:
                for policy in mb.POLICIES:
                    self._check(DS, 64, 2, "softmax", False, 1.0, K, scoring, policy)

    def test_ling_anchor_exact_sigmoid_renorm(self):
        for K in (4, 5):
            for scoring in PRIORITY:
                for policy in mb.POLICIES:
                    self._check(LG, 32, 1, "sigmoid", True, 2.5, K, scoring, policy)

    def test_plain_prob_sum_does_not_guarantee_anchor(self):
        # Documents why anchor priority is the default: plain prob-sum ranking can
        # drop an anchor expert.
        drops = 0
        for p in windows(LG.E, 5, 200, 3, skew=0.0, locality=0.0, router="sigmoid"):
            b = mb.budget_experts(p, LG.k, scoring="prob_sum")
            if sorted(b.ids[0].tolist()) != sorted(b.natural_ids[0].tolist()):
                drops += 1
        self.assertGreater(drops, 0)


class TestBudgetEnforcement(unittest.TestCase):
    def test_loaded_never_exceeds_C(self):
        for shape, router, norm, scale in ((DS, "softmax", False, 1.0), (LG, "sigmoid", True, 2.5)):
            for K in (2, 3, 4, 5, 6, 8):
                for skew, loc in ((0.0, 0.0), (1.5, 0.0), (1.0, 0.8)):
                    for scoring in mb.SCORINGS:
                        for policy in mb.POLICIES:
                            for p in windows(shape.E, K, 25, 11 + K, skew, loc, router):
                                b = mb.budget_experts(p, shape.k, scoring=scoring, policy=policy,
                                                      norm_topk_prob=norm, routed_scaling=scale)
                                loaded = np.unique(b.ids[b.ids >= 0])
                                self.assertLessEqual(len(loaded), shape.C, (shape.name, K, scoring, policy))
                                self.assertLessEqual(int((b.selected >= 0).sum()), shape.C)
                                self.assertTrue(set(loaded.tolist()) <= set(b.selected[b.selected >= 0].tolist()))
                                if policy == "substitute":
                                    self.assertTrue((b.ids >= 0).all())

    def test_non_binding_budget_is_identity(self):
        for p in windows(DS.E, 1, 20, 5, 1.0, 0.0, "softmax"):
            b = mb.budget_experts(p, DS.k, scoring="position_priority")
            self.assertTrue(np.array_equal(b.ids, b.natural_ids))
            self.assertTrue(np.array_equal(b.w, b.natural_w))


class TestUnionReduction(unittest.TestCase):
    def _mean_union(self, shape, router, K, skew, loc, seed):
        naive, bud = [], []
        for p in windows(shape.E, K, 300, seed, skew, loc, router):
            b = mb.budget_experts(p, shape.k, scoring="position_priority")
            naive.append(len(b.naive_union))
            bud.append(len(b.loaded))
        return float(np.mean(naive)), float(np.mean(bud))

    def test_reduction_uniform_and_skewed_local(self):
        report = []
        for shape, router in ((DS, "softmax"), (LG, "sigmoid")):
            for K in (4, 5):
                for li, (label, skew, loc) in enumerate((("uniform", 0.0, 0.0), ("skewed", 2.0, 0.0),
                                                        ("locality", 0.5, 0.8))):
                    n, bd = self._mean_union(shape, router, K, skew, loc, seed=100 * shape.E + 10 * K + li)
                    report.append("%s K=%d %s: naive union %.2f -> MoE-Spec loaded %.2f (C=%d), reduction %.1f%%"
                                  % (shape.name, K, label, n, bd, shape.C, 100 * (1 - bd / n)))
                    self.assertLessEqual(bd, shape.C)
                    self.assertGreater(n, 1.25 * bd, (shape.name, K, label, n, bd))
                    if label == "uniform":
                        theo = mb.expected_union_uniform(shape.E, shape.k, K)
                        self.assertAlmostEqual(n, theo, delta=0.08 * theo)
        print("\n[union reduction]\n  " + "\n  ".join(report))


class TestDispatchConsistency(unittest.TestCase):
    def test_kernel_equivalent_matches_reference(self):
        cases = 0
        for shape, router, norm, scale in ((DS, "softmax", False, 1.0), (LG, "sigmoid", True, 2.5)):
            for K in (2, 4, 5, 8):
                for skew, loc in ((0.0, 0.0), (2.0, 0.6)):
                    ws = windows(shape.E, K, 30, 77 + K, skew, loc, router)
                    if skew == 0.0:
                        ws.append(np.full((K, shape.E), 1.0 / shape.E, dtype=np.float32))  # exact ties
                    for p in ws:
                        for scoring in mb.SCORINGS:
                            for policy in mb.POLICIES:
                                ref = mb.budget_experts(p, shape.k, scoring=scoring, policy=policy,
                                                        norm_topk_prob=norm, routed_scaling=scale)
                                d = mb.compact_dispatch(p, shape.k, shape.C, scoring, policy, norm, scale)
                                cases += 1
                                self.assertTrue(np.array_equal(d["route_ids"], ref.ids))
                                self.assertEqual(d["route_w"].tobytes(), ref.w.tobytes())  # bit-for-bit
                                self.assertTrue(np.array_equal(d["selected"][: ref.C], ref.selected))
                                n_pairs = int(d["stats"][1])
                                offs = d["seg_offsets"]
                                self.assertEqual(int(offs[0]), 0)
                                self.assertTrue(np.all(np.diff(offs) >= 0))
                                self.assertEqual(int(offs[-1]), n_pairs)
                                sel = d["selected"]
                                n_sel = int(d["stats"][0])
                                if n_sel > 1:
                                    self.assertTrue(np.all(np.diff(sel[:n_sel]) > 0))
                                self.assertLessEqual(int(d["stats"][3]), shape.C)
                                seen = set()
                                for s in range(n_sel):
                                    for q in range(int(offs[s]), int(offs[s + 1])):
                                        t, j = int(d["pair_token"][q]), int(d["pair_slot"][q])
                                        self.assertEqual(int(d["route_ids"][t, j]), int(sel[s]))
                                        self.assertEqual(d["pair_weight"][q], d["route_w"][t, j])
                                        seen.add((t, j))
                                expect = {(t, j) for t in range(K) for j in range(shape.k) if ref.ids[t, j] >= 0}
                                self.assertEqual(seen, expect)
                                if scoring in PRIORITY:
                                    self.assertEqual(int(d["stats"][4]), 1, "anchor_exact flag")
        print("\n[dispatch] kernel-equivalent vs reference cases checked: %d" % cases)

    def test_metal_source_static_syntax(self):
        clang = shutil.which("clang++")
        if clang is None:
            self.skipTest("clang++ not available")
        r = subprocess.run([clang, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Wno-unknown-attributes",
                            "-x", "c++", os.path.join(HERE, "moe_spec_router.metal")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_metal_threadgroup_memory_under_32kb(self):
        import re
        with open(os.path.join(HERE, "moe_spec_router.metal")) as fh:
            s = fh.read()
        sizes = {"MS_MAX_K": 8, "MS_MAX_E": 256, "MS_MAX_KTOP": 16, "MS_MAX_C": 32}
        total = 0
        for m in re.finditer(r"threadgroup\s+(\w+)\s+(\w+)((?:\[\w+\])+);", s):
            n = 1
            for d in re.findall(r"\[(\w+)\]", m.group(3)):
                n *= int(d) if d.isdigit() else sizes[d]
            total += n * {"float": 4, "int": 4, "uchar": 1}[m.group(1)]
        self.assertEqual(total, 28448)
        self.assertLess(total, 32 * 1024)


# -----------------------------------------------------------------------------
# Tiny multi-layer causal MoE LM for speculative decoding tests (CPU NumPy)
# -----------------------------------------------------------------------------
class TinyMoELM:
    def __init__(self, shape, vocab=512, d=64, d_ff=48, n_layers=3, seed=0):
        rng = np.random.default_rng(seed)
        self.V, self.d, self.shape = vocab, d, shape
        self.emb = rng.normal(0, 1.0, (vocab, d)).astype(np.float32)
        self.layers = [mb.MoELayer.random(d, d_ff, shape.E, shape.k, n_shared=1, seed=seed * 10 + i,
                                          router=shape.router, norm_topk_prob=shape.norm_topk_prob,
                                          routed_scaling=shape.routed_scaling) for i in range(n_layers)]
        self.head = rng.normal(0, 1.0 / np.sqrt(d), (d, vocab)).astype(np.float32)

    @staticmethod
    def _norm(x):
        return (x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)).astype(np.float32)

    def _attn(self, x, past):
        # causal single-head attention with a growing KV cache (past tokens)
        kv = x if past is None else np.concatenate([past, x], 0)
        q, kk, v = x, kv, kv
        s = (q @ kk.T) / np.sqrt(self.d)
        T, L = x.shape[0], kv.shape[0]
        mask = np.arange(L)[None, :] > (L - T + np.arange(T))[:, None]
        s = np.where(mask, -1e30, s)
        s = s - s.max(-1, keepdims=True)
        a = np.exp(s)
        a /= a.sum(-1, keepdims=True)
        return (a @ v).astype(np.float32), kv

    def forward(self, tokens, caches=None, mode="naive", scoring="position_priority", policy="substitute",
                sequential=False):
        """mode: 'naive' unbudgeted MoE, 'moespec' C-capped verification."""
        x = self.emb[np.asarray(tokens)]
        new_caches = []
        loaded = []
        for li, layer in enumerate(self.layers):
            past = None if caches is None else caches[li]
            a, kv = self._attn(self._norm(x), past)
            new_caches.append(kv)
            h = x + a
            z = self._norm(h)
            p = layer.probs(z)
            if sequential:  # K=1 sequential reference
                ids, w = mb.natural_routing(p, layer.k, layer.norm_topk_prob, layer.routed_scaling)
                y, _, _ = layer.forward_routed(z, ids, w, sequential=True)
            elif mode == "naive" or len(tokens) == 1:
                ids, w = mb.natural_routing(p, layer.k, layer.norm_topk_prob, layer.routed_scaling)
                y, _, u = layer.forward_routed(z, ids, w)
                loaded.append(u)
            else:
                b = mb.budget_experts(p, layer.k, layer_C(layer), scoring, policy, layer.norm_topk_prob,
                                      layer.routed_scaling)
                y, _, u = layer.forward_routed(z, b.ids, b.w)
                loaded.append(u)
            x = h + y
        logits = (self._norm(x) @ self.head).astype(np.float32)
        return logits, new_caches, loaded


def layer_C(layer):
    return mb.budget_C(layer.k)


def greedy_decode(lm, prompt, n, sequential=True):
    caches = None
    logits, caches, _ = lm.forward(prompt, None, sequential=sequential)
    tok = int(np.argmax(logits[-1]))
    out = [tok]
    while len(out) < n:
        logits, caches, _ = lm.forward([tok], caches, sequential=sequential)
        tok = int(np.argmax(logits[-1]))
        out.append(tok)
    return out


def spec_decode_greedy(lm, prompt, n, gamma, mode, draft_fn, scoring="position_priority"):
    """Self-contained greedy speculative decoding with KV cache trimming."""
    logits, caches, _ = lm.forward(prompt, None)
    pending = int(np.argmax(logits[-1]))
    out = [pending]
    hist = list(prompt) + [pending]
    stats = dict(rounds=0, drafted=0, accepted=0, anchor_mismatch=0, loaded=[])
    while len(out) < n:
        draft = draft_fn(hist, gamma)
        if not draft:
            logits, caches, _ = lm.forward([pending], caches, mode="naive")
            pending = int(np.argmax(logits[-1]))
            out.append(pending)
            hist.append(pending)
            continue
        g = len(draft)
        lg, new_caches, loaded = lm.forward([pending] + list(draft), caches, mode=mode, scoring=scoring)
        # unbudgeted logits for the anchor check
        lg_ref, _, _ = lm.forward([pending] + list(draft), caches, mode="naive")
        if int(np.argmax(lg[0])) != int(np.argmax(lg_ref[0])):
            stats["anchor_mismatch"] += 1
        v = mb.speculative_verify_greedy(draft, lg)
        keep = 1 + v["n_accepted"]
        caches = [c[: c.shape[0] - ((g + 1) - keep)] for c in new_caches]
        stats["rounds"] += 1
        stats["drafted"] += g
        stats["accepted"] += v["n_accepted"]
        stats["loaded"].extend(loaded)
        for t in v["committed"]:
            out.append(t)
            hist.append(t)
        pending = v["committed"][-1]
    return out[:n], stats


def make_drafter(reference, prompt, corrupt_every=0, vocab=512, seed=0):
    hist_prompt = list(prompt)
    """Oracle drafter from a reference continuation, optionally corrupted."""
    rng = np.random.default_rng(seed)
    calls = {"n": 0}

    def draft_fn(hist, gamma):
        pos = len(hist) - len(hist_prompt)  # reference[0] = first generated token
        d = list(reference[pos: pos + gamma])
        if len(d) < gamma:
            return []
        calls["n"] += 1
        if corrupt_every and calls["n"] % corrupt_every == 0:
            j = int(rng.integers(0, gamma))
            d[j] = int((d[j] + 1 + rng.integers(0, vocab - 1)) % vocab)
        return d
    return draft_fn


class TestSpeculativeVerification(unittest.TestCase):
    def _run(self, shape, seed):
        lm = TinyMoELM(shape, seed=seed)
        rng = np.random.default_rng(seed)
        prompt = rng.integers(0, lm.V, 16).tolist()
        ref = greedy_decode(lm, prompt, 96)
        res = {}
        for mode in ("naive", "moespec"):
            out, st = spec_decode_greedy(lm, prompt, 96, 3, mode, make_drafter(ref, prompt, corrupt_every=3, seed=seed))
            res[mode] = (out, st)
        return ref, res

    def test_greedy_naive_spec_is_lossless(self):
        for shape in (DS, LG):
            ref, res = self._run(shape, seed=1)
            out, st = res["naive"]
            self.assertEqual(out, ref, shape.name)
            self.assertGreater(st["rounds"], 5)

    def test_moespec_anchor_lossless_and_fidelity(self):
        lines = []
        for shape in (DS, LG):
            ref, res = self._run(shape, seed=2)
            out, st = res["moespec"]
            self.assertEqual(st["anchor_mismatch"], 0, shape.name + ": anchor logits changed by budgeting")
            match = sum(a == b for a, b in zip(out, ref)) / len(ref)
            pref = 0
            for a, b in zip(out, ref):
                if a != b:
                    break
                pref += 1
            lines.append("%s: greedy token match vs non-spec = %.3f, identical prefix = %d/%d, draft accept %.3f, "
                         "mean loaded experts/layer/round = %.2f (C=%d)"
                         % (shape.name, match, pref, len(ref), st["accepted"] / max(st["drafted"], 1),
                            float(np.mean(st["loaded"])), shape.C))
            self.assertLessEqual(max(st["loaded"]), shape.C)
        print("\n[speculative fidelity, tiny CPU MoE LM]\n  " + "\n  ".join(lines))

    def test_verify_greedy_logic(self):
        lg = np.full((4, 10), -5.0)
        lg[0, 3] = 1
        lg[1, 4] = 1
        lg[2, 5] = 1
        lg[3, 6] = 1
        v = mb.speculative_verify_greedy([3, 4, 5], lg)
        self.assertEqual(v["committed"], [3, 4, 5, 6])
        self.assertEqual(v["n_accepted"], 3)
        v = mb.speculative_verify_greedy([3, 9, 5], lg)
        self.assertEqual(v["committed"], [3, 4])
        self.assertEqual(v["n_accepted"], 1)
        v = mb.speculative_verify_greedy([8, 9, 5], lg)
        self.assertEqual(v["committed"], [3])
        self.assertEqual(v["anchor_token"], 3)

    def test_stochastic_rejection_sampling_matches_target(self):
        rng = np.random.default_rng(0)
        V = 20
        tl = rng.normal(0, 2, (2, V))  # K = 1 draft + 1
        p = mb._softmax64(tl)[0]
        q = mb._softmax64(rng.normal(0, 2, (1, V)))[0]
        N = 40000
        counts = np.zeros(V)
        for _ in range(N):
            x = int(rng.choice(V, p=q))
            r = mb.speculative_verify_stochastic([x], tl, q[None], rng)
            counts[r["committed"][0]] += 1
        emp = counts / N
        tv = 0.5 * np.abs(emp - p).sum()
        print("\n[stochastic] TV(empirical output, target p) = %.4f" % tv)
        self.assertLess(tv, 0.03)

    def test_stochastic_anchor_distribution_exact_under_budget(self):
        lm = TinyMoELM(DS, seed=4)
        rng = np.random.default_rng(4)
        toks = rng.integers(0, lm.V, 8).tolist()
        lg_ref, _, _ = lm.forward(toks, None, mode="naive")
        lg_b, _, _ = lm.forward(toks, None, mode="moespec")
        self.assertLessEqual(float(np.max(np.abs(lg_ref[0] - lg_b[0]))), 1e-5)
        self.assertTrue(np.allclose(mb._softmax64(lg_ref[0]), mb._softmax64(lg_b[0]), atol=1e-6))


class TestBytesMath(unittest.TestCase):
    def test_deepseek_accounting(self):
        a = DS.accounting()
        self.assertEqual(DS.expert_params(), 3 * 2048 * 1408)
        self.assertEqual(DS.moe_layers, 26)
        self.assertAlmostEqual(a["total_params"] / 1e9, 15.706, delta=0.002)
        self.assertAlmostEqual(a["kv_bytes"] / 1e6, 27 * 576 * 2 * 4096 / 1e6, places=6)
        # bytes identity
        self.assertAlmostEqual(a["bytes_k1"], a["always_bytes"] + a["routed_k1_params"] * mb.BPW / 8 + a["kv_bytes"])

    def test_ling_accounting(self):
        a = LG.accounting()
        self.assertEqual(LG.expert_params(), 3 * 2048 * 512)
        self.assertEqual(LG.moe_layers, 19)
        self.assertAlmostEqual(a["kv_bytes"] / 1e6, 20 * 2 * 4 * 128 * 2 * 4096 / 1e6, places=6)

    def test_union_formula(self):
        self.assertAlmostEqual(mb.expected_union_uniform(64, 6, 1), 6.0)
        self.assertAlmostEqual(mb.expected_union_uniform(256, 8, 1), 8.0)
        # Monte-carlo check
        rng = np.random.default_rng(0)
        for E, k, K in ((64, 6, 4), (256, 8, 5)):
            sims = [len(set(np.concatenate([rng.choice(E, k, replace=False) for _ in range(K)]))) for _ in range(4000)]
            self.assertAlmostEqual(np.mean(sims), mb.expected_union_uniform(E, k, K), delta=0.4)
        self.assertAlmostEqual(mb.expected_accepted(0.7, 4), (1 - 0.7 ** 4) / 0.3)

    def test_budget_bytes_monotone_and_capped(self):
        for m in (DS, LG):
            b1 = m.accounting()["bytes_k1"]
            for r in mb.roofline_table(m):
                self.assertGreaterEqual(r["bytes_naive_uniform_GB"] * 1e9, b1 * 0.999)
                self.assertLessEqual(r["bytes_moespec_cap_GB"] * 1e9, m.bytes_for_union(m.C) * 1.0000001)
                self.assertLessEqual(r["blowup_moespec_cap"], r["blowup_naive_uniform"] + 1e-12)
            print("\n[bytes] %s K=1 %.4f GB; K=4 naive uniform blow-up %.3fx, MoE-Spec cap blow-up %.3fx"
                  % (m.name, b1 / 1e9, mb.roofline_table(m)[2]["blowup_naive_uniform"],
                     mb.roofline_table(m)[2]["blowup_moespec_cap"]))


class TestForwardByteReads(unittest.TestCase):
    def test_reads(self):
        layer = mb.MoELayer.random(64, 64, DS.E, DS.k, n_shared=2, seed=9)
        rng = np.random.default_rng(9)
        seq, naive, spec = 0, [], []
        for _ in range(50):
            x = rng.normal(0, 1, (4, 64)).astype(np.float32)
            r = mb.compare_forwards(layer, x, 4)
            seq = r["expert_reads"]["sequential"]
            naive.append(r["expert_reads"]["naive"])
            spec.append(r["expert_reads"]["moespec"])
            self.assertLessEqual(r["expert_reads"]["moespec"], DS.C)
        self.assertEqual(seq, 4 * DS.k)
        print("\n[reads] K=4 DeepSeek-shape layer: sequential K=1 reads %d (sum over 4 steps), naive union mean %.2f, "
              "MoE-Spec mean %.2f" % (seq, float(np.mean(naive)), float(np.mean(spec))))


class TestDryRun(unittest.TestCase):
    def test_dry_run_pending(self):
        r = subprocess.run([sys.executable, os.path.join(HERE, "bench_m1.py"), "--dry-run"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("EXP_ID: EXP-005", r.stdout)
        self.assertIn("STATUS: PENDING_M1", r.stdout)
        self.assertIn(mb.KILL_CRITERIA, r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
