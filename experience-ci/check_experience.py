#!/usr/bin/env python3
"""check_experience.py - enforce EXPERIENCE.md format, append-only history, and its machine-checkable rules.

Standard library only. Exit 0 = PASS (warnings allowed), 1 = FAIL, 2 = usage/IO error.
The script lives in experience-ci/ (not tools/) so it does not add to tools/ while Integrator's
uncommitted tools/ files are pending; move it to tools/check_experience.py when committing if preferred.

Checks
------
F  Format: each '## N.' entry in EXPERIENCE.md has exactly 4 non-blank lines, starting with
   "- **What failed:**", "- **Evidence:**", "- **Rule:**", "- **Enforced by:**" in that order.
A  Append-only: every entry on the baseline (--baseline-ref, default origin/main) must still be
   present byte-for-byte and in the same order; new entries may only be appended. If the baseline
   ref cannot be resolved the check FAILS unless --allow-no-baseline is given.
L  Lock: EXPERIENCE.sha256 (next to EXPERIENCE.md), if present, must match the file.
E  Evidence: every ci_results/... path and every 7-40 hex commit SHA cited on an Evidence line
   must exist (path on disk, SHA in git).
R1 Pipeline names: every literal passed to make_pipeline(...) in engine/ must be declared as
   "kernel void <name>" in engine/*.metal (catches the ternary_g160_gemv_f16 typo).
R2 KV default: Metal real-weight E2E default KV format must be fp32 (FAIL otherwise). The CPU
   model_runner default "--kv-fmt q8" and the missing real-weight outlier regression test are WARNs.
R3 Float32 reference: CI must run tools/verify_mlx_f32_diag.py, which must cast mlx-lm params to
   float32 and check verified_f32.
R4 #10a kill: custom-algo-lab/lm_head_svd_real_report.md must exist with the KILL verdict and five
   r=256 energies all < 0.85; Markdown docs saying #10a is "not killed" or a real-weight PASS are WARNs.
R5 No destructive git in scripts: scripts under experience-ci/, tools/ and .github/workflows/ must not contain
   a worktree-wide checkout/restore of '.', reset with --hard, or forced clean (quoted for the scanner)
   (comment lines ignored). Guards the EXPERIENCE.md entry 5 rule: never revert changes you did not make.

Usage
-----
    python3 experience-ci/check_experience.py [--root PATH] [--baseline-ref REF]
        [--allow-no-baseline] [--write-lock] [--strict]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

EXP = "EXPERIENCE.md"
LOCK = "EXPERIENCE.sha256"
LABELS = ["- **What failed:**", "- **Evidence:**", "- **Rule:**", "- **Enforced by:**"]
ENTRY_HEAD_RE = re.compile(r"^##\s+\d+\.\s")
SKIP_PARTS = {".git", "node_modules", ".venv", "listening-post-src", "checkpoints"}
SKIP_PREFIX = ("paper-scout/", "local-ai-news", "lart-sweep/", "algo-discovery", "mke", "harness2-research")


def parse_entries(text: str):
    lines = text.splitlines()
    entries, errors = [], []
    heads = [n for n, l in enumerate(lines) if ENTRY_HEAD_RE.match(l)]
    if not heads:
        return [], ["no '## N.' entry headings found"]
    for l in lines[:heads[0]]:
        if l.startswith("- **"):
            errors.append(f"entry line before the first heading: {l[:60]}")
    for k, start in enumerate(heads):
        end = heads[k + 1] if k + 1 < len(heads) else len(lines)
        body = [l for l in lines[start + 1:end] if l.strip()]
        title = lines[start].strip()
        if len(body) != 4:
            errors.append(f"entry '{title}': expected exactly 4 non-blank lines, found {len(body)}")
            continue
        for j, lab in enumerate(LABELS):
            if not body[j].startswith(lab):
                errors.append(f"entry '{title}': line {j + 1} must start with '{lab}'")
        entries.append("\n".join([title] + body))
    return entries, errors


def git(root: Path, *args):
    p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return p.returncode, p.stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--baseline-ref", default="origin/main")
    ap.add_argument("--allow-no-baseline", action="store_true")
    ap.add_argument("--write-lock", action="store_true", help="write EXPERIENCE.sha256 for the current file")
    ap.add_argument("--strict", action="store_true", help="treat warnings as failures")
    a = ap.parse_args(argv)
    root = a.root
    fails, warns, oks = [], [], []

    exp = root / EXP
    if not exp.is_file():
        print(f"FAIL: {EXP} missing")
        return 1
    text = exp.read_text(encoding="utf-8")
    sha = hashlib.sha256(exp.read_bytes()).hexdigest()
    if a.write_lock:
        (root / LOCK).write_text(f"{sha}  {EXP}\n", encoding="utf-8")
        print(f"wrote {LOCK}: {sha}")

    entries, errs = parse_entries(text)
    if errs:
        fails += [f"F format: {e}" for e in errs]
    else:
        oks.append(f"F format: {len(entries)} entries, 4 labelled lines each")

    lock = root / LOCK
    if lock.is_file():
        want = lock.read_text(encoding="utf-8").split()[0]
        if want != sha:
            fails.append(f"L lock: {EXP} sha256 {sha[:12]} != {LOCK} {want[:12]}")
        else:
            oks.append(f"L lock: sha256 matches {LOCK}")
    else:
        warns.append(f"L lock: {LOCK} not present")

    rc, base = git(root, "show", f"{a.baseline_ref}:{EXP}")
    if rc != 0:
        rc_ref, _ = git(root, "rev-parse", "--verify", "--quiet", f"{a.baseline_ref}^{{commit}}")
        if rc_ref != 0:
            msg = f"A append-only: baseline ref '{a.baseline_ref}' not found"
            (warns if a.allow_no_baseline else fails).append(msg)
        else:
            oks.append(f"A append-only: {EXP} not yet on {a.baseline_ref}; first version (bootstrap)")
    else:
        base_entries, base_errs = parse_entries(base)
        if base_errs:
            fails.append(f"A append-only: baseline {EXP} on {a.baseline_ref} is malformed")
        elif entries[:len(base_entries)] != base_entries:
            changed = [i + 1 for i, b in enumerate(base_entries) if i >= len(entries) or entries[i] != b]
            fails.append(f"A append-only: existing entries changed, deleted or reordered vs {a.baseline_ref}: entries {changed}")
        else:
            oks.append(f"A append-only: all {len(base_entries)} baseline entries unchanged; {len(entries) - len(base_entries)} appended")

    # E evidence references
    ev_bad, n_paths, n_shas = [], 0, 0
    for e in entries:
        ev = [l for l in e.splitlines() if l.startswith("- **Evidence:**")]
        for l in ev:
            for p in re.findall(r"ci_results/[\w./-]+", l):
                p = p.rstrip(".")
                n_paths += 1
                if not (root / p).exists():
                    ev_bad.append(f"evidence path not found: {p}")
            for s in re.findall(r"`([0-9a-f]{7,40})`", l):
                n_shas += 1
                rc_s, _ = git(root, "cat-file", "-e", f"{s}^{{commit}}")
                if rc_s != 0:
                    ev_bad.append(f"evidence commit not found in git: {s}")
    if ev_bad:
        fails += [f"E evidence: {b}" for b in ev_bad]
    else:
        oks.append(f"E evidence: {n_paths} ci_results paths and {n_shas} commit SHAs cited all exist")

    metal_dir = root / "engine"
    kernels = set()
    for m in metal_dir.glob("*.metal"):
        kernels |= set(re.findall(r"\bkernel\s+void\s+([A-Za-z_]\w*)", m.read_text(encoding="utf-8", errors="replace")))
    bad, n_calls = [], 0
    srcs = sorted(list(metal_dir.glob("*.mm")) + list(metal_dir.glob("*.cpp")) + list(metal_dir.glob("*.hpp")))
    for src in srcs:
        for n, line in enumerate(src.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if line.lstrip().startswith("//"):
                continue
            for m in re.finditer(r"make_pipeline\s*\([^;]*?,\s*\"([^\"]+)\"\s*\)", line):
                n_calls += 1
                if m.group(1) not in kernels:
                    bad.append(f"{src.relative_to(root)}:{n}: pipeline '{m.group(1)}' is not a declared kernel")
    if not kernels or n_calls == 0:
        fails.append("R1 pipeline names: no kernels or no make_pipeline calls found")
    elif bad:
        fails += [f"R1 pipeline names: {b}" for b in bad]
    else:
        oks.append(f"R1 pipeline names: {n_calls} make_pipeline names all declared ({len(kernels)} kernels)")

    host = metal_dir / "engine_host.mm"
    if host.is_file():
        h = host.read_text(encoding="utf-8", errors="replace")
        m = re.search(r'std::string\s+e2e_kv_fmt\s*=\s*"([^"]+)"', h)
        if not m:
            hard = h.count("kv_fmt=FP32")
            if hard and "kv_fmt=Q8" not in h and "OUTLIER_SAFE_KV" not in h:
                oks.append(f"R2 KV default: Metal real-weight E2E is hardwired to FP32 KV ({hard} kv_fmt=FP32 lines, no Q8/outlier KV path)")
            else:
                warns.append("R2 KV default: Metal E2E default kv fmt not found in engine_host.mm")
        elif m.group(1).lower() != "fp32":
            fails.append(f"R2 KV default: Metal E2E default kv fmt is '{m.group(1)}', expected 'fp32'")
        else:
            oks.append("R2 KV default: Metal E2E default kv fmt = fp32")
    mr = metal_dir / "model_runner.cpp"
    if mr.is_file():
        m = re.search(r'std::string\s+kv_fmt_str\s*=\s*"([^"]+)"', mr.read_text(encoding="utf-8", errors="replace"))
        if m and m.group(1).lower() == "q8":
            warns.append("R2 KV default: CPU model_runner default --kv-fmt is 'q8' (naive Q8_G32); open item")
    warns.append("R2 KV default: no real-weight outlier-channel KV regression test in CI yet (gap)")

    wf = root / ".github/workflows/m1-ci.yml"
    diag = root / "tools/verify_mlx_f32_diag.py"
    if not wf.is_file():
        fails.append("R3 float32 reference: .github/workflows/m1-ci.yml missing")
    elif "tools/verify_mlx_f32_diag.py" not in wf.read_text(encoding="utf-8", errors="replace"):
        fails.append("R3 float32 reference: CI does not run tools/verify_mlx_f32_diag.py")
    elif not diag.is_file():
        fails.append("R3 float32 reference: tools/verify_mlx_f32_diag.py missing")
    else:
        d = diag.read_text(encoding="utf-8", errors="replace")
        if "astype(mx.float32)" in d and "verified_f32" in d:
            oks.append("R3 float32 reference: CI runs verify_mlx_f32_diag.py (float32 cast + verified_f32)")
        else:
            fails.append("R3 float32 reference: verify_mlx_f32_diag.py lacks float32 cast / verified_f32 check")

    rep = root / "custom-algo-lab/lm_head_svd_real_report.md"
    if not rep.is_file():
        fails.append("R4 #10a: custom-algo-lab/lm_head_svd_real_report.md missing (kill evidence)")
    else:
        r = rep.read_text(encoding="utf-8", errors="replace")
        energies = [float(x) for x in re.findall(r"energy_ratio=([0-9.]+)", r)]
        m = re.search(r"Gate-script `r=256` values[^:]*:\s*([0-9.,\s]+?)\s+at", r)
        table = [float(x) for x in re.findall(r"\d\.\d+", m.group(1))] if m else []
        vals = sorted(set(round(e, 6) for e in energies + table))
        if "KILL" not in r:
            fails.append("R4 #10a: kill report no longer contains the KILL verdict")
        elif len(vals) < 5:
            fails.append(f"R4 #10a: expected 5 real-head r=256 energies in kill report, found {len(vals)}: {vals}")
        elif any(v >= 0.85 for v in vals):
            fails.append(f"R4 #10a: kill report lists an energy >= 0.85 ({vals})")
        else:
            oks.append(f"R4 #10a: kill report present, KILL verdict, r=256 energies {vals} all < 0.85")
    claim_res = [
        re.compile(r"#?10a\b[^\n]{0,80}\bnot killed\b", re.I),
        re.compile(r"^\|\s*#?10a\s*\|\s*not killed", re.I),
        re.compile(r"#?10a\b[^\n]{0,60}real[- ]weight[^\n]{0,40}\bPASS", re.I),
    ]
    hits = []
    for md in sorted(root.rglob("*.md")):
        rel = str(md.relative_to(root))
        if set(Path(rel).parts) & SKIP_PARTS or rel.startswith(SKIP_PREFIX) or rel == EXP:
            continue
        for n, line in enumerate(md.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if "10a" in line and any(c.search(line) for c in claim_res):
                hits.append(f"{rel}:{n}: {line.strip()[:120]}")
    if hits:
        warns += [f"R4 #10a: stale wording: {h}" for h in hits]
    else:
        oks.append("R4 #10a: no doc claims #10a is not killed or a real-weight PASS")


    # R5 destructive git commands in repo test/CI scripts
    r5_pats = [
        re.compile(r"\bgit\b(?:\s+-[cC]\s+\S+)*\s+checkout\b[^\n|;&]*\s(?:--\s+)?\.(?:\s|$|[|;&)])"),
        re.compile(r"\bgit\b(?:\s+-[cC]\s+\S+)*\s+restore\b(?![^\n]*--staged\b)[^\n|;&]*\s(?:--\s+)?\.(?:\s|$|[|;&)])"),
        re.compile(r"\bgit\b(?:\s+-[cC]\s+\S+)*\s+reset\b[^\n|;&]*--hard\b"),
        re.compile(r"\bgit\b(?:\s+-[cC]\s+\S+)*\s+clean\b[^\n|;&]*\s-[a-zA-Z]*f"),
    ]
    r5_hits, r5_scanned = [], 0
    for d in ("experience-ci", "tools", ".github/workflows"):
        base_d = root / d
        if not base_d.is_dir():
            continue
        for f in sorted(base_d.rglob("*")):
            if not f.is_file() or f.suffix not in {".sh", ".py", ".yml", ".yaml", ".bash", ""}:
                continue
            if "__pycache__" in f.parts:
                continue
            r5_scanned += 1
            for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                if any(p.search(line) for p in r5_pats):
                    r5_hits.append(f"{f.relative_to(root)}:{n}: {line.strip()[:120]}")
    if r5_hits:
        fails += [f"R5 no destructive git: {h}" for h in r5_hits]
    else:
        oks.append(f"R5 no destructive git: {r5_scanned} scripts in experience-ci/, tools/, .github/workflows/ contain no worktree-wide checkout/restore/reset --hard/clean")

    for s in oks:
        print("PASS " + s)
    for s in warns:
        print("WARN " + s)
    for s in fails:
        print("FAIL " + s)
    rc_out = 1 if fails or (a.strict and warns) else 0
    print(f"check_experience: {'PASS' if rc_out == 0 else 'FAIL'} ({len(fails)} fail, {len(warns)} warn) sha256({EXP})={sha}")
    return rc_out


if __name__ == "__main__":
    sys.exit(main())
