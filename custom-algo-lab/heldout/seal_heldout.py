#!/usr/bin/env python3
"""Wave 5 AL-4 held-out suite sealer / verifier.

  python3 seal_heldout.py --seal     # (AL-4 only, pre-A2) write MANIFEST.sha256 + SEAL.json
  python3 seal_heldout.py --verify   # recompute hashes, compare with manifest + seal (exit 0 = intact)

MANIFEST.sha256 lists SHA-256 of every frozen suite file (everything in this directory except
MANIFEST.sha256, SEAL.json and transient __pycache__). SEAL.json records the manifest's own
SHA-256, the pre-A2 seal timestamp (America/Detroit and UTC) and the file list.
--verify also fails on unexpected extra files in the directory.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import datetime as dt
import hashlib
import json
import os
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = "MANIFEST.sha256"
SEAL = "SEAL.json"
EXCLUDE = {MANIFEST, SEAL}
EXPECTED = ["README.md", "eval_heldout.py", "generate_adversarial_traces.py", "heldout_prompts.jsonl",
            "heldout_shapes.json", "kv_coherence_needle_probe.jsonl", "moe_routing_worstcase.json",
            "seal_heldout.py"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_files():
    out = []
    for name in sorted(os.listdir(HERE)):
        if name in EXCLUDE or name == "__pycache__":
            continue
        if os.path.isfile(os.path.join(HERE, name)):
            out.append(name)
        else:
            out.append(name + "/")
    return out


def manifest_text(files):
    return "".join("%s  %s\n" % (sha256_file(os.path.join(HERE, n)), n) for n in files)


ORIGINAL_SEAL = {
    "sealed_at_local_human": "2026-12-23 02:00:51 PM EST (America/Detroit)",
    "sealed_at_utc": "2026-12-23T19:00:51Z",
    "manifest_sha256": "b27eb2695425e1c2fe7e2fe8f5f0efa81627d5096f56821bfb896220e2f0a138",
    "files": {
        "README.md": "8819550a0e1caae592a4979d47628abd9c7b9e2af3fea6a2c525a6c8caa3f44b",
        "eval_heldout.py": "b9c9e5d2906e1b03f438f5297fb51a202f99c7e5460c7206a2b9a26461eca9f7",
        "generate_adversarial_traces.py": "3fd5a1f87fee8cc94e1267d92cab3a00386230d8e3fe033a846453c498d5bea6",
        "heldout_prompts.jsonl": "9033ce896919ef2b85abeccb2433ea605606506eba518929aeb8a5b14f972728",
        "heldout_shapes.json": "2b15bfd01e7fa51a5274fa79c5db1a93b7a49c2d4abbe2b3d61c9df81610a54d",
        "moe_routing_worstcase.json": "68109e40276ba09af1a5f835446713d6ed4e8fba037965793960e624d60c84ef",
        "seal_heldout.py": "fb6fb671e9924bbd333e901e08d5527804f4cf68c04f7f05cd015e5b182ac40d",
    },
}


def seal(reseal_reason=None):
    files = list_files()
    missing = [f for f in EXPECTED if f not in files]
    if missing:
        print("SEAL|FAIL|missing=%s" % missing)
        return 1
    text = manifest_text(files)
    with open(os.path.join(HERE, MANIFEST), "w", encoding="utf-8") as f:
        f.write(text)
    now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    now_local = now_utc.astimezone(ZoneInfo("America/Detroit"))
    rec = {
        "suite": "wave5-heldout-adversarial",
        "sealed_by": "AL-4 Adversarial Evaluator",
        "phase": "PRE-A2 (built and sealed before Phase A2 / A3 prototype work begins)",
        "sealed_at_local": now_local.isoformat(),
        "sealed_at_local_human": now_local.strftime("%Y-%m-%d %I:%M:%S %p ") + now_local.tzname() + " (America/Detroit)",
        "sealed_at_utc": now_utc.isoformat().replace("+00:00", "Z"),
        "manifest_file": MANIFEST,
        "manifest_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "files": {n: sha256_file(os.path.join(HERE, n)) for n in files},
        "access": "DO NOT READ: AL-2 / AL-3 FORBIDDEN",
        "policy": "Any change to a listed file, or any added/removed file, after this timestamp is tampering or post-A2 modification and invalidates A5 results until AL-4 re-seals with a written justification.",
    }
    if reseal_reason:
        cur = {n: sha256_file(os.path.join(HERE, n)) for n in files}
        unchanged = sorted(n for n, h in ORIGINAL_SEAL["files"].items() if cur.get(n) == h)
        changed = sorted(n for n, h in ORIGINAL_SEAL["files"].items() if n in cur and cur.get(n) != h)
        added = sorted(n for n in cur if n not in ORIGINAL_SEAL["files"])
        rec["reseal"] = {
            "reason": reseal_reason,
            "resealed_by": "AL-4 Adversarial Evaluator",
            "original_pre_a2_seal": {k: v for k, v in ORIGINAL_SEAL.items()},
            "unchanged_since_original_seal": unchanged,
            "changed_since_original_seal": changed,
            "added_since_original_seal": added,
        }
        rec["phase"] = "PRE-A2 original seal preserved; AL-4 amendment adding the independent KV-coherence needle probe"
    with open(os.path.join(HERE, SEAL), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
        f.write("\n")
    print("SEAL|WRITTEN|sealed_at=%s|manifest_sha256=%s|files=%d" % (rec["sealed_at_local_human"], rec["manifest_sha256"], len(files)))
    return 0


def verify():
    ok = True
    mp, sp = os.path.join(HERE, MANIFEST), os.path.join(HERE, SEAL)
    if not (os.path.exists(mp) and os.path.exists(sp)):
        print("VERIFY|FAIL|manifest or seal missing")
        return 1
    seal_rec = json.load(open(sp, encoding="utf-8"))
    man_bytes = open(mp, "rb").read()
    man_sha = hashlib.sha256(man_bytes).hexdigest()
    same = man_sha == seal_rec["manifest_sha256"]
    ok &= same
    print("VERIFY|MANIFEST_SHA256|%s|recorded=%s|actual=%s" % ("OK" if same else "MISMATCH", seal_rec["manifest_sha256"], man_sha))
    listed = {}
    for line in man_bytes.decode("utf-8").splitlines():
        if line.strip():
            h, n = line.split("  ", 1)
            listed[n] = h
    present = list_files()
    for n, h in sorted(listed.items()):
        p = os.path.join(HERE, n)
        if not os.path.exists(p):
            ok = False
            print("VERIFY|FILE|MISSING|%s" % n)
            continue
        a = sha256_file(p)
        good = a == h and seal_rec["files"].get(n) == h
        ok &= good
        print("VERIFY|FILE|%s|%s|sha256=%s" % ("OK" if good else "MODIFIED", n, a))
    for n in present:
        if n not in listed:
            ok = False
            print("VERIFY|FILE|UNEXPECTED|%s" % n)
    for n in EXPECTED:
        if n not in listed:
            ok = False
            print("VERIFY|FILE|EXPECTED_NOT_LISTED|%s" % n)
    if os.path.isdir(os.path.join(HERE, "__pycache__")):
        print("VERIFY|NOTE|__pycache__ present (transient, not sealed)")
    print("VERIFY|SEAL|sealed_at=%s|phase=%s" % (seal_rec.get("sealed_at_local_human"), seal_rec.get("phase")))
    rs = seal_rec.get("reseal")
    if rs:
        o = rs["original_pre_a2_seal"]
        print("VERIFY|ORIGINAL_SEAL|sealed_at=%s|manifest_sha256=%s" % (o["sealed_at_local_human"], o["manifest_sha256"]))
        for n, h in sorted(o["files"].items()):
            p = os.path.join(HERE, n)
            cur = sha256_file(p) if os.path.exists(p) else None
            print("VERIFY|VS_ORIGINAL|%s|%s" % ("UNCHANGED" if cur == h else "CHANGED", n))
        print("VERIFY|RESEAL|reason=%s|added=%s" % (rs["reason"], ",".join(rs["added_since_original_seal"])))
    print("VERIFY|SUMMARY|status=%s|files=%d" % ("INTACT" if ok else "TAMPERED", len(listed)))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--seal", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--reseal-reason", default=None, help="with --seal: record an AL-4 amendment and preserve the original pre-A2 seal record")
    a = ap.parse_args()
    return seal(a.reseal_reason) if a.seal else verify()


if __name__ == "__main__":
    sys.exit(main())
