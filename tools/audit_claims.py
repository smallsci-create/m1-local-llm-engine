#!/usr/bin/env python3
"""audit_claims.py - claim-language auditor for the Apple M1 16 GB local LLM project.

Standard library only. Exit code 0 = PASS, 1 = violations found, 2 = usage/IO error.

Rules
-----
UNQUALIFIED_COMPARATIVE
    Comparative performance wording (beats, faster than, outperforms, crushes,
    exceeds; case-insensitive, whole word/phrase) must be accompanied by a
    hardware/caveat tag on the same line or in the enclosing prose paragraph:
    MEASURED_M1, CI_MEASURED_M1, PROJECTED, PENDING_M1, byte-cap, theoretical.
    Markdown table rows are judged on that row only. Fenced code is skipped.

BARE_TOK_S
    A numeric tok/s claim in a Markdown table row, or in a prose/list/quote line
    of a report, must carry PENDING_M1, PROJECTED, CI_MEASURED_M1 or MEASURED_M1
    (on the row for tables; on the line or enclosing paragraph for prose).
    Numeric tok/s claims are:
      * a number written with the unit:  "60 tok/s", "60-100 tok/s", "~45.2 tok/s",
        ">= 60 tok/s", "100+ tok/s", "27.5 -> 18.3 tok/s";
      * a bare number in a table column whose header names tok/s, or in a table
        under a heading/caption that says the table reports tok/s.
    Bare unit references with no number ("throughput in tok/s", header
    "| Decode (tok/s) |") are not claims.

Usage
-----
    python3 tools/audit_claims.py [--root PATH] [--json] [FILE ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

TARGET_PATTERNS = [
    "STATUS.md",
    "architecture/*.md",
    "custom-algo-lab/**/*.md",
    "m1_instrumentation/protocol.md",
    "engine/README.md",
]
EXCLUDE_DIRS = {".venv", "venv", "node_modules", ".git", "site-packages", "__pycache__"}

MD = r"[*_`]*"          # optional markdown emphasis / code marks
NUM = r"\d[\d,]*(?:\.\d+)?"

COMPARATIVE_RE = re.compile(
    r"\b(?:beats|faster\s+than|outperforms|crushes|exceeds)\b", re.IGNORECASE)

# tags may be wrapped in backticks/bold/italics; underscores are part of the tag
COMP_TAG_RE = re.compile(
    r"(?:CI_)?MEASURED_M1|PENDING_M1|PROJECTED|\bbyte[-_ ]cap\b|\btheoretical(?:ly)?\b",
    re.IGNORECASE)
TOK_TAG_RE = re.compile(r"(?:CI_)?MEASURED_M1|PENDING_M1|PROJECTED", re.IGNORECASE)
# Status tags that, placed in a table's header row or its immediately preceding
# heading/caption, cover every row of that table.
TABLE_SCOPE_TAG_RE = re.compile(
    r"(?:CI_)?MEASURED_M1|PENDING_M1|PROJECTED|\bbyte[-_ ]cap\b", re.IGNORECASE)

# Tuning 1: 'exceeds' about memory / byte / RAM limits is not a performance claim.
EXCEEDS_RE = re.compile(r"\bexceeds\b", re.IGNORECASE)
MEMORY_CTX_RE = re.compile(
    r"\b(?:GB|MB|KB|GiB|MiB|RAM|memory|budget|ceiling|maxBufferLength|maxThreadsPerThreadgroup)\b"
    r"|GB/tok|MB/tok|B/tok|bytes?\b",
    re.IGNORECASE)

# Tuning 2: project targets / goals and cited survey baselines.
TARGET_GOAL_RE = re.compile(r"\b(?:targets?|goals?)\b", re.IGNORECASE)
TARGET_WINDOW = 60
SURVEY_WORD_RE = re.compile(r"\bsurvey\b", re.IGNORECASE)
SURVEY_FIGURE_RE = re.compile(
    r"\bsurvey(?:'s)?\s+(?:figures?|references?|baselines?|values?|numbers?)\b"
    r"|\b(?:figures?|references?|baselines?|values?|numbers?)\s+(?:from|in|of)\s+(?:the\s+)?(?:kernel\s+)?survey\b"
    r"|\b(?:kernel\s+)?survey\s+(?:1K|2K|4K|\d)"
    r"|\bfrom\s+the\s+(?:kernel\s+)?survey\b",
    re.IGNORECASE)

# Tuning 4: historical ledger rows that record a killed / asserted-only claim.
HISTORICAL_RE = re.compile(r"\bKILLED\b|\bASSERTED-ONLY\b")

UNIT = r"(?:tok|tokens?)\s*/\s*s(?:ec)?\b"
NUMTOK_RE = re.compile(
    r"(?<![\w.])" + MD + r"(?:(?:>=|<=|≥|≤|>|<|~|≈|about)\s*)?" + MD
    + NUM + MD + r"\s*\+?" + MD
    + r"(?:\s*(?:-|–|—|−|to|->|→)\s*" + MD + NUM + MD + r")?"
    + r"\s*" + MD + r"\s*" + UNIT,
    re.IGNORECASE)
TOK_UNIT_RE = re.compile(UNIT, re.IGNORECASE)
CELL_NUM_RE = re.compile(r"(?<![\w.])" + NUM)

THROUGHPUT_HDR_RE = re.compile(
    r"\b(?:projections?|projected|proj|ceilings?|throughput|efficiency|tok/s)\b", re.IGNORECASE)
CAP_HDR_RE = re.compile(r"\b(?:caps?|improvement|gain|share|saved)\b", re.IGNORECASE)
SECONDS_HDR_RE = re.compile(r"\(\s*s\s*\)|\bseconds\b|\bsaved\b", re.IGNORECASE)

FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
LIST_RE = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+")
SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")
HR_RE = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")



def strip_md(s: str) -> str:
    return re.sub(r"[*`]", "", s).strip()


def split_cells(line: str):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", s)]


def is_table_line(line: str) -> bool:
    return "|" in line and line.strip() != ""


def is_sep_row(line: str) -> bool:
    if "|" not in line and "-" not in line:
        return False
    cells = split_cells(line)
    return bool(cells) and all(SEP_CELL_RE.match(c.replace(" ", "")) for c in cells) and any("-" in c for c in cells)


def excerpt(line: str, width: int = 220) -> str:
    s = " ".join(line.strip().split())
    return s if len(s) <= width else s[: width - 1] + "…"


class Line:
    __slots__ = ("no", "raw", "code", "kind", "block", "table", "row_role", "caption",
                 "heading", "ancestors")

    def __init__(self, no, raw):
        self.no = no
        self.raw = raw
        self.code = False
        self.kind = "prose"      # prose | heading | table | blank | hr
        self.block = None       # paragraph id for prose
        self.table = None       # table id
        self.row_role = None    # header | sep | data
        self.caption = ""       # caption text immediately preceding a table
        self.heading = ""       # nearest preceding heading text
        self.ancestors = ""     # enclosing higher-level headings (diagnostics)


def classify(lines):
    """Mark code fences, tables, headings and paragraph blocks."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    for ln in lines:
        m = FENCE_RE.match(ln.raw)
        if in_fence:
            ln.code = True
            if m and m.group(1)[0] == fence_char and len(m.group(1)) >= fence_len \
                    and ln.raw.strip() == m.group(1):
                in_fence = False
            continue
        if m:
            in_fence = True
            fence_char = m.group(1)[0]
            fence_len = len(m.group(1))
            ln.code = True
            continue

    n = len(lines)
    i = 0
    table_id = 0
    last_heading = ""
    hstack = []  # (level, text) of enclosing headings
    while i < n:
        ln = lines[i]
        if ln.code:
            i += 1
            continue
        if not ln.raw.strip():
            ln.kind = "blank"
            i += 1
            continue
        if HR_RE.match(ln.raw):
            ln.kind = "hr"
            i += 1
            continue
        if HEADING_RE.match(ln.raw):
            ln.kind = "heading"
            hm = HEADING_RE.match(ln.raw)
            last_heading = strip_md(hm.group(2))
            level = len(hm.group(1))
            while hstack and hstack[-1][0] >= level:
                hstack.pop()
            hstack.append((level, last_heading))
            i += 1
            continue
        # table: a run of pipe lines containing a separator row as 2nd line,
        # or (lenient) any run of >=2 pipe lines
        if is_table_line(ln.raw):
            j = i
            while j < n and not lines[j].code and is_table_line(lines[j].raw):
                j += 1
            run = lines[i:j]
            has_sep = len(run) >= 2 and is_sep_row(run[1].raw)
            if has_sep or len(run) >= 2:
                table_id += 1
                # caption: nearest preceding non-blank prose line(s) since heading
                # Look back over blank lines to the nearest caption line, but do
                # not cross a heading or an earlier table.
                cap_lines = []
                k = i - 1
                while k >= 0:
                    prev = lines[k]
                    if prev.code or prev.kind == "heading":
                        break
                    if not prev.raw.strip():
                        if cap_lines:
                            break
                        k -= 1
                        continue
                    if prev.kind == "table" or is_table_line(prev.raw):
                        break
                    cap_lines.append(prev.raw)
                    if len(cap_lines) >= 3:
                        break
                    k -= 1
                caption = " ".join(reversed(cap_lines))
                anc = " || ".join(t for _, t in hstack[:-1])
                for idx, r in enumerate(run):
                    r.kind = "table"
                    r.table = table_id
                    r.caption = caption
                    r.heading = last_heading
                    r.ancestors = anc
                    if idx == 0:
                        r.row_role = "header"
                    elif is_sep_row(r.raw):
                        r.row_role = "sep"
                    else:
                        r.row_role = "data"
                i = j
                continue
        i += 1

    # paragraphs: consecutive prose lines; list items, headings start new blocks
    block = 0
    prev_prose = False
    for ln in lines:
        if ln.code or ln.kind in ("blank", "hr", "table"):
            prev_prose = False
            continue
        if ln.kind == "heading":
            block += 1
            ln.block = block
            prev_prose = False
            continue
        starts_item = bool(LIST_RE.match(ln.raw))
        if not prev_prose or starts_item:
            block += 1
        ln.block = block
        prev_prose = True
    return lines


def clause_around(text: str, start: int, end: int) -> str:
    """Sentence/clause containing text[start:end] (split on . ; : and sentence breaks)."""
    left = 0
    for m in re.finditer(r"[;:]\s|[.!?]\s+(?=[A-Z`*(\d])", text[:start]):
        left = m.end()
    right = len(text)
    m = re.search(r"[;:]\s|[.!?](?:\s|$)", text[end:])
    if m:
        right = end + m.start()
    return text[left:right]


def exceeds_is_memory(text: str, m) -> bool:
    clause = clause_around(text, m.start(), m.end())
    if MEMORY_CTX_RE.search(clause):
        return True
    window = text[max(0, m.start() - 80): m.end() + 80]
    return bool(MEMORY_CTX_RE.search(window))


def tok_mentions_exempt(text: str):
    """Return (kept, exempted) numeric tok/s matches in text.

    A match is exempt when it is explicitly a project target/goal (the words
    target/goal appear within TARGET_WINDOW chars before it on the same line or
    in its clause) or a cited survey baseline/figure (survey wording right before
    it, or survey figure/reference wording in its clause).
    """
    kept, exempt = [], []
    for m in NUMTOK_RE.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        before = text[max(line_start, m.start() - TARGET_WINDOW): m.start()]
        clause = clause_around(text, m.start(), m.end())
        near_before = text[max(line_start, m.start() - 30): m.start()]
        if TARGET_GOAL_RE.search(before) or TARGET_GOAL_RE.search(clause.split(m.group(0))[0] if m.group(0) in clause else ""):
            exempt.append(m)
        elif SURVEY_FIGURE_RE.search(near_before) or SURVEY_FIGURE_RE.search(clause):
            exempt.append(m)
        else:
            kept.append(m)
    return kept, exempt


def audit_file(path: Path, rel: str):
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [Line(i + 1, raw) for i, raw in enumerate(text.splitlines())]
    classify(lines)

    blocks = {}
    for ln in lines:
        if ln.block is not None:
            blocks.setdefault(ln.block, []).append(ln)
    block_text = {b: "\n".join(x.raw for x in xs) for b, xs in blocks.items()}

    # table metadata: header cells, tok/s columns, table-level tok/s declaration
    tables = {}
    for ln in lines:
        if ln.kind == "table":
            tables.setdefault(ln.table, []).append(ln)
    tmeta = {}
    for tid, rows in tables.items():
        header = split_cells(rows[0].raw) if rows[0].row_role == "header" else []
        tok_cols = {ci for ci, c in enumerate(header) if TOK_UNIT_RE.search(c)}
        # A caption/heading that merely mentions tok/s (e.g. "decode tok/s
        # improvement ceilings", "raising decode tok/s by +10%") does not make a
        # table of percentages or seconds a tok/s table. Require that the table
        # itself carries throughput vocabulary and is not in % or seconds.
        header_text = " | ".join(header)
        cap = rows[0].heading + " || " + rows[0].caption
        declared = (
            bool(TOK_UNIT_RE.search(cap))
            and bool(THROUGHPUT_HDR_RE.search(header_text))
            and "%" not in header_text
            and not CAP_HDR_RE.search(header_text)
            and not SECONDS_HDR_RE.search(header_text)
        )
        scope = rows[0].raw + "\n" + rows[0].caption + "\n" + rows[0].heading
        tmeta[tid] = {"header": header, "tok_cols": tok_cols, "declared": declared,
                      "scope_tag": bool(TABLE_SCOPE_TAG_RE.search(scope)),
                      "scope_comp_tag": bool(COMP_TAG_RE.search(scope))}

    findings = []

    def add(ln, rule, reason):
        findings.append({"file": rel, "line": ln.no, "rule": rule,
                         "reason": reason, "excerpt": excerpt(ln.raw)})

    for ln in lines:
        if ln.code or ln.kind in ("blank", "hr"):
            continue
        raw = ln.raw

        # ---- Rule 1: comparative wording -------------------------------
        hits = []
        for m in COMPARATIVE_RE.finditer(raw):
            if EXCEEDS_RE.fullmatch(m.group(0)) and exceeds_is_memory(raw, m):
                continue  # tuning 1: memory/byte/RAM ceiling, not performance
            hits.append(m.group(0))
        if hits and not (ln.kind == "table" and HISTORICAL_RE.search(raw)):
            if ln.kind == "table":
                context = raw
                where = "row"
                table_ok = tmeta[ln.table]["scope_comp_tag"]
            else:
                context = block_text.get(ln.block, raw)
                where = "line or enclosing paragraph"
                table_ok = False
            if not COMP_TAG_RE.search(context) and not table_ok:
                words = sorted({h.lower() for h in hits})
                add(ln, "UNQUALIFIED_COMPARATIVE",
                    f"comparative wording {', '.join(repr(w) for w in words)} without "
                    f"MEASURED_M1/CI_MEASURED_M1/PROJECTED/PENDING_M1/byte-cap/theoretical on the {where}"
                    + (" or in the table header/preceding heading/caption" if ln.kind == "table" else ""))

        # ---- Rule 2: bare numeric tok/s ---------------------------------
        if ln.kind == "table":
            if ln.row_role != "data":
                continue
            cells = split_cells(raw)
            meta = tmeta[ln.table]
            kept, _ = tok_mentions_exempt(raw)
            direct = bool(kept)
            col_hit = False
            for ci in meta["tok_cols"]:
                if ci < len(cells) and CELL_NUM_RE.search(strip_md(cells[ci])) \
                        and not TOK_TAG_RE.search(cells[ci]):
                    col_hit = True
            decl_hit = False
            if meta["declared"] and not direct and not col_hit:
                for ci, c in enumerate(cells[1:], start=1):
                    cs = strip_md(c)
                    if CELL_NUM_RE.search(cs) and not re.search(r"%|\bGB\b|\bMB\b|\bB\b|bytes", cs):
                        decl_hit = True
                        break
            # tuning 2 for unit-less rows: a row/header/caption citing a survey
            # baseline, or a target/goal column, is not a bare claim.
            if (col_hit or decl_hit) and not direct:
                ctx = raw + " " + " | ".join(meta["header"]) + " " + ln.caption
                if SURVEY_FIGURE_RE.search(raw) or TARGET_GOAL_RE.search(" | ".join(meta["header"])):
                    col_hit = decl_hit = False
            if (direct or col_hit or decl_hit) and not TOK_TAG_RE.search(raw) \
                    and not meta["scope_tag"]:
                how = ("numeric tok/s value" if direct else
                       "bare number under a tok/s column header" if col_hit else
                       "bare number in a table whose heading/caption reports tok/s")
                add(ln, "BARE_TOK_S",
                    f"{how} in table row without PENDING_M1/PROJECTED/CI_MEASURED_M1/MEASURED_M1 "
                    "on the row or in the table header/preceding heading/caption")
        else:
            if NUMTOK_RE.search(raw):
                kept, _ = tok_mentions_exempt(raw)
                if not kept:
                    continue
                context = block_text.get(ln.block, raw)
                if not TOK_TAG_RE.search(context):
                    add(ln, "BARE_TOK_S",
                        "numeric tok/s claim without PENDING_M1/PROJECTED/CI_MEASURED_M1/MEASURED_M1 "
                        "on the line or enclosing paragraph")
    return findings


def has_targets(root: Path) -> bool:
    return any(next(iter(root.glob(p)), None) is not None for p in TARGET_PATTERNS)


def default_root() -> Path:
    cwd = Path.cwd()
    if has_targets(cwd):
        return cwd
    here = Path(__file__).resolve().parent
    if here.name == "tools" and has_targets(here.parent):
        return here.parent
    return cwd


def collect(root: Path):
    files = []
    per_pattern = {}
    for pat in TARGET_PATTERNS:
        matched = []
        for p in sorted(root.glob(pat)):
            if not p.is_file():
                continue
            if any(part in EXCLUDE_DIRS for part in p.relative_to(root).parts[:-1]):
                continue
            matched.append(p)
        per_pattern[pat] = matched
        for p in matched:
            if p not in files:
                files.append(p)
    return files, per_pattern


def relpath(p: Path, root: Path) -> str:
    try:
        return os.path.relpath(p.resolve(), root.resolve())
    except ValueError:
        return str(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Audit project reports for unqualified comparative performance claims "
                    "and bare numeric tok/s claims. Exit 0 = PASS, 1 = violations, 2 = error.")
    ap.add_argument("--root", type=Path, default=None,
                    help="project root (default: cwd if it holds a target file, else parent of tools/)")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    ap.add_argument("files", nargs="*", help="optional explicit files to audit instead of the target patterns")
    args = ap.parse_args(argv)

    root = (args.root or default_root()).resolve()
    if not root.is_dir():
        print(f"audit_claims: root is not a directory: {root}", file=sys.stderr)
        return 2

    per_pattern = {}
    if args.files:
        files = []
        for f in args.files:
            p = Path(f)
            if not p.is_absolute():
                p = root / p if (root / p).exists() else Path.cwd() / p
            if not p.is_file():
                print(f"audit_claims: no such file: {f}", file=sys.stderr)
                return 2
            files.append(p)
    else:
        files, per_pattern = collect(root)

    findings = []
    scanned = []
    for p in files:
        rel = relpath(p, root)
        try:
            findings.extend(audit_file(p, rel))
        except OSError as e:
            print(f"audit_claims: cannot read {rel}: {e}", file=sys.stderr)
            return 2
        scanned.append(rel)
    findings.sort(key=lambda f: (f["file"], f["line"], f["rule"]))

    by_rule = {"UNQUALIFIED_COMPARATIVE": 0, "BARE_TOK_S": 0}
    for f in findings:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1
    missing = [pat for pat, m in per_pattern.items() if not m]
    status = "FAIL" if findings else "PASS"

    if args.json:
        print(json.dumps({
            "root": str(root),
            "files_scanned": scanned,
            "patterns_with_no_matches": missing,
            "violations_by_rule": by_rule,
            "total_violations": len(findings),
            "status": status,
            "findings": findings,
        }, indent=2, ensure_ascii=False))
    else:
        for f in findings:
            print(f"{f['file']}:{f['line']}: [{f['rule']}] {f['reason']} | {f['excerpt']}")
        if findings:
            print()
        print("=== audit_claims summary ===")
        print(f"root: {root}")
        print(f"files scanned: {len(scanned)}")
        for s in scanned:
            print(f"  - {s}")
        if not args.files:
            for pat in TARGET_PATTERNS:
                print(f"  pattern {pat}: {len(per_pattern.get(pat, []))} file(s)"
                      + ("  (no matches)" if not per_pattern.get(pat) else ""))
        print(f"violations: {len(findings)} total "
              f"(UNQUALIFIED_COMPARATIVE={by_rule['UNQUALIFIED_COMPARATIVE']}, "
              f"BARE_TOK_S={by_rule['BARE_TOK_S']})")
        print(f"result: {status}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
