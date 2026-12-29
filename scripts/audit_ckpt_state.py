#!/usr/bin/env python3
"""Guardrail: hard-fail if any unallowlisted mutable global in src/ is not in CheckpointSave/Load."""
import pathlib
import re
import sys

SKIP_DIRS = {"readalike_prepr", "preprocess", "third_party"}
SKIP_FILES = {
    "checkpoint.h", "checkpoint.cpp", "console_progress.h", "build_guards.h",
    "alias_substring_dedup.h", "alias_title_subst.h", "char_rate.h",
}
# Verified non-coder-loop / startup-constant / diagnostic globals
ALLOWLIST = {
    ("census_block.h", "titelwrt"),             # preprocess-only
    ("computed_values.h", "g_dict_da"),         # startup flag from .dict existence
    ("context-manager.cpp", "bl_digits"),       # startup lookup table
    ("models/fxcmv1.cpp", "g_ckpt_allocs"),     # checkpoint allocator tracker
    ("models/ppmd.cpp", "EscCoef"),             # constant table
    ("models/ppmd_page.cpp", "leer_zelle"),     # constant LEER sentinel
    ("models/ppmd_page.cpp", "freigegeben"),    # one-shot unmap flag
    ("predictor.cpp", "g_sem_sqrt_lut"),        # rebuilt by SemInitSqrtLut() in SemInit()
    ("predictor.cpp", "g_sem_sqrt_ready"),      # rebuilt by SemInitSqrtLut() in SemInit()
    ("runner.cpp", "census_block_active"),      # preprocess/postprocess only
    ("vocab_frozen.h", "g_aux"),                # startup AUX_BUILD flag
}

def audit_repo(root_path: str) -> int:
    base = pathlib.Path(root_path) / "src"
    ckpt_text = ""
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix in (".h", ".hpp", ".cpp"):
            t = p.read_text(errors="ignore")
            for m in re.finditer(r"(CheckpointSave|SaveExtraGlobals|SaveRunnerGlobals)\s*\(", t):
                ckpt_text += "\n" + t[m.start():m.start()+8000]

    unexpected = []
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.suffix not in (".h", ".hpp", ".cpp"):
            continue
        rel = p.relative_to(base)
        rel_str = str(rel).replace("\\", "/")
        if any(part in SKIP_DIRS for part in rel.parts) or p.name in SKIP_FILES:
            continue
        ns_stack = []
        brace = 0
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            s = line.split("//")[0].strip()
            if not s or s.startswith("#") or s.startswith("/*") or s.startswith("*"):
                continue
            m_ns = re.match(r"^namespace\s+([a-zA-Z0-9_]+)\s*\{", s)
            if m_ns:
                ns_stack.append((m_ns.group(1), brace))
            ns = ns_stack[-1][0] if ns_stack else "<global>"
            is_h_inline = (p.suffix in (".h", ".hpp")) and s.startswith("inline ")
            is_cpp_static = (p.suffix == ".cpp") and (brace == len(ns_stack)) and s.startswith("static ")
            if (is_h_inline or is_cpp_static) and ";" in s:
                head = s.split("=")[0].split(";")[0].strip()
                if "(" not in head and "constexpr" not in head and not re.search(r"\bconst\s+[a-zA-Z_]", head):
                    if not head.startswith(("inline const ", "static const ")):
                        m_var = re.search(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\[[^\]]*\])*\s*$", head)
                        if m_var:
                            v = m_var.group(1)
                            if (rel_str, v) in ALLOWLIST or (p.name, v) in ALLOWLIST:
                                pass
                            elif not v.startswith("k") and v not in ckpt_text and f"{ns}::{v}" not in ckpt_text:
                                unexpected.append((rel_str, i, ns, v, s))
            brace += s.count("{") - s.count("}")
            while ns_stack and brace <= ns_stack[-1][1]:
                ns_stack.pop()

    if unexpected:
        print(f"FAIL: {root_path} has {len(unexpected)} unallowlisted unserialized global(s):")
        for f, i, ns, v, s in unexpected:
            print(f"  {f}:{i} [{ns}] {v}: {s}")
        return 1
    print(f"PASS: {root_path} — 0 unallowlisted unserialized globals.")
    return 0

if __name__ == "__main__":
    rc = 0
    for arg in sys.argv[1:]:
        rc |= audit_repo(arg)
    raise SystemExit(rc)
