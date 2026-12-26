#!/usr/bin/env python3
"""Permanent Dead-Ends Graveyard blocklist scanner (06_DEAD_ENDS_GRAVEYARD.md).

Scans comment-stripped tracked source files under src/, include/, and tools/ and fails if any
permanently falsified/killed direction symbol is resurrected. Explicitly exempts itself and
tools/test_elysium_linters.py so negative Red->Green tests can exercise every blocked symbol.
"""
from __future__ import annotations

import io
import pathlib
import re
import subprocess
import sys
import tokenize

ROOT = pathlib.Path(__file__).resolve().parents[1]

SCAN_ROOTS = ("src/", "include/", "tools/")
EXEMPT_PATHS = frozenset({
    "tools/check_graveyard_blocklist.py",
    "tools/test_elysium_linters.py",
})
C_EXTS = frozenset({".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".inc"})
SH_EXTS = frozenset({".sh", ".cmake"})
PY_EXTS = frozenset({".py"})

# Killed directions from 06_DEAD_ENDS_GRAVEYARD.md (matched case-insensitively across '_' and '-').
GRAVEYARD_SYMBOLS = (
    "scl4_lut",
    "e8p_2bit",
    "d4_3p0b",
    "qtip_3b",
    "huff_fp8",
    "slab8_lru",
    "elnc_perm",
    "direct_storage_moe",
    "fsctl_duplicate_extents",
    "cuDeviceGraphMemTrim",
    "grammar_fast_forward",
    "laplace_che",
    "hawkes_core",
    "unimodal_phi",
    "online_lp_polytope",
    "sarathi_128_offload",
    "page0_touch_probe",
    "cache_biased_coupling",
)


def _build_pattern(symbols: tuple[str, ...]) -> re.Pattern[str]:
    alts = [re.escape(s).replace("_", r"[_-]") for s in symbols]
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(alts) + r")(?![A-Za-z0-9])", re.IGNORECASE)


BLOCKLIST_RE = _build_pattern(GRAVEYARD_SYMBOLS)
C_COMMENT_OR_STR = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
HASH_COMMENT_OR_STR = re.compile(r'#[^\n]*|"(?:\\.|[^"\\])*"|\'[^\']*\'')


def strip_comments(text: str, suffix: str) -> str:
    """Strip comments while preserving line numbers so reported lines match the original file."""
    if suffix in C_EXTS:
        return C_COMMENT_OR_STR.sub(
            lambda m: "\n" * m.group(0).count("\n") if m.group(0).startswith(("//", "/*")) else m.group(0),
            text,
        )
    if suffix in PY_EXTS:
        lines = text.splitlines(keepends=True)
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except (tokenize.TokenError, IndentationError):
            return HASH_COMMENT_OR_STR.sub(lambda m: "" if m.group(0).startswith("#") else m.group(0), text)
        out = [list(line) for line in lines]
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                r, c0 = tok.start
                _, c1 = tok.end
                if 1 <= r <= len(out):
                    for idx in range(c0, min(c1, len(out[r - 1]))):
                        if out[r - 1][idx] not in ("\r", "\n"):
                            out[r - 1][idx] = " "
        return "".join("".join(row) for row in out)
    if suffix in SH_EXTS:
        return HASH_COMMENT_OR_STR.sub(lambda m: "" if m.group(0).startswith("#") else m.group(0), text)
    return text


def tracked_files(root: pathlib.Path) -> list[str]:
    try:
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, check=True)
        if pathlib.Path(top.stdout.strip()).resolve() == root.resolve():
            out = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "src", "include", "tools"], cwd=root)
            return [f for f in out.decode("utf-8", "surrogateescape").split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        pass
    out = []
    for prefix in ("src", "include", "tools"):
        base = root / prefix
        if base.is_dir():
            out.extend(p.relative_to(root).as_posix() for p in base.rglob("*") if p.is_file())
    return sorted(out)


def scan_repo(root: pathlib.Path, files: list[str] | None = None) -> list[str]:
    hits: list[str] = []
    candidates = tracked_files(root) if files is None else list(files)
    all_exts = C_EXTS | PY_EXTS | SH_EXTS
    for rel in candidates:
        if rel in EXEMPT_PATHS or not rel.startswith(SCAN_ROOTS):
            continue
        suffix = pathlib.PurePosixPath(rel).suffix.lower()
        if suffix not in all_exts and pathlib.PurePosixPath(rel).name != "CMakeLists.txt":
            continue
        p = root / rel
        if not p.is_file():
            continue
        code = strip_comments(p.read_text(encoding="utf-8", errors="replace"), suffix)
        for lineno, line in enumerate(code.splitlines(), 1):
            for m in BLOCKLIST_RE.finditer(line):
                hits.append(f"{rel}:{lineno}: blocked graveyard symbol '{m.group(1)}'")
    return hits


def main() -> int:
    hits = scan_repo(ROOT)
    if hits:
        print(f"graveyard blocklist: {len(hits)} violation(s) (see 06_DEAD_ENDS_GRAVEYARD.md):", file=sys.stderr)
        for h in hits:
            print("  " + h, file=sys.stderr)
        return 1
    print("graveyard blocklist: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
