#!/usr/bin/env python3
"""Ratcheted lossless-purity linter (fast-math, CUDA __expf, env-var ratchet, flags.toml purity)."""
from __future__ import annotations

import ast
import pathlib
import re
import subprocess
import sys
import tomllib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOW_REL = "tools/lossless_purity.allow"
FAST_MATH_RE = re.compile(r"(?<![\w-])--?use_fast_math\b")
EXPF_RE = re.compile(r"\b__expf\b")
C_COMMENT_OR_STR = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
CMAKE_COMMENT_OR_STR = re.compile(r'#[^\n]*|"(?:\\.|[^"\\])*"')
C_ENV_LITERAL = re.compile(
    r'(?:\b(?:std::)?(?:getenv|secure_getenv|_wgetenv)|GetEnvironmentVariable[AW]?)\s*\(\s*(?:L|u8)?"([^"]+)"'
    r'|\b(?:getenv_s|_dupenv_s|_wdupenv_s)\s*\([^,]+,\s*[^,]+,\s*(?:L|u8)?"([^"]+)"'
)
C_ENV_ANY = re.compile(
    r'\b(?:(?:std::)?(?:getenv|secure_getenv|_wgetenv|getenv_s|_dupenv_s|_wdupenv_s)|GetEnvironmentVariable[AW]?)\s*\('
)
ELYSIUM_ENV_STR = re.compile(r'"ELYSIUM_[A-Z0-9_]+"|\'ELYSIUM_[A-Z0-9_]+\'')
UPSTREAM_LOSSY_DECODE_FLAGS = ("route-tail-skip", "route-prior", "relaxed-drafting")
LOSSY_NAME_TOKENS = (
    "lossy", "approx", "fast-math", "fast_math", "tf32", "w8a8", "w4a4", "turboquant",
    "qjl", "sub-fp32", "low-prec", "mixed-prec", "kv-quant", "fp8-act", "fp4-act",
    "route-skip", "tail-skip", "route-prior", "relaxed-draft", "expert-skip", "prune",
)
LOSSY_TEXT_PHRASES = (
    "lossy", "less accurate", "changes output", "not exact", "not the exact",
    "approximate", "trades accuracy", "precision-trading", "breaks lossless",
    "non-lossless", "disables lossless", "allow_tf32", "w8a8", "w4a4", "fast_math", "fast-math",
)
OFF_DEFAULTS = frozenset({"", "off", "none", "false", "0", "f32"})
CPP_EXTS = frozenset({".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".inc"})


def load_allowlist(path: pathlib.Path) -> dict:
    data = {k: {} for k in ("fast_math", "expf", "env_read", "env_platform_dyn")}
    data.update({k: set() for k in ("env_std", "env_passthrough", "upstream_flag")})
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        kind = parts[0]
        if kind in ("fast_math", "expf", "env_read", "env_platform_dyn") and len(parts) == 3:
            data[kind][parts[2]] = int(parts[1])
        elif kind in ("env_std", "env_passthrough", "upstream_flag") and len(parts) == 2:
            data[kind].add(parts[1])
        else:
            raise ValueError(f"{path}:{lineno}: malformed allowlist line: {raw!r}")
    return data


def tracked_files(root: pathlib.Path) -> list[str]:
    try:
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, check=True)
        if pathlib.Path(top.stdout.strip()).resolve() == root.resolve():
            out = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"], cwd=root)
            return [f for f in out.decode("utf-8", "surrogateescape").split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        pass
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def strip_c_comments(text: str) -> str:
    return C_COMMENT_OR_STR.sub(
        lambda m: "\n" * m.group(0).count("\n") if m.group(0).startswith(("//", "/*")) else m.group(0), text
    )


def strip_cmake_comments(text: str) -> str:
    return CMAKE_COMMENT_OR_STR.sub(lambda m: "" if m.group(0).startswith("#") else m.group(0), text)


def check_ratchet(label: str, counts: Counter, allowed: dict[str, int], allow_rel: str) -> list[str]:
    errs = []
    for path, count in sorted(counts.items()):
        have = allowed.get(path, 0)
        if count > have:
            errs.append(f"{label}: {path} has {count} hit(s), allowed {have}")
        elif count < have:
            errs.append(f"{label}: {path} is down to {count} hit(s) (allowlist says {have}); lower it in {allow_rel}")
    for path in sorted(allowed):
        if path not in counts:
            errs.append(f"{label}: {path} no longer has hits; remove it from {allow_rel}")
    return errs


def _is_os_environ(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "environ"
            and isinstance(node.value, ast.Name) and node.value.id == "os")


def _contains_os_environ(node: ast.AST) -> bool:
    return any(_is_os_environ(sub) for sub in ast.walk(node))


def _call_arg(node: ast.Call, kw_name: str) -> ast.AST | None:
    if node.args:
        return node.args[0]
    return next((kw.value for kw in node.keywords if kw.arg == kw_name), None)


def scan_python_env(text: str, rel: str, allow: dict, env_reads: Counter, errs: list[str]) -> None:
    tree, passthrough, seen_env = ast.parse(text, filename=rel), rel in allow["env_passthrough"], set()

    def record_var(var: str, lineno: int) -> None:
        if var.startswith("ELYSIUM_"):
            errs.append(f"env var: {rel}:{lineno}: forbidden ELYSIUM_* env var read '{var}'")
        elif var not in allow["env_std"]:
            env_reads[rel] += 1

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name in ("environ", "getenv") and not passthrough:
                    errs.append(f"env var: {rel}:{node.lineno}: forbidden 'from os import {alias.name}'")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "getenv" and isinstance(fn.value, ast.Name) and fn.value.id == "os":
                arg = _call_arg(node, "key")
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    record_var(arg.value, node.lineno)
                else:
                    errs.append(f"env var: {rel}:{node.lineno}: dynamic os.getenv() read is forbidden")
            elif isinstance(fn, ast.Attribute) and fn.attr in ("get", "pop") and _contains_os_environ(fn.value):
                seen_env.update(id(s) for s in ast.walk(fn.value) if _is_os_environ(s))
                arg = _call_arg(node, "key")
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    record_var(arg.value, node.lineno)
                elif not passthrough:
                    errs.append(f"env var: {rel}:{node.lineno}: dynamic os.environ.{fn.attr}() read is forbidden")
            elif isinstance(fn, ast.Name) and fn.id == "dict" and len(node.args) == 1 and _is_os_environ(node.args[0]) and passthrough:
                seen_env.add(id(node.args[0]))
        elif isinstance(node, ast.Subscript) and _is_os_environ(node.value) and isinstance(node.ctx, ast.Load):
            seen_env.add(id(node.value))
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                record_var(node.slice.value, node.lineno)
            else:
                errs.append(f"env var: {rel}:{node.lineno}: dynamic os.environ[...] read is forbidden")
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
            if _is_os_environ(node.comparators[0]):
                seen_env.add(id(node.comparators[0]))
                if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                    record_var(node.left.value, node.lineno)
                elif not passthrough:
                    errs.append(f"env var: {rel}:{node.lineno}: dynamic membership check on os.environ is forbidden")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("ELYSIUM_"):
            errs.append(f"env var: {rel}:{node.lineno}: forbidden ELYSIUM_* identifier '{node.value}'")
    if not passthrough:
        for node in ast.walk(tree):
            if _is_os_environ(node) and id(node) not in seen_env:
                errs.append(f"env var: {rel}:{node.lineno}: unallowlisted raw os.environ access")


def scan_cpp_env(code: str, rel: str, allow: dict, env_reads: Counter, dyn_reads: Counter, errs: list[str]) -> None:
    for m in ELYSIUM_ENV_STR.finditer(code):
        errs.append(f"env var: {rel}: forbidden ELYSIUM_* env var literal {m.group(0)}")
    lit_spans: set[int] = set()
    for m in C_ENV_LITERAL.finditer(code):
        lit_spans.add(m.start())
        var = m.group(1) or m.group(2)
        if var.startswith("ELYSIUM_"):
            errs.append(f"env var: {rel}: forbidden ELYSIUM_* env var read '{var}'")
        elif var not in allow["env_std"]:
            env_reads[rel] += 1
    for m in C_ENV_ANY.finditer(code):
        if m.start() not in lit_spans:
            dyn_reads[rel] += 1


def _default_is_off(val: object) -> bool:
    if val is None or val is False:
        return True
    if isinstance(val, (int, float)):
        return val == 0
    return isinstance(val, str) and val.strip().lower() in OFF_DEFAULTS


def _flag_text(entry: dict) -> str:
    parts = []
    for k in ("help", "doc"):
        v = entry.get(k)
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, dict):
            parts.extend(str(x) for x in v.values())
        elif isinstance(v, list):
            parts.extend(str(x) for x in v)
    return " ".join(parts).lower()


def check_flags_toml(flags_path: pathlib.Path, allow: dict) -> list[str]:
    errs, tbl = [], tomllib.loads(flags_path.read_text(encoding="utf-8"))
    engine = tbl.get("engine", {})
    for name in UPSTREAM_LOSSY_DECODE_FLAGS:
        entry = engine.get(name)
        if not isinstance(entry, dict):
            errs.append(f"flags.toml: expected upstream lossy flag engine.{name} is missing")
            continue
        fl = entry.get("flag", {}) if isinstance(entry.get("flag"), dict) else {}
        if "default" in fl and not _default_is_off(fl["default"]):
            errs.append(f"flags.toml: engine.{name} must default OFF (got {fl['default']!r})")
        doc = entry.get("doc", {})
        if isinstance(doc, dict) and "default" in doc and "off" not in str(doc["default"]).lower():
            errs.append(f"flags.toml: engine.{name}.doc.default must stay off (got {doc['default']!r})")
    for sec in ("engine", "server", "bench"):
        for name, entry in (tbl.get(sec, {}) or {}).items():
            if not isinstance(entry, dict):
                continue
            fl = entry.get("flag", {}) if isinstance(entry.get("flag"), dict) else {}
            fq = f"{sec}.{name}"
            if name.startswith("lossy-"):
                if "default" in fl and not _default_is_off(fl["default"]):
                    errs.append(f"flags.toml: {fq} is prefixed lossy- and must default OFF (got {fl['default']!r})")
                continue
            if fq in allow["upstream_flag"]:
                continue
            text = _flag_text(entry)
            if any(t in name.lower() for t in LOSSY_NAME_TOKENS) or any(p in text for p in LOSSY_TEXT_PHRASES):
                errs.append(f"flags.toml: new precision-trading flag {fq} must be prefixed 'lossy-' and default OFF")
    return errs


def check_repo(root: pathlib.Path, allow_path: pathlib.Path | None = None, files: list[str] | None = None) -> list[str]:
    allow = load_allowlist(allow_path or (root / ALLOW_REL))
    all_files = tracked_files(root) if files is None else list(files)
    fast_math, expf, env_reads, dyn_reads, errs = Counter(), Counter(), Counter(), Counter(), []
    for rel in all_files:
        p = root / rel
        if not p.is_file():
            continue
        if rel == "CMakeLists.txt" or rel.endswith(".cmake"):
            n = len(FAST_MATH_RE.findall(strip_cmake_comments(p.read_text(encoding="utf-8", errors="replace"))))
            if n:
                fast_math[rel] += n
        elif rel.startswith(("src/", "include/")) and pathlib.PurePosixPath(rel).suffix in CPP_EXTS:
            code = strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
            n = len(EXPF_RE.findall(code))
            if n:
                expf[rel] += n
            scan_cpp_env(code, rel, allow, env_reads, dyn_reads, errs)
        elif rel.startswith("serve/") and not rel.startswith("serve/tests/") and rel.endswith(".py"):
            scan_python_env(p.read_text(encoding="utf-8", errors="replace"), rel, allow, env_reads, errs)
    errs.extend(check_ratchet("fast-math", fast_math, allow["fast_math"], ALLOW_REL))
    errs.extend(check_ratchet("__expf", expf, allow["expf"], ALLOW_REL))
    errs.extend(check_ratchet("env var", env_reads, allow["env_read"], ALLOW_REL))
    errs.extend(check_ratchet("dynamic env var", dyn_reads, allow["env_platform_dyn"], ALLOW_REL))
    flags_file = root / "data/flags.toml"
    if flags_file.is_file():
        errs.extend(check_flags_toml(flags_file, allow))
    return errs


def main() -> int:
    errs = check_repo(ROOT)
    if errs:
        print(f"lossless purity: {len(errs)} violation(s):", file=sys.stderr)
        for e in errs:
            print("  " + e, file=sys.stderr)
        return 1
    print("lossless purity: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
