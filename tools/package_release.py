#!/usr/bin/env python3
"""Packs a built tree into the release archive: basalt-<tag>-<platform>.tar.gz (linux-*) or .zip (windows-*).

Run from a tree that has been built (the executables are in bin/). The archive holds one top-level directory with the
executables, the server and the Python files it imports, the expert profiles, draft vocabularies and bench fixtures,
pyproject.toml and uv.lock (`uv sync` in the unpacked folder makes the server's environment), the licences, the docs,
and the platform launcher. Passing --bundle-cublas-dir packs ONLY NVIDIA CUDA Toolkit EULA Attachment A cuBLAS and
cuBLASLt runtime libraries strictly inside bin/ (never display drivers, cudart, or a Python environment).

    python tools/package_release.py --tag v0.11.0 --platform linux-x64 [--bundle-cublas-dir DIR] [--root DIR] [--out DIR]

Prints the archive's path.
"""
from __future__ import annotations

import argparse
import re
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

EXECUTABLES = ("basalt", "basalt-bench", "basalt-device", "basalt-vision")
TOOLS = ("tools/tokenizer.py", "tools/model_file.py", "tools/migrations/config_v1_to_v2.py")
FILES = ("pyproject.toml", "uv.lock", "LICENSE", "THIRD_PARTY_LICENSES", "README.md", "data/flags.toml")
TREES = ("serve", "data/profiles", "data/draft-vocab", "data/bench", "docs")
SKIP_DIRS = {"__pycache__", "tests", "img", "community", "assets"}   # docs/img, docs/community, docs/assets are web-only
SKIP_SUFFIXES = (".pyc",)

# Layer 1 input-directory contamination guard: NVIDIA display driver binaries must NEVER be present in --bundle-cublas-dir.
DRIVER_BIN_RE = re.compile(
    r"^(?:nvcuda\.dll|nvml\.dll|libcuda\.so.*|libnvidia-ml\.so.*)$",
    re.IGNORECASE,
)
# Layer 2 archive-member blocklist: neither display driver binaries nor cudart may EVER enter a release archive.
FORBIDDEN_ARCHIVE_RE = re.compile(
    r"^(?:nvcuda\.dll|nvml\.dll|libcuda\.so.*|libnvidia-ml\.so.*|cudart64_.*\.dll|libcudart\.so.*)$",
    re.IGNORECASE,
)
WIN_CUBLAS_RE = re.compile(r"^cublas64_(\d+)\.dll$", re.IGNORECASE)
WIN_CUBLASLT_RE = re.compile(r"^cublasLt64_(\d+)\.dll$", re.IGNORECASE)
LINUX_CUBLAS_RE = re.compile(r"^libcublas\.so\.(\d+)$")
LINUX_CUBLASLT_RE = re.compile(r"^libcublasLt\.so\.(\d+)$")


def _check_eula_notice(root: Path) -> None:
    lic = root / "THIRD_PARTY_LICENSES"
    if not lic.is_file():
        sys.exit(f"package_release: {lic} is missing; required for --bundle-cublas-dir")
    text = lic.read_text(encoding="utf-8")
    if "NVIDIA CUDA Toolkit" not in text or "Attachment A" not in text:
        sys.exit("package_release: THIRD_PARTY_LICENSES lacks NVIDIA CUDA Toolkit Attachment A EULA notice")


def _collect_cublas(cublas_dir: Path, windows: bool) -> list[tuple[Path, str, bool]]:
    if not cublas_dir.is_dir():
        sys.exit(f"package_release: --bundle-cublas-dir {cublas_dir} is not a directory")
    entries = sorted(cublas_dir.iterdir(), key=lambda p: p.name.lower())
    for entry in entries:
        if DRIVER_BIN_RE.fullmatch(entry.name):
            sys.exit(f"package_release: refusing --bundle-cublas-dir {cublas_dir}: "
                     f"driver binary {entry.name!r} is present")
    cublas_re = WIN_CUBLAS_RE if windows else LINUX_CUBLAS_RE
    cublaslt_re = WIN_CUBLASLT_RE if windows else LINUX_CUBLASLT_RE
    cublas_hits: list[tuple[Path, str]] = []
    cublaslt_hits: list[tuple[Path, str]] = []
    for entry in entries:
        m = cublas_re.fullmatch(entry.name)
        if m:
            cublas_hits.append((entry, m.group(1)))
            continue
        m = cublaslt_re.fullmatch(entry.name)
        if m:
            cublaslt_hits.append((entry, m.group(1)))
    if len(cublas_hits) != 1 or len(cublaslt_hits) != 1:
        sys.exit(f"package_release: --bundle-cublas-dir {cublas_dir} must contain exactly 1 cuBLAS and 1 cuBLASLt "
                 f"runtime library (found {len(cublas_hits)} cublas, {len(cublaslt_hits)} cublasLt)")
    (cb_entry, cb_major), (lt_entry, lt_major) = cublas_hits[0], cublaslt_hits[0]
    if cb_major != lt_major:
        sys.exit(f"package_release: cuBLAS major mismatch ({cb_entry.name} vs {lt_entry.name})")
    staged: list[tuple[Path, str, bool]] = []
    for entry in (cb_entry, lt_entry):
        try:
            real = entry.resolve(strict=True)
            st = real.stat()
        except OSError as exc:
            sys.exit(f"package_release: cannot resolve {entry}: {exc}")
        if not stat.S_ISREG(st.st_mode):
            sys.exit(f"package_release: {entry} resolves to non-regular file {real}")
        if FORBIDDEN_ARCHIVE_RE.fullmatch(real.name):
            sys.exit(f"package_release: refusing {entry.name}: resolved target {real.name!r} is forbidden")
        staged.append((real, f"bin/{entry.name}", not windows))
    return staged


def validate_archive_members(files: list[tuple[Path, str, bool]]) -> None:
    """Fail closed if any staged archive member (or its resolved target) matches a forbidden driver/cudart binary."""
    seen: set[str] = set()
    for src, rel, _ in files:
        if rel in seen:
            sys.exit(f"package_release: duplicate archive member {rel!r}")
        seen.add(rel)
        names = {Path(rel).name, src.name}
        try:
            names.add(src.resolve(strict=False).name)
        except OSError:
            pass
        for name in names:
            if FORBIDDEN_ARCHIVE_RE.fullmatch(name):
                sys.exit(f"package_release: forbidden archive member {rel!r} (matched {name!r})")


def members(root: Path, windows: bool, cublas_dir: Path | None = None) -> list[tuple[Path, str, bool]]:
    """(source, archive path inside the top directory, executable) for every file, in a fixed order."""
    out: list[tuple[Path, str, bool]] = []
    for name in EXECUTABLES:
        rel = f"bin/{name}{'.exe' if windows else ''}"
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing; build first")
        out.append((root / rel, rel, True))
    if cublas_dir is not None:
        _check_eula_notice(root)
        out.extend(_collect_cublas(cublas_dir, windows))
    for rel in FILES + TOOLS:
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing")
        out.append((root / rel, rel, False))
    launcher_src = root / ("START-HERE.bat" if windows else "tools/start-here.sh")
    if launcher_src.is_file():
        out.append((launcher_src, "START-HERE.bat" if windows else "start-here.sh", not windows))
    for tree in TREES:
        base = root / tree
        if not base.is_dir():
            sys.exit(f"package_release: {base} is missing")
        for p in sorted(base.rglob("*")):
            rel_parts = p.relative_to(root).parts
            if not p.is_file() or p.suffix in SKIP_SUFFIXES:
                continue
            # the skip list applies below the tree's own directory, not to the tree itself
            if any(part in SKIP_DIRS for part in p.relative_to(base).parts[:-1]):
                continue
            out.append((p, "/".join(rel_parts), False))
    validate_archive_members(out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="the release tag, v<major>.<minor>.<patch>")
    ap.add_argument("--platform", required=True,
                    choices=("linux-x64", "linux-arm64", "windows-x64", "windows-arm64"))
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the built tree")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    ap.add_argument("--bundle-cublas-dir", type=Path, default=None,
                    help="directory containing NVIDIA CUDA Toolkit EULA Attachment A cuBLAS redistributables "
                         "to pack strictly under bin/")
    a = ap.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", a.tag):
        sys.exit(f"package_release: tag {a.tag!r} is not of the form v0.3.1")
    cmake_text = (a.root / "CMakeLists.txt").read_text(encoding="utf-8")
    version = re.search(r"project\(basalt VERSION (\S+)", cmake_text)
    if not version or a.tag[1:].split("-")[0] != version.group(1):
        sys.exit(f"package_release: tag {a.tag} does not match the CMakeLists version {version and version.group(1)}")
    windows = a.platform.startswith("windows")
    top = f"basalt-{a.tag}-{a.platform}"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / (top + (".zip" if windows else ".tar.gz"))
    files = members(a.root.resolve(), windows, a.bundle_cublas_dir)
    if windows:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for src, rel, _ in files:
                z.write(src, f"{top}/{rel}")
    else:
        with tarfile.open(path, "w:gz") as t:
            for src, rel, exe in files:
                info = t.gettarinfo(str(src), f"{top}/{rel}")
                info.uid = info.gid = 0
                info.uname = info.gname = "root"
                info.mode = 0o755 if exe else 0o644
                with open(src, "rb") as f:
                    t.addfile(info, f)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
