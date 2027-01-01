"""Tests for EULA-compliant cuBLAS release packaging, 1-line installers, and launchers.

    python -m pytest tools/test_package_release.py -q
"""
from __future__ import annotations

import io, json, os, re, shutil, subprocess, sys, tarfile, textwrap, zipfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import ci_plan as cp  # noqa: E402
import package_release as pkg  # noqa: E402
import release_manifest as rm  # noqa: E402

EULA_TEXT = (
    "NVIDIA CUDA Toolkit Redistributable Libraries (cuBLAS / cuBLASLt) — CUDA Toolkit EULA Attachment A\n"
    "Copyright (c) NVIDIA Corporation. All rights reserved.\n"
)
WIN_GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")


def _make_tree(tmp_path: Path, windows: bool, *, with_eula: bool = True) -> Path:
    root = tmp_path / "tree"
    (root / "bin").mkdir(parents=True)
    (root / "CMakeLists.txt").write_text("project(basalt VERSION 0.11.0 LANGUAGES C CXX CUDA)\n", encoding="utf-8")
    suffix = ".exe" if windows else ""
    for name in pkg.EXECUTABLES:
        (root / "bin" / f"{name}{suffix}").write_bytes(b"bin-" + name.encode())
    for rel in pkg.FILES + pkg.TOOLS:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(EULA_TEXT if (rel == "THIRD_PARTY_LICENSES" and with_eula) else "x\n", encoding="utf-8")
    for tree in pkg.TREES:
        d = root / tree
        d.mkdir(parents=True, exist_ok=True)
        (d / "sample.txt").write_text("ok\n", encoding="utf-8")
    (root / "START-HERE.bat").write_text("@echo off\r\nexit /b 0\r\n", encoding="utf-8")
    (root / "tools" / "start-here.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    return root


def _find_bash() -> str | None:
    if os.name == "nt":
        return str(WIN_GIT_BASH) if WIN_GIT_BASH.is_file() else None
    found = shutil.which("bash")
    return found if (found and Path(found).name.lower() == "bash") else None


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (PermissionError, OSError) as exc:
        if getattr(exc, "winerror", None) == 1314 or isinstance(exc, PermissionError):
            pytest.skip("symlinks require Developer Mode / privilege on Windows")
        raise


def _run_pkg(root: Path, platform: str, out: Path, cublas_dir: Path | None = None, tag: str = "v0.11.0"):
    cmd = [sys.executable, str(TOOLS / "package_release.py"),
           "--tag", tag, "--platform", platform, "--root", str(root), "--out", str(out)]
    if cublas_dir is not None:
        cmd += ["--bundle-cublas-dir", str(cublas_dir)]
    return subprocess.run(cmd, capture_output=True, text=True)


# ---- 1. App-local bin/ placement, cudart cohabitation & launchers --------------------------------------------------

def test_windows_bundle_packs_cublas_and_launcher_and_excludes_cudart(tmp_path):
    root, cdir, out = _make_tree(tmp_path, windows=True), tmp_path / "cuda_bin", tmp_path / "dist"
    cdir.mkdir()
    for name, data in [("cublas64_13.dll", b"CUBLAS"), ("cublasLt64_13.dll", b"LT"),
                       ("cudart64_13.dll", b"NO"), ("nvrtc64_130_0.dll", b"NO")]:
        (cdir / name).write_bytes(data)
    r = _run_pkg(root, "windows-x64", out, cdir)
    assert r.returncode == 0, r.stderr
    with zipfile.ZipFile(out / "basalt-v0.11.0-windows-x64.zip") as zf:
        names, top = set(zf.namelist()), "basalt-v0.11.0-windows-x64"
        assert {f"{top}/bin/cublas64_13.dll", f"{top}/bin/cublasLt64_13.dll", f"{top}/START-HERE.bat"} <= names
        assert zf.read(f"{top}/bin/cublas64_13.dll") == b"CUBLAS"
        assert all("cudart" not in n.lower() and "nvrtc" not in n.lower() for n in names)


def test_linux_bundle_regular_files_and_launcher_exclude_cudart_and_full_version(tmp_path):
    root, cdir, out = _make_tree(tmp_path, windows=False), tmp_path / "cuda_lib64", tmp_path / "dist"
    cdir.mkdir()
    for name, data in [("libcublas.so.13", b"CB"), ("libcublasLt.so.13", b"LT"),
                       ("libcublas.so.13.0.2.14", b"DUP"), ("libcudart.so.13", b"NO")]:
        (cdir / name).write_bytes(data)
    r = _run_pkg(root, "linux-x64", out, cdir)
    assert r.returncode == 0, r.stderr
    with tarfile.open(out / "basalt-v0.11.0-linux-x64.tar.gz", "r:gz") as tf:
        by_name, top = {m.name: m for m in tf.getmembers()}, "basalt-v0.11.0-linux-x64"
        for rel in ("bin/libcublas.so.13", "bin/libcublasLt.so.13", "start-here.sh"):
            m = by_name[f"{top}/{rel}"]
            assert m.isreg() and not m.issym() and (m.mode & 0o777) == 0o755
        assert all("libcudart" not in n and ".13.0.2.14" not in n for n in by_name)


def test_linux_symlink_soname_dereferences_single_regular_copy(tmp_path):
    root, cdir, out = _make_tree(tmp_path, windows=False), tmp_path / "cuda_lib64", tmp_path / "dist"
    cdir.mkdir()
    real_b, real_lt = cdir / "libcublas.so.13.0.2.14", cdir / "libcublasLt.so.13.0.2.14"
    real_b.write_bytes(b"REAL-CB"); real_lt.write_bytes(b"REAL-LT")
    _symlink_or_skip(cdir / "libcublas.so.13", real_b)
    _symlink_or_skip(cdir / "libcublasLt.so.13", real_lt)
    r = _run_pkg(root, "linux-x64", out, cdir)
    assert r.returncode == 0, r.stderr
    with tarfile.open(out / "basalt-v0.11.0-linux-x64.tar.gz", "r:gz") as tf:
        by_name, top = {m.name: m for m in tf.getmembers()}, "basalt-v0.11.0-linux-x64"
        m_b, m_lt = by_name[f"{top}/bin/libcublas.so.13"], by_name[f"{top}/bin/libcublasLt.so.13"]
        assert m_b.isreg() and not m_b.issym() and m_lt.isreg() and not m_lt.issym()
        assert tf.extractfile(m_b).read() == b"REAL-CB" and tf.extractfile(m_lt).read() == b"REAL-LT"
        assert all(".13.0.2.14" not in n for n in by_name)


# ---- 2. Driver & archive-member blocklist fail-closed --------------------------------------------------------------

@pytest.mark.parametrize("driver_file,windows", [
    ("nvcuda.dll", True), ("nvml.dll", True), ("libcuda.so.1", False), ("libnvidia-ml.so.1", False),
])
def test_driver_contamination_in_cublas_dir_aborts(tmp_path, driver_file, windows):
    root, cdir = _make_tree(tmp_path, windows=windows), tmp_path / "contaminated"
    cdir.mkdir()
    pair = ("cublas64_13.dll", "cublasLt64_13.dll") if windows else ("libcublas.so.13", "libcublasLt.so.13")
    for name in (*pair, driver_file):
        (cdir / name).write_bytes(b"x")
    r = _run_pkg(root, "windows-x64" if windows else "linux-x64", tmp_path / "dist", cdir)
    assert r.returncode != 0 and "driver binary" in r.stderr.lower()


def test_spoofed_linux_symlink_to_libcuda_aborts(tmp_path):
    root, outside, cdir = _make_tree(tmp_path, windows=False), tmp_path / "syslib", tmp_path / "cdir"
    outside.mkdir(); cdir.mkdir()
    drv = outside / "libcuda.so.1"
    drv.write_bytes(b"DRIVER")
    _symlink_or_skip(cdir / "libcublas.so.13", drv)
    (cdir / "libcublasLt.so.13").write_bytes(b"LT")
    r = _run_pkg(root, "linux-x64", tmp_path / "dist", cdir)
    assert r.returncode != 0 and "forbidden" in r.stderr.lower()


@pytest.mark.parametrize("windows,files", [
    (True, ["cublas64_13.dll"]), (True, ["cublas64_13.dll", "cublasLt64_12.dll"]),
    (False, ["libcublas.so.13"]), (False, ["libcublas.so.13", "libcublasLt.so.12"]),
])
def test_missing_or_mismatched_cublas_aborts(tmp_path, windows, files):
    root, cdir = _make_tree(tmp_path, windows=windows), tmp_path / "bad_cublas"
    cdir.mkdir()
    for name in files:
        (cdir / name).write_bytes(b"x")
    assert _run_pkg(root, "windows-x64" if windows else "linux-x64", tmp_path / "dist", cdir).returncode != 0


@pytest.mark.parametrize("bad_name", [
    "cudart64_13.dll", "libcudart.so.13", "nvcuda.dll", "nvml.dll", "libcuda.so.1", "libnvidia-ml.so.1",
])
def test_validate_archive_members_blocks_forbidden_binaries(tmp_path, bad_name):
    src = tmp_path / bad_name
    src.write_bytes(b"x")
    with pytest.raises(SystemExit):
        pkg.validate_archive_members([(src, f"bin/{bad_name}", True)])


# ---- 3. EULA legal guard -------------------------------------------------------------------------------------------

def test_repo_third_party_licenses_and_eula_guard(tmp_path):
    text = (REPO / "THIRD_PARTY_LICENSES").read_text(encoding="utf-8")
    for req in ("Copyright (c) NVIDIA Corporation", "NVIDIA CUDA Toolkit", "Attachment A", "MIT LICENSE does NOT apply"):
        assert req in text
    root, cdir = _make_tree(tmp_path, windows=True, with_eula=False), tmp_path / "cdir"
    cdir.mkdir()
    (cdir / "cublas64_13.dll").write_bytes(b"a"); (cdir / "cublasLt64_13.dll").write_bytes(b"b")
    r = _run_pkg(root, "windows-x64", tmp_path / "dist", cdir)
    assert r.returncode != 0 and "attachment a" in r.stderr.lower()


# ---- 4. Cross-platform installer & launcher checks -----------------------------------------------------------------

def test_windows_installer_and_launcher_contracts():
    ps1 = (REPO / "tools/install.ps1").read_text(encoding="utf-8")
    cmake_uv = (REPO / "cmake/python_env.cmake").read_text(encoding="utf-8")
    for tok in ("System.IO.Compression.FileSystem", "-UseBasicParsing", "SilentlyContinue", "Get-FileHash",
                "ZipFile", "UV_PROJECT_ENVIRONMENT", "PROCESSOR_ARCHITEW6432", "-TotalCount 1", "| Out-Host"):
        assert tok in ps1
    for sha in re.findall(r"windows-msvc\s+([0-9a-f]{64})", cmake_uv):
        assert sha in ps1
    assert not re.search(r"irm\b.*\|\s*iex\b|Invoke-Expression", ps1, re.I)
    assert not re.search(r"(?:Copy-Item|ExtractToFile|Move-Item).*System32", ps1, re.I)

    bat = (REPO / "START-HERE.bat").read_text(encoding="utf-8")
    for tok in ("PYTHONUTF8=1", "UV_PROJECT_ENVIRONMENT=", "VIRTUAL_ENV=", "--locked --inexact --no-dev", "serve --open"):
        assert tok in bat
    assert "EnableDelayedExpansion" not in bat


def test_install_ps1_ast_and_fail_closed_inputs():
    pwsh = shutil.which("powershell") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("neither powershell nor pwsh is installed")
    ps1 = str(REPO / "tools/install.ps1").replace("'", "''")
    ast_cmd = (
        f"$e=$null;$t=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1}',[ref]$t,[ref]$e);"
        "if($e.Count -ne 0){$e|ForEach-Object{[Console]::Error.WriteLine($_.Message)};exit 1}"
    )
    r = subprocess.run([pwsh, "-NoProfile", "-Command", ast_cmd], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    # Verify Invoke-Native returns scalar int exit code even when native stdout is emitted
    fn = re.search(r"function Invoke-Native\(.*?\n\}", (REPO / "tools/install.ps1").read_text(encoding="utf-8"), re.S)
    assert fn is not None
    if os.name == "nt":
        probe = (f"{fn.group(0)}\n"
                 "$r0 = Invoke-Native 'cmd.exe' @('/c', 'echo ok && exit /b 0')\n"
                 "$r7 = Invoke-Native 'cmd.exe' @('/c', 'echo fail && exit /b 7')\n"
                 "if ($r0 -isnot [int] -or $r0 -ne 0 -or $r7 -isnot [int] -or $r7 -ne 7) { exit 1 }\n")
        assert subprocess.run([pwsh, "-NoProfile", "-Command", probe], capture_output=True, text=True).returncode == 0
    for bad in (["-Repo", "bad repo"], ["-Tag", "../evil"], ["-InstallDir", r"C:\Windows\System32"]):
        res = subprocess.run([pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO / "tools/install.ps1"), *bad], capture_output=True, text=True)
        assert res.returncode != 0, bad


def test_linux_installer_static_and_bash_checks(tmp_path):
    sh = (REPO / "tools/install.sh").read_text(encoding="utf-8")
    cmake_uv = (REPO / "cmake/python_env.cmake").read_text(encoding="utf-8")
    for tok in ("sha256sum", "--proto '=https'", "--no-same-owner", "UV_PROJECT_ENVIRONMENT"):
        assert tok in sh
    for sha in re.findall(r"linux-gnu\s+([0-9a-f]{64})", cmake_uv):
        assert sha in sh
    assert not re.search(r"curl\b.*\|\s*(ba)?sh\b", sh)

    bash = _find_bash()
    if not bash:
        pytest.skip("bash not available")
    for rel in ("tools/install.sh", "tools/start-here.sh"):
        r = subprocess.run([bash, "-n", str(REPO / rel)], capture_output=True, text=True)
        assert r.returncode == 0, f"{rel}: {r.stderr}"

    # Verify printf 'BASE=%q\n' safely preserves spaces and shell metacharacters without expansion
    tricky = "/tmp/elysium dir/$HOME 'sq' \"dq\" `uname`"
    wrapper = tmp_path / "wrap.sh"
    gen = subprocess.run(
        [bash, "-c", 'printf \'#!/usr/bin/env bash\nBASE=%q\nprintf "%%s" "$BASE"\n\' "$1" > "$2"', "_", tricky, str(wrapper)],
        capture_output=True, text=True,
    )
    assert gen.returncode == 0, gen.stderr
    run = subprocess.run([bash, str(wrapper)], capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout == tricky

    # Verify install.sh's block-scoped POSIX awk fallback parses a 4-asset release.json cleanly
    m = re.search(r"(parse_manifest_awk\(\) \{.*?\n\})", sh, re.S)
    assert m is not None
    doc = {
        "schema": 1, "version": "0.11.0", "tag": "v0.11.0", "commit": "a" * 40, "min_driver": 580,
        "assets": [
            {"name": "basalt-v0.11.0-linux-arm64.tar.gz", "platform": "linux-arm64", "size": 1, "sha256": "1" * 64, "cuda_version": "13.0.2"},
            {"name": "basalt-v0.11.0-linux-x64.tar.gz", "platform": "linux-x64", "size": 2, "sha256": "2" * 64, "cuda_version": "13.0.2"},
            {"name": "basalt-v0.11.0-windows-arm64.zip", "platform": "windows-arm64", "size": 3, "sha256": "3" * 64, "cuda_version": "13.5.0"},
            {"name": "basalt-v0.11.0-windows-x64.zip", "platform": "windows-x64", "size": 4, "sha256": "4" * 64, "cuda_version": "13.0.2"},
        ],
    }
    mf = tmp_path / "release.json"
    mf.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    for asset in doc["assets"]:
        out = subprocess.run([bash, "-c", f'{m.group(1)}\nparse_manifest_awk "$1" "$2"\n', "_", str(mf), asset["platform"]],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert out.stdout.splitlines() == ["v0.11.0", asset["name"], asset["sha256"]]
    bad = subprocess.run([bash, "-c", f'{m.group(1)}\nparse_manifest_awk "$1" "$2"\n', "_", str(mf), "macos-arm64"],
                         capture_output=True, text=True)
    assert bad.returncode != 0


# ---- 5. requirements.cmake, release_manifest.py & ci_plan.py contracts ---------------------------------------------

def test_release_workflow_manifest_and_ci_plan_contracts(tmp_path):
    yml = (REPO / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert re.search(r'^  CUDA_VERSION: "[0-9]+\.[0-9]+', yml, re.M)
    assert "--bundle-cublas-dir" in yml
    assert "dist/* release.json tools/install.ps1 tools/install.sh" in yml
    sign_block = re.search(r'if \[ -n "\$SIGN_KEY" \]; then(.*?)\n          fi', yml, re.S)
    assert sign_block is not None
    sb = sign_block.group(1)
    assert "apt-get update" in sb and "--no-install-recommends minisign" in sb
    assert "umask 077" in sb and "trap 'rm -f \"$RUNNER_TEMP/sign.key\"' EXIT INT TERM" in sb
    bash = _find_bash()
    if bash:
        m = re.search(r"- name: Package\n(?:[^\n]*\n){1,4}?        run: \|\n((?:          [^\n]*\n)+)", yml)
        assert m is not None
        pkg_sh = tmp_path / "release_package.sh"
        pkg_sh.write_text(textwrap.dedent(m.group(1)), encoding="utf-8", newline="\n")
        r = subprocess.run([bash, "-n", str(pkg_sh)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

    root, cdir, dist, meta = _make_tree(tmp_path, windows=True), tmp_path / "cdir", tmp_path / "dist", tmp_path / "meta"
    cdir.mkdir(); meta.mkdir()
    (cdir / "cublas64_13.dll").write_bytes(b"CB"); (cdir / "cublasLt64_13.dll").write_bytes(b"LT")
    assert _run_pkg(root, "windows-x64", dist, cdir, tag="v0.11.0").returncode == 0
    (meta / "windows-x64.json").write_text('{"cuda_version": "13.0.2"}\n', encoding="utf-8")
    doc = rm.manifest("v0.11.0", "b" * 40, dist, meta, 580)
    assert doc["tag"] == "v0.11.0" and len(doc["assets"]) == 1
    assert doc["assets"][0]["name"] == "basalt-v0.11.0-windows-x64.zip"

    own = cp.Ownership(REPO, cp.builtin_models(REPO))
    for path in ("tools/install.ps1", "tools/install.sh", "tools/start-here.sh", "START-HERE.bat"):
        plan = cp.classify([path], own)
        assert not (plan.shared or plan.models or plan.everything), path


def test_install_sh_validate_tar_archive_rejects_tarslip_symlink_and_forbidden(tmp_path):
    bash = _find_bash()
    if not bash:
        pytest.skip("bash not available")
    sh = (REPO / "tools/install.sh").read_text(encoding="utf-8")
    m = re.search(r"(validate_tar_archive\(\) \{.*?\n\})", sh, re.S)
    assert m is not None
    helper = f'die() {{ echo "$*" >&2; exit 1; }}\n{m.group(1)}\nvalidate_tar_archive "$1" 1\n'

    def _make_tar(name: str, entries: list[tuple[str, bytes | None, str | None]]) -> Path:
        p = tmp_path / name
        with tarfile.open(p, "w:gz") as tf:
            for arc, data, link in entries:
                ti = tarfile.TarInfo(arc)
                if link is not None:
                    ti.type = tarfile.SYMTYPE; ti.linkname = link; tf.addfile(ti)
                else:
                    ti.size = len(data or b""); tf.addfile(ti, io.BytesIO(data or b""))
        return p

    good = _make_tar("good.tar.gz", [("top/bin/basalt", b"ok", None), ("top/bin/libcublas.so.13", b"ok", None)])
    assert subprocess.run([bash, "-c", helper, "_", good.name], cwd=tmp_path, capture_output=True, text=True).returncode == 0
    for name, entries in [
        ("slip.tar.gz", [("top/../../evil", b"x", None)]), ("sym.tar.gz", [("top/bin/libcublas.so.13", None, "/usr/lib/libcuda.so.1")]),
        ("drv.tar.gz", [("top/bin/libcuda.so.1", b"x", None)]), ("cudart.tar.gz", [("top/bin/libcudart.so.13", b"x", None)]),
    ]:
        bad = _make_tar(name, entries)
        res = subprocess.run([bash, "-c", helper, "_", bad.name], cwd=tmp_path, capture_output=True, text=True)
        assert res.returncode != 0 and "refusing" in res.stderr.lower(), (name, res.stderr)


def test_installers_preserve_models_after_sync_and_wrappers_with_rollback_and_totals():
    ps1 = (REPO / "tools/install.ps1").read_text(encoding="utf-8")
    sh = (REPO / "tools/install.sh").read_text(encoding="utf-8")
    # Both installers preserve basalt_config.totals*.json alongside basalt_config.json
    assert "basalt_config.totals*.json" in ps1
    assert "basalt_config.totals*.json" in sh
    # install.ps1: models\ moved strictly AFTER uv sync and BEFORE $installSucceeded = $true, with rollback guard
    idx_sync_ps = ps1.index("uv sync failed")
    idx_move_ps = ps1.index("[IO.Directory]::Move($prevModels, $newModels)")
    idx_done_ps = ps1.index("$installSucceeded = $true")
    assert idx_sync_ps < idx_move_ps < idx_done_ps
    assert "$movedModels" in ps1 and "[IO.Directory]::Move($newModels, $prevModels)" in ps1
    # install.sh: models/ moved strictly AFTER uv sync AND write_wrapper, BEFORE INSTALL_DONE=1, with cleanup rollback guard
    idx_sync_sh = sh.index("sync --locked --inexact --no-dev")
    idx_wrap_sh = sh.index("write_wrapper basalt-bench basalt-bench")
    idx_move_sh = sh.index('mv -- "$BACKUP/models" "$INSTALL_DIR/models"')
    idx_done_sh = sh.index("INSTALL_DONE=1")
    assert idx_sync_sh < idx_wrap_sh < idx_move_sh < idx_done_sh
    assert 'mv -- "$INSTALL_DIR/models" "$BACKUP/models"' in sh and "MODELS_MOVED=1" in sh
