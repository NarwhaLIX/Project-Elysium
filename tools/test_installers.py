"""Runtime tests for tools/install.sh and tools/install.ps1 (P0-01, P0-02, P1-18)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
WIN_GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")


def _find_bash() -> str | None:
    if os.name == "nt":
        return str(WIN_GIT_BASH) if WIN_GIT_BASH.is_file() else None
    found = shutil.which("bash")
    return found if (found and Path(found).name.lower() == "bash") else None


def _to_bash_path(p: Path) -> str:
    s = str(p.resolve())
    if os.name == "nt" and len(s) >= 2 and s[1] == ":":
        return f"/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s


def _extract_sh_block(sh: str, start_pat: str, end_pat: str) -> str:
    m = re.search(f"({start_pat}.*?{end_pat})", sh, re.S)
    assert m is not None, f"missing block {start_pat!r}..{end_pat!r} in tools/install.sh"
    return m.group(1)


def test_install_sh_help_exits_cleanly_under_set_u():
    bash = _find_bash()
    if not bash:
        pytest.skip("bash not available")
    r = subprocess.run([bash, str(TOOLS / "install.sh"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "Usage: install.sh" in r.stdout


def test_install_sh_p0_01_write_wrapper_executes_under_set_euo_pipefail(tmp_path):
    bash = _find_bash()
    if not bash:
        pytest.skip("bash not available")
    sh = (TOOLS / "install.sh").read_text(encoding="utf-8")
    fn = _extract_sh_block(sh, r"write_wrapper\(\) \{", r"\n\}")
    install_dir = tmp_path / "install dir"
    bin_dir = tmp_path / "bin dir"
    (install_dir / "bin").mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    fake = install_dir / "bin" / "basalt"
    fake.write_text('#!/usr/bin/env bash\nprintf "ok:%s:%s" "$LD_LIBRARY_PATH" "$*"\n', encoding="utf-8", newline="\n")
    fake.chmod(0o755)
    script = (
        "set -euo pipefail\n"
        f'INSTALL_DIR="{_to_bash_path(install_dir)}"\n'
        f'BIN_DIR="{_to_bash_path(bin_dir)}"\n'
        f"{fn}\n"
        "write_wrapper basalt basalt\n"
    )
    r = subprocess.run([bash, "-c", script], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    wrapper = bin_dir / "basalt"
    assert wrapper.is_file()
    txt = wrapper.read_text(encoding="utf-8")
    assert "LD_LIBRARY_PATH=" in txt and 'exec "$BASE/bin/basalt" "$@"' in txt
    if os.name != "nt":
        assert (os.stat(wrapper).st_mode & 0o777) == 0o755
    run = subprocess.run([bash, str(wrapper), "arg1", "arg2"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("ok:") and run.stdout.endswith(":arg1 arg2")


def test_install_sh_p1_18_rollback_on_uv_failure_and_no_rollback_on_no_path_success(tmp_path):
    bash = _find_bash()
    if not bash:
        pytest.skip("bash not available")
    sh = (TOOLS / "install.sh").read_text(encoding="utf-8")
    hdr = _extract_sh_block(sh, r'TMP_DIR=""', r"trap 'exit 143' TERM")
    swap = _extract_sh_block(sh, r"# 5\. Atomic swap preserving user config", r'die "failed to install into \$INSTALL_DIR"')
    tail = _extract_sh_block(sh, r'if \[ "\$NO_PATH" -eq 0 \]; then', r'\$INSTALL_DIR/bin/basalt" doctor \|\| true\nfi')

    def _seed_pair(case: Path):
        inst, stage, tmp = case / "inst", case / "tmp" / "stage", case / "tmp"
        (inst / "bin").mkdir(parents=True)
        (inst / ".venv").mkdir(parents=True)
        (inst / "bin" / "basalt").write_text("#!/usr/bin/env bash\necho v1\n", encoding="utf-8", newline="\n")
        (inst / ".venv" / "marker").write_text("v1-venv", encoding="utf-8")
        (inst / "basalt_config.json").write_text('{"keep": 1}\n', encoding="utf-8")
        (stage / "bin").mkdir(parents=True)
        (stage / "bin" / "basalt").write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8", newline="\n")
        (stage / "bin" / "basalt").chmod(0o755)
        return inst, stage, tmp

    # Case 1: post-swap uv sync fails -> cleanup trap restores v1 + .venv + basalt_config.json intact
    inst1, stage1, tmp1 = _seed_pair(tmp_path / "fail_case")
    s_fail = (
        "set -euo pipefail\n"
        f"{hdr}\n"
        f'TMP_DIR="{_to_bash_path(tmp1)}"\n'
        f'INSTALL_DIR="{_to_bash_path(inst1)}"\n'
        f'STAGED_ROOT="{_to_bash_path(stage1)}"\n'
        f"{swap}\n"
        "false\n"
    )
    r1 = subprocess.run([bash, "-c", s_fail], capture_output=True, text=True)
    assert r1.returncode != 0
    assert (inst1 / "bin" / "basalt").read_text(encoding="utf-8").strip().endswith("v1")
    assert (inst1 / ".venv" / "marker").read_text(encoding="utf-8") == "v1-venv"
    assert (inst1 / "basalt_config.json").read_text(encoding="utf-8").strip() == '{"keep": 1}'
    assert not tmp1.exists()

    # Case 2: --no-path upgrade succeeds even if optional doctor exits 1 -> NO rollback, v2 kept + config preserved
    inst2, stage2, tmp2 = _seed_pair(tmp_path / "nopath_ok")
    s_ok = (
        "set -euo pipefail\n"
        f"{hdr}\n"
        "NO_PATH=1\n"
        f'BIN_DIR="{_to_bash_path(tmp_path / "unused_bin")}"\n'
        f'TMP_DIR="{_to_bash_path(tmp2)}"\n'
        f'INSTALL_DIR="{_to_bash_path(inst2)}"\n'
        f'STAGED_ROOT="{_to_bash_path(stage2)}"\n'
        f"{swap}\n"
        f"{tail}\n"
    )
    r2 = subprocess.run([bash, "-c", s_ok], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    assert "exit 1" in (inst2 / "bin" / "basalt").read_text(encoding="utf-8")
    assert (inst2 / "basalt_config.json").read_text(encoding="utf-8").strip() == '{"keep": 1}'
    assert not (inst2 / ".venv" / "marker").exists()
    assert not tmp2.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows NTFS lock semantics")
def test_install_ps1_p0_02_locked_exe_and_p1_18_finally_rollback(tmp_path):
    pwsh = shutil.which("powershell") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("powershell not installed")
    ps1 = (TOOLS / "install.ps1").read_text(encoding="utf-8")
    m_init = re.search(r"(\$preserveTmp = \$false;.*?\$backup = Join-Path \$tmp 'prev')", ps1, re.S)
    m_swap = re.search(r"(# 4\. Atomic swap preserving user config.*?\[IO\.Directory\]::Move\(\$stagedRoot, \$fullInstall\))", ps1, re.S)
    m_fin = re.search(r"(\} finally \{\r?\n\s*if \(\$movedOld -and -not \$installSucceeded\).*?\r?\n\})", ps1, re.S)
    assert m_init and m_swap and m_fin, "tools/install.ps1 missing expected swap/rollback blocks"

    def _seed_win(case: Path):
        inst, tmp, stage = case / "inst", case / "tmp", case / "tmp" / "stage"
        (inst / "bin").mkdir(parents=True)
        (inst / ".venv").mkdir(parents=True)
        (inst / "bin" / "basalt.exe").write_bytes(b"v1-exe")
        (inst / ".venv" / "marker").write_text("v1-venv", encoding="utf-8")
        (inst / "basalt_config.json").write_text('{"cfg": "v1"}\n', encoding="utf-8")
        (stage / "bin").mkdir(parents=True)
        (stage / "bin" / "basalt.exe").write_bytes(b"v2-exe")
        return inst, tmp, stage

    psq = lambda p: str(p).replace("'", "''")
    # 1. P0-02: open handle on bin\basalt.exe blocks Directory.Move atomically without deleting .venv or config!
    inst1, tmp1, stage1 = _seed_win(tmp_path / "locked")
    ps_lock = (
        "Set-StrictMode -Version Latest; $ErrorActionPreference = 'Stop'\n"
        f"$fullInstall = '{psq(inst1)}'; $tmp = '{psq(tmp1)}'; $stagedRoot = '{psq(stage1)}'\n"
        f"{m_init.group(1)}\n"
        "try {\n"
        f"{m_swap.group(1)}\n"
        "  $installSucceeded = $true\n"
        f"{m_fin.group(1)}\n"
    )
    with open(inst1 / "bin" / "basalt.exe", "rb") as _held:
        r_lock = subprocess.run([pwsh, "-NoProfile", "-Command", ps_lock], capture_output=True, text=True)
    assert r_lock.returncode != 0
    assert "in use" in (r_lock.stderr + r_lock.stdout).lower()
    assert (inst1 / "bin" / "basalt.exe").read_bytes() == b"v1-exe"
    assert (inst1 / ".venv" / "marker").read_text(encoding="utf-8") == "v1-venv"
    assert (inst1 / "basalt_config.json").read_text(encoding="utf-8").strip() == '{"cfg": "v1"}'
    assert not tmp1.exists()

    # 2. P1-18: post-swap uv sync failure triggers finally rollback restoring v1 + .venv + basalt_config.json
    inst2, tmp2, stage2 = _seed_win(tmp_path / "uv_fail")
    ps_fail = (
        "Set-StrictMode -Version Latest; $ErrorActionPreference = 'Stop'\n"
        f"$fullInstall = '{psq(inst2)}'; $tmp = '{psq(tmp2)}'; $stagedRoot = '{psq(stage2)}'\n"
        f"{m_init.group(1)}\n"
        "try {\n"
        f"{m_swap.group(1)}\n"
        "  throw 'uv sync failed with exit code 1.'\n"
        f"{m_fin.group(1)}\n"
    )
    r_fail = subprocess.run([pwsh, "-NoProfile", "-Command", ps_fail], capture_output=True, text=True)
    assert r_fail.returncode != 0
    assert (inst2 / "bin" / "basalt.exe").read_bytes() == b"v1-exe"
    assert (inst2 / ".venv" / "marker").read_text(encoding="utf-8") == "v1-venv"
    assert (inst2 / "basalt_config.json").read_text(encoding="utf-8").strip() == '{"cfg": "v1"}'
    assert not tmp2.exists()

    # 3. Early failure before swap under Set-StrictMode does not crash finally
    inst3, tmp3, stage3 = _seed_win(tmp_path / "early_fail")
    ps_early = (
        "Set-StrictMode -Version Latest; $ErrorActionPreference = 'Stop'\n"
        f"$fullInstall = '{psq(inst3)}'; $tmp = '{psq(tmp3)}'; $stagedRoot = '{psq(stage3)}'\n"
        f"{m_init.group(1)}\n"
        "try { throw 'download failed' }\n"
        f"{m_fin.group(1)[2:]}\n"
    )
    r_early = subprocess.run([pwsh, "-NoProfile", "-Command", ps_early], capture_output=True, text=True)
    assert r_early.returncode != 0 and "download failed" in (r_early.stderr + r_early.stdout)
    assert not tmp3.exists()
