#!/usr/bin/env python3
"""Pure-Python unit & fault-injection test suite for tools/gauntlet_ab_bench.py."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "tools" / "gauntlet_ab_bench.py"
sys.path.insert(0, str(ROOT / "tools"))
import gauntlet_ab_bench as gab  # noqa: E402


def _write_stub(tmp_path: Path, name: str, body: str) -> str:
    p = tmp_path / name; p.write_text(body, encoding="utf-8"); return json.dumps([sys.executable, str(p)])

def _run_harness(args: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(HARNESS), *args], capture_output=True, text=True, timeout=timeout)

def _pid_alive(pid: int) -> bool:
    if os.name == "nt": return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    try: os.kill(pid, 0); return True
    except OSError: return False


def test_abba_order_warmup_exclusion_and_win_regress(tmp_path: Path) -> None:
    log = tmp_path / "order.txt"
    stub_body = (
        "import json, sys, pathlib\n"
        f"log = pathlib.Path({str(log)!r})\n"
        "arm = sys.argv[1]\n"
        "count = len(log.read_text().splitlines()) if log.exists() else 0\n"
        "with log.open('a') as f: f.write(arm + '\\n')\n"
        "tok = 999.0 if count < 2 else (100.0 if arm == 'A' else float(sys.argv[2]))\n"
        "print(json.dumps({'summary':[{'test':'tg conv','tok_s_mean':tok}],'results':[{'test':'tg conv','tok_s':tok,'tokens_per_pass':2.5}]}))\n"
    )
    p = tmp_path / "stub.py"
    p.write_text(stub_body, encoding="utf-8")
    out_win = tmp_path / "win.json"
    r = _run_harness([
        "--cmd-a", json.dumps([sys.executable, str(p), "A", "100.0"]),
        "--cmd-b", json.dumps([sys.executable, str(p), "B", "105.0"]),
        "--repeats", "1", "--out-json", str(out_win),
    ])
    assert r.returncode == 0, r.stderr
    assert log.read_text().splitlines() == ["A", "B", "A", "B", "B", "A"]
    rec = json.loads(out_win.read_text(encoding="utf-8"))
    assert rec["verdict"] == "WIN"
    assert len(rec["warmups"]) == 2 and len(rec["legs"]) == 4
    assert rec["summary"]["a_tok_s_mean"] == pytest.approx(100.0)
    assert rec["summary"]["b_tok_s_mean"] == pytest.approx(105.0)

    # Asymmetric regression -> REGRESS
    log.unlink()
    out_reg = tmp_path / "reg.json"
    r2 = _run_harness([
        "--cmd-a", json.dumps([sys.executable, str(p), "A", "100.0"]),
        "--cmd-b", json.dumps([sys.executable, str(p), "B", "95.0"]),
        "--repeats", "1", "--out-json", str(out_reg),
    ])
    assert r2.returncode == 0
    assert json.loads(out_reg.read_text(encoding="utf-8"))["verdict"] == "REGRESS"


def test_repeats_zero_rejected(tmp_path: Path) -> None:
    out = tmp_path / "rep0.json"
    r = _run_harness(["--cmd-a", '["echo","a"]', "--cmd-b", '["echo","b"]', "--repeats", "0", "--out-json", str(out)])
    assert r.returncode == 2
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "ERROR"


def test_output_sanity_fault_payloads() -> None:
    assert gab.check_output_sanity(b"Hello world, exact lossless answer.")[0]
    assert not gab.check_output_sanity(b"\xff\xfe")[0]
    assert not gab.check_output_sanity(b"   ")[0]
    assert not gab.check_output_sanity(b"logit = NaN in step 4")[0]
    assert not gab.check_output_sanity(("the " * 60).encode("utf-8"))[0]


@pytest.mark.parametrize("payload,extra", [
    ('print("{\\"summary\\":[{\\"test\\":\\"tg\\",\\"tok_s_mean\\":NaN}],\\"results\\":[{\\"tok_s\\":NaN}]}")', []),
    ('print("{\\"summary\\":[{\\"test\\":\\"tg\\",\\"tok_s_mean\\":null}],\\"results\\":[{\\"tok_s\\":null}]}")', []),
    ('import json; print(json.dumps({"results":[{"tok_s":0.0}]}))', []),
    ('print("{truncated json")', []),
    ('import sys; sys.stdout.buffer.write(b"\\xff\\xfe")', []),
    ('import json; print(json.dumps({"results":[{"tok_s":100.0}],"kld":{"ran":True,"kld_mean":2e-4}}))', ["--max-kld", "1e-4"]),
    ('import json; print(json.dumps({"results":[{"tok_s":100.0}],"kld":{"ran":False,"kld_mean":0.0}}))', []),
    ('import json; print(json.dumps({"results":[{"tok_s":100.0}],"kld":{"ran":True,"kld_mean":False}}))', []),
    ('import json; print(json.dumps({"results":[{"tok_s":100.0}],"kld":{"ran":True,"kld_mean":-0.1}}))', []),
])
def test_corrupt_nan_kld_emit_error_receipt(tmp_path: Path, payload: str, extra: list[str]) -> None:
    cmd = _write_stub(tmp_path, "bad.py", payload + "\n")
    out = tmp_path / "err.json"
    r = _run_harness(["--cmd-a", cmd, "--cmd-b", cmd, "--repeats", "1", "--out-json", str(out), *extra])
    assert r.returncode != 0
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["verdict"] == "ERROR" and rec["errors"]


def test_ar_specdec_check_pass_and_fail(tmp_path: Path) -> None:
    ok_bench = _write_stub(tmp_path, "b.py",
        "import json; print(json.dumps({'results':[{'tok_s':50.0,'tokens_per_pass':2.4}]}))\n")
    ok_cli_a = _write_stub(tmp_path, "cli_ok_a.py", "print('auto flags: resident 2.1 GB\\nT 271\\nT 71093')\n")
    ok_cli_b = _write_stub(tmp_path, "cli_ok_b.py", "print('auto flags: resident 2.2 GB\\nT 271\\nT 71093')\n")
    bad_cli = _write_stub(tmp_path, "cli_bad.py", "print('T 271\\nT 99999')\n")
    out1 = tmp_path / "ar_ok.json"
    r1 = _run_harness(["--cmd-a", ok_bench, "--cmd-b", ok_bench, "--repeats", "1",
                       "--sanity-cmd-a", ok_cli_a, "--sanity-cmd-b", ok_cli_b,
                       "--ar-specdec-check", "--out-json", str(out1)])
    assert r1.returncode == 0
    assert json.loads(out1.read_text(encoding="utf-8"))["verdict"] == "TIE"

    out2 = tmp_path / "ar_bad.json"
    r2 = _run_harness(["--cmd-a", ok_bench, "--cmd-b", ok_bench, "--repeats", "1",
                       "--sanity-cmd-a", ok_cli_a, "--sanity-cmd-b", bad_cli,
                       "--ar-specdec-check", "--out-json", str(out2)])
    assert r2.returncode != 0
    assert json.loads(out2.read_text(encoding="utf-8"))["verdict"] == "ERROR"
    # Fail closed on missing sanity cmds, empty tokens_per_pass, and zero-token CLI header only.
    assert _run_harness(["--cmd-a", ok_bench, "--cmd-b", ok_bench, "--repeats", "1", "--ar-specdec-check"]).returncode == 2
    no_tpp = _write_stub(tmp_path, "notpp.py", "import json; print(json.dumps({'results':[{'tok_s':50.0}]}))\n")
    assert _run_harness(["--cmd-a", no_tpp, "--cmd-b", no_tpp, "--repeats", "1", "--sanity-cmd-a", ok_cli_a, "--sanity-cmd-b", ok_cli_b, "--ar-specdec-check"]).returncode != 0
    hdr_only = _write_stub(tmp_path, "hdr.py", "print('auto flags: resident 2.1 GB')\n")
    assert _run_harness(["--cmd-a", ok_bench, "--cmd-b", ok_bench, "--repeats", "1", "--sanity-cmd-a", hdr_only, "--sanity-cmd-b", hdr_only, "--ar-specdec-check"]).returncode != 0


def test_build_arm_cmd_inserts_before_double_dash() -> None:
    ns = type("A", (), {"seed": 42, "raw_cmds": False, "kld_base": "ref.bin", "kld_chunks": 8, "kld_t": 4, "quality": None, "smoke": False})()
    got = gab.build_arm_cmd(["basalt-bench", "--model", "m", "--", "--preload-mode", "off"], ns, None)
    assert got.index("--seed") < got.index("--") and got.index("--kld-base") < got.index("--")
    assert got[got.index("--") + 1:] == ["--preload-mode", "off"]


def _make_sleeper_stub(tmp_path: Path, pid_file: Path) -> str:
    body = (
        "import os, subprocess, sys, time, pathlib\n"
        f"pf = pathlib.Path({str(pid_file)!r})\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "pf.write_text(f'{os.getpid()} {child.pid}', encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    return _write_stub(tmp_path, "sleeper.py", body)


def test_process_tree_kill_on_timeout(tmp_path: Path) -> None:
    pid_file = tmp_path / "pids_to.txt"
    cmd = _make_sleeper_stub(tmp_path, pid_file)
    out = tmp_path / "to.json"
    t0 = time.monotonic()
    r = _run_harness(["--cmd-a", cmd, "--cmd-b", cmd, "--repeats", "1", "--timeout-s", "0.8", "--out-json", str(out)])
    assert r.returncode != 0
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "ERROR"
    assert pid_file.exists()
    p_pid, c_pid = (int(x) for x in pid_file.read_text(encoding="utf-8").split())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and (_pid_alive(p_pid) or _pid_alive(c_pid)):
        time.sleep(0.05)
    assert not _pid_alive(p_pid) and not _pid_alive(c_pid), f"leaked pids {p_pid}, {c_pid} after {time.monotonic()-t0:.2f}s"


def test_process_tree_kill_on_sigint(tmp_path: Path) -> None:
    pid_file = tmp_path / "pids_int.txt"
    cmd = _make_sleeper_stub(tmp_path, pid_file)
    out = tmp_path / "int.json"
    kw = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    proc = subprocess.Popen(
        [sys.executable, str(HARNESS), "--cmd-a", cmd, "--cmd-b", cmd, "--repeats", "1", "--out-json", str(out)], **kw)
    t_wait = time.monotonic() + 5.0
    while time.monotonic() < t_wait and not pid_file.exists():
        time.sleep(0.05)
    assert pid_file.exists(), "sleeper stub did not start"
    p_pid, c_pid = (int(x) for x in pid_file.read_text(encoding="utf-8").split())
    t_sig = time.monotonic()
    if os.name == "nt":
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        proc.send_signal(signal.SIGINT)
    proc.wait(timeout=5.0)
    deadline = t_sig + 2.0
    while time.monotonic() < deadline and (_pid_alive(p_pid) or _pid_alive(c_pid)):
        time.sleep(0.05)
    assert not _pid_alive(p_pid) and not _pid_alive(c_pid), f"leaked pids {p_pid}, {c_pid}"
