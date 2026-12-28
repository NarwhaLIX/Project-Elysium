#!/usr/bin/env python3
"""Shared Cloud GPU ABBA benchmark harness wrapping basalt-bench (-o json) and basalt CLI."""
from __future__ import annotations

import argparse, ctypes, json, math, os, re, shlex, signal, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path
from typing import Any

_BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf|\+inf)(?![A-Za-z0-9_])", re.I)
_REP_RE = re.compile(r"(.{1,24}?)\1{19,}|\b(\w+(?:\s+\w+){0,5})\b(?:\s+\2\b){19,}", re.I | re.S)
_NUM_KEYS = ("tok_s", "engine_tok_s", "wall_tok_s", "first_token_s", "ms_per_window", "passes_per_s",
             "tokens", "windows", "tokens_per_pass", "mean_draft_len", "hit_pct")
_ACTIVE: list[subprocess.Popen[bytes] | None] = [None]

class _MemInfo(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("pf", ctypes.c_uint32)] + [(f"m{i}", ctypes.c_size_t) for i in range(8)]
class _PerfInfo(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32)] + [(f"f{i}", ctypes.c_size_t) for i in range(10)] + [(f"u{i}", ctypes.c_uint32) for i in range(3)]

def _num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def parse_cmd(raw: str) -> list[str]:
    s = raw.strip()
    if s.startswith("["):
        arr = json.loads(s)
        if not isinstance(arr, list) or not arr or not all(isinstance(x, str) for x in arr): raise ValueError("JSON command must be a non-empty list of strings")
        return arr
    parts = shlex.split(s, posix=(os.name != "nt"))
    if os.name == "nt": parts = [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in ('"', "'") else p for p in parts]
    if not parts: raise ValueError("empty command")
    return parts

def check_output_sanity(raw: bytes) -> tuple[bool, str]:
    try: text = raw.decode("utf-8", errors="strict").strip()
    except UnicodeDecodeError as exc: return False, f"invalid UTF-8: {exc}"
    if not text: return False, "empty output"
    if _BAD_NUM_RE.search(text): return False, "NaN/Inf token detected"
    return (False, "degenerate repetition loop detected") if _REP_RE.search(text) else (True, "ok")

def sample_telemetry(pid: int | None) -> dict[str, float | int | None]:
    rss = vram = commit = fd = None
    if os.name == "nt":
        k32, ps = ctypes.windll.kernel32, ctypes.windll.psapi
        if pid and (h := k32.OpenProcess(0x0410, False, int(pid))):
            try:
                mc, hc = _MemInfo(cb=ctypes.sizeof(_MemInfo)), ctypes.c_uint32(0)
                if ps.GetProcessMemoryInfo(h, ctypes.byref(mc), mc.cb): rss = round(mc.m1 / 1048576.0, 2)
                if k32.GetProcessHandleCount(h, ctypes.byref(hc)): fd = int(hc.value)
            finally: k32.CloseHandle(h)
        pi = _PerfInfo(cb=ctypes.sizeof(_PerfInfo))
        if ps.GetPerformanceInfo(ctypes.byref(pi), pi.cb): commit = round((pi.f0 * pi.f9) / 1048576.0, 2)
    elif pid:
        try:
            for ln in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("VmRSS:"): rss = round(int(ln.split()[1]) / 1024.0, 2); break
            fd = len(os.listdir(f"/proc/{pid}/fd"))
        except OSError: pass
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2.0)
        if r.returncode == 0 and r.stdout.strip(): vram = round(sum(float(x) for x in r.stdout.split()), 2)
    except (OSError, ValueError, subprocess.SubprocessError): pass
    return {"rss_mib": rss, "vram_mib": vram, "commit_mib": commit, "fd_count": fd}

def drop_os_caches(model_path: str | None) -> str:
    if os.name != "nt":
        try: os.sync()
        except OSError: pass
        if getattr(os, "geteuid", lambda: 1)() == 0:
            try: Path("/proc/sys/vm/drop_caches").write_text("3\n", encoding="utf-8"); return "drop_caches"
            except OSError: pass
        if model_path and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            p = Path(model_path)
            files = [p] if p.is_file() else (sorted(p.glob("*.safetensors")) if p.is_dir() else [])
            for fp in files:
                try:
                    fd = os.open(str(fp), os.O_RDONLY)
                    try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally: os.close(fd)
                except OSError: pass
            if files: return "posix_fadvise"
    return "o_direct_check"

def kill_process_tree(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None: return
    try:
        if os.name == "nt": subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=5.0, check=False)
        else: os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        try: proc.kill()
        except OSError: pass
    try: proc.wait(timeout=3.0)
    except subprocess.SubprocessError: pass

def run_isolated(cmd: list[str], timeout_s: float) -> tuple[int, bytes, bytes, float, dict[str, Any]]:
    kw: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
                          ("creationflags" if os.name == "nt" else "start_new_session"): subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else True}
    t0, proc = time.monotonic(), subprocess.Popen(cmd, **kw)
    _ACTIVE[0], bufs, stop_ev = proc, [b"", b""], threading.Event()
    peak: dict[str, Any] = {"rss_mib": None, "vram_mib": None, "commit_mib": None, "fd_count": None}
    def _drain(idx: int, pipe: Any) -> None:
        try: bufs[idx] = pipe.read()
        except OSError: pass
    def _poll() -> None:
        while not stop_ev.is_set() and proc.poll() is None:
            for k, v in sample_telemetry(proc.pid).items():
                if v is not None and (peak[k] is None or v > peak[k]): peak[k] = v
            stop_ev.wait(0.25)
    ts = [threading.Thread(target=_drain, args=(0, proc.stdout), daemon=True),
          threading.Thread(target=_drain, args=(1, proc.stderr), daemon=True), threading.Thread(target=_poll, daemon=True)]
    for t in ts: t.start()
    try:
        while proc.poll() is None:
            if time.monotonic() - t0 > timeout_s:
                kill_process_tree(proc); return -9, bufs[0], bufs[1] + b"\nTIMEOUT", round(time.monotonic() - t0, 3), peak
            time.sleep(0.05)
        for t in ts[:2]: t.join(timeout=2.0)
        return proc.returncode, bufs[0], bufs[1], round(time.monotonic() - t0, 3), peak
    finally:
        stop_ev.set(); kill_process_tree(proc); _ACTIVE[0] = None
        for t in ts: t.join(timeout=1.0)

def _finite(obj: Any, path: str = "") -> str | None:
    if isinstance(obj, float) and not math.isfinite(obj): return f"non-finite float at {path or 'root'}"
    if isinstance(obj, dict):
        for k, v in obj.items():
            if (b := _finite(v, f"{path}.{k}" if path else str(k))): return b
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if (b := _finite(v, f"{path}[{i}]")): return b
    return None

def parse_bench_json(raw: bytes, max_kld: float, req_kld: bool, req_qual: bool) -> tuple[dict[str, Any] | None, str | None]:
    try: text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc: return None, f"invalid UTF-8 stdout: {exc}"
    if (idx := text.find("{")) < 0: return None, "no JSON object in stdout"
    try: data = json.loads(text[idx:], parse_constant=lambda _: float("nan"))
    except json.JSONDecodeError as exc: return None, f"corrupt JSON stdout: {exc}"
    if not isinstance(data, dict): return None, "JSON root is not an object"
    if (bad := _finite(data)): return None, bad
    results, summary = data.get("results") or [], data.get("summary") or []
    if not isinstance(results, list) or not isinstance(summary, list): return None, "missing summary/results arrays"
    if any(not isinstance(s, dict) or ("tok_s_mean" in s and not _num(s["tok_s_mean"])) for s in summary): return None, "non-numeric summary.tok_s_mean"
    for key, req in (("kld", req_kld), ("quality", req_qual)):
        blk = data.get(key)
        if req and not isinstance(blk, dict): return None, f"missing required {key} object"
        if isinstance(blk, dict):
            if blk.get("ran") is not True: return None, f"{key}.ran is not true ({blk.get('error', '')})"
            if not _num(km := blk.get("kld_mean")) or km < 0.0 or km > max_kld: return None, f"{key}.kld_mean={km} invalid (max_kld={max_kld})"
    items = []
    for r in results:
        if not isinstance(r, dict): return None, "malformed result entry"
        if any(not _num(r[k]) for k in _NUM_KEYS if k in r): return None, "non-numeric field in results"
        item: dict[str, Any] = {"test": r.get("test", ""), **{k: float(r[k]) for k in _NUM_KEYS if k in r}}
        if "verify_ms_by_t" in r:
            if not isinstance(vm := r["verify_ms_by_t"], dict) or any(not _num(v) for v in vm.values()): return None, "non-numeric verify_ms_by_t"
            item["verify_ms_by_t"] = vm
        items.append(item)
    if not items and not summary and not data.get("kld") and not data.get("quality"): return None, "empty benchmark receipt"
    return {"results": items, "summary": summary, "kld": data.get("kld"), "quality": data.get("quality")}, None

def primary_tok_s(m: dict[str, Any]) -> float | None:
    for key in ("tok_s", "engine_tok_s", "wall_tok_s"):
        if (vals := [float(r[key]) for r in m["results"] if key in r]): return statistics.fmean(vals)
    return statistics.fmean(vals) if (vals := [float(s["tok_s_mean"]) for s in m["summary"] if "tok_s_mean" in s]) else None

def atomic_write_json(path: str, payload: dict[str, Any]) -> None:
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".abba_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh: json.dump(payload, fh, indent=2, allow_nan=False); fh.write("\n")
        os.replace(tmp, target)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise

def build_arm_cmd(base: list[str], args: argparse.Namespace, nsys_stem: Path | None) -> list[str]:
    sep = base.index("--") if "--" in base else len(base)
    head, tail = list(base[:sep]), list(base[sep:])
    if args.seed is not None and "--seed" not in head and not args.raw_cmds: head += ["--seed", str(args.seed)]
    if args.kld_base and "--kld-base" not in head:
        head += ["--kld"] + ([str(args.kld_chunks)] if args.kld_chunks else []) + ["--kld-base", args.kld_base] + (["--kld-t", str(args.kld_t)] if args.kld_t else [])
    if args.quality and "--quality" not in head: head += ["--quality", args.quality] + (["--smoke"] if args.smoke else [])
    return ["nsys", "profile", "--force-overwrite=true", "--export=sqlite", "-o", str(nsys_stem), *head, *tail] if nsys_stem else head + tail

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shared Cloud GPU ABBA benchmark harness")
    for fl, kw in (("--cmd-a", {"required": True}), ("--cmd-b", {"required": True}), ("--repeats", {"type": int, "default": 2}),
                   ("--seed", {"type": int, "default": 42}), ("--raw-cmds", {"action": "store_true"}), ("--timeout-s", {"type": float, "default": 600.0}),
                   ("--kld-base", {}), ("--kld-chunks", {"type": int}), ("--kld-t", {"type": int}), ("--quality", {}), ("--smoke", {"action": "store_true"}),
                   ("--max-kld", {"type": float, "default": 1e-4}), ("--drop-caches", {"action": "store_true"}), ("--model-path", {}),
                   ("--sanity-cmd-a", {}), ("--sanity-cmd-b", {}), ("--ar-specdec-check", {"action": "store_true"}), ("--nsys-out", {}),
                   ("--soak", {"action": "store_true"}), ("--win-pct", {"type": float, "default": 1.0}), ("--regress-pct", {"type": float, "default": 0.5}), ("--out-json", {})):
        ap.add_argument(fl, **kw)
    args = ap.parse_args(argv)
    rec: dict[str, Any] = {"verdict": "ERROR", "errors": [], "warmups": [], "legs": [], "sanity": {}, "summary": {}}
    def _finish(code: int) -> int:
        if args.out_json: atomic_write_json(args.out_json, rec)
        s = rec["summary"]
        print(f"| Verdict | Arm A tok/s | Arm B tok/s | Delta % | Errors |\n| :--- | ---: | ---: | ---: | :--- |\n"
              f"| **{rec['verdict']}** | {s.get('a_tok_s_mean', 0.0):.3f} | {s.get('b_tok_s_mean', 0.0):.3f} | {s.get('delta_pct', 0.0):+.2f}% | {'; '.join(rec['errors']) or 'none'} |")
        return code
    if args.repeats < 1: rec["errors"].append(f"--repeats must be >= 1 (got {args.repeats})"); return _finish(2)
    if args.ar_specdec_check and not (args.sanity_cmd_a and args.sanity_cmd_b): rec["errors"].append("--ar-specdec-check requires both --sanity-cmd-a and --sanity-cmd-b"); return _finish(2)
    try: cmd_a, cmd_b, san_cmds = parse_cmd(args.cmd_a), parse_cmd(args.cmd_b), {k: parse_cmd(v) for k, v in (("A", args.sanity_cmd_a), ("B", args.sanity_cmd_b)) if v}
    except ValueError as exc: rec["errors"].append(str(exc)); return _finish(2)
    sigs = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)) if s is not None]
    prev = {s: signal.getsignal(s) for s in sigs}
    def _on_sig(signum: int, _f: Any) -> None: kill_process_tree(_ACTIVE[0]); raise KeyboardInterrupt(f"signal {signum}")
    for s in sigs: signal.signal(s, _on_sig)
    try:
        nsys_dir = Path(args.nsys_out) if args.nsys_out else None
        if nsys_dir: nsys_dir.mkdir(parents=True, exist_ok=True)
        sched = [("A", True, "A_warm"), ("B", True, "B_warm")] + [(arm, False, f"r{r}_{i}_{arm}") for r in range(args.repeats) for i, arm in enumerate(("A", "B", "B", "A"))]
        for arm, is_warm, label in sched:
            cold = drop_os_caches(args.model_path) if args.drop_caches else None
            rc, out, err, elapsed, peak = run_isolated(build_arm_cmd(cmd_a if arm == "A" else cmd_b, args, (nsys_dir / label) if (nsys_dir and not is_warm) else None), args.timeout_s)
            ent: dict[str, Any] = {"label": label, "arm": arm, "warmup": is_warm, "rc": rc, "wall_s": elapsed, "cold_cache": cold, "telemetry": peak}
            if rc != 0: ent["error"] = f"rc={rc}: {err.decode('utf-8', 'replace')[-200:]}"; rec["errors"].append(f"{label} failed ({ent['error']})")
            else:
                parsed, perr = parse_bench_json(out, args.max_kld, bool(args.kld_base), bool(args.quality))
                if perr or parsed is None: ent["error"] = perr or "parse failure"; rec["errors"].append(f"{label}: {ent['error']}")
                else:
                    ent["metrics"], ent["tok_s"] = parsed, primary_tok_s(parsed)
                    if cold == "o_direct_check": ent["o_direct_seen"] = "unbuffered" in err.decode("utf-8", "replace").lower()
            (rec["warmups"] if is_warm else rec["legs"]).append(ent)
            if rec["errors"]: return _finish(1)
        if san_cmds:
            s_out: dict[str, bytes] = {}
            for key, base_s in san_cmds.items():
                scmd = list(base_s) + (["--spec", "0" if key == "A" else "4"] if args.ar_specdec_check and "--spec" not in base_s else [])
                if args.seed is not None and "--seed" not in scmd and not args.raw_cmds: scmd += ["--seed", str(args.seed)]
                rc, out, _, elapsed, peak = run_isolated(scmd, args.timeout_s)
                ok, reason = (False, f"rc={rc}") if rc != 0 else check_output_sanity(out)
                rec["sanity"][key] = {"rc": rc, "ok": ok, "reason": reason, "wall_s": elapsed, "telemetry": peak}
                if not ok: rec["errors"].append(f"sanity {key}: {reason}"); return _finish(1)
                s_out[key] = out
            if args.ar_specdec_check:
                ta, tb = [l for l in s_out["A"].splitlines() if l.startswith(b"T ")], [l for l in s_out["B"].splitlines() if l.startswith(b"T ")]
                is_cli = bool(ta or tb or b"auto flags:" in s_out["A"] or b"auto flags:" in s_out["B"])
                if (not ta or ta != tb) if is_cli else (s_out["A"] != s_out["B"]): rec["errors"].append("AR==SpecDec mismatch between --spec 0 (A) and --spec N (B)"); return _finish(1)
                tpp = [float(r["tokens_per_pass"]) for lg in rec["legs"] if lg["arm"] == "B" for r in lg["metrics"]["results"] if "tokens_per_pass" in r]
                if not tpp or statistics.fmean(tpp) <= 1.0: rec["errors"].append(f"AR==SpecDec missing or trivial drafting (tpp={tpp})"); return _finish(1)
        if args.soak and len(rec["legs"]) >= 2:
            f0, f1 = rec["legs"][0]["telemetry"], rec["legs"][-1]["telemetry"]
            for k, lim in (("rss_mib", 64.0), ("vram_mib", 64.0), ("commit_mib", 64.0), ("fd_count", 0)):
                if f0.get(k) is not None and f1.get(k) is not None and (f1[k] - f0[k]) > lim: rec["errors"].append(f"soak plateau exceeded for {k}: {f0[k]} -> {f1[k]}"); return _finish(1)
        a_v = [lg["tok_s"] for lg in rec["legs"] if lg["arm"] == "A" and _num(lg.get("tok_s")) and lg["tok_s"] > 0.0]
        b_v = [lg["tok_s"] for lg in rec["legs"] if lg["arm"] == "B" and _num(lg.get("tok_s")) and lg["tok_s"] > 0.0]
        if len(a_v) != args.repeats * 2 or len(b_v) != args.repeats * 2: rec["errors"].append("missing or non-positive tok_s in timed legs"); return _finish(1)
        a_m, b_m = statistics.fmean(a_v), statistics.fmean(b_v); dp = (b_m - a_m) / a_m * 100.0
        rec["summary"] = {"a_tok_s_mean": round(a_m, 4), "b_tok_s_mean": round(b_m, 4), "delta_pct": round(dp, 3), "timed_legs": len(rec["legs"])}
        rec["verdict"] = "WIN" if dp >= args.win_pct else ("REGRESS" if dp < -args.regress_pct else "TIE")
        return _finish(0)
    except KeyboardInterrupt: kill_process_tree(_ACTIVE[0]); rec["errors"].append("interrupted by signal"); return _finish(130)
    finally:
        for s, h in prev.items(): signal.signal(s, h)

if __name__ == "__main__": sys.exit(main())
