"""Tests for POST /api/precision, svc.arch wiring, ParkEngine/pool rollback, and 200 Hz purity race."""
from __future__ import annotations

import http.client
import json
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve import handler, server as srv
from serve.config import build_parser
from serve.engine.errors import EngineStartError
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.models import normalize_arch
from serve.router import Router
from serve.service import Service
from serve.startup import Registry, Shared
from serve.util.logbuf import LogBuffer
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"


class SpawnMockEngine(MockEngine):
    """MockEngine emulating ProcessEngine spawn tuple, unload/restart/discard, sleep/park, and batch ctl lock."""

    def __init__(self, tok, text="ok", *, args=None, loaded=True, batch=0, delay_s=0.0):
        super().__init__(tok, text, max_context=8192, batch=batch, delay_s=delay_s)
        self.spawn = ("basalt", list(args or ["--model", "m.basalt"]), None)
        self._alive = loaded
        self.unloaded = not loaded
        self.asleep = False
        self.ctl = threading.Lock() if batch else None
        self.unload_calls = 0
        self.restart_calls = 0
        self.discard_calls = 0
        self.fail_restart = None
        self.restart_gate: threading.Event | None = None
        self.restart_started: threading.Event | None = None
        self.info = self._info_for_args() if loaded else {}

    def _info_for_args(self):
        if "--lossy-fp4-prefill" in self.spawn[1]:
            return {"lossy": "--lossy-fp4-prefill", "purity": "lossy"}
        return {"lossy": "none", "purity": "certified"}

    def alive(self): return self._alive

    def unload(self):
        self.unload_calls += 1
        self._alive, self.unloaded, self.asleep = False, True, False

    def discard(self):
        self.discard_calls += 1
        self.asleep = False
        self.unload()

    def close(self): self.unload()
    def park(self, fits=None): self.asleep = True; return "asleep"
    def held_mib(self): return 512

    def restart(self, tries=1):
        self.restart_calls += 1
        if self.restart_started is not None:
            self.restart_started.set()
        if self.restart_gate is not None:
            self.restart_gate.wait(10)
        if self.fail_restart is not None:
            raise self.fail_restart
        self._alive, self.unloaded, self.asleep = True, False, False
        self.info = self._info_for_args()


def _make_svc(name: str, arch: str | None = "qwen35moe", **eng_kw):
    tok = ByteTokenizer()
    eng = SpawnMockEngine(tok, **eng_kw)
    svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name=name)
    svc.arch = arch
    return svc, eng


def _http(port: int, method: str, path: str, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    hdrs = dict(headers or {})
    if host is not None: hdrs["Host"] = host
    data = json.dumps(body).encode("utf-8") if body is not None else None
    if data is not None: hdrs.setdefault("Content-Type", "application/json")
    try:
        c.request(method, path, body=data, headers=hdrs)
        r = c.getresponse()
        raw = r.read()
        return r.status, json.loads(raw) if raw[:1] in (b"{", b"[") else raw
    finally:
        c.close()


def _own_headers(port: int, extra=None):
    return {"Origin": f"http://127.0.0.1:{port}", "Host": f"127.0.0.1:{port}", **(extra or {})}


class BuildModelArchAndMutualExclusion(unittest.TestCase):
    def test_build_model_populates_arch_and_normalize_arch(self):
        self.assertEqual(normalize_arch("hy_v4_flash"), "hy4flash")
        self.assertEqual(normalize_arch("glm5-next"), "glm5next")
        self.assertEqual(normalize_arch("qwen35moe"), "qwen35moe")
        self.assertIsNone(normalize_arch(None))
        a = build_parser().parse_args(["--mock-engine"])
        a.sampling_launch = {}
        for raw_arch in ("qwen35moe", "hy_v4_flash"):
            svc = srv.build_model(a, {"arch": raw_arch, "model_name": f"m-{raw_arch}", "items": [], "start_lines": []},
                                  LogBuffer(), False, None)
            self.assertEqual(svc.arch, raw_arch)

    def test_arch_validation_and_diag_w4a16_mutual_exclusion(self):
        for bad_arch in ("deepseek41", "mistral5", None):
            svc, eng = _make_svc("bad", arch=bad_arch)
            r = Router([svc])
            with self.assertRaisesRegex(ValueError, "not supported"):
                r.set_precision(svc, "fast")
            self.assertEqual(r.metrics(svc)["engine"]["precision_supported"], False)
        for ok_arch in ("qwen35moe", "qwen4exp", "hy_v4_flash"):
            svc, eng = _make_svc("ok", arch=ok_arch)
            r = Router([svc])
            self.assertEqual(r.metrics(svc)["engine"]["precision_supported"], True)
            self.assertEqual(r.set_precision(svc, "fast"), "ok")
            self.assertIn("--lossy-fp4-prefill", eng.spawn[1])
            self.assertEqual(eng.unload_calls, 1)
            self.assertEqual(eng.restart_calls, 1)
        # 00ec654 mutual exclusion: --diag-w4a16-prefill forbids mode="fast" and hides precision_supported
        svc, eng = _make_svc("diag", arch="qwen35moe", args=["--model", "m.basalt", "--diag-w4a16-prefill"])
        r = Router([svc])
        m = r.metrics(svc)
        self.assertTrue(m["engine"]["diag_w4a16_prefill"])
        self.assertFalse(m["engine"]["precision_supported"])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            r.set_precision(svc, "fast")
        self.assertEqual(eng.unload_calls, 0)
        self.assertIsNone(r.swap)
        self.assertIsNone(r._unloading)


class PrecisionHttpAndLifecycle(unittest.TestCase):
    def _serve(self, router):
        httpd = handler.serve(router, port=0)
        self.addCleanup(lambda: (router.stop(), httpd.shutdown(), httpd.server_close()))
        return httpd.server_address[1]

    def test_loaded_single_and_batched_toggle_immutable_spawn_and_busy_pause_409(self):
        for batch in (0, 2):
            svc, eng = _make_svc("qwen", arch="qwen35moe", batch=batch, delay_s=0.01)
            r = Router([svc])
            port = self._serve(r)
            old_args_ref = eng.spawn[1]
            code, body = _http(port, "POST", "/api/precision", {"model": "qwen", "mode": "fast"}, _own_headers(port))
            self.assertEqual(code, 200, body)
            self.assertIsNot(eng.spawn[1], old_args_ref, "spawn[1] must be replaced with a fresh list")
            self.assertEqual(old_args_ref, ["--model", "m.basalt"])
            self.assertIn("--lossy-fp4-prefill", eng.spawn[1])
            self.assertEqual(eng.unload_calls, 1)
            self.assertEqual(eng.restart_calls, 1)
            self.assertEqual(body["purity"]["purity"], "lossy")
            # Toggle back to lossless
            code, body = _http(port, "POST", "/api/precision", {"model": "qwen", "mode": "lossless"}, _own_headers(port))
            self.assertEqual(code, 200, body)
            self.assertNotIn("--lossy-fp4-prefill", eng.spawn[1])
            self.assertTrue(body["purity"]["lossless_certified"])
            # Concurrent generation -> 409 without breaking the stream
            started = threading.Event()
            release = threading.Event()
            orig_gen = eng.generate
            def slow_gen(*a, **kw):
                started.set()
                release.wait(5)
                yield from orig_gen(*a, **kw)
            eng.generate = slow_gen
            chat_res = []
            t = threading.Thread(target=lambda: chat_res.append(_http(
                port, "POST", "/v1/chat/completions",
                {"model": "qwen", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
            )), daemon=True)
            t.start()
            self.assertTrue(started.wait(5))
            c_busy, b_busy = _http(port, "POST", "/api/precision", {"mode": "fast"}, _own_headers(port))
            self.assertEqual(c_busy, 409, b_busy)
            release.set()
            t.join(10)
            self.assertEqual(chat_res[0][0], 200)
            # Paused server -> 409
            c_p, _ = _http(port, "POST", "/pause", {}, _own_headers(port))
            self.assertEqual(c_p, 200)
            c_pf, _ = _http(port, "POST", "/api/precision", {"mode": "fast"}, _own_headers(port))
            self.assertEqual(c_pf, 409)

    def test_unloaded_and_asleep_clear_stale_info_without_loading_or_waking(self):
        # Unloaded single model with stale lossy info: toggle lossless clears info and does NOT cold-load
        svc, eng = _make_svc("lazy", arch="qwen35moe", loaded=False, args=["--model", "m.basalt", "--lossy-fp4-prefill"])
        eng.info = {"lossy": "--lossy-fp4-prefill", "purity": "lossy"}
        r = Router([svc])
        port = self._serve(r)
        code, body = _http(port, "POST", "/api/precision", {"mode": "lossless"}, _own_headers(port))
        self.assertEqual(code, 200, body)
        self.assertFalse(svc.loaded())
        self.assertEqual(eng.restart_calls, 0)
        self.assertNotIn("--lossy-fp4-prefill", eng.spawn[1])
        self.assertNotIn("lossy", eng.info)
        self.assertNotIn("purity", eng.info)
        _, h = _http(port, "GET", "/health")
        self.assertNotEqual(h["purity"], "lossy")
        self.assertEqual(h["active_lossy_flags"], [])

        # Idle-slept model (asleep=True): calls discard(), clears stale info, does NOT wake onto GPU
        svc2, eng2 = _make_svc("nap", arch="qwen35moe", loaded=True, args=["--model", "m.basalt", "--lossy-fp4-prefill"])
        eng2.asleep = True
        r2 = Router([svc2])
        port2 = self._serve(r2)
        code2, body2 = _http(port2, "POST", "/api/precision", {"mode": "lossless"}, _own_headers(port2))
        self.assertEqual(code2, 200, body2)
        self.assertEqual(eng2.discard_calls, 1)
        self.assertEqual(eng2.restart_calls, 0)
        self.assertFalse(svc2.loaded())
        self.assertNotIn("--lossy-fp4-prefill", eng2.spawn[1])
        self.assertNotIn("lossy", eng2.info)
        _, h2 = _http(port2, "GET", "/health")
        self.assertNotEqual(h2["purity"], "lossy")
        self.assertEqual(h2["active_lossy_flags"], [])

    def test_200hz_precision_purity_race_never_emits_torn_certified_frame(self):
        svc, eng = _make_svc("race", arch="qwen35moe", loaded=True)
        r = Router([svc])
        port = self._serve(r)
        # Seed fast -> toggle back to lossless under 8-thread 200 Hz /health + /metrics hammer
        eng.restart_started = threading.Event()
        eng.restart_gate = threading.Event()
        self.addCleanup(eng.restart_gate.set)
        stop, lock, errors, h_samples, m_samples, saw_reloading = threading.Event(), threading.Lock(), [], [], [], [0]

        def hammer(idx):
            try:
                while not stop.is_set():
                    path = "/health" if idx % 2 == 0 else "/metrics"
                    st, data = _http(port, "GET", path)
                    with lock:
                        if path == "/health":
                            h_samples.append((st, data))
                            if data.get("loading") or data.get("swap") is not None:
                                saw_reloading[0] += 1
                        else:
                            m_samples.append((st, data))
                            if data.get("swap") is not None or (data.get("live") or {}).get("state") == "loading":
                                saw_reloading[0] += 1
                    time.sleep(0.005)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        workers = [threading.Thread(target=hammer, args=(i,), daemon=True) for i in range(8)]
        [w.start() for w in workers]
        try:
            res = []
            t = threading.Thread(target=lambda: res.append(
                _http(port, "POST", "/api/precision", {"mode": "fast"}, _own_headers(port))
            ), daemon=True)
            t.start()
            self.assertTrue(eng.restart_started.wait(5))
            deadline = time.monotonic() + 5.0
            while saw_reloading[0] < 40 and time.monotonic() < deadline:
                time.sleep(0.01)
            eng.restart_gate.set()
            t.join(10)
            self.assertEqual(res[0][0], 200)
            # Now toggle BACK from fast -> lossless (checking zero stale info resurrection)
            eng.restart_started.clear()
            eng.restart_gate.clear()
            res2 = []
            t2 = threading.Thread(target=lambda: res2.append(
                _http(port, "POST", "/api/precision", {"mode": "lossless"}, _own_headers(port))
            ), daemon=True)
            t2.start()
            self.assertTrue(eng.restart_started.wait(5))
            base = saw_reloading[0]
            deadline = time.monotonic() + 5.0
            while saw_reloading[0] < base + 40 and time.monotonic() < deadline:
                time.sleep(0.01)
            eng.restart_gate.set()
            t2.join(10)
            self.assertEqual(res2[0][0], 200)
        finally:
            stop.set()
            [w.join(5) for w in workers]
        self.assertEqual(errors, [])
        self.assertGreaterEqual(saw_reloading[0], 80)
        for st, d in h_samples:
            self.assertIn(st, (200, 503))
            if d.get("loading") or d.get("swap") is not None:
                self.assertFalse(d["lossless_certified"], f"certified /health during precision reload: {d}")
                self.assertNotEqual(d["purity"], "certified")
        for st, d in m_samples:
            self.assertEqual(st, 200)
            ps = d["purity_summary"]
            if d.get("swap") is not None or (d.get("live") or {}).get("state") == "loading":
                self.assertFalse(ps["lossless_certified"], f"torn /metrics during precision reload: {d}")
                self.assertNotEqual(ps["purity"], "certified")
        _, h_end = _http(port, "GET", "/health")
        self.assertTrue(h_end["lossless_certified"])
        self.assertEqual(h_end["purity"], "certified")
        self.assertEqual(h_end["active_lossy_flags"], [])

    def test_parked_isolation_cache_vram_loaded_and_pool_rollback(self):
        # Co-resident with cache_mib > 0: A loaded in VRAM, B parked in ModelCache
        svc_a, eng_a = _make_svc("A", arch="qwen35moe", loaded=True)
        svc_b, eng_b = _make_svc("B", arch="qwen35moe", loaded=True)
        svc_a.gpu_indices, svc_b.gpu_indices = [0], [1]
        r = Router([svc_a, svc_b], cache_mib=4096)
        r.active[svc_a] = None
        eng_b.asleep = True
        r.cache.add(svc_b, 512)
        port = self._serve(r)
        # Toggle parked B: evicts B via park_lock, leaves loaded A untouched!
        c_b, _ = _http(port, "POST", "/api/precision", {"model": "B", "mode": "fast"}, _own_headers(port))
        self.assertEqual(c_b, 200)
        self.assertNotIn(svc_b, r.cache)
        self.assertIn("--lossy-fp4-prefill", eng_b.spawn[1])
        self.assertEqual(eng_b.restart_calls, 0)
        self.assertEqual(eng_a.unload_calls, 0)
        self.assertTrue(svc_a.loaded())
        # Toggle VRAM-loaded A WHILE self.cache is not None: MUST unload & respawn A!
        c_a, b_a = _http(port, "POST", "/api/precision", {"model": "A", "mode": "fast"}, _own_headers(port))
        self.assertEqual(c_a, 200, b_a)
        self.assertEqual(eng_a.unload_calls, 1)
        self.assertEqual(eng_a.restart_calls, 1)
        self.assertIn("--lossy-fp4-prefill", eng_a.spawn[1])

        # 2-replica pool rollback on replica 1 EngineStartError: zero split-brain!
        r0, e0 = _make_svc("P", arch="qwen35moe", loaded=True)
        r1, e1 = _make_svc("P", arch="qwen35moe", loaded=True)
        r0.gpu_index, r1.gpu_index = 0, 1
        e1.fail_restart = EngineStartError("boom on replica 1")
        rp = Router([r0], pools={r0: [r0, r1]})
        rp.active[r0] = None
        port_p = self._serve(rp)
        c_fail, _ = _http(port_p, "POST", "/api/precision", {"model": "P", "mode": "fast"}, _own_headers(port_p))
        self.assertEqual(c_fail, 503)
        self.assertFalse(r0.loaded(), "replica 0 must be unloaded to prevent split-brain precision")
        self.assertFalse(r1.loaded())
        self.assertNotIn("--lossy-fp4-prefill", e0.spawn[1])
        self.assertNotIn("--lossy-fp4-prefill", e1.spawn[1])
        self.assertNotIn(r0, rp.active)
        self.assertIsNone(rp.swap)
        self.assertIsNone(rp._unloading)

        # Single-model dynamic router rollback also pops self.active
        rd_svc, rd_eng = _make_svc("D", arch="qwen35moe", loaded=True)
        rd_eng.fail_restart = EngineStartError("dynamic boom")
        rd = Router([rd_svc])
        rd.shared.dynamic_loader = lambda item: rd_svc
        port_d = self._serve(rd)
        self.assertEqual(_http(port_d, "POST", "/api/precision", {"mode": "fast"}, _own_headers(port_d))[0], 503)
        self.assertNotIn(rd_svc, rd.active)
        self.assertNotIn("--lossy-fp4-prefill", rd_eng.spawn[1])

    def test_security_and_idle_picker_guards(self):
        svc, _ = _make_svc("sec", arch="qwen35moe", loaded=True)
        r = Router([svc])
        port = self._serve(r)
        # Missing Origin -> 403; Foreign Origin -> 403
        self.assertEqual(_http(port, "POST", "/api/precision", {"mode": "fast"})[0], 403)
        self.assertEqual(_http(port, "POST", "/api/precision", {"mode": "fast"},
                               {"Origin": "http://evil.example", "Host": f"127.0.0.1:{port}"})[0], 403)
        # Remote peer without API key (via X-Forwarded-For / non-loopback check) -> 403
        self.assertEqual(_http(port, "POST", "/api/precision", {"mode": "fast"},
                               _own_headers(port, {"X-Forwarded-For": "203.0.113.5"}))[0], 403)
        # API key configured: bad key -> 401
        r.shared.api_key = "top-secret"
        self.assertEqual(_http(port, "POST", "/api/precision", {"mode": "fast"},
                               _own_headers(port, {"Authorization": "Bearer wrong"}))[0], 401)
        # Idle picker (zero services): omitting model -> 404
        reg = Registry([])
        reg.finish()
        idle_r = Router([], shared=Shared(LogBuffer()), registry=reg)
        idle_port = self._serve(idle_r)
        self.assertEqual(_http(idle_port, "POST", "/api/precision", {"mode": "fast"}, _own_headers(idle_port))[0], 404)

    def test_idempotent_toggle_skips_reload_swap_and_parked_eviction_and_unverified_reloads(self):
        svc_a, eng_a = _make_svc("A", arch="qwen35moe", loaded=True)
        svc_b, eng_b = _make_svc("B", arch="qwen35moe", loaded=True)
        svc_a.gpu_indices, svc_b.gpu_indices = [0], [1]
        r = Router([svc_a, svc_b], cache_mib=4096)
        r.active[svc_a] = None
        eng_b.asleep = True
        r.cache.add(svc_b, 512)
        swap_seen = []
        orig_notify = r.cv.notify_all
        def watch_notify():
            if r.swap is not None:
                swap_seen.append(dict(r.swap))
            return orig_notify()
        r.cv.notify_all = watch_notify
        port = self._serve(r)
        # 1. Idempotent lossless on already-lossless loaded A: 200, 0 unload/restart, 0 swap transition
        c, b = _http(port, "POST", "/api/precision", {"model": "A", "mode": "lossless"}, _own_headers(port))
        self.assertEqual((c, eng_a.unload_calls, eng_a.restart_calls, swap_seen), (200, 0, 0, []))
        self.assertTrue(b["purity"]["lossless_certified"])
        # 2. Idempotent lossless on parked B: 200, 0 parked eviction, 0 swap transition
        c_b, _ = _http(port, "POST", "/api/precision", {"model": "B", "mode": "lossless"}, _own_headers(port))
        self.assertEqual((c_b, eng_b.discard_calls, swap_seen), (200, 0, []))
        self.assertIn(svc_b, r.cache)
        # 3. Loaded engine with unverified/missing info["lossy"] must NOT short-circuit on lossless
        eng_a.info = {}
        c_u, _ = _http(port, "POST", "/api/precision", {"model": "A", "mode": "lossless"}, _own_headers(port))
        self.assertEqual((c_u, eng_a.unload_calls, eng_a.restart_calls), (200, 1, 1))
        self.assertTrue(len(swap_seen) >= 1)
        # 4. Non-idempotent fast on parked B still obeys park_lock -> fifo and evicts cleanly
        c_bf, _ = _http(port, "POST", "/api/precision", {"model": "B", "mode": "fast"}, _own_headers(port))
        self.assertEqual(c_bf, 200)
        self.assertNotIn(svc_b, r.cache)
        self.assertIn("--lossy-fp4-prefill", eng_b.spawn[1])

    def test_w3_zero_arg_idle_pause_wake_and_load_discovered_precheck(self):
        reg = Registry([])
        reg.finish()
        sh = Shared(LogBuffer())
        loader_calls = []
        fake_item = SimpleNamespace(id="a" * 16, status="ready", path="/tmp/m.basalt", reason="", redact_text=lambda s: s)
        sh.discovery = SimpleNamespace(lookup=lambda _id: fake_item, snapshot=lambda force=False: [fake_item])
        sh.dynamic_loader = lambda item: (loader_calls.append(item), None)[1]
        r = Router([], shared=sh, registry=reg)
        port = self._serve(r)
        # Zero-arg idle: POST /pause -> 200 paused, load-discovered returns 503 BEFORE calling loader
        c_p, b_p = _http(port, "POST", "/pause", {}, _own_headers(port))
        self.assertEqual((c_p, b_p["status"]), (200, "paused"))
        c_ld, _ = _http(port, "POST", "/api/models/load-discovered", {"id": "a" * 16}, _own_headers(port))
        self.assertEqual((c_ld, loader_calls), (503, []))
        # POST /wake unblocks zero-arg idle cleanly (200 awake, not 503 ServerStarting)
        c_w, b_w = _http(port, "POST", "/wake", {}, _own_headers(port))
        self.assertEqual((c_w, b_w["status"]), (200, "awake"))
        self.assertFalse(r.paused)

    def test_w4_row_precision_e1_ui_state_key_and_e2_starting_frame_telemetry(self):
        from serve.util.ui_state import UIState
        from serve.tests.test_sse_streams import FakeRouter

        # W4: Router._row() exposes per-model precision_supported, diag_w4a16_prefill, lossy, purity
        svc_a, _ = _make_svc("A", arch="qwen35moe", loaded=True)
        svc_b, _ = _make_svc("B", arch="qwen35moe", args=["--model", "b.basalt", "--lossy-fp4-prefill"], loaded=True)
        svc_c, _ = _make_svc("C", arch="deepseek41", loaded=True)
        svc_a.gpu_indices, svc_b.gpu_indices, svc_c.gpu_indices = [0], [1], [2]
        r = Router([svc_a, svc_b, svc_c], max_loaded=3)
        rows = {row["id"]: row for row in r.models()}
        self.assertEqual((rows["A"]["precision_supported"], rows["A"]["lossy"], rows["A"]["purity"]), (True, "none", "certified"))
        self.assertEqual((rows["B"]["precision_supported"], rows["B"]["lossy"], rows["B"]["purity"]), (True, "--lossy-fp4-prefill", "lossy"))
        self.assertEqual((rows["C"]["precision_supported"], rows["C"]["lossy"], rows["C"]["purity"]), (False, "none", "certified"))

        # E1: UIState._key() works safely on FakeRouter (no errors/paused/error_seq) and detects errors/paused/error_seq on Router
        fk = UIState(FakeRouter())._key()
        self.assertIsInstance(fk, list)
        ui = UIState(r)
        k0 = ui._key()
        r.paused = True
        k1 = ui._key()
        self.assertNotEqual(k0, k1)
        r.errors[id(svc_a)] = "OOM"
        r.error_seq += 1
        k2 = ui._key()
        self.assertNotEqual(k1, k2)

        # E2: starting_frame includes guarded hardware telemetry when shared.telemetry is present, and survives without shared
        reg = Registry([])
        reg.finish()
        sh = Shared(LogBuffer())
        sh.telemetry = SimpleNamespace(snapshot=lambda: {
            "now": {"gpus": [{"index": 0, "util": 12, "mem_used": 100, "mem_total": 1000}], "ram_used": 100, "ram_total": 1000},
            "static": {"gpus": [{"index": 0, "name": "RTX 5070 Ti", "bus": "0000:01:00.0"}]},
            "history": {"t": [1]},
        })
        r_idle = Router([], shared=sh, registry=reg)
        sf = r_idle.starting_frame()
        self.assertEqual(sf["hardware_static"]["gpus"][0]["name"], "RTX 5070 Ti")
        self.assertEqual(sf["hardware"]["gpus"][0]["util"], 12)
        self.assertEqual(sf["history"], {"t": [1]})


if __name__ == "__main__":
    unittest.main()
