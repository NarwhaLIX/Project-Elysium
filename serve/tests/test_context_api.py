"""Tests for POST /api/context, RouterUx.set_context(), fail-fast OOM rollback, and telemetry/UIState parity."""
from __future__ import annotations

import http.client
import json
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve import handler
from serve.engine.errors import EngineStartError, EngineStuck
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.router_ux import MAX_LIVE_CONTEXT, MIN_LIVE_CONTEXT, _configured_context, _strip_flag_with_value
from serve.service import Service
from serve.startup import Registry, Shared
from serve.util.logbuf import LogBuffer
from serve.util.text import ByteTokenizer
from serve.util.ui_state import UIState

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"


class ContextSpawnMockEngine(MockEngine):
    """MockEngine emulating ProcessEngine spawn tuple, --max-context parsing, restart(tries), proc, and batch ctl."""

    def __init__(self, tok, text="ok", *, args=None, loaded=True, max_context=8192, batch=0, delay_s=0.0):
        super().__init__(tok, text, max_context=max_context, batch=batch, delay_s=delay_s)
        self.spawn = ("basalt", list(args if args is not None else ["--model", "m.basalt"]), None)
        self._alive = loaded
        self.unloaded = not loaded
        self.asleep = False
        self.proc = object() if loaded else None
        self.ctl = threading.Lock() if batch else None
        self.unload_calls = 0
        self.restart_calls = 0
        self.restart_tries: list[int | None] = []
        self.discard_calls = 0
        self.fail_restart = None
        self.fail_unload = None
        self.leave_proc_on_fail = False
        self.clamped_ctx: int | None = None
        self.restart_started: threading.Event | None = None
        self.restart_gate: threading.Event | None = None
        self.load_status = {"percent": 100} if loaded else {}
        self.info = self._info_for_args() if loaded else {}

    def _info_for_args(self):
        ctx = self.clamped_ctx if self.clamped_ctx is not None else (_configured_context(self) or self.max_context or 8192)
        base = {"context": ctx, "slot_context": ctx, "vram": {"used": 1024}, "kv_room": 4096}
        if "--lossy-fp4-prefill" in self.spawn[1]:
            return {**base, "lossy": "--lossy-fp4-prefill", "purity": "lossy"}
        return {**base, "lossy": "none", "purity": "certified"}

    def alive(self):
        return self._alive

    def unload(self):
        self.unload_calls += 1
        if self.fail_unload is not None:
            raise self.fail_unload
        self._alive, self.unloaded, self.asleep, self.proc = False, True, False, None

    def discard(self):
        self.discard_calls += 1
        self.asleep = False
        self.unload()

    def close(self):
        self.unload()

    def park(self, fits=None):
        self.asleep = True
        return "asleep"

    def can_sleep(self):
        return True

    def sleep(self, ram_check=None):
        self.asleep = True

    def wake(self, vram_check=None):
        self.asleep = False

    def held_mib(self):
        return 512

    def restart(self, tries=None):
        self.restart_calls += 1
        self.restart_tries.append(tries)
        # Emulate ProcessEngine._restart() info.copy() + setdefault() across READY
        preserved = {k: v for k, v in self.info.copy().items() if not k.startswith("batch_slots")}
        if self.restart_started is not None:
            self.restart_started.set()
        if self.restart_gate is not None:
            self.restart_gate.wait(10)
        if self.fail_restart is not None:
            self._alive = False
            self.unloaded = False
            self.proc = object() if self.leave_proc_on_fail else None
            raise self.fail_restart
        ctx = self.clamped_ctx if self.clamped_ctx is not None else (_configured_context(self) or self.max_context or 8192)
        self.max_context = ctx
        self.known_ctx = ctx
        self._alive, self.unloaded, self.asleep, self.proc = True, False, False, object()
        self.info = self._info_for_args()
        for k, v in preserved.items():
            self.info.setdefault(k, v)


def _make_svc(name: str, arch: str | None = "qwen35moe", **eng_kw):
    tok = ByteTokenizer()
    eng = ContextSpawnMockEngine(tok, **eng_kw)
    svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name=name)
    svc.arch = arch
    return svc, eng


def _http(port: int, method: str, path: str, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    hdrs = dict(headers or {})
    if host is not None:
        hdrs["Host"] = host
    data = json.dumps(body).encode("utf-8") if body is not None else None
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    try:
        c.request(method, path, body=data, headers=hdrs)
        r = c.getresponse()
        raw = r.read()
        return r.status, json.loads(raw) if raw[:1] in (b"{", b"[") else raw
    finally:
        c.close()


def _own_headers(port: int, extra=None):
    return {"Origin": f"http://127.0.0.1:{port}", "Host": f"127.0.0.1:{port}", **(extra or {})}


class ContextApiTests(unittest.TestCase):
    def _serve(self, router):
        httpd = handler.serve(router, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        return httpd.server_address[1]

    def test_validation_and_bounds(self):
        svc, eng = _make_svc("qwen", loaded=True)
        r = Router([svc])
        self.addCleanup(r.stop)
        port = self._serve(r)
        hdrs = _own_headers(port)
        for bad in (
            {},
            {"max_context": 8192, "extra": 1},
            {"max_context": True},
            {"max_context": False},
            {"max_context": 8192.0},
            {"max_context": "8192"},
            {"max_context": None},
            {"max_context": MIN_LIVE_CONTEXT - 1},
            {"max_context": 0},
            {"max_context": -1},
            {"max_context": MAX_LIVE_CONTEXT + 1},
            {"model": "", "max_context": 8192},
            {"model": "   ", "max_context": 8192},
            {"model": 123, "max_context": 8192},
        ):
            code, _ = _http(port, "POST", "/api/context", bad, hdrs)
            self.assertEqual(code, 400, f"expected 400 for {bad!r}")
        # Boundary values accepted
        for bound in (MIN_LIVE_CONTEXT, MAX_LIVE_CONTEXT):
            code, body = _http(port, "POST", "/api/context", {"max_context": bound}, hdrs)
            self.assertEqual((code, body["max_context"]), (200, bound))

        # Engine without spawn list (MockEngine) -> 501 and context_supported=False
        tok = ByteTokenizer()
        plain = Service(MockEngine(tok, "ok", max_context=8192), tok, ChatTemplate.from_file(TEMPLATE), model_name="plain")
        r_plain = Router([plain])
        self.addCleanup(r_plain.stop)
        self.assertFalse(r_plain.metrics(plain)["engine"]["context_supported"])
        self.assertFalse(r_plain.models()[0]["context_supported"])
        port_plain = self._serve(r_plain)
        code, _ = _http(port_plain, "POST", "/api/context", {"max_context": 32768}, _own_headers(port_plain))
        self.assertEqual(code, 501)

    def test_loaded_single_and_batched_live_context_and_busy_pause_409(self):
        # Direct helper checks: stripping both forms + conservative _configured_context on trailing unparseable value
        self.assertEqual(
            _strip_flag_with_value(
                ["--model", "m", "--max-context=4096", "--lossy-fp4-prefill", "--max-context", "8192", "--max-context"],
                "--max-context",
            ),
            ["--model", "m", "--lossy-fp4-prefill"],
        )
        for bad_args in (
            ["--max-context", "8192", "--max-context", "8k"],
            ["--max-context=8192", "--max-context=bad"],
            ["--max-context=8_192"],
            ["--max-context", "+8192"],
            ["--max-context", "8192", "--max-context"],
            ["--max-context", "8192", "--max-context", "--lossy-fp4-prefill"],
        ):
            self.assertIsNone(_configured_context(SimpleNamespace(spawn=("b", bad_args, None))))

        for batch in (0, 2):
            svc, eng = _make_svc(
                "qwen",
                arch="qwen35moe",
                batch=batch,
                delay_s=0.01,
                args=["--model", "m.basalt", "--max-context=4096", "--max-context", "8192", "--lossy-fp4-prefill"],
            )
            r = Router([svc])
            self.addCleanup(r.stop)
            self.assertTrue(r.metrics(svc)["engine"]["context_supported"])
            self.assertTrue(r.models()[0]["context_supported"])
            port = self._serve(r)
            hdrs = _own_headers(port)

            with svc.status_lock:
                svc.slot_last[0] = {"ctx": 7000, "at": 1.0}
                svc.best["decode"] = {"tok_s": 120.0}
            r.errors[id(svc)] = "stale OOM"
            old_args_ref = eng.spawn[1]

            code, body = _http(port, "POST", "/api/context", {"model": "qwen", "max_context": 32768}, hdrs)
            self.assertEqual(code, 200, body)
            self.assertEqual(body["max_context"], 32768)
            self.assertIsNot(eng.spawn[1], old_args_ref, "spawn[1] must be replaced with a fresh list")
            self.assertEqual(old_args_ref, ["--model", "m.basalt", "--max-context=4096", "--max-context", "8192", "--lossy-fp4-prefill"])
            self.assertEqual(eng.spawn[1], ["--model", "m.basalt", "--lossy-fp4-prefill", "--max-context", "32768"])
            self.assertEqual((eng.unload_calls, eng.restart_calls), (1, 1))
            self.assertEqual(svc.slot_last, {})
            self.assertEqual(svc.best, {})
            self.assertNotIn(id(svc), r.errors)

            code2, body2 = _http(port, "POST", "/api/context", {"model": "qwen", "max_context": 65536}, hdrs)
            self.assertEqual((code2, body2["max_context"]), (200, 65536))
            self.assertEqual(eng.spawn[1], ["--model", "m.basalt", "--lossy-fp4-prefill", "--max-context", "65536"])

            # Loading / booting race guard -> 409 ("model is loading")
            svc.loading = True
            c_ld, b_ld = _http(port, "POST", "/api/context", {"max_context": 8192}, hdrs)
            svc.loading = False
            self.assertEqual(c_ld, 409)
            self.assertIn("loading", b_ld["error"]["message"])
            svc.booting = True
            c_bt, b_bt = _http(port, "POST", "/api/context", {"max_context": 8192}, hdrs)
            svc.booting = False
            self.assertEqual(c_bt, 409)
            self.assertIn("loading", b_bt["error"]["message"])

            # Concurrent generation -> 409 without breaking stream
            started, release = threading.Event(), threading.Event()
            orig_gen = eng.generate

            def slow_gen(*a, **kw):
                started.set()
                release.wait(5)
                yield from orig_gen(*a, **kw)

            eng.generate = slow_gen
            chat_res = []
            t = threading.Thread(
                target=lambda: chat_res.append(
                    _http(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {"model": "qwen", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
                    )
                ),
                daemon=True,
            )
            t.start()
            self.assertTrue(started.wait(5))
            c_busy, b_busy = _http(port, "POST", "/api/context", {"max_context": 16384}, hdrs)
            self.assertEqual(c_busy, 409, b_busy)
            release.set()
            t.join(10)
            self.assertEqual(chat_res[0][0], 200)

            # Paused server -> 409
            c_p, _ = _http(port, "POST", "/pause", {}, hdrs)
            self.assertEqual(c_p, 200)
            c_pf, _ = _http(port, "POST", "/api/context", {"max_context": 16384}, hdrs)
            self.assertEqual(c_pf, 409)

    def test_unloaded_asleep_and_parked_do_not_load_and_update_all_endpoints(self):
        # 1. Unloaded single model with max_context=0 & known_ctx=0 (omitted --max-context) + stale info
        svc, eng = _make_svc("lazy", loaded=False, max_context=0, args=["--model", "m.basalt"])
        eng.known_ctx = 0
        eng.info = {"context": 4096, "slot_context": 4096, "vram": {"used": 1}, "kv_room": 1}
        r = Router([svc])
        self.addCleanup(r.stop)
        port = self._serve(r)
        code, body = _http(port, "POST", "/api/context", {"max_context": 32768}, _own_headers(port))
        self.assertEqual((code, body["max_context"]), (200, 32768))
        self.assertFalse(svc.loaded())
        self.assertEqual(eng.restart_calls, 0)
        self.assertEqual(eng.spawn[1], ["--model", "m.basalt", "--max-context", "32768"])
        self.assertEqual((eng.configured_ctx, eng.max_context, eng.known_ctx), (32768, 32768, 0))
        for k in ("context", "slot_context", "vram", "kv_room"):
            self.assertNotIn(k, eng.info)
        # All 5 read endpoints immediately report 32768
        _, h = _http(port, "GET", "/health")
        _, mods = _http(port, "GET", "/v1/models")
        _, met = _http(port, "GET", "/metrics")
        _, st = _http(port, "GET", "/v1/status")
        _, pr = _http(port, "GET", "/props")
        self.assertEqual(h["max_context"], 32768)
        self.assertEqual(mods["data"][0]["context_length"], 32768)
        self.assertEqual(mods["data"][0]["meta"]["n_ctx"], 32768)
        self.assertEqual(met["engine"]["max_context"], 32768)
        self.assertEqual(st["cache_max_tokens"], 32768)
        self.assertEqual(st["context"]["max_positions"], 32768)
        self.assertEqual(pr["default_generation_settings"]["n_ctx"], 32768)

        # Unloaded model with non-zero known_ctx updates known_ctx too
        eng.known_ctx = 8192
        code_k, _ = _http(port, "POST", "/api/context", {"max_context": 65536}, _own_headers(port))
        self.assertEqual((code_k, eng.known_ctx, eng.max_context), (200, 65536, 65536))

        # 2. Asleep model: calls discard(), updates spawn + max_context, does NOT wake onto GPU
        svc2, eng2 = _make_svc("nap", loaded=True, max_context=8192)
        eng2.asleep = True
        r2 = Router([svc2])
        self.addCleanup(r2.stop)
        port2 = self._serve(r2)
        code2, body2 = _http(port2, "POST", "/api/context", {"max_context": 32768}, _own_headers(port2))
        self.assertEqual((code2, body2["max_context"]), (200, 32768))
        self.assertEqual((eng2.discard_calls, eng2.restart_calls), (1, 0))
        self.assertFalse(svc2.loaded())
        self.assertEqual((eng2.max_context, eng2.configured_ctx), (32768, 32768))
        self.assertEqual(eng2.spawn[1], ["--model", "m.basalt", "--max-context", "32768"])

        # 3. Parked model in ModelCache: evicts B via park_lock, leaves co-resident loaded A untouched
        svc_a, eng_a = _make_svc("A", loaded=True, max_context=8192)
        svc_b, eng_b = _make_svc("B", loaded=True, max_context=8192)
        svc_a.gpu_indices, svc_b.gpu_indices = [0], [1]
        rc = Router([svc_a, svc_b], cache_mib=4096)
        self.addCleanup(rc.stop)
        rc.active[svc_a] = None
        eng_b.asleep = True
        rc.cache.add(svc_b, 512)
        port_c = self._serve(rc)
        c_b, _ = _http(port_c, "POST", "/api/context", {"model": "B", "max_context": 32768}, _own_headers(port_c))
        self.assertEqual(c_b, 200)
        self.assertNotIn(svc_b, rc.cache)
        self.assertEqual((eng_b.restart_calls, eng_b.max_context), (0, 32768))
        self.assertEqual(eng_b.spawn[1], ["--model", "m.basalt", "--max-context", "32768"])
        self.assertEqual(eng_a.unload_calls, 0)
        self.assertTrue(svc_a.loaded())

    def test_idempotent_context_skips_reload_and_unloaded_omitted_does_not_assume_8192(self):
        svc, eng = _make_svc("A", loaded=True, max_context=32768, args=["--model", "m.basalt", "--max-context", "32768"])
        r = Router([svc])
        self.addCleanup(r.stop)
        swap_seen = []
        orig_notify = r.cv.notify_all

        def watch_notify():
            if r.swap is not None:
                swap_seen.append(dict(r.swap))
            return orig_notify()

        r.cv.notify_all = watch_notify
        port = self._serve(r)
        c, b = _http(port, "POST", "/api/context", {"max_context": 32768}, _own_headers(port))
        self.assertEqual((c, b["max_context"], eng.unload_calls, eng.restart_calls, swap_seen), (200, 32768, 0, 0, []))

        # Unloaded replica with NO --max-context in spawn[1] must NOT assume 8192 default
        svc_u, eng_u = _make_svc("U", loaded=False, max_context=0, args=["--model", "u.basalt"])
        ru = Router([svc_u])
        self.addCleanup(ru.stop)
        port_u = self._serve(ru)
        c_u, b_u = _http(port_u, "POST", "/api/context", {"max_context": 8192}, _own_headers(port_u))
        self.assertEqual((c_u, b_u["max_context"]), (200, 8192))
        self.assertEqual(eng_u.spawn[1], ["--model", "u.basalt", "--max-context", "8192"])
        self.assertEqual(eng_u.restart_calls, 0)

    def test_single_model_fail_fast_and_pool_oom_rollback(self):
        # Single-model OOM with proc left non-None (emulating ProcessEngine._abort_start)
        svc, eng = _make_svc("solo", loaded=True, max_context=8192, args=["--model", "m.basalt"])
        self.assertIsNone(svc.start_tries)
        self.assertFalse(hasattr(eng, "configured_ctx"))
        self.assertFalse(hasattr(eng, "known_ctx"))
        eng.fail_restart = EngineStartError("out of device memory allocating KV cache")
        eng.leave_proc_on_fail = True
        r = Router([svc])
        self.addCleanup(r.stop)
        port = self._serve(r)
        c, b = _http(port, "POST", "/api/context", {"max_context": 131072}, _own_headers(port))
        self.assertEqual(c, 503)
        self.assertIn("out of device memory", b["error"]["message"])
        self.assertEqual(eng.restart_tries, [1], "must fail fast with single restart attempt")
        self.assertIsNone(svc.start_tries, "start_tries must be restored in finally")
        self.assertTrue(eng.unloaded)
        self.assertIsNone(eng.proc)
        self.assertEqual(eng.spawn[1], ["--model", "m.basalt"])
        self.assertEqual(eng.max_context, 8192)
        self.assertFalse(hasattr(eng, "configured_ctx"), "absent attrs must be deleted on rollback")
        self.assertFalse(hasattr(eng, "known_ctx"))
        # /props still returns 200 (not 503) after rollback because eng.unloaded is True
        cp, bp = _http(port, "GET", "/props")
        self.assertEqual((cp, bp["is_sleeping"], bp["default_generation_settings"]["n_ctx"]), (200, True, 8192))

        # Single-model OOM with proc=None also sets unloaded=True and pops self.active when dynamic_loader present
        svc_d, eng_d = _make_svc("dyn", loaded=True, max_context=16384, args=["--model", "d.basalt", "--max-context", "16384"])
        eng_d.known_ctx = 16384
        eng_d.configured_ctx = 16384
        eng_d.fail_restart = EngineStartError("context exceeds trained length")
        eng_d.leave_proc_on_fail = False
        rd = Router([svc_d])
        self.addCleanup(rd.stop)
        rd.shared.dynamic_loader = lambda item: svc_d
        rd.active[svc_d] = None
        port_d = self._serve(rd)
        cd, _ = _http(port_d, "POST", "/api/context", {"max_context": 262144}, _own_headers(port_d))
        self.assertEqual(cd, 503)
        self.assertTrue(eng_d.unloaded)
        self.assertNotIn(svc_d, rd.active)
        self.assertEqual((eng_d.max_context, eng_d.known_ctx, eng_d.configured_ctx), (16384, 16384, 16384))
        self.assertEqual(eng_d.spawn[1], ["--model", "d.basalt", "--max-context", "16384"])

        # 2-replica pool rollback on replica 1 OOM: zero split-brain
        r0, e0 = _make_svc("P", loaded=True, max_context=8192, args=["--model", "p.basalt", "--max-context", "8192"])
        r1, e1 = _make_svc("P", loaded=True, max_context=8192, args=["--model", "p.basalt", "--max-context", "8192"])
        r0.gpu_index, r1.gpu_index = 0, 1
        e1.fail_restart = EngineStartError("replica 1 OOM")
        rp = Router([r0], pools={r0: [r0, r1]})
        self.addCleanup(rp.stop)
        rp.active[r0] = None
        port_p = self._serve(rp)
        c_fail, _ = _http(port_p, "POST", "/api/context", {"model": "P", "max_context": 65536}, _own_headers(port_p))
        self.assertEqual(c_fail, 503)
        self.assertFalse(r0.loaded(), "replica 0 must be unloaded to prevent split-brain context")
        self.assertFalse(r1.loaded())
        self.assertEqual(e0.spawn[1], ["--model", "p.basalt", "--max-context", "8192"])
        self.assertEqual(e1.spawn[1], ["--model", "p.basalt", "--max-context", "8192"])
        self.assertEqual((e0.max_context, e1.max_context), (8192, 8192))
        self.assertNotIn(r0, rp.active)
        self.assertIsNone(rp.swap)
        self.assertIsNone(rp._unloading)

    def test_security_and_split_web_port_and_idle_picker(self):
        svc, _ = _make_svc("sec", loaded=True)
        r = Router([svc])
        self.addCleanup(r.stop)
        port = self._serve(r)
        # Missing Origin -> 403; Foreign Origin -> 403; X-Forwarded-For without API key -> 403
        self.assertEqual(_http(port, "POST", "/api/context", {"max_context": 32768})[0], 403)
        self.assertEqual(
            _http(port, "POST", "/api/context", {"max_context": 32768}, {"Origin": "http://evil.example", "Host": f"127.0.0.1:{port}"})[0],
            403,
        )
        self.assertEqual(
            _http(port, "POST", "/api/context", {"max_context": 32768}, _own_headers(port, {"X-Forwarded-For": "203.0.113.5"}))[0],
            403,
        )
        # API key configured: bad Bearer token -> 401
        r.shared.api_key = "top-secret"
        self.assertEqual(
            _http(port, "POST", "/api/context", {"max_context": 32768}, _own_headers(port, {"Authorization": "Bearer wrong"}))[0],
            401,
        )
        # Idle picker (0 services): omitting model -> 404
        reg = Registry([])
        reg.finish()
        idle_r = Router([], shared=Shared(LogBuffer()), registry=reg)
        self.addCleanup(idle_r.stop)
        idle_port = self._serve(idle_r)
        self.assertEqual(_http(idle_port, "POST", "/api/context", {"max_context": 32768}, _own_headers(idle_port))[0], 404)

        # Split --web-port: served on surface="web" and 404 on surface="api"
        svc_s, _ = _make_svc("split", loaded=True)
        rs = Router([svc_s])
        self.addCleanup(rs.stop)
        split_httpd = handler.serve(rs, port=0, web_port=0)
        self.addCleanup(lambda: (split_httpd.web.shutdown(), split_httpd.web.server_close(),
                                 split_httpd.shutdown(), split_httpd.server_close()))
        web_port = split_httpd.web.server_address[1]
        api_port = split_httpd.server_address[1]
        self.assertEqual(_http(web_port, "POST", "/api/context", {"max_context": 32768}, _own_headers(web_port))[0], 200)
        self.assertEqual(_http(api_port, "POST", "/api/context", {"max_context": 32768}, _own_headers(api_port))[0], 404)

    def test_ui_state_key_detects_unloaded_context_change(self):
        svc, _ = _make_svc("lazy", loaded=False, max_context=0, args=["--model", "m.basalt"])
        r = Router([svc])
        self.addCleanup(r.stop)
        ui = UIState(r)
        k0 = ui._key()
        self.assertEqual(r.set_context(svc, 32768), "ok")
        k1 = ui._key()
        self.assertNotEqual(k0, k1)

    def test_runtime_info_cards_not_resurrected_and_sleeping_slot_last_cleared(self):
        # F1: ProcessEngine._restart() setdefault() must NOT resurrect stale cards/peer_slots/spill/expert_slots
        svc, eng = _make_svc("moe", loaded=True, max_context=8192)
        eng.info.update({
            "cards": "0000:01:00.0/120/25.0/8000/500",
            "peer_slots": 16,
            "expert_slots": 120,
            "expert_slots_primary": 104,
            "ram_experts_mib": 2048,
            "spill_experts": 4,
            "spill_total": 128,
            "spill_bytes": 4096,
        })
        r = Router([svc])
        self.addCleanup(r.stop)
        port = self._serve(r)
        code, body = _http(port, "POST", "/api/context", {"max_context": 65536}, _own_headers(port))
        self.assertEqual((code, body["max_context"]), (200, 65536))
        for stale in ("cards", "peer_slots", "expert_slots", "expert_slots_primary", "ram_experts_mib",
                      "spill_experts", "spill_total", "spill_bytes"):
            self.assertNotIn(stale, eng.info, f"stale runtime key {stale!r} resurrected across restart")

        # F4: sleeping and unloaded context changes clear stale slot_last & best
        svc_s, eng_s = _make_svc("nap", loaded=True, max_context=8192)
        eng_s.asleep = True
        with svc_s.status_lock:
            svc_s.slot_last[0] = {"ctx": 6000, "at": 1.0}
            svc_s.best["decode"] = {"tok_s": 88.0}
        rs = Router([svc_s])
        self.addCleanup(rs.stop)
        self.assertEqual(rs.set_context(svc_s, 4096), "ok")
        self.assertEqual((svc_s.slot_last, svc_s.best), ({}, {}))

        svc_u, _ = _make_svc("unld", loaded=False, max_context=0, args=["--model", "u.basalt"])
        with svc_u.status_lock:
            svc_u.slot_last[0] = {"ctx": 6000, "at": 1.0}
            svc_u.best["decode"] = {"tok_s": 88.0}
        ru = Router([svc_u])
        self.addCleanup(ru.stop)
        self.assertEqual(ru.set_context(svc_u, 4096), "ok")
        self.assertEqual((svc_u.slot_last, svc_u.best), ({}, {}))

    def test_engine_stuck_rollback_mixed_pool_clamped_ready_and_http_matrix(self):
        # F2: EngineStuck on replica 0 cleanup keeps svc in active and preserves live max_context while restoring spawn
        r0, e0 = _make_svc("P", loaded=True, max_context=8192, args=["--model", "p.basalt", "--max-context", "8192"])
        r1, e1 = _make_svc("P", loaded=True, max_context=8192, args=["--model", "p.basalt", "--max-context", "8192"])
        r0.gpu_index, r1.gpu_index = 0, 1
        e1.fail_restart = EngineStartError("replica 1 OOM")
        orig_unload = e0.unload

        def stuck_on_second_unload():
            if e0.unload_calls >= 1:
                e0.unload_calls += 1
                raise EngineStuck("GPU 0 still releasing")
            orig_unload()

        e0.unload = stuck_on_second_unload
        rp = Router([r0], pools={r0: [r0, r1]})
        self.addCleanup(rp.stop)
        rp.active[r0] = None
        with self.assertRaises(EngineStartError):
            rp.set_context(r0, 65536)
        self.assertTrue(r0.loaded())
        self.assertEqual(e0.unload_calls, 2, "stuck rollback must not retry unload() a second time in loop 2")
        self.assertIn(r0, rp.active, "svc must remain in active when a replica is still live on GPU")
        self.assertEqual(e0.max_context, 65536, "live replica max_context must not be corrupted")
        self.assertEqual(e0.spawn[1], ["--model", "p.basalt", "--max-context", "8192"])
        self.assertFalse(r1.loaded())
        self.assertEqual(e1.max_context, 8192)

        # Initial unload EngineStuck must NOT be retried in rollback loops (exact count == 1)
        s0, se0 = _make_svc("S", loaded=True, max_context=8192, args=["--model", "s.basalt", "--max-context", "8192"])
        se0.info.update({"continuous": "1", "slot_cache": "1", "slot0_solo": "1", "solo_any_slot": "1",
                         "slot_bias": "1", "batch_slots": "4", "batch_slots_0": "2"})
        def stuck_on_first_unload():
            se0.unload_calls += 1
            raise EngineStuck("GPU stuck on initial unload")
        se0.unload = stuck_on_first_unload
        rs = Router([s0])
        self.addCleanup(rs.stop)
        with self.assertRaises(EngineStuck):
            rs.set_context(s0, 32768)
        self.assertEqual(se0.unload_calls, 1, "initial EngineStuck must not retry unload() in rollback")
        self.assertTrue(s0.loaded())
        for k in ("continuous", "slot_cache", "slot0_solo", "solo_any_slot", "slot_bias", "batch_slots", "batch_slots_0"):
            self.assertNotIn(k, se0.info)

        # Mixed-state pool: replica 0 sleeping + replica 1 awake OOM -> both rolled back & unloaded
        m0, me0 = _make_svc("M", loaded=True, max_context=8192, args=["--model", "m.basalt", "--max-context", "8192"])
        m1, me1 = _make_svc("M", loaded=True, max_context=8192, args=["--model", "m.basalt", "--max-context", "8192"])
        m0.gpu_index, m1.gpu_index = 0, 1
        me0.asleep = True
        me1.fail_restart = EngineStartError("awake replica OOM")
        rm = Router([m0], pools={m0: [m0, m1]})
        self.addCleanup(rm.stop)
        rm.active[m0] = None
        with self.assertRaises(EngineStartError):
            rm.set_context(m0, 65536)
        self.assertFalse(m0.loaded())
        self.assertFalse(m1.loaded())
        self.assertNotIn(m0, rm.active)
        self.assertEqual((me0.max_context, me1.max_context), (8192, 8192))
        self.assertEqual(me0.spawn[1], ["--model", "m.basalt", "--max-context", "8192"])

        # Pool where one replica lacks spawn -> context_supported=False and 501
        tok = ByteTokenizer()
        p0, _ = _make_svc("H", loaded=True)
        p1 = Service(MockEngine(tok, "ok", max_context=8192), tok, ChatTemplate.from_file(TEMPLATE), model_name="H")
        p0.gpu_index, p1.gpu_index = 0, 1
        rh = Router([p0], pools={p0: [p0, p1]})
        self.addCleanup(rh.stop)
        self.assertFalse(rh.metrics(p0)["engine"]["context_supported"])
        self.assertFalse(rh.models()[0]["context_supported"])
        self.assertEqual(rh.set_context(p0, 32768), "unsupported")

        # Clamped READY context: request 131072, engine clamps to 65536 -> HTTP 200 reports 65536 & repeat does not short-circuit
        sc, ec = _make_svc("clamp", loaded=True, max_context=8192)
        ec.clamped_ctx = 65536
        rc = Router([sc])
        self.addCleanup(rc.stop)
        port_c = self._serve(rc)
        c1, b1 = _http(port_c, "POST", "/api/context", {"max_context": 131072}, _own_headers(port_c))
        self.assertEqual((c1, b1["max_context"], ec.restart_calls), (200, 65536, 1))
        c2, b2 = _http(port_c, "POST", "/api/context", {"max_context": 131072}, _own_headers(port_c))
        self.assertEqual((c2, b2["max_context"], ec.restart_calls), (200, 65536, 2))

        # HTTP matrix: 415 bad Content-Type, 403 Sec-Fetch-Site cross-site, 200 valid API key, 404 unknown model, 409 sleep hold, 503 registering
        sm, _ = _make_svc("mat", loaded=True)
        rmat = Router([sm])
        self.addCleanup(rmat.stop)
        rmat.shared.api_key = "good-key"
        pm = self._serve(rmat)
        c_ct, _ = _http(pm, "POST", "/api/context", {"max_context": 32768},
                        _own_headers(pm, {"Authorization": "Bearer good-key", "Content-Type": "text/plain"}))
        self.assertEqual(c_ct, 415)
        c_sf, _ = _http(pm, "POST", "/api/context", {"max_context": 32768},
                        _own_headers(pm, {"Authorization": "Bearer good-key", "Sec-Fetch-Site": "cross-site"}))
        self.assertEqual(c_sf, 403)
        c_ok, b_ok = _http(pm, "POST", "/api/context", {"max_context": 32768},
                           _own_headers(pm, {"Authorization": "Bearer good-key"}))
        self.assertEqual((c_ok, b_ok["max_context"]), (200, 32768))
        c_nf, _ = _http(pm, "POST", "/api/context", {"model": "nope", "max_context": 32768},
                        _own_headers(pm, {"Authorization": "Bearer good-key"}))
        self.assertEqual(c_nf, 404)
        c_sl, _ = _http(pm, "POST", "/sleep", {}, _own_headers(pm, {"Authorization": "Bearer good-key"}))
        self.assertEqual(c_sl, 200)
        c_sh, _ = _http(pm, "POST", "/api/context", {"max_context": 65536},
                        _own_headers(pm, {"Authorization": "Bearer good-key"}))
        self.assertEqual(c_sh, 409)
        reg = Registry([("pending", "pending.basalt")])
        rreg = Router([], shared=Shared(LogBuffer()), registry=reg)
        self.addCleanup(rreg.stop)
        preg = self._serve(rreg)
        self.assertEqual(_http(preg, "POST", "/api/context", {"max_context": 32768}, _own_headers(preg))[0], 503)

    def test_200hz_context_reload_race_and_concurrent_precision_409(self):
        # F3 + F5: 200 Hz /health + /metrics hammer during gated context reload + stale load_status reset + concurrent /api/precision 409
        svc, eng = _make_svc("race", arch="qwen35moe", loaded=True, max_context=8192)
        eng.load_status = {"percent": 100}
        eng.restart_started = threading.Event()
        eng.restart_gate = threading.Event()
        self.addCleanup(eng.restart_gate.set)
        r = Router([svc])
        self.addCleanup(r.stop)
        port = self._serve(r)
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

        workers = [threading.Thread(target=hammer, args=(i,), daemon=True) for i in range(6)]
        [w.start() for w in workers]
        try:
            res = []
            t = threading.Thread(
                target=lambda: res.append(_http(port, "POST", "/api/context", {"max_context": 32768}, _own_headers(port))),
                daemon=True,
            )
            t.start()
            self.assertTrue(eng.restart_started.wait(5))
            self.assertEqual(eng.load_status, {}, "F3: stale load_status must be cleared before reload")
            # Concurrent /api/precision during /api/context -> 409
            c_prec, _ = _http(port, "POST", "/api/precision", {"mode": "fast"}, _own_headers(port))
            self.assertEqual(c_prec, 409)
            deadline = time.monotonic() + 5.0
            while saw_reloading[0] < 30 and time.monotonic() < deadline:
                time.sleep(0.01)
            eng.restart_gate.set()
            t.join(10)
            self.assertEqual((res[0][0], res[0][1]["max_context"]), (200, 32768))
        finally:
            stop.set()
            [w.join(5) for w in workers]
        self.assertEqual(errors, [])
        self.assertGreaterEqual(saw_reloading[0], 30)
        for st, d in h_samples:
            self.assertIn(st, (200, 503))
            if d.get("loading") or d.get("swap") is not None:
                self.assertFalse(d["lossless_certified"], f"torn certified /health during context reload: {d}")
                self.assertNotEqual(d["purity"], "certified")
        for st, d in m_samples:
            self.assertEqual(st, 200)
            ps = d["purity_summary"]
            if d.get("swap") is not None or (d.get("live") or {}).get("state") == "loading":
                self.assertFalse(ps["lossless_certified"], f"torn /metrics during context reload: {d}")
                self.assertNotEqual(ps["purity"], "certified")
        _, h_end = _http(port, "GET", "/health")
        self.assertEqual((h_end["max_context"], h_end["purity"], h_end["lossless_certified"]), (32768, "certified", True))


if __name__ == "__main__":
    unittest.main()
