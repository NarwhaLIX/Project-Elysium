"""Gauntlet G7 pure-Python lifecycle races: 200 Hz /health swap race & 2-slot mid-SSE cancel exactness."""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import unittest

from serve import handler
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.tests.test_co_resident import CoResident
from serve.tests.test_router import TEMPLATE
from serve.util.text import ByteTokenizer


def _wait_for(pred, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while not pred() and time.monotonic() < end:
        time.sleep(0.005)
    return bool(pred())


class HealthSwapPurityRace(CoResident):
    CACHE = 10_000

    def setUp(self):
        super().setUp()
        self.wake_started, self.wake_gate = threading.Event(), threading.Event()
        self.addCleanup(self.wake_gate.set)
        for e in self.engines.values():
            e.info = {"lossy": "none", "purity": "certified"}
        orig = self.engines["A"].wake
        self.engines["A"].wake = lambda timeout=120.0, vram_check=None: (
            self.wake_started.set(), self.wake_gate.wait(10), orig(timeout=timeout, vram_check=vram_check))

    def test_eight_thread_200hz_health_hammer_fails_closed_across_swaps(self):
        self.assertEqual((self.chat("A")[0], self.chat("B")[0]), (200, 200))
        self.wait_for_idle()
        st, b, _ = self.get("/health")
        self.assertEqual((st, b["lossless_certified"], b["purity"], b["active_lossy_flags"]), (200, True, "certified", []))
        stop, lock, samples, errors, in_swap = threading.Event(), threading.Lock(), [], [], [0]

        def hammer():
            try:
                while not stop.is_set():
                    conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                    try:
                        conn.request("GET", "/health")
                        resp = conn.getresponse()
                        data = json.loads(resp.read().decode())
                        with lock:
                            samples.append((resp.status, data))
                            in_swap[0] += int(bool(data.get("loading") or data.get("swap") is not None))
                    finally:
                        conn.close()
                    time.sleep(0.005)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        workers = [threading.Thread(target=hammer, daemon=True) for _ in range(8)]
        [w.start() for w in workers]
        try:
            replies: dict[str, tuple[int, str]] = {}
            self.engines["C"].hold_start = True
            t_c = self.chat_later("C", replies)
            self.wait_until(lambda: self.router.swap_status() is not None and in_swap[0] >= 40)
            self.engines["C"].gate.set()
            t_c.join(10)
            base = in_swap[0]
            t_a = self.chat_later("A", replies)
            self.wait_until(lambda: self.wake_started.is_set() and in_swap[0] >= base + 20)
            self.wake_gate.set()
            t_a.join(10)
            self.assertEqual((replies["C"][0], replies["A"][0]), (200, 200))
        finally:
            stop.set()
            [w.join(5) for w in workers]
        self.assertEqual(errors, [])
        self.assertGreaterEqual(in_swap[0], 60)
        for status, p in samples:
            self.assertIn(status, (200, 503))
            if p.get("loading") or p.get("swap") is not None:
                self.assertFalse(p["lossless_certified"], f"certified during swap/loading: {p}")
                self.assertNotEqual(p["purity"], "certified")
        self.wait_for_idle()
        st, b, _ = self.get("/health")
        self.assertEqual((st, b["lossless_certified"], b["purity"], b["active_lossy_flags"], b["loading"], b["swap"]),
                         (200, True, "certified", [], False, None))


class TwoSlotMidSseCancelRace(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        scripts = ["cancel-noise " * 60, "REF:" + " ".join(f"w{i:03d}" for i in range(44)) + ":END"]
        self.engine = MockEngine(tok, scripts, delay_s=0.005, batch=2,
                                 route=lambda ids: 1 if b"SURVIVE" in bytes(b for b in ids if 0 <= b < 256) else 0)
        self.router = Router([Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE), model_name="m")])
        self.httpd = handler.serve(self.router, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(lambda: (self.router.stop(), self.httpd.shutdown(), self.httpd.server_close()))

    def _stream_sse(self, prompt: str) -> tuple[int, str]:
        body = json.dumps({"model": "m", "stream": True, "max_tokens": 256, "reasoning_effort": "none",
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            parts = [json.loads(ln[6:])["choices"][0].get("delta", {}).get("content", "")
                     for ln in resp.read().decode("utf-8").splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
            return resp.status, "".join(parts)
        finally:
            conn.close()

    def test_mid_sse_cancel_preserves_surviving_slot_bit_exactness(self):
        st_ref, ref_text = self._stream_sse("SURVIVE")
        self.assertTrue(st_ref == 200 and ref_text.startswith("REF:") and ref_text.endswith(":END"))
        body = json.dumps({"model": "m", "stream": True, "max_tokens": 256, "reasoning_effort": "none",
                           "messages": [{"role": "user", "content": "CANCEL"}]}).encode()
        surv_out: list[tuple[int, str]] = []
        t_surv = threading.Thread(target=lambda: surv_out.append(self._stream_sse("SURVIVE")), daemon=True)
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as sock:
            sock.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            t_surv.start()
            self.assertTrue(_wait_for(lambda: self.engine.peak >= 2), "failed to overlap 2 SSE slots")
            self.assertIn(b"200", sock.recv(512))
        t_surv.join(15)
        self.assertEqual(surv_out, [(200, ref_text)])
        self.assertTrue(_wait_for(lambda: self.engine.busy == 0 and self.router.running == 0))
        self.assertEqual(self._stream_sse("SURVIVE"), (200, ref_text))
