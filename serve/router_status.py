"""What the router reports: slot rows, /metrics and the Prometheus snapshot, a pool's replicas folded into one model."""
from __future__ import annotations

import time

from serve.flag_table import load as load_flag_table
from serve.models import normalize_arch
from serve.purity import _PURITY_SEVERITY, aggregate_purity, purity_fields
from serve.router_ux import _supports_spawn_edit
from serve.service_core import REQUESTS_SHOWN
from serve.service_status import pool_kv

LIVE_ORDER = ("generating", "reading", "loading", "idle", "asleep", "unloaded")   # a pool shows its busiest replica
LOSSY_FP4_ARCHS = frozenset(load_flag_table()["engine"]["lossy-fp4-prefill"]["flag"]["models"])


class RouterStatus:
    """Router's reports: slot rows, metrics and the Prometheus snapshot; Router supplies the queue, pools and services."""

    def _row_precision(self, svc) -> dict:
        """Per-model precision & purity fields attached to each Router._row() entry."""
        replicas = tuple(self.replicas_for(svc)) or (svc,)
        arch = normalize_arch(getattr(svc, "arch", None))
        diag_w4a16 = any(
            isinstance(getattr(getattr(r, "engine", None), "spawn", None), tuple)
            and len(r.engine.spawn) >= 2
            and "--diag-w4a16-prefill" in r.engine.spawn[1]
            for r in replicas
        )
        results = [purity_fields(r) for r in replicas]
        flags = sorted({f for res in results for f in res["active_lossy_flags"]})
        worst = max((res["purity"] for res in results), key=lambda p: _PURITY_SEVERITY.get(p, 3))
        if flags:
            lossy = ",".join(flags)
        elif all(
            (bool(r.loaded()) if callable(getattr(r, "loaded", None)) else bool(getattr(r, "loaded", False)))
            and not bool(getattr(r, "loading", False))
            and res["purity"] not in ("unverified", "loading")
            for r, res in zip(replicas, results)
        ):
            lossy = "none"
        else:
            lossy = ""
        out = {
            "precision_supported": bool(arch in LOSSY_FP4_ARCHS and not diag_w4a16),
            "context_supported": bool(replicas and all(_supports_spawn_edit(getattr(r, "engine", None)) for r in replicas)),
            "diag_w4a16_prefill": diag_w4a16,
            "lossy": lossy,
            "purity": worst,
        }
        errs = getattr(self, "errors", None)
        seqs = getattr(self, "_error_seqs", None)
        if isinstance(errs, dict) and isinstance(seqs, dict) and id(svc) in errs and id(svc) in seqs:
            out["error_seq"] = seqs[id(svc)]
        return out

    def _slot_offsets(self, svc):
        offsets = {}
        start = 0
        for replica in self.replicas_for(svc):
            offsets[replica] = start
            start += self._replica_slots(replica)
        return offsets

    @staticmethod
    def _rows_at(rows, offset):
        return [{**row, "id": offset + row["id"]} for row in rows]

    def slot_rows(self, svc):
        if svc not in self.pools:
            return svc.slot_table()[0] if svc.loaded() else []
        return [row for replica, offset in self._slot_offsets(svc).items() if replica.loaded()
                for row in self._rows_at(replica.slot_table()[0], offset)]

    def metrics(self, svc, include_slots: bool = False, *, model_queue: bool = False, combined: bool = False) -> dict:
        """Include the router queue for the console or only this model's turns for its Prometheus series. `combined`
        (the console, /metrics without a model): with several models loaded, the generation rate is all of theirs, and
        `live.models` and `loaded_requests` give each loaded model's own run and recent requests."""
        m = svc.metrics(include_slots=True) if include_slots else svc.metrics()
        if svc in self.pools:
            replicas = [m, *(r.metrics(include_slots=True) if include_slots else r.metrics() for r in self.pools[svc][1:])]
            live = [r["live"] for r in replicas]
            m = {**m, "live": dict(m["live"])}
            m["replicas"] = [{"gpu": r.gpu_index, "state": state["state"], "queued": state["queued"],
                              "tok_s": state["tok_s"], "load": state["load"], "slots": state["slots"]}
                             for r, state in zip(self.pools[svc], live)]
            lead = min(live, key=lambda r: LIVE_ORDER.index(r["state"]))
            m["live"].update(lead)
            m["live"]["slots"] = {key: sum(r["slots"][key] for r in live) for key in ("total", "active", "queue_depth")}
            m["live"]["kv"] = pool_kv([r["kv"] for r in live])
            said = [r["preempted"] for r in live if r["preempted"] is not None]
            m["live"]["preempted"] = sum(said) if said else None
            # Keep each engine's slot identity in history and use pool-wide slot numbers for display.
            offsets = self._slot_offsets(svc)
            if include_slots:
                m["slots"] = [row for replica, snapshot in zip(self.pools[svc], replicas)
                              for row in self._rows_at(snapshot["slots"], offsets[replica])]
            m["requests"] = self._pool_slots(svc, m["requests"])
            m["live"]["queued"] = sum(r["queued"] for r in live)
            m["live"]["queue"] = [q for r in live for q in r["queue"]]
            rates = [r["tok_s"] for r in live if r["tok_s"] is not None]
            m["live"]["tok_s"] = round(sum(rates), 1) if rates else None
            if model_queue:
                m["engine"] = dict(m["engine"])
                for key in ("ram_experts_mib", "resident_budget_requested_bytes"):
                    values = [replica["engine"].get(key) for replica in replicas]
                    reported = [value for value in values if type(value) is int and value >= 0]
                    if reported:
                        m["engine"][key] = sum(reported)
        if combined and self.max_loaded > 1:
            with self.cv:
                others = [r for s in self.active if s is not svc for r in self.replicas_for(s)]
            rate = sum(r.telemetry_extra()["tok_s"] or 0.0 for r in others)
            if rate > 0:                                # another model generates: the figure is the sum, like a pool's
                live = m["live"] = dict(m["live"])
                live["tok_s"] = round((live["tok_s"] or 0.0) + rate, 1)
                if live["state"] in ("idle", "asleep", "unloaded"):
                    live["state"] = "generating"
            with self.cv:
                loaded = list(self.active)
            if len(loaded) > 1:                         # the Requests table: each loaded model's own run and requests
                m["live"] = {**m["live"], "models": [{"model": s.model, **self._run_state(s)} for s in loaded]}
                m["loaded_requests"] = sorted((dict(r, model=s.model) for s in loaded for r in self._requests_of(s)),
                                              key=lambda r: r["time"], reverse=True)[:REQUESTS_SHOWN]
        now = self.clock()
        with self.cv:
            waiting = [{"api": None, "model": t.svc.model, "prompt_tokens": None, "waited_s": round(now - t.at, 1)}
                       for t in self.queue if t.holds and (not model_queue or t.svc is svc)]
        m["live"]["queued"] += len(waiting)
        m["live"]["queue"] = m["live"]["queue"] + waiting
        startup = {"startup": self.registry.status()} if self.registry is not None else {}
        swap = self.swap_status()
        ps = aggregate_purity(self, svc, swap)
        live_state = (m.get("live") or {}).get("state")
        if live_state in ("loading", "unloaded") and ps["purity"] not in ("lossy", "loading"):
            ps = {**ps, "purity": "loading" if live_state == "loading" else "unverified", "lossless_certified": False}
        arch = normalize_arch(getattr(svc, "arch", None))
        replicas = tuple(self.replicas_for(svc)) or (svc,)
        diag_w4a16 = any(
            isinstance(getattr(r.engine, "spawn", None), tuple) and len(r.engine.spawn) >= 2
            and "--diag-w4a16-prefill" in r.engine.spawn[1]
            for r in replicas
        )
        eng = dict(m.get("engine") or {})
        eng["arch"] = arch
        eng["diag_w4a16_prefill"] = diag_w4a16
        eng["precision_supported"] = bool(arch in LOSSY_FP4_ARCHS and not diag_w4a16)
        eng["context_supported"] = bool(replicas and all(_supports_spawn_edit(getattr(r, "engine", None)) for r in replicas))
        return {**m, "engine": eng, "models": self.models(), "swap": swap, "purity_summary": ps,
                **startup, **self.extra_fields(), "build": self.build()}

    def _pool_slots(self, svc, reqs) -> list:
        """A pool's requests with their slots numbered across the pool, as its slot rows are."""
        if svc not in self.pools:
            return reqs
        gpu_offset = {r.gpu_index: offset for r, offset in self._slot_offsets(svc).items()}
        return [{**req, "slot": gpu_offset[req["gpu"]] + req["slot"]}
                if req.get("gpu") in gpu_offset and req.get("slot") is not None else req for req in reqs]

    def _requests_of(self, svc) -> list:
        """A model's recent finished requests, newest first (a pool's replicas share them)."""
        with svc.status_lock:
            hist = list(svc.history)[::-1][:REQUESTS_SHOWN]
        return self._pool_slots(svc, hist)

    def _run_state(self, svc) -> dict:
        """What a model does now; a pool's busiest replica, with the rate of every replica."""
        runs = [r.run_state() for r in self.replicas_for(svc)]
        rates = [r["tok_s"] for r in runs if r["tok_s"] is not None]
        return {**min(runs, key=lambda r: LIVE_ORDER.index(r["state"])), "tok_s": round(sum(rates), 1) if rates else None}

    def prom_snapshot(self, svc) -> dict:
        """Prometheus snapshot for `svc`, summing engine-scoped counters across pooled replicas."""
        snap = svc.prom_snapshot()
        if svc not in self.pools:
            return snap
        snaps = [snap, *(r.prom_snapshot() for r in self.pools[svc][1:])]
        lookups = [s["expert_lookups"] for s in snaps if isinstance(s.get("expert_lookups"), dict)]
        if lookups:
            snap["expert_lookups"] = {k: sum(x.get(k, 0) for x in lookups) for k in ("vram", "peer", "bus", "ram", "ssd")}
        acc = [s["accept_pos"] for s in snaps if s.get("accept_pos")]
        if acc:
            n = max(len(x) for x in acc)
            snap["accept_pos"] = [
                (sum(x[j][0] for x in acc if j < len(x)), sum(x[j][1] for x in acc if j < len(x)))
                for j in range(n)
            ]
        pre = [s["preemptions"] for s in snaps if isinstance(s.get("preemptions"), dict)]
        if pre:
            snap["preemptions"] = {"count": sum(x["count"] for x in pre), "seconds": sum(x["seconds"] for x in pre)}
        ct = [s["conversation_totals"] for s in snaps if isinstance(s.get("conversation_totals"), dict)]
        if ct:
            snap["conversation_totals"] = {
                "restores": sum(x.get("restores", 0) for x in ct),
                "restored_tokens": sum(x.get("restored_tokens", 0) for x in ct),
                "restored_ms": sum(x.get("restored_ms", 0.0) for x in ct),
            }
        return snap
