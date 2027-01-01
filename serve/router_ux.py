"""UX-2 Router mixin (idle-picker frames, lock-safe snapshots, dynamic registration) & sanitized dynamic loader."""
from __future__ import annotations

import os
import threading
import time

from serve.config import engine_flags_of, parse_settings
from serve.flag_table import load as load_flag_table
from serve.models import normalize_arch
from serve.purity import parse_lossy_flags
from serve.service_core import Outcome

LOSSY_FP4_ARCHS = frozenset(load_flag_table()["engine"]["lossy-fp4-prefill"]["flag"]["models"])


def _supports_precision(engine) -> bool:
    sp = getattr(engine, "spawn", None)
    return (isinstance(sp, tuple) and len(sp) >= 2 and isinstance(sp[1], list)) or callable(
        getattr(engine, "set_precision_flag", None)
    )


def _has_diag_w4a16(engine) -> bool:
    sp = getattr(engine, "spawn", None)
    return isinstance(sp, tuple) and len(sp) >= 2 and "--diag-w4a16-prefill" in sp[1]


def _snapshot_precision(engine, fast: bool):
    sp = getattr(engine, "spawn", None)
    if isinstance(sp, tuple) and len(sp) >= 2 and isinstance(sp[1], list):
        return ("spawn", (sp[0], list(sp[1]), *sp[2:]))
    if hasattr(engine, "lossy_fp4_prefill"):
        return ("flag", bool(engine.lossy_fp4_prefill))
    return ("flag", not fast)


def _apply_precision_spawn(engine, fast: bool) -> None:
    sp = getattr(engine, "spawn", None)
    if isinstance(sp, tuple) and len(sp) >= 2 and isinstance(sp[1], list):
        new_args = [a for a in sp[1] if a != "--lossy-fp4-prefill"] + (["--lossy-fp4-prefill"] if fast else [])
        engine.spawn = (sp[0], new_args, *sp[2:])
        return
    engine.set_precision_flag(fast)


def _restore_precision(engine, snap) -> None:
    kind, val = snap
    if kind == "spawn":
        engine.spawn = val
    else:
        engine.set_precision_flag(val)


def _clear_purity_info(engine) -> None:
    info = getattr(engine, "info", None)
    if isinstance(info, dict):
        info.pop("lossy", None)
        info.pop("purity", None)


def _replica_is_fast(engine) -> bool | None:
    sp = getattr(engine, "spawn", None)
    if isinstance(sp, tuple) and len(sp) >= 2 and isinstance(sp[1], list):
        return "--lossy-fp4-prefill" in sp[1]
    return bool(engine.lossy_fp4_prefill) if hasattr(engine, "lossy_fp4_prefill") else None


def _loaded_replica_matches_fast(engine, fast: bool) -> bool:
    info = getattr(engine, "info", None)
    raw = info.get("lossy") if isinstance(info, dict) else None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return False
    return ("--lossy-fp4-prefill" in parse_lossy_flags(raw)) is fast


class RouterUx:
    """Mixin inherited by Router before RouterStatus (owns starting_text/starting_frame & dynamic registration)."""

    def services_snapshot(self) -> list:
        """Lock-safe snapshot of registered primary services."""
        with self.cv:
            return list(self.services)

    def engines_snapshot(self) -> list:
        """Lock-safe snapshot of all engine services (including pool replicas)."""
        with self.cv:
            return list(self.engines)

    def starting_text(self) -> str:
        if self.registry is not None and self.registry.done and not self.services_snapshot():
            return "no model is loaded yet; pick one in the web console or pass --model"
        status = self.registry.status() if self.registry else {"checked": 0, "total": 0}
        return f"the server is starting: {status['checked']} of {status['total']} models checked; try again shortly"

    def starting_frame(self) -> dict:
        """What the page shows before any model is registered (starting or zero-arg idle picker)."""
        ps = {"purity": "starting" if self.registering else "unverified", "lossless_certified": False,
              "active_lossy_flags": []}
        tel_obj = getattr(getattr(self, "shared", None), "telemetry", None)
        if callable(getattr(tel_obj, "snapshot", None)):
            from serve.engine.console import hardware_view
            tel = tel_obj.snapshot()
            hw = {"hardware": hardware_view(tel["now"], tel["static"], {}, {}, []),
                  "hardware_static": tel["static"], "history": tel["history"]}
        else:
            hw = {"history": {}}
        if not self.services_snapshot() and self.registry is not None and self.registry.done:
            return {
                "live": {"state": "unloaded"},
                "engine": {},
                "requests": [],
                "slots": [],
                "models": [],
                "swap": None,
                "purity_summary": ps,
                **hw,
                "build": self.build(),
            }
        return {
            "live": {"state": "starting"},
            "engine": {},
            "requests": [],
            "slots": [],
            "models": self.models(),
            "swap": None,
            "purity_summary": ps,
            "startup": self.registry.status(),
            **hw,
            "build": self.build(),
        }

    def set_precision(self, svc, mode: str) -> str:
        """Toggle --lossy-fp4-prefill ('lossless' | 'fast') safely across unloaded, parked, asleep, or loaded replicas."""
        if mode not in ("lossless", "fast"):
            raise ValueError('mode must be "lossless" or "fast"')
        fast = mode == "fast"
        arch = normalize_arch(getattr(svc, "arch", None))
        if arch not in LOSSY_FP4_ARCHS:
            raise ValueError(f"{svc.model}: --lossy-fp4-prefill is not supported on architecture {arch or 'unknown'}")
        replicas = list(self.replicas_for(svc))
        if fast and any(_has_diag_w4a16(r.engine) for r in replicas):
            raise ValueError(f"{svc.model}: --lossy-fp4-prefill is mutually exclusive with --diag-w4a16-prefill")
        if not replicas or not all(_supports_precision(r.engine) for r in replicas):
            return "unsupported"
        with self.cv:
            if self.stopping or self.slept or self._sleep_control or self.paused:
                return Outcome("busy", "server is paused, stopping, or GPU control is held")
            if self.swap is not None or self._unloading is not None:
                return Outcome("busy", "another model is swapping, unloading, or changing precision")
            if self.busy[svc] > 0 or any(t.svc is svc for t in self.queue):
                return Outcome("busy", "a request is running or queued for this model")
            self._unloading = svc
            self.cv.notify_all()
        try:
            # Phase 1: idle probe & idempotency check (NO park_lock, NO self.swap flash).
            held_fifo: list = []
            try:
                for r in replicas:
                    if not r.fifo.acquire(blocking=False):
                        return Outcome("busy", "a request is running or queued")
                    held_fifo.append(r)
                for r in replicas:
                    with r.status_lock:
                        if r.live_reqs or r.status.get("busy") or r.status.get("queued"):
                            return Outcome("busy", "a request is running or queued")
                if (all(_replica_is_fast(r.engine) is fast for r in replicas)
                        and all(_loaded_replica_matches_fast(r.engine, fast) for r in replicas if r.loaded())):
                    for r in replicas:
                        if not r.loaded(): _clear_purity_info(r.engine)
                    return "ok"
            finally:
                for r in reversed(held_fifo): r.fifo.release()
            # Phase 2: mutating swap — strict park_lock -> r.fifo -> ctl lock order.
            with self.cv:
                if self.stopping or self.slept or self._sleep_control or self.paused:
                    return Outcome("busy", "server is stopping")
                self.swap = {"svc": svc, "from": svc.model, "victims": [svc], "phase": "precision", "since": time.time()}
                self.cv.notify_all()
            if self.cache is not None:
                with self.park_lock:
                    self.prune()
                    for r in replicas:
                        if r in self.cache:
                            self._evict(r, "precision change")
            held_fifo = []
            held_ctl: dict[int, object] = {}
            try:
                for r in replicas:
                    if not r.fifo.acquire(blocking=False):
                        return Outcome("busy", "a request is running or queued")
                    held_fifo.append(r)
                loaded_any = any(r.loaded() for r in replicas)
                if loaded_any:
                    for r in replicas:
                        ctl = getattr(r.engine, "ctl", None) if getattr(r.engine, "batch", 0) else None
                        if ctl is not None:
                            if not ctl.acquire(blocking=False):
                                return Outcome("busy", "a request is running or queued")
                            held_ctl[id(r)] = ctl
                for r in replicas:
                    with r.status_lock:
                        if r.live_reqs or r.status.get("busy") or r.status.get("queued"):
                            return Outcome("busy", "a request is running or queued")
                if not loaded_any:
                    for r in replicas:
                        _clear_purity_info(r.engine)
                        _apply_precision_spawn(r.engine, fast)
                    return "ok"
                prev_spawns = [(r, _snapshot_precision(r.engine, fast)) for r in replicas]
                sleeping = [r for r in replicas if r.loaded() and getattr(r.engine, "asleep", False) is True]
                unloaded = [r for r in replicas if not r.loaded()]
                awake = [r for r in replicas if r.loaded() and getattr(r.engine, "asleep", False) is not True]
                respawned: list = []
                drop_active = self.multi or svc in self.pools or getattr(self.shared, "dynamic_loader", None) is not None
                try:
                    for r in sleeping:
                        r.engine.discard()
                        _clear_purity_info(r.engine)
                        _apply_precision_spawn(r.engine, fast)
                    for r in unloaded:
                        _clear_purity_info(r.engine)
                        _apply_precision_spawn(r.engine, fast)
                    for r in awake:
                        _clear_purity_info(r.engine)
                        r.engine.unload()
                        ctl = held_ctl.pop(id(r), None)
                        if ctl is not None:
                            ctl.release()
                        _clear_purity_info(r.engine)
                        with r.status_lock:
                            r.best = {}
                        r.load_kind, r.loading = "weights", True
                        _apply_precision_spawn(r.engine, fast)
                    for r in awake:
                        try:
                            r.ensure_loaded()
                        finally:
                            r.loading = False
                        respawned.append(r)
                except Exception:
                    for r in dict.fromkeys((*respawned, *(x for x in awake if x.loaded()))):
                        try:
                            r.engine.unload()
                        except Exception:  # noqa: BLE001
                            pass
                    for r, snap in prev_spawns:
                        _clear_purity_info(r.engine)
                        _restore_precision(r.engine, snap)
                        r.loading = False
                    if drop_active:
                        with self.cv:
                            self.active.pop(svc, None)
                    raise
                if not respawned and drop_active:
                    with self.cv:
                        self.active.pop(svc, None)
                return "ok"
            finally:
                for ctl in reversed(list(held_ctl.values())):
                    ctl.release()
                for r in reversed(held_fifo):
                    r.fifo.release()
        finally:
            with self.cv:
                self.swap = None
                self._unloading = None
                self.cv.notify_all()

    def register_discovered(self, svc, replicas=()):
        """Thread-safely register a dynamically built discovered Service and attach telemetry."""
        target_path = getattr(getattr(svc, "engine", None), "model_path", "") or ""
        target_real = os.path.realpath(target_path) if target_path else ""
        with self.cv:
            if target_real:
                for existing in self.services:
                    mp = getattr(getattr(existing, "engine", None), "model_path", "") or ""
                    if mp and os.path.realpath(mp) == target_real:
                        return existing
            if replicas:
                self.pools[svc] = replicas
                self.primary.update((r, svc) for r in replicas)
            group = self.replicas_for(svc)
            self.engines.extend(group)
            telemetry = getattr(self.shared, "telemetry", None)
            for r in group:
                r.telemetry = telemetry
            if self._front is None:
                self._front = svc
            self.services.append(svc)
            self.cv.notify_all()
        if self.registry is not None:
            self.registry.append_ready(svc)
        return svc


def _unique_alias(base: str, item_id: str, used: set[str]) -> str:
    if base not in used:
        return base
    cand = f"{base}-{item_id[:6]}"
    if cand not in used:
        return cand
    n = 2
    while f"{cand}-{n}" in used:
        n += 1
    return f"{cand}-{n}"


def _build_dynamic_cli(a, engine_bin: str, item_path: str, alias: str) -> list[str]:
    """Sanitized CLI list parsed via canonical parse_settings() for a dynamically loaded model."""
    cli = [f"--engine-bin={engine_bin}", f"--model={item_path}", f"--alias={alias}"]
    if a.debug:
        cli.append("--debug")
    if a.fit_max_tokens:
        cli.append("--fit-max-tokens")
    if not a.grammar:
        cli.append("--no-grammar")
    for flag, val in (
        ("--more-samplers", a.more_samplers),
        ("--gbnf-grammar", a.gbnf_grammar),
        ("--idle-unload", a.idle_unload),
        ("--idle-sleep", a.idle_sleep),
        ("--min-free-vram-mib", a.min_free_vram_mib),
    ):
        if val is not None:
            cli.extend([flag, str(val)])
    if not a.config:
        for flag, val in (("--gpu", a.gpu), ("--gpu-mode", a.gpu_mode), ("--gpu-share", a.gpu_share)):
            if val is not None:
                cli.extend([flag, str(val)])
        if getattr(a, "max_running_cards", None):
            cli.extend(["--max-running", ",".join(map(str, a.max_running_cards))])
        elif a.max_running:
            cli.extend(["--max-running", str(a.max_running)])
        if a.kv_pool != "on":
            cli.extend(["--kv-pool", str(a.kv_pool)])
    return cli


def make_dynamic_loader(ap, a, engine_bin: str, logs, router, announcer):
    """Build a serialized, race-safe dynamic model loader for POST /api/models/load-discovered."""
    build_lock = threading.Lock()
    known_cache: dict[str, object] = {"done": False, "val": None}

    def load_discovered(item):
        from serve import server as srv
        target_real = os.path.realpath(item.path)
        with build_lock:
            for existing in router.services_snapshot():
                mp = getattr(getattr(existing, "engine", None), "model_path", "") or ""
                if mp and os.path.realpath(mp) == target_real:
                    return existing
            if not known_cache["done"]:
                known_cache["val"] = engine_flags_of(engine_bin)
                known_cache["done"] = True
            known = known_cache["val"]
            used_names = {s.model for s in router.services_snapshot()}
            alias = _unique_alias(item.short_name, item.id, used_names)
            dyn_cli = _build_dynamic_cli(a, engine_bin, item.path, alias)
            from serve.config_check import raising_parser
            m, used, file_engine, cli_engine = parse_settings(raising_parser(), dyn_cli)
            plan = srv.plan_of(m, file_engine, cli_engine)
            cfg = srv.check_model(m, file_engine, cli_engine, used, known, plan)
            configs = srv.replica_configs(cfg)
            replicas = [srv.build_model(m, rcfg, logs, True, known) for rcfg in configs]
            s = replicas[0]
            pool = replicas if len(replicas) > 1 else []
            srv.check_models([*router.services_snapshot(), s], {**router.pools, s: replicas})
            for replica in replicas[1:]:
                replica.share_model_state(s)
            s.cost_input_per_million = a.cost_in
            s.cost_output_per_million = a.cost_out
            s.cost_cache_write_per_million = a.cost_cache_write
            s.cost_cache_hit_per_million = a.cost_cache_hit
            for replica in replicas:
                replica.start_idle_unload(unloader=lambda idle_for=None, r=replica: router.unload(r, idle_for=idle_for))
                replica.start_idle_sleep(announce=True, name=s.model)
                replica.on_loaded = announcer(replica, m)
            return router.register_discovered(s, pool)

    return load_discovered
