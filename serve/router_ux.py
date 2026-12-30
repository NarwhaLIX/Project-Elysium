"""UX-2 Router mixin (idle-picker frames, lock-safe snapshots, dynamic registration) & sanitized dynamic loader."""
from __future__ import annotations

import os
import threading

from serve.config import engine_flags_of, parse_settings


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
        if not self.services_snapshot() and self.registry is not None and self.registry.done:
            return {
                "live": {"state": "unloaded"},
                "engine": {},
                "history": {},
                "requests": [],
                "slots": [],
                "models": [],
                "swap": None,
                "build": self.build(),
            }
        return {
            "live": {"state": "starting"},
            "engine": {},
            "history": {},
            "requests": [],
            "slots": [],
            "models": self.models(),
            "swap": None,
            "startup": self.registry.status(),
            "build": self.build(),
        }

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
    cli = ["--engine-bin", engine_bin, "--model", item_path, "--alias", alias]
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
            m, used, file_engine, cli_engine = parse_settings(ap, dyn_cli)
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
