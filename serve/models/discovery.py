"""Read-only local Hugging Face cache & .basalt model discovery, short-name CLI resolution, and `basalt models`."""
from __future__ import annotations

import argparse, difflib, hashlib, json, os, re, struct, sys, threading, time
from dataclasses import dataclass
from pathlib import Path

from serve.engine.safetensors_dir import safetensors_dir_problem
from serve.models.hf_layouts import resolve_hf_layout
from serve.util.telemetry import machine_cards

ROOT = Path(__file__).resolve().parents[2]
_REV_RE = re.compile(r"[0-9A-Za-z._-]{1,128}")
_CONT_BASALT_RE = re.compile(r"-(?!01)\d\d\.basalt$")
_NEEDS_CONVERT_HINTS = ("convert.py", "unsupported Hugging Face architecture", "requires")


def _redact_paths(text: str, paths: tuple[str, ...], label: str) -> str:
    if not text: return text
    reps: dict[str, str] = {}
    def add(s: str, repl: str) -> None:
        win = s.replace("/", "\\")
        for p in (s, s.replace("\\", "/"), win, win.replace("\\", "\\\\")): reps[p] = repl
    for raw in paths:
        if not raw: continue
        add(raw, label)
        parts = Path(raw).parts
        if "snapshots" in parts and (idx := parts.index("snapshots")) >= 1:
            add(str(Path(*parts[:idx])), label)
    if len(home := str(Path.home())) > 3: add(home, "~")
    for needle, repl in sorted(reps.items(), key=lambda kv: len(kv[0]), reverse=True):
        if needle: text = text.replace(needle, repl)
    return text


@dataclass(frozen=True)
class DiscoveredModel:
    id: str; name: str; short_name: str; format: str; arch: str
    size_gib: float; fit: str; status: str; reason: str; path: str

    def redact_text(self, text: str) -> str:
        return _redact_paths(text, (self.path, os.path.abspath(self.path)), self.short_name)

    def to_public_dict(self) -> dict:
        """HTTP-safe representation omitting local filesystem `path` and redacting paths in `reason`."""
        return {"id": self.id, "name": self.name, "short_name": self.short_name, "format": self.format,
                "arch": self.arch, "size_gib": self.size_gib, "fit": self.fit, "status": self.status,
                "reason": self.redact_text(self.reason)}


def _dedup_existing_dirs(paths: list[Path]) -> list[Path]:
    out, seen = [], set()
    for p in paths:
        try:
            if p.is_dir() and (key := os.path.normcase(real := os.path.realpath(str(p)))) not in seen:
                seen.add(key); out.append(Path(real))
        except OSError: continue
    return out


def hf_cache_roots(environ: dict[str, str] | None = None) -> list[Path]:
    """Resolve Hugging Face hub cache root(s) in huggingface_hub precedence."""
    hub, legacy, home = ((environ.get("HF_HUB_CACHE"), environ.get("HUGGINGFACE_HUB_CACHE"), environ.get("HF_HOME"))
                         if environ is not None else
                         (os.environ.get("HF_HUB_CACHE"), os.environ.get("HUGGINGFACE_HUB_CACHE"), os.environ.get("HF_HOME")))
    cands = ([Path(os.path.expanduser(hub))] if hub else [Path(os.path.expanduser(legacy))] if legacy else
             [Path(os.path.expanduser(home)) / "hub"] if home else [Path.home() / ".cache" / "huggingface" / "hub"])
    return _dedup_existing_dirs(cands)


def local_model_roots(extra_dirs=(), *, include_defaults: bool = True) -> list[Path]:
    """Deduplicated local model directories (CWD, install root, user home, basalt cache, plus extra_dirs)."""
    cands = [Path.cwd() / "models", ROOT / "models", Path.home() / "models", Path.home() / ".cache" / "basalt" / "models"] if include_defaults else []
    cands.extend(Path(os.path.expanduser(str(d))) for d in (extra_dirs or ()) if d)
    return _dedup_existing_dirs(cands)


def estimate_fit(size_bytes: int, cards: list[dict] | None, ram_bytes: int | None) -> str:
    """Estimate memory tier fit using conservative 2 GiB VRAM and 6 GiB RAM headroom."""
    if size_bytes <= 0:
        return "Unknown"
    vram_gib = sum(float(c["gib"]) for c in (cards or []) if isinstance(c.get("gib"), (int, float)) and c["gib"] > 0)
    ram_gib = (float(ram_bytes) / (1 << 30)) if isinstance(ram_bytes, (int, float)) and ram_bytes > 0 else 0.0
    if vram_gib <= 0.0 and ram_gib <= 0.0:
        return "Unknown"
    size_gib, u_vram, u_ram = size_bytes / (1 << 30), max(0.0, vram_gib - 2.0), max(0.0, ram_gib - 6.0)
    if u_vram > 0.0 and size_gib <= u_vram:
        return "VRAM"
    return "VRAM+RAM" if (u_vram + u_ram) > 0.0 and size_gib <= (u_vram + u_ram) else "3-Tier NVMe"


def _pick_hf_snapshot(repo_dir: Path) -> Path | None:
    """Pick the active snapshot directory for a `models--org--repo` HF cache folder."""
    snaps, ref_file = repo_dir / "snapshots", repo_dir / "refs" / "main"
    try:
        if ref_file.is_file():
            with open(ref_file, "rb") as f:
                raw = f.read(257)
            if len(raw) <= 256 and b"\x00" not in raw:
                rev = raw.decode("utf-8").strip()
                if _REV_RE.fullmatch(rev) and rev not in (".", "..") and ".." not in rev and (snaps / rev).is_dir():
                    return snaps / rev
    except (OSError, UnicodeDecodeError):
        pass
    try:
        with os.scandir(snaps) as it:
            entries = list(it)
    except OSError:
        return None
    ranked = []
    for ent in entries:
        try:
            if ent.is_dir() and (Path(ent.path) / "config.json").is_file():
                p = Path(ent.path)
                ranked.append((p.stat().st_mtime, p))
        except OSError:
            continue
    return max(ranked, key=lambda x: (x[0], x[1].name))[1] if ranked else None


def _rough_hf_size(snap: Path) -> int:
    total = 0
    for folder in (snap, snap / "tensors"):
        try:
            with os.scandir(folder) as it:
                for ent in it:
                    if ent.name.endswith(".safetensors"):
                        try: total += os.stat(ent.path).st_size
                        except OSError: pass
        except OSError: continue
    return total


def _looks_like_hf_dir(path: Path) -> bool:
    """True when `path` looks like an HF checkpoint directory (not an arbitrary folder with config.json)."""
    try:
        cfg_path = path / "config.json"
        if not cfg_path.is_file():
            return False
    except OSError:
        return False
    for rel in ("model.safetensors.index.json", "tensors/model.safetensors.index.json"):
        try:
            if (path / rel).is_file():
                return True
        except OSError:
            continue
    for sub in (path, path / "tensors"):
        try:
            with os.scandir(sub) as it:
                for e in it:
                    try:
                        if e.name.endswith(".safetensors") and e.is_file():
                            return True
                    except OSError:
                        continue
        except OSError:
            continue
    try:
        if cfg_path.stat().st_size > (4 << 20):
            return False
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    if not isinstance(raw, dict):
        return False
    tc = raw.get("text_config")
    if isinstance(tc, dict) and tc:
        return True
    if isinstance(raw.get("model_type"), str) and raw["model_type"].strip():
        return True
    arch = raw.get("architectures")
    return isinstance(arch, list) and any(isinstance(a, str) and a.strip() for a in arch)


def _classify_hf_dir(snap: Path, name: str, short_name: str, cards: list[dict], ram_bytes: int | None) -> DiscoveredModel:
    real = os.path.realpath(str(snap))
    oid = hashlib.sha256(real.encode("utf-8")).hexdigest()[:16]
    cfg, cfg_path, too_big = None, snap / "config.json", False
    try:
        too_big = cfg_path.is_file() and cfg_path.stat().st_size > (4 << 20)
    except OSError:
        pass
    if too_big:
        sz = _rough_hf_size(snap)
        return DiscoveredModel(oid, name, short_name, "direct-hf", "unknown", round(sz / (1 << 30), 2),
                               estimate_fit(sz, cards, ram_bytes), "incomplete", f"{short_name}: config.json exceeds 4 MiB", real)
    try:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = raw_cfg if isinstance(raw_cfg, dict) else None
    except (OSError, ValueError):
        pass
    tc = cfg.get("text_config") if isinstance(cfg, dict) and isinstance(cfg.get("text_config"), dict) else (cfg or {})
    arch = next((v.strip() for v in (tc.get("model_type"), (cfg or {}).get("model_type")) if isinstance(v, str) and v.strip()), None)
    if not arch and isinstance(cfg, dict) and isinstance(cfg.get("architectures"), list) and cfg["architectures"]:
        arch = str(cfg["architectures"][0])
    arch, size_bytes, prob, layout = arch or "unknown", 0, None, None
    try:
        try:
            res = safetensors_dir_problem(str(snap), return_layout=True)
        except TypeError:
            res = safetensors_dir_problem(str(snap))
        prob, layout = res if isinstance(res, tuple) else (res, None)
    except (OSError, ValueError, KeyError, TypeError) as e:
        prob = str(e)
    if prob is None and (layout is not None or cfg is not None):
        try:
            if layout is None:
                layout = resolve_hf_layout(snap, cfg)
            arch = layout.arch
            if not layout.shards:
                status, reason = "incomplete", "metadata only (0 .safetensors shards on disk)"
            else:
                size_bytes, status, reason = sum(os.stat(p).st_size for p in layout.shards), "ready", ""
        except (OSError, ValueError, KeyError, TypeError) as e:
            reason = str(e)
            hint = _redact_paths(reason, (str(snap), real), "")
            status, size_bytes = ("needs_convert" if any(h in hint for h in _NEEDS_CONVERT_HINTS) else "incomplete"), _rough_hf_size(snap)
    else:
        reason = prob or "missing or unreadable config.json"
        hint = _redact_paths(reason, (str(snap), real), "")
        status, size_bytes = ("needs_convert" if any(h in hint for h in _NEEDS_CONVERT_HINTS) else "incomplete"), _rough_hf_size(snap)
    clean_reason = _redact_paths(reason, (str(snap), real), short_name)
    return DiscoveredModel(oid, name, short_name, "direct-hf", arch, round(size_bytes / (1 << 30), 2),
                           estimate_fit(size_bytes, cards, ram_bytes), status, clean_reason, real)


def _classify_basalt(path: Path, cards: list[dict], ram_bytes: int | None) -> DiscoveredModel:
    real, status, reason, size_bytes, arch = os.path.realpath(str(path)), "ready", "", 0, "basalt"
    try:
        with open(path, "rb"): pass
        if path.name.endswith("-01.basalt"):
            pat = re.compile(re.escape(path.name[:-len("01.basalt")]) + r"\d\d\.basalt$")
            size_bytes = sum(os.stat(p).st_size for p in path.parent.iterdir() if pat.fullmatch(p.name))
        else:
            size_bytes = os.stat(path).st_size
    except OSError as e:
        status, reason = "incomplete", str(e.strerror or e)
    if status == "ready":
        if (td := str(ROOT / "tools")) not in sys.path:
            sys.path.insert(0, td)
        try:
            from model_file import ModelFile
            mf = ModelFile(str(path))
        except (OSError, ValueError, struct.error) as e:
            status, reason = "incomplete", str(e)
        else:
            if "meta" in mf.sections:
                try:
                    meta = json.loads(mf.read("meta"))
                    kv = meta.get("gguf_kv") if isinstance(meta, dict) else None
                    got = kv.get("general.architecture") if isinstance(kv, dict) else None
                    if isinstance(got, str) and got.strip():
                        arch = got.strip()
                except (OSError, ValueError, KeyError, TypeError):
                    pass
    stem = path.name[:-len("-01.basalt")] if path.name.endswith("-01.basalt") else path.stem
    oid = hashlib.sha256(real.encode("utf-8")).hexdigest()[:16]
    clean_reason = _redact_paths(reason, (str(path), real), stem)
    return DiscoveredModel(oid, path.name, stem, "basalt", arch, round(size_bytes / (1 << 30), 2),
                           estimate_fit(size_bytes, cards, ram_bytes), status, clean_reason, real)


def discover_models(*, extra_dirs=(), environ: dict[str, str] | None = None, include_hf: bool = True,
                    include_default_local: bool = True, cards: list[dict] | None = None,
                    ram_bytes: int | None = None) -> list[DiscoveredModel]:
    """Scan local HF caches and .basalt/direct-HF model directories strictly read-only."""
    if cards is None:
        try: cards = list(machine_cards() or [])
        except Exception: cards = []  # noqa: BLE001
    if ram_bytes is None:
        try:
            import psutil
            ram_bytes = int(psutil.virtual_memory().total)
        except Exception: ram_bytes = None  # noqa: BLE001
    found: dict[str, DiscoveredModel] = {}
    if include_hf:
        for hub in hf_cache_roots(environ):
            try:
                with os.scandir(hub) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError: continue
            for ent in entries:
                try:
                    if ent.name.startswith("models--") and ent.is_dir() and (repo := ent.name.removeprefix("models--").replace("--", "/", 1)):
                        if (snap := _pick_hf_snapshot(Path(ent.path))) is not None:
                            item = _classify_hf_dir(snap, repo, repo, cards, ram_bytes)
                            found.setdefault(item.id, item)
                except OSError:
                    continue
    for folder in local_model_roots(extra_dirs, include_defaults=include_default_local):
        try:
            if _looks_like_hf_dir(folder):
                label = folder.name or "model"
                item = _classify_hf_dir(folder, label, label, cards, ram_bytes)
                found.setdefault(item.id, item)
                continue
        except OSError:
            continue
        try:
            with os.scandir(folder) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError: continue
        subdirs: list[tuple[str, Path]] = []
        for ent in entries:
            try:
                if ent.name.startswith("."):
                    continue
                p = Path(ent.path)
                if ent.is_file() and ent.name.endswith(".basalt") and not _CONT_BASALT_RE.search(ent.name):
                    item = _classify_basalt(p, cards, ram_bytes)
                    found.setdefault(item.id, item)
                elif ent.is_dir():
                    if _looks_like_hf_dir(p):
                        item = _classify_hf_dir(p, ent.name, ent.name, cards, ram_bytes)
                        found.setdefault(item.id, item)
                    else:
                        subdirs.append((ent.name, p))
            except OSError:
                continue
        folder_key = os.path.normcase(str(folder))
        for org, p in subdirs:
            try:
                if os.path.normcase(os.path.realpath(str(p))) == folder_key:
                    continue
                with os.scandir(p) as sub_it:
                    subs = sorted(sub_it, key=lambda e: e.name)
            except OSError:
                continue
            for sub in subs:
                try:
                    if sub.name.startswith("."):
                        continue
                    if sub.is_dir() and _looks_like_hf_dir(sp := Path(sub.path)):
                        rel = f"{org}/{sub.name}"
                        item = _classify_hf_dir(sp, rel, rel, cards, ram_bytes)
                        found.setdefault(item.id, item)
                except OSError:
                    continue
    rank = {"ready": 0, "needs_convert": 1, "incomplete": 2}
    return sorted(found.values(), key=lambda m: (rank.get(m.status, 3), m.short_name.lower(), m.id))


class DiscoveryRegistry:
    """Thread-safe TTL-cached discovery registry performing all filesystem I/O outside its lock."""

    def __init__(self, extra_dirs=(), *, ttl_s: float = 5.0, environ: dict[str, str] | None = None,
                 include_hf: bool = True, include_default_local: bool = True):
        self._extra_dirs, self._ttl_s, self._environ = tuple(extra_dirs or ()), ttl_s, environ
        self._include_hf, self._include_default_local = include_hf, include_default_local
        self._cond, self._entries, self._at, self._flight = threading.Condition(), None, 0.0, None

    def snapshot(self, *, force: bool = False) -> list[DiscoveredModel]:
        with self._cond:
            if not force and self._entries is not None and (time.monotonic() - self._at) < self._ttl_s:
                return list(self._entries.values())
            if self._flight is not None:
                flight = self._flight
                self._cond.wait_for(lambda: flight["done"])
                if flight["err"] is not None:
                    raise flight["err"]
                return list(flight["items"])
            flight = {"done": False, "items": None, "err": None}
            self._flight = flight
        try:
            items = discover_models(extra_dirs=self._extra_dirs, environ=self._environ,
                                    include_hf=self._include_hf, include_default_local=self._include_default_local)
            fresh = {m.id: m for m in items}
        except BaseException as e:
            with self._cond:
                flight["err"], flight["done"] = e, True
                if self._flight is flight:
                    self._flight = None
                self._cond.notify_all()
            raise
        with self._cond:
            self._entries, self._at = fresh, time.monotonic()
            flight["items"], flight["done"] = list(fresh.values()), True
            if self._flight is flight:
                self._flight = None
            self._cond.notify_all()
            return list(fresh.values())

    def lookup(self, model_id: str) -> DiscoveredModel | None:
        with self._cond:
            entries = self._entries
        if entries is None:
            self.snapshot(force=False)
            with self._cond:
                entries = self._entries or {}
        return entries.get(model_id)


def looks_like_explicit_path(ref: str) -> bool:
    """True when `ref` is an explicit filesystem path (never substituted with a discovered model)."""
    if not ref:
        return False
    if ref.startswith((".", "/", "\\", "~")) or "\\" in ref or ref.count("/") > 1:
        return True
    return (len(ref) >= 2 and ref[0].isascii() and ref[0].isalpha() and ref[1] == ":") or ref.lower().endswith((".basalt", ".safetensors"))


def resolve_model_ref(ref: str, *, extra_dirs=(), environ: dict[str, str] | None = None,
                      include_default_local: bool = True) -> tuple[str, str | None]:
    """Resolve a path or short model name to `(abs_path, inferred_short_alias)`."""
    cleaned = ref.strip()
    stripped = cleaned.rstrip("/\\")
    norm = stripped if stripped and not (len(stripped) == 2 and stripped[0].isascii() and stripped[0].isalpha() and stripped[1] == ":") else cleaned
    if norm and os.path.exists(expanded := os.path.expanduser(norm)):
        return os.path.abspath(expanded), None
    items = discover_models(extra_dirs=extra_dirs, environ=environ, include_default_local=include_default_local)
    ready = [m for m in items if m.status == "ready"]
    ready_names = [m.short_name for m in ready]
    if looks_like_explicit_path(norm):
        sugg = difflib.get_close_matches(Path(norm).stem, ready_names, n=3, cutoff=0.4)
        raise ValueError(f"model path not found: {ref}" + (f". Did you mean: {', '.join(sugg)}?" if sugg else ""))
    low = norm.lower()
    for matches in ([m for m in ready if m.short_name.lower() == low],
                    [m for m in ready if low in {m.short_name.rsplit("/", 1)[-1].lower(), m.name.lower()}]):
        if len(matches) == 1:
            return matches[0].path, matches[0].short_name
        if len(matches) > 1:
            lines = "\n".join(f"  {i}. {m.short_name} ({m.format}, {m.size_gib:.1f} GiB)" for i, m in enumerate(matches, 1))
            raise ValueError(f"ambiguous model name {ref!r} matches {len(matches)} models:\n{lines}")
    non_ready = [m for m in items if m.status != "ready" and low in {m.short_name.lower(), m.short_name.rsplit("/", 1)[-1].lower(), m.name.lower()}]
    if non_ready:
        raise ValueError(f"model {ref!r} was found locally ({non_ready[0].short_name}) but is {non_ready[0].status}: {non_ready[0].reason}")
    sugg = difflib.get_close_matches(norm, ready_names, n=3, cutoff=0.4)
    raise ValueError(f"unknown model {ref!r}" + (f" (did you mean: {', '.join(sugg)}?)" if sugg else "")
                     + "; run `basalt models` to list available local models")


def resolve_cli_argv(argv: list[str], *, extra_dirs=(), environ: dict[str, str] | None = None,
                     include_default_local: bool = True) -> list[str]:
    """Resolve short `--model` names in CLI argv, injecting `--alias` when absent and preserving explicit paths."""
    if any(w in ("-h", "--help", "--config", "--mock-engine") or w.startswith("--config=") for w in argv):
        return list(argv)
    sep = argv.index("--") if "--" in argv else len(argv)
    head, tail, out, i = list(argv[:sep]), list(argv[sep:]), [], 0
    has_alias = any(w == "--alias" or w.startswith("--alias=") for w in head)
    while i < len(head):
        w = head[i]
        if w == "--model" and i + 1 < len(head): val, step = head[i + 1], 2
        elif w.startswith("--model="): val, step = w[len("--model="):], 1
        else: out.append(w); i += 1; continue
        if val and not os.path.exists(os.path.expanduser(val)) and not looks_like_explicit_path(val):
            abs_path, inferred = resolve_model_ref(val, extra_dirs=extra_dirs, environ=environ, include_default_local=include_default_local)
            out.extend(["--model", abs_path])
            if not has_alias and inferred:
                out.extend(["--alias", inferred])
                has_alias = True
        else:
            out.extend(head[i:i + step])
        i += step
    return out + tail


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(prog="basalt models", description="Discover local Hugging Face and .basalt models.")
    ap.add_argument("--all", action="store_true", help="Include models that need conversion or are incomplete.")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print discovered models as JSON.")
    ap.add_argument("--dir", action="append", default=[], dest="dirs", help="Additional directory to scan (repeatable).")
    args = ap.parse_args(argv)
    models = discover_models(extra_dirs=args.dirs)
    shown = models if args.all else [m for m in models if m.status == "ready"]
    if args.as_json:
        print(json.dumps([{**m.to_public_dict(), "path": m.path} for m in shown], indent=2))
    elif not shown:
        if not args.all and models:
            print(f"No ready local models found ({len(models)} non-ready; run `basalt models --all` for details).")
        else:
            print("No local models found. Point --dir at a folder or download a checkpoint into the Hugging Face cache.")
    else:
        if args.all:
            rows = [("NAME", "FORMAT", "ARCH", "SIZE", "FIT", "STATUS", "REASON")] + [
                (m.short_name, m.format, m.arch, f"{m.size_gib:.1f} GiB" if m.size_gib > 0 else "-",
                 m.fit, m.status, " ".join(m.reason.split())) for m in shown]
        else:
            rows = [("NAME", "FORMAT", "ARCH", "SIZE", "FIT", "STATUS")] + [
                (m.short_name, m.format, m.arch, f"{m.size_gib:.1f} GiB" if m.size_gib > 0 else "-",
                 m.fit, m.status) for m in shown]
        ncols = len(rows[0])
        widths = [max(len(r[i]) for r in rows) for i in range(ncols)]
        print("\n".join("  ".join(r[i].ljust(widths[i]) for i in range(ncols)).rstrip() for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
