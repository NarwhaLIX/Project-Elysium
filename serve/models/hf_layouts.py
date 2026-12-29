"""Per-architecture direct Hugging Face .safetensors layout registry for `basalt serve`."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

MUSEGLIMMER_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_MAX_HEADER_BYTES = 256 << 20
_MG_L0_RELS = (
    "self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


@dataclass(frozen=True)
class HfLayout:
    arch: str
    pre: str
    text_config: dict
    shards: tuple[Path, ...]
    index_path: Path | None
    chat_protocol: str | None = None
    allow_ignore_merges: bool = False
    expected_split_regex: str | None = None
    angle_pipe_specials: bool = True
    compat_subdir_fallback: bool = True
    unpadded_vocab_size: int = 0


def _is_safe_rel(rel: str) -> bool:
    p = Path(rel)
    return bool(rel) and not p.is_absolute() and ".." not in p.parts


def _discover_shards(root: Path) -> tuple[tuple[Path, ...], Path | None]:
    for idx_rel in ("model.safetensors.index.json", "tensors/model.safetensors.index.json"):
        idx_path = root / idx_rel
        if not idx_path.is_file():
            continue
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValueError(f"{root}: invalid {idx_rel} ({e})") from None
        wm = idx.get("weight_map") if isinstance(idx, dict) else None
        if not isinstance(wm, dict):
            raise ValueError(f"{root}: malformed weight_map in {idx_rel}")
        names = sorted({str(v) for v in wm.values() if isinstance(v, str) and v})
        if not names:
            return (), idx_path
        existing, missing = [], []
        for name in names:
            if not _is_safe_rel(name):
                raise ValueError(f"{root}: unsafe shard path {name!r} in {idx_rel}")
            sp = idx_path.parent / name
            (existing if sp.is_file() else missing).append(sp)
        if not existing:
            return (), idx_path
        if missing:
            raise ValueError(f"{root}: missing shard listed in {idx_rel}: {missing[0].name}")
        return tuple(existing), idx_path
    shards = sorted(p for p in root.iterdir() if p.is_file() and p.name.endswith(".safetensors"))
    if not shards and (root / "tensors").is_dir():
        shards = sorted(p for p in (root / "tensors").iterdir() if p.is_file() and p.name.endswith(".safetensors"))
    if len(shards) > 1:
        shards = [p for p in shards if p.name != "mtp.safetensors"]
    return tuple(shards), None


def _read_st_header(path: Path) -> dict:
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"{path.name}: truncated safetensors header")
        (hlen,) = struct.unpack("<Q", head)
        if hlen == 0 or hlen > _MAX_HEADER_BYTES:
            raise ValueError(f"{path.name}: invalid safetensors header length {hlen}")
        raw = f.read(hlen)
        if len(raw) != hlen:
            raise ValueError(f"{path.name}: truncated safetensors header JSON")
    hdr = json.loads(raw.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"{path.name}: safetensors header is not a JSON object")
    return hdr


def _check_museglimmer_nvfp4(root: Path, config: dict, shards: tuple[Path, ...], index_path: Path | None) -> None:
    q = config.get("quantization_config")
    if not isinstance(q, dict) or q.get("quant_method") != "modelopt" or q.get("quant_algo") != "MIXED_PRECISION":
        raise ValueError(f"{root}: museglimmer direct .safetensors requires a ModelOpt NVFP4 checkpoint "
                         "(convert raw BF16 checkpoints offline with tools/convert/convert.py)")
    if not shards:
        wm = (json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}) if index_path else {}
        pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in wm else "model."
        req = [f"{pfx}embed_tokens", "lm_head", *(f"{pfx}layers.0.{r}" for r in _MG_L0_RELS)]
        if all(f"{b}.weight_scale" in wm and f"{b}.weight_scale_2" in wm for b in req):
            return
        raise ValueError(f"{root}: museglimmer direct .safetensors requires ModelOpt NVFP4 scales "
                         "(convert raw BF16 checkpoints offline with tools/convert/convert.py)")
    headers = {k: v for sp in shards for k, v in _read_st_header(sp).items() if k != "__metadata__" and isinstance(v, dict)}
    pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in headers else "model."
    for base in (f"{pfx}embed_tokens", "lm_head", *(f"{pfx}layers.0.{r}" for r in _MG_L0_RELS)):
        w, ws, ws2 = headers.get(f"{base}.weight"), headers.get(f"{base}.weight_scale"), headers.get(f"{base}.weight_scale_2")
        if not (w and ws and ws2 and w.get("dtype") == "U8" and ws.get("dtype") == "F8_E4M3" and ws2.get("dtype") == "F32"):
            raise ValueError(f"{root}: museglimmer '{base}' is not ModelOpt NVFP4 "
                             "(convert raw BF16 checkpoints offline with tools/convert/convert.py)")


def _detect_arch(config: dict) -> tuple[str, dict]:
    tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    for raw in (tc.get("model_type"), config.get("model_type")):
        if not isinstance(raw, str) or not (s := raw.strip().lower()):
            continue
        if s in ("qwen3_5_moe", "qwen3_5_moe_text"):
            return "qwen35moe", tc
        if s in ("qwen3_5", "qwen3_5_text"):
            return "qwen35", tc
        if s in ("muse_glimmer", "muse_glimmer_text"):
            return "museglimmer", tc
        raise ValueError(f"unsupported Hugging Face architecture {raw!r}: convert to a .basalt pack with tools/convert/convert.py")
    for a in (config.get("architectures") if isinstance(config.get("architectures"), list) else ()):
        if isinstance(a, str):
            low = a.lower().replace("_", "")
            if low.startswith("qwen35moe"):
                return "qwen35moe", tc
            if low.startswith("qwen35"):
                return "qwen35", tc
    raise ValueError("unsupported Hugging Face architecture in config.json: convert to a .basalt pack")


def tokenizer_path_for(root: Path, layout: HfLayout) -> Path | None:
    rels = ("tokenizer.json", "tokenizer-compat/tokenizer.json") if layout.compat_subdir_fallback else ("tokenizer.json",)
    return next((cand for rel in rels if (cand := root / rel).is_file()), None)


def resolve_hf_layout(root: Path, config: dict) -> HfLayout:
    """Resolve and validate a direct HF .safetensors layout from `root` and parsed `config.json`."""
    arch, text_cfg = _detect_arch(config)
    shards, index_path = _discover_shards(root)
    if arch in ("qwen35", "qwen35moe"):
        return HfLayout(arch=arch, pre="qwen35", text_config=text_cfg, shards=shards, index_path=index_path,
                        allow_ignore_merges=False, compat_subdir_fallback=True)
    if arch == "museglimmer":
        if shards or index_path is not None:
            _check_museglimmer_nvfp4(root, config, shards, index_path)
        return HfLayout(arch="museglimmer", pre="museglimmer", text_config=text_cfg, shards=shards,
                        index_path=index_path, allow_ignore_merges=True, expected_split_regex=MUSEGLIMMER_SPLIT,
                        compat_subdir_fallback=False)
    raise ValueError(f"unsupported Hugging Face architecture {arch!r}; convert to a .basalt pack")
