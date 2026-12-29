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
_MG_L0_RELS = ("self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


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
    fullwidth_specials: bool = False
    compat_subdir_fallback: bool = True
    sentencepiece_respell: bool = False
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


def _load_tensor_meta(shards: tuple[Path, ...], index_path: Path | None) -> tuple[dict, bool]:
    if shards:
        return {k: v for sp in shards for k, v in _read_st_header(sp).items() if k != "__metadata__" and isinstance(v, dict)}, False
    wm = (json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}) if index_path else {}
    return ({k: {} for k in wm} if isinstance(wm, dict) else {}), True


def _check_museglimmer_nvfp4(root: Path, config: dict, shards: tuple[Path, ...], index_path: Path | None) -> None:
    q = config.get("quantization_config")
    if not isinstance(q, dict) or q.get("quant_method") != "modelopt" or q.get("quant_algo") != "MIXED_PRECISION":
        raise ValueError(f"{root}: museglimmer direct .safetensors requires a ModelOpt NVFP4 checkpoint (convert with tools/convert/convert.py)")
    meta, mo = _load_tensor_meta(shards, index_path)
    pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in meta else "model."
    for b in (f"{pfx}embed_tokens", "lm_head", *(f"{pfx}layers.0.{r}" for r in _MG_L0_RELS)):
        w, ws, ws2 = meta.get(f"{b}.weight"), meta.get(f"{b}.weight_scale"), meta.get(f"{b}.weight_scale_2")
        if not (w is not None and ws is not None and ws2 is not None and (mo or (w.get("dtype") == "U8" and ws.get("dtype") == "F8_E4M3" and ws2.get("dtype") == "F32"))):
            raise ValueError(f"{root}: museglimmer '{b}' is not ModelOpt NVFP4 (convert with tools/convert/convert.py)")


def _check_inkling2(root: Path, text_cfg: dict) -> None:
    qc_path = root / "hf_quant_config.json"
    if not qc_path.is_file():
        raise ValueError(f"{root}: inkling2 direct .safetensors requires hf_quant_config.json")
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    groups = (qc.get("model") or {}).get("parameter_groups") if isinstance(qc, dict) else None
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{root}: hf_quant_config.json missing model.parameter_groups")
    schemes = {}
    for g in groups:
        if not isinstance(g, dict): continue
        wt, sf = g.get("weight_transform"), g.get("weight_scale_format")
        for tn in g.get("tensors") or ():
            if isinstance(tn, str) and tn.endswith((".w13_weight", ".w2_weight")):
                if wt == "nvfp4_nearest" and sf != "amax_denominator":
                    raise ValueError(f"{root}: inkling2 NVFP4 scale format must be amax_denominator")
                schemes[tn] = wt
    for l in range(int(text_cfg.get("num_hidden_layers") or 0)):
        p = f"model.llm.layers.{l}.mlp.experts."
        s13, s2 = schemes.get(p + "w13_weight"), schemes.get(p + "w2_weight")
        if s13 != s2 or s13 not in ("nvfp4_nearest", "mxfp8_nearest"):
            raise ValueError(f"{root}: inkling2 layer {l} missing/mismatched expert quant scheme")


def _check_gemma4_option_c(root: Path, config: dict, tc: dict, shards: tuple[Path, ...], index_path: Path | None) -> None:
    meta, mo = _load_tensor_meta(shards, index_path)
    pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in meta else "model."
    l0 = f"{pfx}layers.0."
    is_f8 = lambda b: (w := meta.get(f"{b}.weight")) is not None and f"{b}.weight_scale" in meta and (mo or w.get("dtype") == "F8_E4M3")
    is_f4 = lambda b: (w := meta.get(f"{b}.weight") or meta.get(f"{b}.weight_packed")) is not None and (s := meta.get(f"{b}.weight_scale")) is not None and (f"{b}.weight_scale_2" in meta or f"{b}.weight_global_scale" in meta) and (mo or (w.get("dtype") == "U8" and s.get("dtype") == "F8_E4M3"))
    msg = f"{root}: gemma4 direct .safetensors requires pre-quantized FP8 attention/MLP (and NVFP4/MXFP8 experts for MoE); convert raw BF16 with tools/convert/convert.py"
    tied = tc.get("tie_word_embeddings", config.get("tie_word_embeddings", True))
    lt = tc.get("layer_types") or []
    need_v0 = not (bool(lt) and lt[0] == "full_attention" and bool(tc.get("attention_k_eq_v")))
    if (not tied and not is_f8("lm_head")) or not (is_f8(l0 + "self_attn.q_proj") and is_f8(l0 + "self_attn.k_proj") and is_f8(l0 + "self_attn.o_proj") and (not need_v0 or is_f8(l0 + "self_attn.v_proj"))):
        raise ValueError(msg)
    if not (all(is_f8(l0 + f"mlp.{r}") for r in ("gate_proj", "up_proj", "down_proj")) or all(is_f4(l0 + f"mlp.{r}") for r in ("gate_proj", "up_proj", "down_proj"))):
        raise ValueError(msg)
    if tc.get("enable_moe_block"):
        ep, e0 = l0 + "experts.", l0 + "experts.0."
        has_3d = (ep + "gate_up_proj" in meta or ep + "gate_up_proj.weight" in meta) and (ep + "gate_up_proj_scale" in meta or ep + "gate_up_proj.weight_scale" in meta)
        has_2d = all(is_f4(e0 + r) for r in ("gate_proj", "up_proj", "down_proj")) or all(e0 + r + ".weight" in meta and e0 + r + ".weight_scale" in meta and (mo or (meta[e0 + r + ".weight"].get("dtype") == "F8_E4M3" and meta[e0 + r + ".weight_scale"].get("dtype") in ("U8", "F8_E8M0"))) for r in ("gate_proj", "up_proj", "down_proj"))
        if not ((has_3d or has_2d) and (l0 + "router.per_expert_scale" in meta)):
            raise ValueError(msg)


def _check_deepseek41(root: Path, tc: dict, shards: tuple[Path, ...], index_path: Path | None) -> None:
    if tc.get("scoring_func") != "sqrtsoftplus" or tc.get("hidden_act", "silu") != "silu":
        raise ValueError(f"{root}: deepseek41 config must have scoring_func=sqrtsoftplus and hidden_act=silu")
    meta, mo = _load_tensor_meta(shards, index_path)
    ew, es = meta.get("layers.0.ffn.experts.0.w1.weight"), meta.get("layers.0.ffn.experts.0.w1.scale")
    emb, hd = meta.get("embed.weight"), meta.get("head.weight")
    if not (emb is not None and hd is not None and ew is not None and es is not None and
            (mo or (emb.get("dtype") == "BF16" and hd.get("dtype") == "BF16" and ew.get("dtype") == "I8" and es.get("dtype") == "F8_E8M0"))):
        raise ValueError(f"{root}: deepseek41 direct .safetensors requires official MXFP4+FP8 release format (convert with tools/convert/convert.py)")


def _detect_arch(config: dict) -> tuple[str, dict]:
    tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    for raw in (tc.get("model_type"), config.get("model_type")):
        if not isinstance(raw, str) or not (s := raw.strip().lower()): continue
        for keys, arch in ((("qwen3_5_moe", "qwen3_5_moe_text"), "qwen35moe"), (("qwen3_5", "qwen3_5_text"), "qwen35"),
                           (("muse_glimmer", "muse_glimmer_text"), "museglimmer"), (("inkling2_loop", "inkling2_loop_text"), "inkling2"),
                           (("gemma4", "gemma4_unified", "gemma4_text", "gemma4_unified_text"), "gemma4"),
                           (("deepseek_v41", "deepseek_v41_text"), "deepseek41")):
            if s in keys: return arch, tc
        raise ValueError(f"unsupported Hugging Face architecture {raw!r}: convert to a .basalt pack with tools/convert/convert.py")
    for a in (config.get("architectures") if isinstance(config.get("architectures"), list) else ()):
        if isinstance(a, str):
            low = a.lower().replace("_", "")
            if low.startswith("qwen35moe"): return "qwen35moe", tc
            if low.startswith("qwen35"): return "qwen35", tc
    raise ValueError("unsupported Hugging Face architecture in config.json: convert to a .basalt pack")


def tokenizer_path_for(root: Path, layout: HfLayout) -> Path | None:
    rels = ("tokenizer.json", "tokenizer-compat/tokenizer.json") if layout.compat_subdir_fallback else ("tokenizer.json",)
    return next((cand for rel in rels if (cand := root / rel).is_file()), None)


def resolve_hf_layout(root: Path, config: dict) -> HfLayout:
    """Resolve and validate a direct HF .safetensors layout from `root` and parsed `config.json`."""
    arch, text_cfg = _detect_arch(config)
    shards, index_path = _discover_shards(root)
    if arch in ("qwen35", "qwen35moe"):
        return HfLayout(arch=arch, pre="qwen35", text_config=text_cfg, shards=shards, index_path=index_path, allow_ignore_merges=False, compat_subdir_fallback=True)
    if arch == "museglimmer":
        if shards or index_path is not None: _check_museglimmer_nvfp4(root, config, shards, index_path)
        return HfLayout(arch="museglimmer", pre="museglimmer", text_config=text_cfg, shards=shards, index_path=index_path,
                        allow_ignore_merges=True, expected_split_regex=MUSEGLIMMER_SPLIT, compat_subdir_fallback=False)
    if arch == "inkling2":
        _check_inkling2(root, text_cfg)
        uv = int(text_cfg.get("unpadded_vocab_size") or text_cfg.get("vocab_size") or 0)
        return HfLayout(arch="inkling2", pre="inkling2", text_config=text_cfg, shards=shards, index_path=index_path,
                        allow_ignore_merges=True, expected_split_regex=MUSEGLIMMER_SPLIT, compat_subdir_fallback=False, unpadded_vocab_size=uv)
    if arch == "gemma4":
        if shards or index_path is not None: _check_gemma4_option_c(root, config, text_cfg, shards, index_path)
        return HfLayout(arch="gemma4", pre="gemma4", text_config=text_cfg, shards=shards, index_path=index_path,
                        allow_ignore_merges=False, angle_pipe_specials=False, compat_subdir_fallback=False, sentencepiece_respell=True)
    if arch == "deepseek41":
        if shards or index_path is not None: _check_deepseek41(root, text_cfg, shards, index_path)
        return HfLayout(arch="deepseek41", pre="joyai-llm", text_config=text_cfg, shards=shards, index_path=index_path,
                        allow_ignore_merges=False, angle_pipe_specials=True, fullwidth_specials=True, compat_subdir_fallback=False)
    raise ValueError(f"unsupported Hugging Face architecture {arch!r}; convert to a .basalt pack")
