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
QWEN35_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_Q4_SHAPES = {(2560, 24, 48, 128, 640, 320), (2048, 16, 32, 256, 512, 320), (2048, 16, 32, 128, 512, 256)}
_MAX_HEADER_BYTES = 256 << 20
_MG_L0_RELS = ("self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_PROBE_PREFIXES = ("embed.", "head.", "lm_head.", "model.embed_tokens.", "model.language_model.embed_tokens.",
                   "layers.0.", "model.layers.0.", "model.language_model.layers.0.")
_Q35_ALLOWED_QMETHODS = frozenset({"fp8", "finegrained_fp8", "fbgemm_fp8", "modelopt", "compressed-tensors", "nvfp4"})
_Q35_FLOAT_DTYPES = ("F32", "BF16", "F16")
_Q35_BAD_SUFFIXES = (".qweight", ".qzeros", ".g_idx", ".q_weight", ".q_invperm", ".trellis", ".W_q",
                     ".absmax", ".quant_map", ".SCB", ".indices", ".centroids", ".weight_zero_point")
_Q35_VISION_PREFIXES = ("visual.", "model.visual.", "vision_tower.", "model.vision_tower.",
                        "vision_adapter.", "model.vision_adapter.", "vision_projection.", "model.vision_projection.")
_Q35_CT_LEAF_FORMATS = frozenset({"nvfp4-pack-quantized", "float-quantized", "naive-quantized", "dense"})
_Q35_L0_RELS = frozenset({"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                          "linear_attn.out_proj", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
                          "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"})


def _is_vision_key(k: str) -> bool:
    return k.startswith(_Q35_VISION_PREFIXES) or ".visual." in k


def _bad_modelopt_algo(algo: str) -> bool:
    a = algo.strip().upper()
    if not a or a == "MIXED_PRECISION": return False
    if "MX" in a or any(tok in a for tok in ("INT", "AWQ", "GPTQ", "NF4", "SQ")): return True
    return not (a in ("NVFP4", "W4A16_NVFP4", "W4A8_NVFP4_FP8", "W8A16_FP8") or a.startswith("FP8"))


def _bad_ct_format(fmt: object, *, allow_mixed: bool = False) -> bool:
    if fmt is None: return False
    if not isinstance(fmt, str): return True
    f = fmt.strip().lower()
    if not f or (allow_mixed and f == "mixed-precision"): return False
    return ("mx" in f or "int" in f or f == "pack-quantized") or (f not in _Q35_CT_LEAF_FORMATS)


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
    tiktoken_fallback: bool = False
    ignore_merges_pre: str | None = None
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
        if index_path is not None:
            wm = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
            if isinstance(wm, dict) and wm:
                meta = {k: {} for k in wm}
                base = index_path.parent
                by_rel = {sp.relative_to(base).as_posix(): sp for sp in shards if sp.is_relative_to(base)}
                probe, seen = [], set()
                for k, v in wm.items():
                    if isinstance(k, str) and isinstance(v, str) and k.startswith(_PROBE_PREFIXES):
                        sp = by_rel.get(Path(v).as_posix())
                        if sp is not None and sp not in seen:
                            seen.add(sp); probe.append(sp)
                for sp in (probe or [shards[0]]):
                    for k, v in _read_st_header(sp).items():
                        if k != "__metadata__" and isinstance(v, dict):
                            meta[k] = v
                return meta, False
        return {k: v for sp in shards for k, v in _read_st_header(sp).items() if k != "__metadata__" and isinstance(v, dict)}, False
    wm = (json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}) if index_path else {}
    return ({k: {} for k in wm} if isinstance(wm, dict) else {}), True


def _check_qwen35_dense(root: Path, config: dict, text_cfg: dict, shards: tuple[Path, ...], index_path: Path | None) -> None:
    def _reject(detail: str) -> None:
        d = (detail[:160] + "...") if len(detail) > 160 else detail
        raise ValueError(f"{root}: qwen35 direct .safetensors supports BF16/F16/F32, FP8, or NVFP4 checkpoints ({d}; convert with tools/convert/convert.py)")

    qcs: list[dict] = []
    for src in ((config,) if text_cfg is config else (config, text_cfg)):
        if (qc_raw := src.get("quantization_config")) is not None:
            if not isinstance(qc_raw, dict): _reject("invalid quantization_config")
            qcs.append(qc_raw)
    hq_path, hq = root / "hf_quant_config.json", None
    try:
        if hq_path.is_file():
            if hq_path.stat().st_size > (4 << 20): raise ValueError("file exceeds 4 MiB")
            hq = json.loads(hq_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e: raise ValueError(f"{root}: invalid hf_quant_config.json ({e})") from None
    if hq is not None:
        if not isinstance(hq, dict): raise ValueError(f"{root}: invalid hf_quant_config.json (expected JSON object)")
        qcs.append(hq)
        if (hq_q := hq.get("quantization")) is not None:
            if not isinstance(hq_q, dict): raise ValueError(f"{root}: invalid hf_quant_config.json (expected quantization object)")
            qcs.append(hq_q)
    for qc in qcs:
        if qc.get("load_in_4bit") or qc.get("load_in_8bit"): _reject("bitsandbytes 4/8-bit quantization is unsupported")
        if (qm_raw := qc.get("quant_method")) is not None and not isinstance(qm_raw, str): _reject(f"invalid quant_method {qm_raw!r}")
        qm = (qm_raw or "").strip().lower()
        if qm and qm not in _Q35_ALLOWED_QMETHODS: _reject(f"unsupported quant_method {qm!r}")
        if isinstance(fmt := qc.get("fmt"), str) and "e5m2" in fmt.lower(): _reject(f"unsupported FP8 format {fmt!r}")
        if (qa_raw := qc.get("quant_algo")) is not None and (not isinstance(qa_raw, str) or _bad_modelopt_algo(qa_raw)):
            _reject(f"unsupported quant_algo {qa_raw!r}")
        if isinstance(ql := qc.get("quantized_layers"), dict):
            for lk, v in ql.items():
                if isinstance(lk, str) and _is_vision_key(lk): continue
                la_raw = v.get("quant_algo") if isinstance(v, dict) else v
                if la_raw is not None and (not isinstance(la_raw, str) or _bad_modelopt_algo(la_raw)):
                    _reject(f"unsupported quantized_layers algo {la_raw!r}")
        if qm == "compressed-tensors" or "config_groups" in qc:
            cgroups = qc.get("config_groups")
            if _bad_ct_format(qc.get("format"), allow_mixed=isinstance(cgroups, dict) and bool(cgroups)):
                _reject(f"unsupported compressed-tensors format {qc.get('format')!r}")
            if isinstance(cgroups, dict):
                for grp in cgroups.values():
                    if not isinstance(grp, dict): _reject(f"invalid compressed-tensors group {grp!r}")
                    tgts = grp.get("targets")
                    if isinstance(tgts, list) and tgts and all(isinstance(t, str) and not t.startswith("re:") and _is_vision_key(t) for t in tgts):
                        continue
                    if _bad_ct_format(grp.get("format"), allow_mixed=False):
                        _reject(f"unsupported compressed-tensors group format {grp.get('format')!r}")
                    if isinstance(w := grp.get("weights"), dict):
                        wt_raw, nb, gs, sd_raw = w.get("type"), w.get("num_bits"), w.get("group_size"), w.get("scale_dtype")
                        if wt_raw is not None and (not isinstance(wt_raw, str) or (wt_raw.strip().lower() and wt_raw.strip().lower() != "float")):
                            _reject(f"unsupported compressed-tensors weight type {wt_raw!r}")
                        if nb is not None and (isinstance(nb, bool) or nb not in (4, 8)): _reject(f"unsupported compressed-tensors num_bits {nb!r}")
                        if isinstance(gs, bool) or (nb == 4 and gs not in (None, 16)): _reject(f"unsupported compressed-tensors group_size {gs!r}")
                        if sd_raw is not None and not isinstance(sd_raw, str): _reject(f"invalid compressed-tensors scale_dtype {sd_raw!r}")
                        sd = (sd_raw or "").strip().lower()
                        if bool(w.get("is_mx")) or any(tok in sd for tok in ("e8m0", "mx", "uint", "u8", "int", "i8")) or (nb == 4 and sd and "e4m3" not in sd):
                            _reject("unsupported compressed-tensors MX/INT weight scale configuration")
    if not (shards or index_path is not None): return
    meta, mo = _load_tensor_meta(shards, index_path)
    if not meta: return
    for k in meta:
        if isinstance(k, str) and not _is_vision_key(k) and (k.endswith(_Q35_BAD_SUFFIXES) or ".quant_state." in k):
            _reject(f"unsupported quantized tensor '{k}'")
    pfx = "model.language_model." if any(isinstance(k, str) and k.startswith("model.language_model.") for k in meta) else "model."
    lpfx, has_lm_head = f"{pfx}layers.", ("lm_head.weight" in meta or "lm_head.weight_packed" in meta)
    bases, seen_b = [f"{pfx}embed_tokens", "lm_head"], {f"{pfx}embed_tokens", "lm_head"}
    for k in meta:
        if isinstance(k, str) and k.startswith(lpfx):
            b = k[:-7] if k.endswith(".weight") else (k[:-14] if k.endswith(".weight_packed") else "")
            if b and b not in seen_b:
                idx, sep, rel = b[len(lpfx):].partition(".")
                if sep and idx.isdigit() and rel in _Q35_L0_RELS: seen_b.add(b); bases.append(b)
    for b in bases:
        is_embed, has_packed = (b == f"{pfx}embed_tokens"), (f"{b}.weight_packed" in meta)
        strict = not b.startswith(lpfx) or b.startswith(f"{lpfx}0.")
        w = meta[f"{b}.weight"] if f"{b}.weight" in meta else meta.get(f"{b}.weight_packed")
        ws, ws_inv = meta.get(f"{b}.weight_scale"), meta.get(f"{b}.weight_scale_inv")
        ws2 = meta[f"{b}.weight_scale_2"] if f"{b}.weight_scale_2" in meta else meta.get(f"{b}.weight_global_scale")
        if w is None: continue
        if mo:
            if is_embed and (has_packed or (ws is not None and ws2 is not None)): _reject(f"quantized NVFP4 '{b}' is unsupported")
            if has_packed and (ws is None or ws2 is None): _reject(f"'{b}.weight_packed' is missing NVFP4 weight_scale/weight_scale_2")
            continue
        if not w or (dt := w.get("dtype")) in _Q35_FLOAT_DTYPES: continue
        if dt == "F8_E4M3":
            sc = ws if ws is not None else ws_inv
            if sc is None:
                if not (b.endswith((".linear_attn.in_proj_a", ".linear_attn.in_proj_b")) or (is_embed and has_lm_head)):
                    _reject(f"'{b}' F8_E4M3 weight is missing weight_scale/weight_scale_inv")
            elif (sc or strict) and sc.get("dtype") not in _Q35_FLOAT_DTYPES:
                _reject(f"'{b}' FP8 scale dtype {sc.get('dtype')!r} is unsupported")
        elif dt == "U8":
            if is_embed: _reject(f"quantized U8 '{b}' is unsupported")
            if ws is None or ws2 is None or ((ws or strict) and ws.get("dtype") != "F8_E4M3") or ((ws2 or strict) and ws2.get("dtype") not in _Q35_FLOAT_DTYPES):
                _reject(f"'{b}' U8 weight is not valid NVFP4 (requires F8_E4M3 weight_scale and float weight_scale_2/weight_global_scale)")
        else:
            _reject(f"'{b}' weight dtype {dt!r} is unsupported")


def _check_qwen35moe_experts(root: Path, shards: tuple[Path, ...], index_path: Path | None) -> None:
    meta, mo = _load_tensor_meta(shards, index_path)
    pfx = ("model.language_model."
           if ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in meta
               or "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed" in meta
               or "model.language_model.embed_tokens.weight" in meta)
           else "model.")
    msg = f"{root}: qwen35moe direct .safetensors requires 2D NVFP4 routed experts (convert BF16/other checkpoints with tools/convert/convert.py)"
    ep = f"{pfx}layers.0.mlp.experts."
    if (ep + "gate_up_proj") in meta or (ep + "gate_up_proj.weight") in meta:
        raise ValueError(msg)
    for r in ("gate_proj", "up_proj", "down_proj"):
        b = f"{ep}0.{r}"
        w = meta[f"{b}.weight"] if f"{b}.weight" in meta else meta.get(f"{b}.weight_packed")
        ws = meta.get(f"{b}.weight_scale")
        ws2 = meta[f"{b}.weight_scale_2"] if f"{b}.weight_scale_2" in meta else meta.get(f"{b}.weight_global_scale")
        if w is None or ws is None or ws2 is None:
            raise ValueError(msg)
        if not mo and not (w.get("dtype") == "U8" and ws.get("dtype") == "F8_E4M3" and ws2.get("dtype") in ("F32", "BF16", "F16")):
            raise ValueError(msg)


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


def _check_qwen4exp(root: Path, tc: dict, shards: tuple[Path, ...], index_path: Path | None) -> None:
    g = lambda k, d: int(tc[k]) if tc.get(k) is not None else d
    h, n_l, nh, kv, hd = g("hidden_size", 2048), g("num_hidden_layers", 40), g("num_attention_heads", 16), g("num_key_value_heads", 2), g("head_dim", 256)
    gv, gk, gkd, gvd, gc = g("linear_num_value_heads", 32), g("linear_num_key_heads", 16), g("linear_key_head_dim", 128), g("linear_value_head_dim", 128), g("linear_conv_kernel_dim", 4)
    ff, sff, ne, nu = g("moe_intermediate_size", 512), g("shared_expert_intermediate_size", g("moe_intermediate_size", 512)), g("num_experts", 512), g("num_experts_per_tok", 10)
    hc, lr, ih, ikv, idim, ir, ib = g("hc_count", 4), g("hc_lowrank", 320), g("indexer_n_heads", 4), g("indexer_kv_heads", 1), g("indexer_head_dim", 256), g("indexer_compress_ratio", 4), g("indexer_budget", 2048)
    ro = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else tc
    rdim = int(hd * float(ro.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))))
    gact = tc.get("output_gate_type") or tc.get("hidden_act") or "silu"
    if ((h, nh, gv, idim, ff, lr) not in _Q4_SHAPES or kv != 2 or hd != 256 or rdim != 64 or hc != 4 or gk != 16 or gkd != 128 or gvd != 128 or gc != 4 or
            ih != 4 or ikv != 1 or ir != 4 or n_l <= 0 or n_l % 4 != 0 or sff != ff or not (1 <= nu <= min(10, ne)) or ib <= 0 or ib % 4 != 0 or gact not in ("silu", "sigmoid")):
        raise ValueError(f"{root}: qwen4exp config violates shipping shape / kernel contract (convert with tools/convert/convert.py)")
    lt = tc.get("layer_types")
    if isinstance(lt, list) and (len(lt) != n_l or any((lt[l] in ("full_attention", "indexed_attention")) != ((l + 1) % 4 == 0) or lt[l] not in ("full_attention", "indexed_attention", "linear_attention") for l in range(n_l))):
        raise ValueError(f"{root}: qwen4exp layer_types must place QSA at every 4th layer")
    ple_ids = {i - 1 for i in (tc.get("ple_layer_ids") or ()) if isinstance(i, int) and not isinstance(i, bool)}
    meta, mo = _load_tensor_meta(shards, index_path) if (shards or index_path is not None) else ({}, False)
    pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in meta else "model."
    for l in range(n_l):
        if f"{pfx}layers.{l}.ple.key_proj.weight" in meta: ple_ids.add(l)
    if len(ple_ids) > 1 or (len(ple_ids) == 1 and next(iter(ple_ids)) != 1):
        raise ValueError(f"{root}: qwen4exp direct .safetensors supports at most 1 PLE layer (at layer 1)")
    if not (shards or index_path is not None):
        return
    ep = f"{pfx}layers.0.mlp.experts."
    msg = f"{root}: qwen4exp direct .safetensors requires pre-quantized NVFP4, NVFP4-CSF, or MXFP8 experts; convert raw BF16 with tools/convert/convert.py"
    if (ep + "gate_up_proj") in meta or (ep + "0.gate_proj.weight_scale_inv") in meta:
        raise ValueError(msg)
    all_fp4 = all_mx8 = True
    for r in ("gate_proj", "up_proj", "down_proj"):
        rp = f"{ep}0.{r}."
        w, ws, ws2 = meta.get(rp + "weight"), meta.get(rp + "weight_scale"), meta.get(rp + "weight_scale_2")
        cf, ce = meta.get(rp + "weight_scale.nvfp4_csf_fixed"), meta.get(rp + "weight_scale.nvfp4_csf_exceptions")
        if w is None or ((cf is not None) != (ce is not None)): raise ValueError(msg)
        all_fp4 &= ((cf is not None) or ws is not None) and ws2 is not None and (mo or w.get("dtype") == "U8")
        all_mx8 &= cf is None and ws is not None and ws2 is None and (mo or (w.get("dtype") == "F8_E4M3" and ws.get("dtype") in ("U8", "F8_E8M0")))
    if not (all_fp4 or (all_mx8 and h % 128 == 0 and ff % 128 == 0)):
        raise ValueError(msg)


def _detect_arch(config: dict) -> tuple[str, dict]:
    tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    for raw in (tc.get("model_type"), config.get("model_type")):
        if not isinstance(raw, str) or not (s := raw.strip().lower()): continue
        if s in ("qwen4", "qwen4_text"):
            raise ValueError(f"dense {raw!r} direct .safetensors is unsupported: convert to a .basalt pack with tools/convert/convert.py")
        for keys, arch in ((("qwen3_5_moe", "qwen3_5_moe_text"), "qwen35moe"), (("qwen3_5", "qwen3_5_text"), "qwen35"),
                           (("muse_glimmer", "muse_glimmer_text"), "museglimmer"), (("inkling2_loop", "inkling2_loop_text"), "inkling2"),
                           (("gemma4", "gemma4_unified", "gemma4_text", "gemma4_unified_text"), "gemma4"),
                           (("deepseek_v41", "deepseek_v41_text"), "deepseek41"),
                           (("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"), "qwen4exp")):
            if s in keys: return arch, tc
        raise ValueError(f"unsupported Hugging Face architecture {raw!r}: convert to a .basalt pack with tools/convert/convert.py")
    for a in (config.get("architectures") if isinstance(config.get("architectures"), list) else ()):
        if isinstance(a, str):
            low = a.lower().replace("_", "")
            if low.startswith("qwen35moe"): return "qwen35moe", tc
            if low.startswith("qwen35"): return "qwen35", tc
    raise ValueError("unsupported Hugging Face architecture in config.json: convert to a .basalt pack")


def tokenizer_path_for(root: Path, layout: HfLayout) -> Path | None:
    rels = ["tokenizer.json"]
    if layout.tiktoken_fallback: rels.append("tiktoken.model")
    if layout.compat_subdir_fallback: rels.append("tokenizer-compat/tokenizer.json")
    return next((cand for rel in rels if (cand := root / rel).is_file()), None)


def resolve_hf_layout(root: Path, config: dict) -> HfLayout:
    """Resolve and validate a direct HF .safetensors layout from `root` and parsed `config.json`."""
    arch, text_cfg = _detect_arch(config)
    shards, index_path = _discover_shards(root)
    if arch in ("qwen35", "qwen35moe"):
        if arch == "qwen35moe":
            if shards or index_path is not None:
                _check_qwen35moe_experts(root, shards, index_path)
        else:
            _check_qwen35_dense(root, config, text_cfg, shards, index_path)
        return HfLayout(arch=arch, pre="qwen35", text_config=text_cfg, shards=shards, index_path=index_path, allow_ignore_merges=False, compat_subdir_fallback=True)
    if arch == "museglimmer":
        if shards or index_path is not None: _check_museglimmer_nvfp4(root, config, shards, index_path)
        return HfLayout(arch="museglimmer", pre="museglimmer", text_config=text_cfg, shards=shards, index_path=index_path,
                        allow_ignore_merges=True, expected_split_regex=MUSEGLIMMER_SPLIT, compat_subdir_fallback=False)
    if arch == "inkling2":
        _check_inkling2(root, text_cfg)
        if shards:
            _read_st_header(shards[0])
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
    if arch == "qwen4exp":
        _check_qwen4exp(root, text_cfg, shards, index_path)
        q4_proto = "qwen4" if ((root / "encoding_qwen4.py").is_file() or (not (root / "tokenizer.json").is_file() and (root / "tiktoken.model").is_file())) else None
        return HfLayout(arch="qwen4exp", pre="qwen35", text_config=text_cfg, shards=shards, index_path=index_path,
                        chat_protocol=q4_proto, allow_ignore_merges=True, expected_split_regex=QWEN35_SPLIT,
                        angle_pipe_specials=True, compat_subdir_fallback=True, tiktoken_fallback=True, ignore_merges_pre="qwen4")
    raise ValueError(f"unsupported Hugging Face architecture {arch!r}; convert to a .basalt pack")
