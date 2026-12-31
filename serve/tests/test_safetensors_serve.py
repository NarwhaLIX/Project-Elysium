"""Direct Hugging Face .safetensors directory serving checks, config synthesis, and tokenizer round-trip."""
from __future__ import annotations

import errno
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine import modelfile
from serve.models import dialect_for
from serve.models.deepseek41 import DeepSeek41
from serve.models.gemma4 import Gemma4
from serve.models.hf_layouts import MUSEGLIMMER_SPLIT, QWEN35_SPLIT
from serve.models.inkling2 import Inkling2
from serve.models.museglimmer import MuseGlimmer
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.server import tokenizer_of
from serve.start_checks import model_file_problems


def _byte_alphabet() -> list[str]:
    out = [""] * 256
    nxt = 256
    for b in range(256):
        if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
            out[b] = chr(b)
        else:
            out[b] = chr(nxt)
            nxt += 1
    return out


def _make_tokenizer_json(*, ignore_merges: bool = False, model_type: str = "BPE") -> dict:
    alpha = _byte_alphabet()
    vocab = {alpha[b]: b for b in range(256)}
    merges: list = [
        "H e",
        ["l", "l"],
        "ll o",
        ["He", "llo"],
        "u s",
        ["e", "r"],
        "us er",
    ]
    nxt = 256
    for m in merges:
        a, b = m.split(" ") if isinstance(m, str) else m
        vocab[a + b] = nxt
        nxt += 1
    # Duplicate string collision: model.vocab holds "<think>" at 270 while added_tokens holds it at 280.
    vocab["<think>"] = 270
    added = [
        {"id": 280, "content": "<think>", "special": False},
        {"id": 281, "content": "</think>", "special": False},
        {"id": 282, "content": "<|im_start|>", "special": True},
        {"id": 283, "content": "<|im_end|>", "special": True},
        {"id": 284, "content": "<|endoftext|>", "special": False},
    ]
    return {
        "version": "1.0",
        "added_tokens": added,
        "model": {
            "type": model_type,
            "ignore_merges": ignore_merges,
            "vocab": vocab,
            "merges": merges,
        },
    }


def _q35moe_nvfp4_hdr(pfx: str = "model.language_model.", *, packed: bool = False, global_scale: bool = False, s2_dtype: str = "F32") -> dict:
    hdr: dict = {f"{pfx}embed_tokens.weight": {"dtype": "BF16", "shape": [290, 64], "data_offsets": [0, 0]}}
    wsuf = "weight_packed" if packed else "weight"
    s2suf = "weight_global_scale" if global_scale else "weight_scale_2"
    for r in ("gate_proj", "up_proj", "down_proj"):
        b = f"{pfx}layers.0.mlp.experts.0.{r}"
        hdr[f"{b}.{wsuf}"] = {"dtype": "U8", "shape": [16, 32], "data_offsets": [0, 0]}
        hdr[f"{b}.weight_scale"] = {"dtype": "F8_E4M3", "shape": [16, 4], "data_offsets": [0, 0]}
        hdr[f"{b}.{s2suf}"] = {"dtype": s2_dtype, "shape": [1], "data_offsets": [0, 0]}
    return hdr


def _pack_st_hdr(hdr: dict) -> bytes:
    raw = json.dumps(hdr).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_hf_dir(
    root: Path,
    *,
    config: dict | None = None,
    tokenizer: dict | None = None,
    compat_tokenizer: bool = False,
    shard: bool = True,
    shard_hdr: dict | None = None,
    index: bool = False,
    chat_template_file: str | None = None,
    tokenizer_config: dict | None = None,
    generation_config: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if tokenizer is not None:
        tdir = root / "tokenizer-compat" if compat_tokenizer else root
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    if shard:
        mt = (config or {}).get("model_type") if isinstance(config, dict) else None
        hdr = shard_hdr if shard_hdr is not None else (_q35moe_nvfp4_hdr() if mt in ("qwen3_5_moe", "qwen3_5_moe_text") else {})
        (root / "model-00001-of-00001.safetensors").write_bytes(_pack_st_hdr(hdr))
    if index:
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    if chat_template_file is not None:
        (root / "chat_template.jinja").write_text(chat_template_file, encoding="utf-8")
    if tokenizer_config is not None:
        (root / "tokenizer_config.json").write_text(json.dumps(tokenizer_config), encoding="utf-8")
    if generation_config is not None:
        (root / "generation_config.json").write_text(json.dumps(generation_config), encoding="utf-8")
    return root


MOE_VLM_CFG = {
    "model_type": "qwen3_5_moe",
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "text_config": {"model_type": "qwen3_5_moe_text", "vocab_size": 290},
}
DENSE_CFG = {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForCausalLM"], "vocab_size": 290}


class SafetensorsServeTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.dir = Path(self.td.name)
        patch = mock.patch.object(modelfile, "cache_root", lambda: self.dir / "cache")
        patch.start()
        self.addCleanup(patch.stop)
        self.engine_bin = self.dir / "bin" / "basalt"
        self.engine_bin.parent.mkdir()
        self.engine_bin.write_text("", encoding="utf-8")

    def _setting(self, model_path: Path, alias: str | None = None):
        return (SimpleNamespace(model=str(model_path), engine_bin=str(self.engine_bin),
                                mock_engine=False, config=None, alias=alias),)

    def test_start_checks_model_file_problems(self):
        ok_dir = _write_hf_dir(self.dir / "ok", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json())
        self.assertEqual(model_file_problems([self._setting(ok_dir)]), [])

        ok_compat = _write_hf_dir(self.dir / "compat", config=DENSE_CFG, tokenizer=_make_tokenizer_json(),
                                  compat_tokenizer=True, shard=True, index=False)
        self.assertEqual(model_file_problems([self._setting(ok_compat)]), [])

        empty = self.dir / "empty"
        empty.mkdir()
        probs = model_file_problems([self._setting(empty)])
        self.assertEqual(len(probs), 1)
        self.assertIn(f"{empty} is a directory", probs[0])
        self.assertIn("config.json", probs[0])

        no_cfg = _write_hf_dir(self.dir / "no_cfg", config=None, tokenizer=_make_tokenizer_json())
        self.assertEqual(len(model_file_problems([self._setting(no_cfg)])), 1)

        no_tok = _write_hf_dir(self.dir / "no_tok", config=MOE_VLM_CFG, tokenizer=None)
        probs = model_file_problems([self._setting(no_tok)])
        self.assertEqual(len(probs), 1)
        self.assertIn("tokenizer.json", probs[0])

        no_shards = _write_hf_dir(self.dir / "no_shards", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json(),
                                  shard=False, index=False)
        probs = model_file_problems([self._setting(no_shards)])
        self.assertEqual(len(probs), 1)
        self.assertIn("safetensors", probs[0])

    def test_model_config_qwen35moe_vlm_and_conversation_dir(self):
        d = _write_hf_dir(
            self.dir / "q35moe",
            config=MOE_VLM_CFG,
            tokenizer=_make_tokenizer_json(),
            generation_config={"temperature": 0.7, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.05},
            chat_template_file="{{ messages }}",
        )
        spec = modelfile.ModelSpec(str(d), alias="q36", engine_words=("--conversation-cache-disk-mib", "4096"))
        cfg = modelfile.model_config(spec, str(self.engine_bin))
        self.assertEqual(cfg["arch"], "qwen35moe")
        self.assertIsNone(cfg["chat_protocol"])
        self.assertEqual(cfg["model_name"], "q36")
        self.assertEqual(cfg["sampling"], {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.05})
        self.assertEqual(cfg["args"][:2], ["--model", str(d.resolve())])
        self.assertIn("--conversation-cache-dir", cfg["args"])
        conv_dir = cfg["args"][cfg["args"].index("--conversation-cache-dir") + 1]
        self.assertEqual(Path(conv_dir), Path(cfg["log"]).parent / "conversations")
        self.assertEqual(cfg["tokenizer"]["chat_template.jinja"], b"{{ messages }}")

        # Explicit --conversation-cache-dir is preserved
        spec2 = modelfile.ModelSpec(str(d), engine_words=("--conversation-cache-disk-mib", "4096",
                                                          "--conversation-cache-dir", "/custom"))
        args2 = modelfile.model_config(spec2, str(self.engine_bin))["args"]
        self.assertEqual(args2[args2.index("--conversation-cache-dir") + 1], "/custom")

    def test_model_config_qwen35_dense_and_chat_template_variants(self):
        # 1. list chat_template with default entry
        d1 = _write_hf_dir(
            self.dir / "dense_list",
            config=DENSE_CFG,
            tokenizer=_make_tokenizer_json(),
            tokenizer_config={"chat_template": [{"name": "rag", "template": "R"},
                                                {"name": "default", "template": "DEF_TPL"}]},
        )
        cfg1 = modelfile.model_config(modelfile.ModelSpec(str(d1)), str(self.engine_bin))
        self.assertEqual(cfg1["arch"], "qwen35")
        self.assertIsNone(cfg1["chat_protocol"])
        self.assertEqual(cfg1["tokenizer"]["chat_template.jinja"], b"DEF_TPL")
        self.assertIs(type(dialect_for(cfg1["arch"], "DEF_TPL", cfg1["chat_protocol"])), Qwen)

        # 2. chat_template: None -> cleanly omitted
        d2 = _write_hf_dir(self.dir / "dense_none", config=DENSE_CFG, tokenizer=_make_tokenizer_json(),
                           tokenizer_config={"chat_template": None})
        cfg2 = modelfile.model_config(modelfile.ModelSpec(str(d2)), str(self.engine_bin))
        self.assertNotIn("chat_template.jinja", cfg2["tokenizer"])

        # 3. missing tokenizer_config.json -> cleanly omitted
        d3 = _write_hf_dir(self.dir / "dense_missing", config=DENSE_CFG, tokenizer=_make_tokenizer_json())
        cfg3 = modelfile.model_config(modelfile.ModelSpec(str(d3)), str(self.engine_bin))
        self.assertNotIn("chat_template.jinja", cfg3["tokenizer"])
        self.assertNotEqual(cfg1["log"], cfg3["log"])

    def test_tokenizer_unique_keys_merges_and_server_round_trip(self):
        d = _write_hf_dir(self.dir / "tok_rt", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json())
        cfg = modelfile.model_config(modelfile.ModelSpec(str(d)), str(self.engine_bin))
        files = cfg["tokenizer"]
        self.assertEqual(files["tokenizer.json"], b'{"pre": "qwen35"}')
        self.assertFalse(files["merges.txt"].endswith(b"\n"))
        vocab = json.loads(files["vocab.json"].decode("utf-8"))
        types = json.loads(files["token_type.json"].decode("utf-8"))
        self.assertEqual(len(vocab), 290)
        self.assertEqual(len(types), 290)
        self.assertEqual(vocab["[DUP270]"], 270)
        self.assertEqual(types[270], 5)
        self.assertEqual(vocab["<think>"], 280)
        self.assertEqual(types[280], 4)
        self.assertEqual(vocab["<|im_start|>"], 282)
        self.assertEqual(types[282], 3)
        self.assertEqual(vocab["<|endoftext|>"], 284)
        self.assertEqual(types[284], 3)
        self.assertEqual(vocab["[PAD289]"], 289)
        self.assertEqual(types[289], 5)

        # End-to-end round-trip through serve.server.tokenizer_of (requires tools/ on sys.path)
        tok = tokenizer_of(files)
        text = "<|im_start|>user\nHello<|im_end|>"
        ids = tok.encode(text, parse_special=True)
        self.assertEqual(ids[0], 282)
        self.assertEqual(ids[-1], 283)
        self.assertEqual(len(ids), 5)  # <|im_start|>, merged 'user', '\n', merged 'Hello', <|im_end|>
        self.assertEqual(tok.decode(ids), text)

    def test_rejections_arch_vision_ignore_merges_and_cache_perms(self):
        bad_arch = _write_hf_dir(self.dir / "llama", config={"model_type": "llama", "vocab_size": 290},
                                 tokenizer=_make_tokenizer_json())
        with self.assertRaisesRegex(ValueError, r"\.basalt"):
            modelfile.model_config(modelfile.ModelSpec(str(bad_arch)), str(self.engine_bin))

        good = _write_hf_dir(self.dir / "good", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json())
        for vmode in (True, "dynamic", "cpu"):
            with self.subTest(vision=vmode), self.assertRaisesRegex(ValueError, "text-only"):
                modelfile.model_config(modelfile.ModelSpec(str(good), vision=vmode), str(self.engine_bin))

        ign = _write_hf_dir(self.dir / "ign", config=MOE_VLM_CFG,
                            tokenizer=_make_tokenizer_json(ignore_merges=True))
        with self.assertRaisesRegex(ValueError, "ignore_merges"):
            modelfile.model_config(modelfile.ModelSpec(str(ign)), str(self.engine_bin))

        exc = PermissionError(errno.EACCES, "Permission denied")
        with mock.patch.object(Path, "mkdir", side_effect=exc), self.assertRaises(PermissionError) as err:
            modelfile.model_config(modelfile.ModelSpec(str(good)), str(self.engine_bin))
        self.assertIn("engine.log", str(err.exception))

    def test_museglimmer_nvfp4_positive_and_bf16_vision_rejections(self):
        import struct
        prefix = "model.language_model."
        l0_bases = [
            f"{prefix}embed_tokens", "lm_head",
            f"{prefix}layers.0.self_attn.q_proj", f"{prefix}layers.0.self_attn.gate_proj",
            f"{prefix}layers.0.self_attn.k_proj", f"{prefix}layers.0.self_attn.v_proj",
            f"{prefix}layers.0.self_attn.o_proj",
            f"{prefix}layers.0.mlp.gate_proj", f"{prefix}layers.0.mlp.up_proj", f"{prefix}layers.0.mlp.down_proj",
        ]
        nvfp4_hdr = {}
        for b in l0_bases:
            nvfp4_hdr[f"{b}.weight"] = {"dtype": "U8", "shape": [2, 2], "data_offsets": [0, 4]}
            nvfp4_hdr[f"{b}.weight_scale"] = {"dtype": "F8_E4M3", "shape": [2, 1], "data_offsets": [0, 2]}
            nvfp4_hdr[f"{b}.weight_scale_2"] = {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}
        nvfp4_hb = json.dumps(nvfp4_hdr, separators=(",", ":")).encode("utf-8")
        nvfp4_shard = struct.pack("<Q", len(nvfp4_hb)) + nvfp4_hb + b"\x00" * 4

        mg_tok = _make_tokenizer_json(ignore_merges=True)
        mg_tok["pre_tokenizer"] = {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": MUSEGLIMMER_SPLIT}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        }
        mg_cfg = {
            "model_type": "muse_glimmer",
            "image_token_id": 285,
            "text_config": {"model_type": "muse_glimmer_text", "vocab_size": 290},
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
        }
        mg_ok = _write_hf_dir(self.dir / "mg_ok", config=mg_cfg, tokenizer=mg_tok, shard=False,
                              chat_template_file="{{ messages }}")
        (mg_ok / "model-00001-of-00001.safetensors").write_bytes(nvfp4_shard)
        self.assertEqual(model_file_problems([self._setting(mg_ok)]), [])
        cfg = modelfile.model_config(modelfile.ModelSpec(str(mg_ok)), str(self.engine_bin))
        self.assertEqual(cfg["arch"], "museglimmer")
        self.assertEqual(cfg["tokenizer"]["tokenizer.json"], b'{"pre": "museglimmer"}')
        self.assertIs(type(dialect_for(cfg["arch"], "{{ messages }}", cfg["chat_protocol"])), MuseGlimmer)
        self.assertNotIn("vision", cfg)
        for vmode in (True, "dynamic", "cpu"):
            with self.subTest(vision=vmode), self.assertRaisesRegex(ValueError, "text-only"):
                modelfile.model_config(modelfile.ModelSpec(str(mg_ok), vision=vmode), str(self.engine_bin))

        # Raw BF16 muse_glimmer must be rejected both at preflight (start_checks) and model_config!
        bf16_cfg = {"model_type": "muse_glimmer", "text_config": {"model_type": "muse_glimmer_text", "vocab_size": 290}}
        mg_bf16 = _write_hf_dir(self.dir / "mg_bf16", config=bf16_cfg, tokenizer=mg_tok, shard=True)
        probs = model_file_problems([self._setting(mg_bf16)])
        self.assertEqual(len(probs), 1)
        self.assertIn("convert.py", probs[0])
        with self.assertRaisesRegex(ValueError, r"convert\.py"):
            modelfile.model_config(modelfile.ModelSpec(str(mg_bf16)), str(self.engine_bin))

        # ModelOpt config header but BF16 weights on disk -> also rejected by Option-C header check!
        bf16_hdr = {f"{prefix}layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}
        bf16_hb = json.dumps(bf16_hdr, separators=(",", ":")).encode("utf-8")
        mg_fake = _write_hf_dir(self.dir / "mg_fake", config=mg_cfg, tokenizer=mg_tok, shard=False)
        (mg_fake / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(bf16_hb)) + bf16_hb + b"\x00" * 8)
        probs2 = model_file_problems([self._setting(mg_fake)])
        self.assertEqual(len(probs2), 1)
        self.assertIn("convert.py", probs2[0])

    def test_inkling2_direct_hf_and_rejections(self):
        ik_tok = _make_tokenizer_json(ignore_merges=True)
        ik_tok["pre_tokenizer"] = {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": MUSEGLIMMER_SPLIT}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        }
        ik_cfg = {
            "model_type": "inkling2_loop",
            "text_config": {"model_type": "inkling2_loop_text", "num_hidden_layers": 1, "vocab_size": 300, "unpadded_vocab_size": 286},
        }
        ik_ok = _write_hf_dir(self.dir / "ik_ok", config=ik_cfg, tokenizer=ik_tok, chat_template_file="{{ messages }}")
        (ik_ok / "hf_quant_config.json").write_text(json.dumps({
            "model": {"parameter_groups": [{
                "weight_transform": "nvfp4_nearest", "weight_scale_format": "amax_denominator",
                "tensors": ["model.llm.layers.0.mlp.experts.w13_weight", "model.llm.layers.0.mlp.experts.w2_weight"],
            }]}
        }), encoding="utf-8")
        self.assertEqual(model_file_problems([self._setting(ik_ok)]), [])
        cfg = modelfile.model_config(modelfile.ModelSpec(str(ik_ok)), str(self.engine_bin))
        self.assertEqual(cfg["arch"], "inkling2")
        self.assertEqual(cfg["tokenizer"]["tokenizer.json"], b'{"pre": "inkling2"}')
        self.assertEqual(len(json.loads(cfg["tokenizer"]["vocab.json"])), 286)
        self.assertIs(type(dialect_for(cfg["arch"], "{{ messages }}", cfg["chat_protocol"])), Inkling2)
        with self.assertRaisesRegex(ValueError, "text-only"):
            modelfile.model_config(modelfile.ModelSpec(str(ik_ok), vision=True), str(self.engine_bin))

        ik_no_q = _write_hf_dir(self.dir / "ik_no_q", config=ik_cfg, tokenizer=ik_tok)
        self.assertIn("hf_quant_config.json", model_file_problems([self._setting(ik_no_q)])[0])

    def test_gemma4_option_c_sentencepiece_and_rejections(self):
        import struct

        def pack_shard(hdr: dict) -> bytes:
            hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            return struct.pack("<Q", len(hb)) + hb + b"\x00" * 8

        sp_vocab = {f"<0x{b:02X}>": b for b in range(256)}
        sp_vocab.update({"\u2581": 256, "\u2581h": 257, "i": 258, "\u2581hi": 259, "\u2581w": 260,
                         "o": 261, "r": 262, "l": 263, "d": 264, "h": 265, "\u00e9": 266})
        sp_tok = {
            "version": "1.0",
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
            "added_tokens": [
                {"id": 280, "content": "<eos>", "special": True},
                {"id": 281, "content": "<turn|>", "special": True},
                {"id": 282, "content": '<|"|>', "special": False},
                {"id": 283, "content": "<|tool_call>", "special": False},
                {"id": 284, "content": "<|image|>", "special": False},
                {"id": 285, "content": "<|video|>", "special": False},
            ],
            "model": {"type": "BPE", "byte_fallback": True, "vocab": sp_vocab, "merges": [["\u2581", "h"], ["\u2581h", "i"]]},
        }
        # MoE Option-C fixture (FP8 attn/MLP + 3D NVFP4 experts)
        p = "model.language_model."
        hdr = {f"{p}embed_tokens.weight": {"dtype": "BF16", "shape": [32, 128], "data_offsets": [0, 8]}}
        for nm in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                   "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            hdr[f"{p}layers.0.{nm}.weight"] = {"dtype": "F8_E4M3", "shape": [128, 128], "data_offsets": [0, 8]}
            hdr[f"{p}layers.0.{nm}.weight_scale"] = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
        hdr[f"{p}layers.0.experts.gate_up_proj"] = {"dtype": "U8", "shape": [2, 128, 64], "data_offsets": [0, 8]}
        hdr[f"{p}layers.0.experts.gate_up_proj_scale"] = {"dtype": "F8_E4M3", "shape": [2, 128, 8], "data_offsets": [0, 8]}
        hdr[f"{p}layers.0.experts.gate_up_proj_scale_2"] = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
        hdr[f"{p}layers.0.experts.down_proj"] = {"dtype": "U8", "shape": [2, 128, 32], "data_offsets": [0, 8]}
        hdr[f"{p}layers.0.experts.down_proj_scale"] = {"dtype": "F8_E4M3", "shape": [2, 128, 4], "data_offsets": [0, 8]}
        hdr[f"{p}layers.0.experts.down_proj_scale_2"] = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
        hdr[f"{p}layers.0.router.per_expert_scale"] = {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}

        g4_moe_cfg = {
            "model_type": "gemma4_unified",
            "text_config": {"model_type": "gemma4_unified_text", "vocab_size": 300, "enable_moe_block": True,
                            "tie_word_embeddings": True},
        }
        g4_ok = _write_hf_dir(self.dir / "g4_ok", config=g4_moe_cfg, tokenizer=sp_tok, shard=False,
                              chat_template_file="{{ messages }}")
        (g4_ok / "model-00001-of-00001.safetensors").write_bytes(pack_shard(hdr))
        self.assertEqual(model_file_problems([self._setting(g4_ok)]), [])
        cfg = modelfile.model_config(modelfile.ModelSpec(str(g4_ok)), str(self.engine_bin))
        self.assertEqual(cfg["arch"], "gemma4")
        self.assertEqual(cfg["tokenizer"]["tokenizer.json"], b'{"pre": "gemma4"}')
        self.assertIs(type(dialect_for(cfg["arch"], "{{ messages }}", cfg["chat_protocol"])), Gemma4)
        types = json.loads(cfg["tokenizer"]["token_type.json"].decode("utf-8"))
        self.assertEqual(types[0x0A], 6)
        self.assertEqual(types[280], 3)
        self.assertEqual(types[281], 3)
        for tid in (282, 283, 284, 285):
            self.assertEqual(types[tid], 4)
        tok = tokenizer_of(cfg["tokenizer"])
        ids = tok.encode('<turn|> hi\n\u00e9<|"|><eos>', parse_special=True)
        self.assertEqual(ids[0], 281)
        self.assertIn(259, ids)   # merged " hi"
        self.assertIn(0x0A, ids)  # <0x0A> byte token
        self.assertIn(282, ids)   # non-special <|"|> preserved
        self.assertEqual(ids[-1], 280)
        self.assertEqual(tok.decode(ids), '<turn|> hi\n\u00e9<|"|><eos>')
        with self.assertRaisesRegex(ValueError, "text-only"):
            modelfile.model_config(modelfile.ModelSpec(str(g4_ok), vision="dynamic"), str(self.engine_bin))

        # Raw BF16 gemma4 rejected at both start_checks and model_config
        bf_hdr = {f"{p}layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [128, 128], "data_offsets": [0, 8]}}
        g4_bf = _write_hf_dir(self.dir / "g4_bf", config=g4_moe_cfg, tokenizer=sp_tok, shard=False)
        (g4_bf / "model-00001-of-00001.safetensors").write_bytes(pack_shard(bf_hdr))
        self.assertIn("convert.py", model_file_problems([self._setting(g4_bf)])[0])
        with self.assertRaisesRegex(ValueError, r"convert\.py"):
            modelfile.model_config(modelfile.ModelSpec(str(g4_bf)), str(self.engine_bin))

    def test_deepseek41_direct_hf_fullwidth_specials_and_rejections(self):
        import struct

        def pack_shard(hdr: dict) -> bytes:
            hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            return struct.pack("<Q", len(hb)) + hb + b"\x00" * 8

        ds_tok = _make_tokenizer_json()
        ds_tok["decoder"] = {"type": "ByteLevel"}
        ds_tok["added_tokens"] = [
            {"id": 280, "content": "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "special": True},
            {"id": 281, "content": "<\uff5cend\u2581of\u2581sentence\uff5c>", "special": True},
            {"id": 282, "content": "<\uff5cUser\uff5c>", "special": False},
            {"id": 283, "content": "<think>", "special": False},
        ]
        ds_cfg = {
            "model_type": "deepseek_v41",
            "text_config": {"vocab_size": 290, "scoring_func": "sqrtsoftplus", "hidden_act": "silu"},
        }
        hdr = {
            "embed.weight": {"dtype": "BF16", "shape": [290, 128], "data_offsets": [0, 8]},
            "head.weight": {"dtype": "BF16", "shape": [290, 128], "data_offsets": [0, 8]},
            "layers.0.ffn.experts.0.w1.weight": {"dtype": "I8", "shape": [128, 64], "data_offsets": [0, 8]},
            "layers.0.ffn.experts.0.w1.scale": {"dtype": "F8_E8M0", "shape": [128, 4], "data_offsets": [0, 8]},
        }
        ds_ok = _write_hf_dir(self.dir / "ds_ok", config=ds_cfg, tokenizer=ds_tok, shard=False)
        (ds_ok / "model-00001-of-00001.safetensors").write_bytes(pack_shard(hdr))
        self.assertEqual(model_file_problems([self._setting(ds_ok)]), [])
        cfg = modelfile.model_config(modelfile.ModelSpec(str(ds_ok)), str(self.engine_bin))
        self.assertEqual(cfg["arch"], "deepseek41")
        self.assertEqual(cfg["tokenizer"]["tokenizer.json"], b'{"pre": "joyai-llm"}')
        self.assertIs(type(dialect_for(cfg["arch"], "", cfg["chat_protocol"])), DeepSeek41)
        types = json.loads(cfg["tokenizer"]["token_type.json"].decode("utf-8"))
        self.assertEqual((types[280], types[281], types[282], types[283]), (3, 3, 3, 4))
        with self.assertRaisesRegex(ValueError, "text-only"):
            modelfile.model_config(modelfile.ModelSpec(str(ds_ok), vision=True), str(self.engine_bin))

        bad_hdr = {"embed.weight": {"dtype": "BF16", "shape": [290, 128], "data_offsets": [0, 8]},
                   "head.weight": {"dtype": "BF16", "shape": [290, 128], "data_offsets": [0, 8]},
                   "layers.0.ffn.experts.0.w1.weight": {"dtype": "BF16", "shape": [128, 128], "data_offsets": [0, 8]}}
        ds_bad = _write_hf_dir(self.dir / "ds_bad", config=ds_cfg, tokenizer=ds_tok, shard=False)
        (ds_bad / "model-00001-of-00001.safetensors").write_bytes(pack_shard(bad_hdr))
        self.assertIn("convert.py", model_file_problems([self._setting(ds_bad)])[0])
        with self.assertRaisesRegex(ValueError, r"convert\.py"):
            modelfile.model_config(modelfile.ModelSpec(str(ds_bad)), str(self.engine_bin))

    def test_qwen4exp_nvfp4_csf_mxfp8_tiktoken_and_rejections(self):
        import base64
        import struct

        def pack_shard(hdr: dict) -> bytes:
            hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            return struct.pack("<Q", len(hb)) + hb + b"\x00" * 16

        def q4_cfg(shape: str = "a3b", **extra) -> dict:
            base = {
                "model_type": "qwen4_moe_text", "num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 256,
                "vocab_size": 290, "num_experts": 4, "num_experts_per_tok": 2, "hc_count": 4,
                "linear_num_key_heads": 16, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_compress_ratio": 4, "indexer_budget": 2048,
                "rope_parameters": {"rope_theta": 1e6, "partial_rotary_factor": 0.25}, "ple_layer_ids": [2],
            }
            if shape == "flash":
                base.update(hidden_size=2560, num_attention_heads=24, linear_num_value_heads=48,
                            indexer_head_dim=128, moe_intermediate_size=640, shared_expert_intermediate_size=640, hc_lowrank=320)
            else:
                base.update(hidden_size=2048, num_attention_heads=16, linear_num_value_heads=32,
                            indexer_head_dim=128, moe_intermediate_size=512, shared_expert_intermediate_size=512, hc_lowrank=256)
            base.update(extra)
            return {"model_type": "qwen4_moe", "text_config": base}

        def exp_hdr(kind: str) -> dict:
            p = "model.language_model."
            h = {f"{p}embed_tokens.weight": {"dtype": "BF16", "shape": [290, 2048], "data_offsets": [0, 8]}}
            for r in ("gate_proj", "up_proj", "down_proj"):
                rp = f"{p}layers.0.mlp.experts.0.{r}."
                if kind == "nvfp4":
                    h[rp + "weight"] = {"dtype": "U8", "shape": [16, 8], "data_offsets": [0, 8]}
                    h[rp + "weight_scale"] = {"dtype": "F8_E4M3", "shape": [16, 1], "data_offsets": [0, 8]}
                    h[rp + "weight_scale_2"] = {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}
                elif kind == "csf":
                    h[rp + "weight"] = {"dtype": "U8", "shape": [16, 8], "data_offsets": [0, 8]}
                    h[rp + "weight_scale.nvfp4_csf_fixed"] = {"dtype": "U8", "shape": [1, 24], "data_offsets": [0, 8]}
                    h[rp + "weight_scale.nvfp4_csf_exceptions"] = {"dtype": "U32", "shape": [0], "data_offsets": [0, 0]}
                    h[rp + "weight_scale_2"] = {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}
                elif kind == "mxfp8":
                    h[rp + "weight"] = {"dtype": "F8_E4M3", "shape": [16, 32], "data_offsets": [0, 8]}
                    h[rp + "weight_scale"] = {"dtype": "F8_E8M0", "shape": [16, 1], "data_offsets": [0, 8]}
                else:
                    h[rp + "weight"] = {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 8]}
            return h

        q4_tok = _make_tokenizer_json(ignore_merges=True)
        q4_tok["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN35_SPLIT}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        ]}

        # 1. NVFP4 with ignore_merges=True and NO encoding_qwen4.py -> chat_protocol="qwen4" via PROTOCOL_PRETOKENIZERS
        d_nv = _write_hf_dir(self.dir / "q4_nv", config=q4_cfg("a3b"), tokenizer=q4_tok, shard=False)
        (d_nv / "model-00001-of-00001.safetensors").write_bytes(pack_shard(exp_hdr("nvfp4")))
        self.assertEqual(model_file_problems([self._setting(d_nv)]), [])
        cfg_nv = modelfile.model_config(modelfile.ModelSpec(str(d_nv)), str(self.engine_bin))
        self.assertEqual(cfg_nv["arch"], "qwen4exp")
        self.assertEqual(cfg_nv["tokenizer"]["tokenizer.json"], b'{"pre": "qwen4"}')
        self.assertEqual(cfg_nv["chat_protocol"], "qwen4")
        self.assertIs(type(dialect_for(cfg_nv["arch"], "", cfg_nv["chat_protocol"])), Qwen4)
        for vmode in (True, "dynamic", "cpu"):
            with self.subTest(vision=vmode), self.assertRaisesRegex(ValueError, "text-only"):
                modelfile.model_config(modelfile.ModelSpec(str(d_nv), vision=vmode), str(self.engine_bin))

        # 2. FP4-Local CSF under tensors/ + tiktoken.model with inverted rank (split part ranks ABOVE merged entry!)
        d_csf = _write_hf_dir(self.dir / "q4_csf", config=q4_cfg("flash", vocab_size=266), tokenizer=None, shard=False)
        (d_csf / "tensors").mkdir()
        sh_bytes = pack_shard(exp_hdr("csf"))
        (d_csf / "tensors" / "model-00001-of-00001.safetensors").write_bytes(sh_bytes)
        (d_csf / "tensors" / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {k: "model-00001-of-00001.safetensors" for k in exp_hdr("csf")}
        }), encoding="utf-8")
        # Rank 256="abc", rank 257="ab" (part ranks ABOVE merged token!), rank 258="bc"
        entries = [(bytes([b]), b) for b in range(256)] + [(b"abc", 256), (b"ab", 257), (b"bc", 258)]
        (d_csf / "tiktoken.model").write_bytes(b"".join(base64.b64encode(t) + f" {r}\n".encode() for t, r in entries))
        (d_csf / "tokenizer_config.json").write_text(json.dumps({
            "pretokenize_regex": QWEN35_SPLIT,
            "added_tokens_decoder": {"259": {"content": "<|im_start|>"}, "260": {"content": "<|im_end|>"}},
        }), encoding="utf-8")
        self.assertEqual(model_file_problems([self._setting(d_csf)]), [])
        cfg_csf = modelfile.model_config(modelfile.ModelSpec(str(d_csf)), str(self.engine_bin))
        self.assertEqual(cfg_csf["arch"], "qwen4exp")
        self.assertEqual(cfg_csf["chat_protocol"], "qwen4")
        self.assertEqual(cfg_csf["tokenizer"]["tokenizer.json"], b'{"pre": "qwen4"}')
        merges = cfg_csf["tokenizer"]["merges.txt"].decode("utf-8").splitlines()
        self.assertIn("a bc", merges)
        self.assertIn("ab c", merges)
        vocab = json.loads(cfg_csf["tokenizer"]["vocab.json"].decode("utf-8"))
        types = json.loads(cfg_csf["tokenizer"]["token_type.json"].decode("utf-8"))
        self.assertEqual(vocab["<|reserved_token_261|>"], 261)
        self.assertEqual(set(types[259:]), {3})

        # 3. MXFP8 + distinct _hf_cache_dir() for tensors/ shard layout vs root shard layout
        d_mx = _write_hf_dir(self.dir / "q4_mx", config=q4_cfg("a3b"), tokenizer=q4_tok, shard=False)
        (d_mx / "model-00001-of-00001.safetensors").write_bytes(pack_shard(exp_hdr("mxfp8")))
        self.assertEqual(model_file_problems([self._setting(d_mx)]), [])
        cfg_mx = modelfile.model_config(modelfile.ModelSpec(str(d_mx)), str(self.engine_bin))
        from serve.engine.safetensors_dir import _hf_cache_dir
        (d_mx / "tensors").mkdir()
        (d_mx / "tensors" / "model-00001-of-00001.safetensors").write_bytes(pack_shard(exp_hdr("mxfp8")))
        c_root = _hf_cache_dir(d_mx, b"{}", (d_mx / "model-00001-of-00001.safetensors",))
        c_tens = _hf_cache_dir(d_mx, b"{}", (d_mx / "tensors" / "model-00001-of-00001.safetensors",))
        self.assertNotEqual(c_root, c_tens)
        self.assertNotEqual(cfg_csf["log"], cfg_mx["log"])

        # 4. Rejections: raw BF16 experts, dense qwen4, >1 PLE layer, non-shipping shape
        d_bf = _write_hf_dir(self.dir / "q4_bf", config=q4_cfg("a3b"), tokenizer=q4_tok, shard=False)
        (d_bf / "model-00001-of-00001.safetensors").write_bytes(pack_shard(exp_hdr("bf16")))
        self.assertIn("convert.py", model_file_problems([self._setting(d_bf)])[0])
        with self.assertRaisesRegex(ValueError, r"convert\.py"):
            modelfile.model_config(modelfile.ModelSpec(str(d_bf)), str(self.engine_bin))

        d_dense = _write_hf_dir(self.dir / "q4_dense", config={"model_type": "qwen4", "vocab_size": 290}, tokenizer=q4_tok)
        self.assertIn("dense", model_file_problems([self._setting(d_dense)])[0])

        d_2ple = _write_hf_dir(self.dir / "q4_2ple", config=q4_cfg("a3b", ple_layer_ids=[2, 3]), tokenizer=q4_tok, shard=False)
        (d_2ple / "model-00001-of-00001.safetensors").write_bytes(pack_shard(exp_hdr("nvfp4")))
        self.assertIn("PLE", model_file_problems([self._setting(d_2ple)])[0])

        d_badshape = _write_hf_dir(self.dir / "q4_badshape", config=q4_cfg("a3b", hidden_size=256), tokenizer=q4_tok, shard=False)
        (d_badshape / "model-00001-of-00001.safetensors").write_bytes(pack_shard(exp_hdr("nvfp4")))
        self.assertIn("shipping shape", model_file_problems([self._setting(d_badshape)])[0])

    def test_safetensors_file_rejection_and_qwen35moe_preflight(self):
        # 1. Individual .safetensors file rejected consistently by start_checks and modelfile naming parent dir
        ok_dir = _write_hf_dir(self.dir / "q35m_ok", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json())
        shard_path = ok_dir / "model-00001-of-00001.safetensors"
        probs = model_file_problems([self._setting(shard_path)])
        self.assertEqual(len(probs), 1)
        self.assertIn(str(ok_dir), probs[0])
        self.assertIn("not an individual .safetensors file", probs[0])
        with self.assertRaisesRegex(ValueError, "not an individual \\.safetensors file") as cm:
            modelfile.model_config(modelfile.ModelSpec(str(shard_path)), str(self.engine_bin))
        self.assertIn(str(ok_dir), str(cm.exception))

        # 2. Raw BF16 qwen35moe and fused-3D gate_up_proj qwen35moe both rejected with convert.py hint
        bf16_hdr = {
            "model.language_model.embed_tokens.weight": {"dtype": "BF16", "shape": [290, 64], "data_offsets": [0, 0]},
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "BF16", "shape": [16, 64], "data_offsets": [0, 0]},
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"dtype": "BF16", "shape": [16, 64], "data_offsets": [0, 0]},
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight": {"dtype": "BF16", "shape": [64, 16], "data_offsets": [0, 0]},
        }
        d_bf16 = _write_hf_dir(self.dir / "q35m_bf16", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json(), shard_hdr=bf16_hdr)
        self.assertIn("tools/convert/convert.py", model_file_problems([self._setting(d_bf16)])[0])
        with self.assertRaisesRegex(ValueError, r"tools/convert/convert\.py"):
            modelfile.model_config(modelfile.ModelSpec(str(d_bf16)), str(self.engine_bin))

        fused3d_hdr = {
            "model.language_model.embed_tokens.weight": {"dtype": "BF16", "shape": [290, 64], "data_offsets": [0, 0]},
            "model.language_model.layers.0.mlp.experts.gate_up_proj": {"dtype": "U8", "shape": [8, 32, 32], "data_offsets": [0, 0]},
            "model.language_model.layers.0.mlp.experts.down_proj": {"dtype": "U8", "shape": [8, 64, 16], "data_offsets": [0, 0]},
        }
        d_3d = _write_hf_dir(self.dir / "q35m_3d", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json(), shard_hdr=fused3d_hdr)
        self.assertIn("tools/convert/convert.py", model_file_problems([self._setting(d_3d)])[0])

        # 3. Valid 2D NVFP4-split qwen35moe (weight_packed + weight_global_scale F16, and metadata-only index) passes
        d_packed = _write_hf_dir(
            self.dir / "q35m_packed", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json(),
            shard_hdr=_q35moe_nvfp4_hdr("model.", packed=True, global_scale=True, s2_dtype="F16"),
        )
        self.assertEqual(model_file_problems([self._setting(d_packed)]), [])

        d_meta = _write_hf_dir(self.dir / "q35m_meta", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json(), shard=False)
        wm = {k: "model-00001-of-00001.safetensors" for k in _q35moe_nvfp4_hdr()}
        (d_meta / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")
        probs_meta = model_file_problems([self._setting(d_meta)])
        self.assertEqual(len(probs_meta), 1)
        self.assertIn("metadata only", probs_meta[0])

    def test_modelfile_truncated_corrupt_hf_and_30_shard_indexed_probe(self):
        td = str(Path(__file__).resolve().parents[2] / "tools")
        if td not in sys.path: sys.path.insert(0, td)
        from model_file import HEADER, MAGIC, ModelFile
        from serve.engine.safetensors_dir import safetensors_dir_problem
        from serve.models import hf_layouts

        for name, data in (("z.basalt", b""), ("s.basalt", b"BASALTMF" + b"\x00" * 24),
                           ("t.basalt", HEADER.pack(MAGIC, 2, 5, 64, 0, 0, b"\0" * 6, b"\0" * 32))):
            p = self.dir / name; p.write_bytes(data)
            with self.assertRaises(ValueError, msg=name): ModelFile(str(p))

        d_corrupt = _write_hf_dir(self.dir / "dense_bad_st", config=DENSE_CFG, tokenizer=_make_tokenizer_json())
        (d_corrupt / "model-00001-of-00001.safetensors").write_bytes(b"\x01\x02")
        self.assertIsNotNone(safetensors_dir_problem(str(d_corrupt)))

        d_badtok = _write_hf_dir(self.dir / "dense_bad_tok", config=DENSE_CFG, tokenizer=_make_tokenizer_json())
        (d_badtok / "tokenizer.json").write_text("{not valid", encoding="utf-8")
        self.assertIn("invalid tokenizer.json", safetensors_dir_problem(str(d_badtok)) or "")
        (d_badtok / "tokenizer.json").write_bytes(b"NOT_JSON" + b" " * (300 << 10))
        self.assertIn("invalid tokenizer.json", safetensors_dir_problem(str(d_badtok)) or "")

        d30 = _write_hf_dir(self.dir / "q35m_30", config=MOE_VLM_CFG, tokenizer=_make_tokenizer_json(), shard=False)
        l0_hdr, wm = _q35moe_nvfp4_hdr(), {}
        for i in range(1, 31):
            sname = f"model-{i:05d}-of-00030.safetensors"
            shdr = l0_hdr if i == 1 else {f"model.language_model.layers.{i}.mlp.gate.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 0]}}
            (d30 / sname).write_bytes(_pack_st_hdr(shdr))
            for k in shdr: wm[k] = sname
        (d30 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")
        with mock.patch.object(hf_layouts, "_read_st_header", wraps=hf_layouts._read_st_header) as spy:
            prob, layout = safetensors_dir_problem(str(d30), return_layout=True)
        self.assertIsNone(prob)
        self.assertEqual(len(layout.shards), 30)
        self.assertLessEqual(spy.call_count, 2)

    def test_qwen35_dense_preflight_pass_cases_and_30_shard_probe(self):
        from serve.engine.safetensors_dir import safetensors_dir_problem
        from serve.models import hf_layouts

        def _t(dtype: str, shape: list[int] | None = None) -> dict:
            return {"dtype": dtype, "shape": shape or [16, 16], "data_offsets": [0, 0]}

        def _nv4(b: str, *, packed: bool = False, gs: bool = False, s2: str = "F32") -> dict:
            ws = "weight_packed" if packed else "weight"
            s2k = "weight_global_scale" if gs else "weight_scale_2"
            return {f"{b}.{ws}": _t("U8"), f"{b}.weight_scale": _t("F8_E4M3"), f"{b}.{s2k}": _t(s2, [1])}

        def _assert_ok(name: str, cfg: dict, hdr: dict, *, hq: dict | None = None) -> None:
            d = _write_hf_dir(self.dir / name, config=cfg, tokenizer=_make_tokenizer_json(), shard_hdr=hdr)
            if hq is not None:
                (d / "hf_quant_config.json").write_text(json.dumps(hq), encoding="utf-8")
            self.assertEqual(model_file_problems([self._setting(d)]), [], name)
            self.assertEqual(modelfile.model_config(modelfile.ModelSpec(str(d)), str(self.engine_bin))["arch"], "qwen35")

        vlm_dense = {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "vocab_size": 290}}
        # 1. Empty synthetic header + raw BF16/F16/F32 (including VLM prefix + layer-0 self_attn)
        _assert_ok("q35d_empty", DENSE_CFG, {})
        for dt in ("BF16", "F16", "F32"):
            hdr = {
                "model.language_model.embed_tokens.weight": _t(dt), "lm_head.weight": _t(dt),
                "model.language_model.layers.0.self_attn.q_proj.weight": _t(dt),
                "model.language_model.layers.0.mlp.gate_proj.weight": _t(dt),
            }
            _assert_ok(f"q35d_raw_{dt}", vlm_dense, hdr)

        # 2. Valid FP8 (weight_scale_inv F32, compressed-tensors float-quantized BF16, unscaled in_proj_a & untied embed)
        fp8_hdr = {
            "model.embed_tokens.weight": _t("F8_E4M3"),
            "lm_head.weight": _t("F8_E4M3"), "lm_head.weight_scale_inv": _t("F32", [1]),
            "model.layers.0.mlp.gate_proj.weight": _t("F8_E4M3"), "model.layers.0.mlp.gate_proj.weight_scale_inv": _t("F32", [1]),
            "model.layers.0.linear_attn.in_proj_a.weight": _t("F8_E4M3"),
        }
        _assert_ok("q35d_fp8", {**DENSE_CFG, "quantization_config": {"quant_method": "fp8"}}, fp8_hdr)
        ct_fp8_cfg = {**DENSE_CFG, "quantization_config": {
            "quant_method": "compressed-tensors", "format": "float-quantized",
            "config_groups": {"g0": {"format": "float-quantized", "weights": {"type": "float", "num_bits": 8}}},
        }}
        _assert_ok("q35d_ct_fp8", ct_fp8_cfg, {
            "model.embed_tokens.weight": _t("BF16"),
            "model.layers.0.mlp.gate_proj.weight": _t("F8_E4M3"), "model.layers.0.mlp.gate_proj.weight_scale": _t("BF16", [1]),
        })

        # 3. Valid ModelOpt NVFP4 (NVFP4, W4A16_NVFP4, W4A8_NVFP4_FP8, W8A16_FP8, MIXED_PRECISION + vision MXFP8)
        nv4_hdr = {
            "model.language_model.embed_tokens.weight": _t("BF16"),
            **_nv4("lm_head"), **_nv4("model.language_model.layers.0.mlp.gate_proj"),
            **_nv4("model.language_model.layers.0.linear_attn.in_proj_a"),
            **_nv4("model.language_model.layers.0.linear_attn.in_proj_b"),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": _t("F8_E4M3"),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale": _t("F32", [1]),
            "model.visual.blocks.0.attn.qkv.weight": _t("F8_E4M3"),
            "model.visual.blocks.0.attn.qkv.weight_scale": _t("F8_E8M0"),
        }
        for algo in ("NVFP4", "W4A16_NVFP4", "W4A8_NVFP4_FP8"):
            _assert_ok(f"q35d_mo_{algo}", {**vlm_dense, "quantization_config": {"quant_method": "modelopt", "quant_algo": algo}}, nv4_hdr)
        _assert_ok("q35d_mo_w8", {**DENSE_CFG, "quantization_config": {"quant_method": "modelopt", "quant_algo": "W8A16_FP8"}}, fp8_hdr,
                   hq={"quantization": {"quant_algo": "W8A16_FP8"}})
        # MIXED_PRECISION VLM with dict quantized_layers AND vision-only MXFP8 config_groups entry must pass
        _assert_ok("q35d_mo_mixed", {**vlm_dense, "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "W4A16_NVFP4"},
                "model.language_model.layers.0.linear_attn.in_proj_qkv": "FP8",
                "model.visual.blocks.0.attn.qkv": "MXFP8",
            },
            "config_groups": {
                "g_vis": {"format": "mxfp8-quantized", "targets": ["model.visual.blocks.0.attn.qkv"],
                          "weights": {"type": "float", "num_bits": 8, "is_mx": True, "scale_dtype": "torch.uint8"}},
                "g_txt": {"format": "nvfp4-pack-quantized", "targets": ["model.language_model.layers.0.mlp.gate_proj"],
                          "weights": {"type": "float", "num_bits": 4, "group_size": 16, "scale_dtype": "torch.float8_e4m3fn"}},
            },
        }}, nv4_hdr)

        # 4. Valid compressed-tensors NVFP4 + mixed-precision (FP8 + NVFP4 groups)
        ct_nv4_hdr = {"model.embed_tokens.weight": _t("BF16"), **_nv4("model.layers.0.mlp.gate_proj", packed=True, gs=True, s2="F16")}
        _assert_ok("q35d_ct_nv4", {**DENSE_CFG, "quantization_config": {
            "quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
            "config_groups": {"g0": {"format": "nvfp4-pack-quantized", "weights": {"type": "float", "num_bits": 4, "group_size": 16, "scale_dtype": "torch.float8_e4m3fn"}}},
        }}, ct_nv4_hdr)
        _assert_ok("q35d_ct_mixed", {**DENSE_CFG, "quantization_config": {
            "quant_method": "compressed-tensors", "format": "mixed-precision",
            "config_groups": {
                "g_fp8": {"format": "float-quantized", "weights": {"type": "float", "num_bits": 8}},
                "g_nv4": {"format": "nvfp4-pack-quantized", "weights": {"type": "float", "num_bits": 4, "group_size": 16}},
            },
        }}, {**ct_nv4_hdr, "model.layers.0.linear_attn.in_proj_qkv.weight": _t("F8_E4M3"), "model.layers.0.linear_attn.in_proj_qkv.weight_scale": _t("F32", [1])})

        # 5. 30-shard indexed dense qwen35 probes <= 2 shards (shard 1 embed/layers.0 + shard 30 lm_head)
        d30 = _write_hf_dir(self.dir / "q35d_30", config=DENSE_CFG, tokenizer=_make_tokenizer_json(), shard=False)
        wm = {}
        for i in range(1, 31):
            sname = f"model-{i:05d}-of-00030.safetensors"
            shdr = ({"model.embed_tokens.weight": _t("BF16"), "model.layers.0.mlp.gate_proj.weight": _t("BF16")} if i == 1 else
                    {"lm_head.weight": _t("BF16")} if i == 30 else {f"model.layers.{i}.mlp.gate_proj.weight": _t("BF16")})
            (d30 / sname).write_bytes(_pack_st_hdr(shdr))
            for k in shdr: wm[k] = sname
        (d30 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")
        with mock.patch.object(hf_layouts, "_read_st_header", wraps=hf_layouts._read_st_header) as spy:
            prob, layout = safetensors_dir_problem(str(d30), return_layout=True)
        self.assertIsNone(prob)
        self.assertEqual(len(layout.shards), 30)
        self.assertLessEqual(spy.call_count, 2)

    def test_qwen35_dense_preflight_rejections(self):
        def _t(dtype, shape: list[int] | None = None) -> dict:
            return {"dtype": dtype, "shape": shape or [16, 16], "data_offsets": [0, 0]}

        def _assert_reject(name: str, cfg: dict, hdr: dict | None = None, *, hq_text: str | None = None,
                           index_wm: dict | None = None, expect_convert: bool = True) -> None:
            d = _write_hf_dir(self.dir / name, config=cfg, tokenizer=_make_tokenizer_json(),
                              shard=(index_wm is None), shard_hdr=(hdr if hdr is not None else {}))
            if hq_text is not None: (d / "hf_quant_config.json").write_text(hq_text, encoding="utf-8")
            if index_wm is not None: (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index_wm}), encoding="utf-8")
            probs = model_file_problems([self._setting(d)])
            self.assertEqual(len(probs), 1, name)
            (self.assertIn if expect_convert else self.assertNotIn)("convert.py", probs[0], name)
            with self.assertRaises(ValueError, msg=name) as cm:
                modelfile.model_config(modelfile.ModelSpec(str(d)), str(self.engine_bin))
            (self.assertIn if expect_convert else self.assertNotIn)("convert.py", str(cm.exception), name)

        # 1. quant_method, load_in_4/8bit, fp8 e5m2, & nested text_config quantization_config rejections
        for qm in ("awq", "gptq", "bitsandbytes", "bnb", "exl2", "exl3", "hqq", "mxfp4", "mxfp8", "vptq", 123):
            with self.subTest(qm=qm): _assert_reject(f"rej_qm_{qm}", {**DENSE_CFG, "quantization_config": {"quant_method": qm}})
        _assert_reject("rej_bnb_4bit", {**DENSE_CFG, "quantization_config": {"load_in_4bit": True}})
        _assert_reject("rej_bnb_8bit", {**DENSE_CFG, "quantization_config": {"load_in_8bit": True}})
        _assert_reject("rej_fp8_e5m2", {**DENSE_CFG, "quantization_config": {"quant_method": "fp8", "fmt": "e5m2"}})
        _assert_reject("rej_tc_awq", {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "vocab_size": 290, "quantization_config": {"quant_method": "awq"}}})

        # 2. ModelOpt quant_algo, text-layer MIXED_PRECISION, & hf_quant_config.json (MXFP4, corrupt, non-object, >4 MiB)
        for algo in ("MXFP4", "MXFP8", "W4A8_MXFP4_FP8", "INT4_AWQ", "INT8_SQ", "W4A16_AWQ", "W4A16"):
            with self.subTest(algo=algo): _assert_reject(f"rej_mo_{algo}", {**DENSE_CFG, "quantization_config": {"quant_method": "modelopt", "quant_algo": algo}})
        _assert_reject("rej_mo_text_mx", {**DENSE_CFG, "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "MXFP8"}},
        }})
        _assert_reject("rej_hq_mx4", DENSE_CFG, hq_text=json.dumps({"quantization": {"quant_algo": "MXFP4"}}))
        _assert_reject("rej_hq_corrupt", DENSE_CFG, hq_text="{bad json", expect_convert=False)
        _assert_reject("rej_hq_list", DENSE_CFG, hq_text="[]", expect_convert=False)
        _assert_reject("rej_hq_badq", DENSE_CFG, hq_text=json.dumps({"quantization": "MXFP4"}), expect_convert=False)
        _assert_reject("rej_hq_big", DENSE_CFG, hq_text="{" + " " * (4 << 20) + "}", expect_convert=False)

        # 3. compressed-tensors rejections
        ct_cases = [
            ("pack", {"format": "pack-quantized"}), ("int_fmt", {"format": "int-quantized"}), ("mx4_fmt", {"format": "mxfp4-pack-quantized"}),
            ("mix_empty", {"format": "mixed-precision"}), ("mix_nondict", {"format": "mixed-precision", "config_groups": {"g": "mxfp4-pack-quantized"}}),
            ("mix_mx4", {"format": "mixed-precision", "config_groups": {"g": {"format": "mxfp4-pack-quantized"}}}),
            ("mix_mx8", {"format": "mixed-precision", "config_groups": {"g": {"format": "mxfp8-quantized"}}}),
            ("wt_int", {"format": "naive-quantized", "config_groups": {"g": {"weights": {"type": "int", "num_bits": 8}}}}),
            ("is_mx", {"format": "float-quantized", "config_groups": {"g": {"weights": {"type": "float", "num_bits": 8, "is_mx": True}}}}),
            ("gs32", {"format": "nvfp4-pack-quantized", "config_groups": {"g": {"weights": {"type": "float", "num_bits": 4, "group_size": 32}}}}),
            ("gs_bool", {"format": "nvfp4-pack-quantized", "config_groups": {"g": {"weights": {"type": "float", "num_bits": 4, "group_size": True}}}}),
            ("sd_u8", {"format": "float-quantized", "config_groups": {"g": {"weights": {"type": "float", "num_bits": 8, "scale_dtype": "torch.uint8"}}}}),
            ("nb_bool", {"format": "float-quantized", "config_groups": {"g": {"weights": {"type": "float", "num_bits": True}}}}),
            ("sd_e8m0", {"format": "nvfp4-pack-quantized", "config_groups": {"g": {"weights": {"type": "float", "num_bits": 4, "group_size": 16, "scale_dtype": "torch.float8_e8m0fnu"}}}}),
        ]
        for tag, qc in ct_cases:
            with self.subTest(ct=tag): _assert_reject(f"rej_ct_{tag}", {**DENSE_CFG, "quantization_config": {"quant_method": "compressed-tensors", **qc}})

        # 4. Stripped-config tensor-level rejections (bad suffixes, dtypes, unhashable dtype, layer-3 self_attn, scales, embed)
        bad_suffix_keys = [
            ("qweight", "model.layers.0.mlp.gate_proj.qweight"), ("qzeros", "model.layers.0.mlp.up_proj.qzeros"),
            ("g_idx", "model.layers.0.mlp.down_proj.g_idx"), ("q_weight", "model.layers.0.linear_attn.in_proj_qkv.q_weight"),
            ("q_invperm", "model.layers.0.linear_attn.out_proj.q_invperm"), ("trellis", "model.layers.0.self_attn.q_proj.trellis"),
            ("W_q", "model.layers.0.self_attn.k_proj.W_q"), ("absmax", "model.layers.0.self_attn.v_proj.weight.absmax"),
            ("qmap", "model.layers.0.self_attn.o_proj.weight.quant_map"),
            ("qstate", "model.layers.0.mlp.gate_proj.weight.quant_state.bitsandbytes__nf4"), ("SCB", "lm_head.SCB"),
            ("indices", "model.layers.0.mlp.gate_proj.indices"), ("centroids", "model.layers.0.mlp.gate_proj.centroids"),
            ("zp", "model.layers.0.mlp.gate_proj.weight_zero_point"), ("l3_qweight", "model.layers.3.self_attn.q_proj.qweight"),
        ]
        for tag, key in bad_suffix_keys:
            with self.subTest(bad_key=tag): _assert_reject(f"rej_suf_{tag}", DENSE_CFG, {key: _t("I32")})

        tensor_cases = [
            ("u8_unscaled", {"model.layers.0.mlp.gate_proj.weight": _t("U8")}),
            ("mxfp4_u8_e8m0", {"model.layers.0.linear_attn.in_proj_qkv.weight": _t("U8"), "model.layers.0.linear_attn.in_proj_qkv.weight_scale": _t("F8_E8M0")}),
            ("u8_embed_nv4", {"model.embed_tokens.weight": _t("U8"), "model.embed_tokens.weight_scale": _t("F8_E4M3"), "model.embed_tokens.weight_scale_2": _t("F32", [1])}),
            ("i32_w", {"model.layers.0.self_attn.q_proj.weight": _t("I32")}), ("i8_w", {"model.layers.0.mlp.up_proj.weight": _t("I8")}),
            ("e5m2_w", {"model.layers.0.mlp.gate_proj.weight": _t("F8_E5M2")}),
            ("unhashable_dt", {"model.layers.0.mlp.gate_proj.weight": _t(["BF16"])}),
            ("l3_self_attn_i8", {"model.layers.0.mlp.gate_proj.weight": _t("BF16"), "model.layers.3.self_attn.q_proj.weight": _t("I8")}),
            ("fp8_unscaled_mlp", {"model.layers.0.mlp.gate_proj.weight": _t("F8_E4M3")}),
            ("fp8_unscaled_lm", {"lm_head.weight": _t("F8_E4M3")}), ("fp8_unscaled_tied_emb", {"model.embed_tokens.weight": _t("F8_E4M3")}),
            ("fp8_scale_e8m0", {"model.layers.0.mlp.gate_proj.weight": _t("F8_E4M3"), "model.layers.0.mlp.gate_proj.weight_scale": _t("F8_E8M0")}),
            ("fp8_scale_u8", {"model.layers.0.mlp.gate_proj.weight": _t("F8_E4M3"), "model.layers.0.mlp.gate_proj.weight_scale": _t("U8")}),
            ("fp8_scale_i8", {"model.layers.0.mlp.gate_proj.weight": _t("F8_E4M3"), "model.layers.0.mlp.gate_proj.weight_scale_inv": _t("I8")}),
        ]
        for tag, hdr in tensor_cases:
            with self.subTest(tensor=tag): _assert_reject(f"rej_t_{tag}", DENSE_CFG, hdr)

        # 5. Metadata-only rejections: weight_packed missing dual scales + ModelOpt NVFP4 embed_tokens
        _assert_reject("rej_mo_packed_noscale", DENSE_CFG, index_wm={
            "model.layers.0.mlp.gate_proj.weight_packed": "missing.safetensors",
            "model.layers.0.mlp.gate_proj.weight_scale": "missing.safetensors",
        })
        _assert_reject("rej_mo_nv4_embed", DENSE_CFG, index_wm={
            "model.embed_tokens.weight": "missing.safetensors", "model.embed_tokens.weight_scale": "missing.safetensors",
            "model.embed_tokens.weight_scale_2": "missing.safetensors",
        })


if __name__ == "__main__":
    unittest.main()
