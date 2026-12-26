"""Red->Green unit tests for Project Elysium purity and graveyard CI linters.

    python -m pytest tools/test_elysium_linters.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import check_graveyard_blocklist as cgb  # noqa: E402
import check_lossless_purity as clp  # noqa: E402

BASE_ALLOW = (
    "fast_math 1 cmake/core_libs.cmake\n"
    "env_read 1 src/core/shared_ram.cpp\n"
    "env_std CUDA_VISIBLE_DEVICES\n"
    "env_std PATH\n"
    "env_passthrough serve/engine/vision.py\n"
    "expf 1 src/kernels/cuda/legacy.cu\n"
    "upstream_flag engine.route-tail-skip\n"
    "upstream_flag engine.route-prior\n"
    "upstream_flag engine.relaxed-drafting\n"
)

BASE_FLAGS_TOML = (
    "[engine]\n"
    "route-tail-skip.flag = {value = \"[R]\", form = \"optional\", type = \"custom\"}\n"
    "route-tail-skip.help = \"Default off (exact)\"\n"
    "route-tail-skip.doc = {default = \"off\", text = \"Changes output.\"}\n"
    "route-prior.flag = {value = \"[L]\", form = \"optional\", type = \"custom\"}\n"
    "route-prior.help = \"Default off (exact)\"\n"
    "route-prior.doc = {default = \"off\", text = \"Changes output.\"}\n"
    "relaxed-drafting.flag = {value = \"[P]\", form = \"optional\", type = \"custom\"}\n"
    "relaxed-drafting.help = \"Default off (exact)\"\n"
    "relaxed-drafting.doc = {default = \"off\", text = \"Changes output.\"}\n"
)


class LosslessPurityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self._write("tools/lossless_purity.allow", BASE_ALLOW)
        self._write("cmake/core_libs.cmake", 'set_property(SOURCE a.cu PROPERTY COMPILE_OPTIONS "--use_fast_math")\n')
        self._write("src/core/shared_ram.cpp", 'const char* v = std::getenv("BASALT_RAM_TABLE_SHARE");\n')
        self._write("src/kernels/cuda/legacy.cu", "__device__ float f(float x) { return __expf(x); }\n")
        self._write("serve/engine/vision.py", "import os\ndef f(): return dict(os.environ)\n")
        self._write("data/flags.toml", BASE_FLAGS_TOML)

    def _write(self, rel: str, text: str) -> str:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return rel

    def _run(self, extra: list[str] | None = None) -> list[str]:
        files = [
            "cmake/core_libs.cmake", "src/core/shared_ram.cpp", "src/kernels/cuda/legacy.cu",
            "serve/engine/vision.py", "data/flags.toml",
        ] + (extra or [])
        return clp.check_repo(self.root, self.root / "tools/lossless_purity.allow", files)

    def test_clean_baseline_fixture_passes(self) -> None:
        self.assertEqual(self._run(), [])

    def test_catches_new_double_dash_and_single_dash_fast_math(self) -> None:
        f1 = self._write("cmake/elysium.cmake", 'target_compile_options(k PRIVATE "--use_fast_math")\n')
        self.assertTrue(any("fast-math" in e and f1 in e for e in self._run([f1])))
        f2 = self._write("cmake/elysium_single.cmake", "target_compile_options(k PRIVATE -use_fast_math)\n")
        self.assertTrue(any("fast-math" in e and f2 in e for e in self._run([f2])))

    def test_catches_expf_in_new_cuda_file_and_ignores_comments(self) -> None:
        f_bad = self._write("src/kernels/cuda/ozaki_fp4.cu", "__device__ float g(float x) { return __expf(x); }\n")
        self.assertTrue(any("__expf" in e and f_bad in e for e in self._run([f_bad])))
        f_ok = self._write("src/kernels/cuda/ozaki_ok.cu", "// never call __expf here\n__device__ float g(float x) { return expf(x); }\n")
        self.assertEqual(self._run([f_ok]), [])

    def test_catches_elysium_and_new_basalt_env_vars_in_cpp_and_python(self) -> None:
        c_ely = self._write("src/core/bad_e.cpp", 'const char* p = std::getenv("ELYSIUM_FAST");\n')
        self.assertTrue(any("ELYSIUM_FAST" in e for e in self._run([c_ely])))
        c_bas = self._write("src/core/bad_b.cpp", 'const char* p = std::getenv("BASALT_NEW_KNOB");\n')
        self.assertTrue(any("bad_b.cpp" in e for e in self._run([c_bas])))
        p_ely = self._write("serve/bad_e.py", 'import os\nX = os.environ.get("ELYSIUM_MODE")\n')
        self.assertTrue(any("ELYSIUM_MODE" in e for e in self._run([p_ely])))
        p_bas = self._write("serve/bad_b.py", 'import os\nX = os.getenv("BASALT_NEW_KNOB")\n')
        self.assertTrue(any("bad_b.py" in e for e in self._run([p_bas])))
        p_std = self._write("serve/ok_std.py", 'import os\nX = os.environ.get("CUDA_VISIBLE_DEVICES")\n')
        self.assertEqual(self._run([p_std]), [])
        p_imp = self._write("serve/bad_imp.py", 'from os import getenv\nX = getenv("BASALT_NEW_KNOB")\n')
        self.assertTrue(any("from os import getenv" in e for e in self._run([p_imp])))
        p_kw = self._write("serve/bad_kw.py", 'import os\nX = os.getenv(key="BASALT_NEW_KNOB")\n')
        self.assertTrue(any("bad_kw.py" in e for e in self._run([p_kw])))
        p_dyn = self._write("serve/bad_dyn.py", 'import os\ndef f(k): return os.getenv(key=k)\n')
        self.assertTrue(any("dynamic os.getenv()" in e for e in self._run([p_dyn])))
        p_ekw = self._write("serve/bad_ekw.py", 'import os\nX = os.environ.get(key="BASALT_NEW_KNOB")\n')
        self.assertTrue(any("bad_ekw.py" in e for e in self._run([p_ekw])))
        c_dyn = self._write("src/core/bad_dyn.cpp", 'const char* f(const char* k) { return std::getenv(k); }\n')
        self.assertTrue(any("dynamic env var" in e and c_dyn in e for e in self._run([c_dyn])))

    def test_catches_enabled_upstream_lossy_flags(self) -> None:
        for flag in ("route-tail-skip", "route-prior", "relaxed-drafting"):
            mutated = BASE_FLAGS_TOML.replace(
                f'{flag}.flag = {{', f'{flag}.flag = {{default = 1, '
            )
            self._write("data/flags.toml", mutated)
            errs = self._run()
            self.assertTrue(any(f"engine.{flag}" in e for e in errs), f"{flag}: {errs}")

    def test_catches_unprefixed_lossy_flag_and_on_by_default_lossy_flag(self) -> None:
        self._write("data/flags.toml", BASE_FLAGS_TOML + 'approx-attn.flag = {}\napprox-attn.help = "approximate; changes output"\n')
        self.assertTrue(any("approx-attn" in e and "lossy-" in e for e in self._run()))

        self._write("data/flags.toml", BASE_FLAGS_TOML + 'lossy-kv-tq3.flag = {default = "on"}\nlossy-kv-tq3.help = "lossy KV"\n')
        self.assertTrue(any("lossy-kv-tq3" in e for e in self._run()))

        self._write("data/flags.toml", BASE_FLAGS_TOML + 'lossy-kv-tq3.flag = {default = "off"}\nlossy-kv-tq3.help = "lossy KV"\n'
                                                         'diag-residency-exact.flag = {by_hand = true}\ndiag-residency-exact.help = "0-ULP GPU/CPU invariance"\n')
        self.assertEqual(self._run(), [])

    def test_ratchet_enforces_lowering_stale_allowlist(self) -> None:
        self._write("cmake/core_libs.cmake", "# fast-math removed\n")
        self.assertTrue(any("no longer has hits" in e for e in self._run()))

    def test_live_repo_baseline_passes(self) -> None:
        self.assertEqual(clp.check_repo(ROOT), [])


class GraveyardBlocklistTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)

    def _write(self, rel: str, text: str) -> str:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return rel

    def test_catches_every_graveyard_symbol_in_code(self) -> None:
        for sym in cgb.GRAVEYARD_SYMBOLS:
            rel = self._write(f"src/core/test_{sym}.cpp", f"int run_{sym}_impl() {{ return 0; }}\n")
            hits = cgb.scan_repo(self.root, [rel])
            self.assertTrue(hits, f"failed to catch prefixed snake_case {sym}")
            kebab = sym.replace("_", "-")
            rel_k = self._write(f"tools/cli_{sym}.py", f'FLAG = "--{kebab}"\n')
            hits_k = cgb.scan_repo(self.root, [rel_k])
            self.assertTrue(hits_k, f"failed to catch kebab form {kebab}")
        rel_win = self._write("src/core/win_clone.cpp", "DWORD code = FSCTL_DUPLICATE_EXTENTS_TO_FILE;\n")
        self.assertTrue(cgb.scan_repo(self.root, [rel_win]), "failed to catch FSCTL_DUPLICATE_EXTENTS_TO_FILE")

    def test_ignores_comments_in_cpp_python_and_shell(self) -> None:
        f_cpp = self._write("src/core/clean.cpp", "// never resurrect scl4_lut or hawkes_core\n/* online_lp_polytope */\nint ok() { return 0; }\n")
        f_py = self._write("tools/clean.py", "# do not use unimodal_phi or grammar_fast_forward\ndef ok(): return 0\n")
        f_sh = self._write("tools/clean.sh", "# cuDeviceGraphMemTrim is dead\necho ok\n")
        self.assertEqual(cgb.scan_repo(self.root, [f_cpp, f_py, f_sh]), [])

    def test_exempts_scanner_and_linter_test_file(self) -> None:
        self.assertEqual(cgb.scan_repo(ROOT), [])


if __name__ == "__main__":
    unittest.main()
