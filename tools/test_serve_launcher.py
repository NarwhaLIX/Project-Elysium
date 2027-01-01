"""`basalt serve` / `models` / `connect` launcher tests: path resolution, zero-arg serve, short names & CWD preservation.

    BASALT_BIN=bin/basalt python -m unittest tools.test_serve_launcher
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
ENGINE = Path(os.environ.get("BASALT_BIN", DEFAULT_BIN)).resolve()

SITE_STUB = """import os, sys
out = os.environ.get("BASALT_STUB_OUT")
if out:
    with open(out, "w", encoding="utf-8") as f:
        f.write("\\n".join(sys.orig_argv[1:]) + "\\n")
    cwd_out = os.environ.get("BASALT_STUB_CWD")
    if cwd_out:
        with open(cwd_out, "w", encoding="utf-8") as f:
            f.write(os.getcwd())
    os._exit(0)
"""


@unittest.skipUnless(ENGINE.is_file(), "build bin/basalt first")
class ServeLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name).resolve()
        self.dir = d
        (d / "m.basalt").write_text("")
        (d / "c.json").write_text("{}")
        self.out = d / "argv.txt"
        self.cwd_out = d / "cwd.txt"
        self.site_dir = d / "py_stub"
        self.site_dir.mkdir()
        (self.site_dir / "sitecustomize.py").write_text(SITE_STUB, encoding="utf-8")
        if os.name == "posix":
            stub = d / "python"
            stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{self.out}"\npwd > "{self.cwd_out}"\n')
            stub.chmod(0o755)
            self.stub = stub
        else:
            self.stub = Path(sys.executable)

    def tearDown(self):
        self.tmp.cleanup()

    def _stub_env(self, *, record_cwd: bool = False) -> dict[str, str]:
        env = dict(os.environ)
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.site_dir) + (os.pathsep + prev if prev else "")
        env["BASALT_STUB_OUT"] = str(self.out)
        if record_cwd:
            env["BASALT_STUB_CWD"] = str(self.cwd_out)
        return env

    def _run_serve(self, *args: str, mock_engine: bool = False, record_cwd: bool = False) -> list[str]:
        extra = ["--mock-engine"] if mock_engine else []
        env = self._stub_env(record_cwd=record_cwd) if os.name == "nt" else None
        r = subprocess.run([str(ENGINE), "serve", *args, *extra, "--python", str(self.stub)],
                           capture_output=True, text=True, cwd=self.dir, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = self.out.read_text(encoding="utf-8").splitlines()
        self.assertEqual((argv[0], argv[3], argv[4]), ("-c", "serve.server", "--engine-bin"))
        self.assertEqual(Path(argv[5]).resolve(), ENGINE)
        if record_cwd:
            self.assertEqual(Path(self.cwd_out.read_text(encoding="utf-8").strip()).resolve(), self.dir.resolve())
        return [x for x in argv[6:] if x != "--mock-engine"] if mock_engine else argv[6:]

    def served(self, *args: str) -> list[str]:
        return self._run_serve(*args, mock_engine=True)

    def test_option_values_pass_through(self):
        self.assertEqual(self.served("--config", "c.json", "--parallel", "4"),
                         ["--config", str(self.dir / "c.json"), "--parallel", "4"])

    @unittest.skipUnless(os.name == "posix", "symlinks")
    def test_a_symlinked_config_keeps_its_name(self):
        (real := self.dir / "real").mkdir()
        (real / "c.json").write_text("{}")
        (self.dir / "link.json").symlink_to(real / "c.json")
        self.assertEqual(self.served("--config", "link.json"), ["--config", str(self.dir / "link.json")])

    def test_joined_paths_are_made_absolute(self):
        self.assertEqual(self.served("--config=c.json", "--model=m.basalt", "--parallel", "4"),
                         ["--config", str(self.dir / "c.json"), "--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_first_bare_argument_is_the_model(self):
        self.assertEqual(self.served("m.basalt", "--parallel", "4"), ["--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_later_bare_word_is_not_a_model(self):
        self.assertEqual(self.served("--max-context", "4096", "--parallel", "4", "--config", "c.json"),
                         ["--max-context", "4096", "--parallel", "4", "--config", str(self.dir / "c.json")])

    def test_true_zero_arg_serve_not_refused_with_usage(self):
        r = subprocess.run([str(ENGINE), "serve"], capture_output=True, text=True, cwd=self.dir, env=self._stub_env())
        self.assertNotEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("usage: basalt serve", r.stderr)
        if r.returncode == 0:
            argv = self.out.read_text(encoding="utf-8").splitlines()
            self.assertEqual((argv[0], argv[3], argv[4], Path(argv[5]).resolve(), argv[6:]),
                             ("-c", "serve.server", "--engine-bin", ENGINE, []))

    def test_short_name_passthrough_explicit_path_and_cwd_models(self):
        self.assertEqual(self.served("nvidia/Qwen3.6-35B-A3B-NVFP4"), ["--model", "nvidia/Qwen3.6-35B-A3B-NVFP4"])
        self.assertEqual(self.served("--model", "./missing.basalt"), ["--model", str(self.dir / "missing.basalt")])
        (self.dir / "models").mkdir()
        (local_pack := self.dir / "models" / "mypack.basalt").write_text("")
        self.assertEqual(self.served("mypack"), ["--model", str(local_pack)])

    def test_serve_doctor_and_config_check_preserve_cwd_and_joined_python_and_tilde(self):
        self._run_serve("--config", "c.json", mock_engine=True, record_cwd=True)
        # --python=VAL and ~/ path passthrough (not prefixed with CWD)
        env = self._stub_env(record_cwd=True) if os.name == "nt" else None
        r_eq = subprocess.run([str(ENGINE), "serve", f"--python={self.stub}", "--model", "~/m.basalt", "--mock-engine"],
                              capture_output=True, text=True, cwd=self.dir, env=env)
        self.assertEqual(r_eq.returncode, 0, r_eq.stderr)
        argv = self.out.read_text(encoding="utf-8").splitlines()
        self.assertEqual((argv[0], argv[3], argv[4]), ("-c", "serve.server", "--engine-bin"))
        self.assertIn("~/m.basalt", argv[6:])
        self.assertEqual(Path(self.cwd_out.read_text(encoding="utf-8").strip()).resolve(), self.dir.resolve())
        # doctor (both normal and --json) and config check preserve caller CWD & use runpy.run_module
        for sub_args, mod in (
            (["doctor", "--mock-engine", f"--python={self.stub}", "--models-dir=~/models"], "serve.doctor"),
            (["doctor", "--mock-engine", "--json", f"--python={self.stub}"], "serve.doctor"),
            (["config", "check", "c.json", f"--python={self.stub}"], "serve.config_check"),
        ):
            with self.subTest(sub_args=sub_args):
                r = subprocess.run([str(ENGINE), *sub_args], capture_output=True, text=True, cwd=self.dir, env=env)
                self.assertEqual(r.returncode, 0, r.stderr)
                out_argv = self.out.read_text(encoding="utf-8").splitlines()
                self.assertEqual((out_argv[0], out_argv[3]), ("-c", mod))
                self.assertEqual(Path(self.cwd_out.read_text(encoding="utf-8").strip()).resolve(), self.dir.resolve())
        # doctor --help exits 0 without invoking Python or hardware probes
        r_help = subprocess.run([str(ENGINE), "doctor", "--help"], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertIn("usage: basalt doctor", r_help.stdout)

    def test_models_and_connect_subcommands_preserve_cwd(self):
        for sub, mod, extra in (("models", "serve.models.discovery", ["--all", "--dir", "./x"]),
                                ("connect", "serve.connect", ["claude", "--exec", "--", "--print"])):
            with self.subTest(sub=sub):
                r = subprocess.run([str(ENGINE), sub, "--python", str(sys.executable), *extra],
                                   capture_output=True, text=True, cwd=self.dir, env=self._stub_env(record_cwd=True))
                self.assertEqual(r.returncode, 0, r.stderr)
                argv = self.out.read_text(encoding="utf-8").splitlines()
                self.assertEqual((argv[0], argv[3], argv[4:]), ("-c", mod, extra))
                self.assertEqual(Path(self.cwd_out.read_text(encoding="utf-8")).resolve(), self.dir.resolve())


if __name__ == "__main__":
    unittest.main()
