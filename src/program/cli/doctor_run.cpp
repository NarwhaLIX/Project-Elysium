// src/program/cli/doctor_run.cpp - `basalt doctor` and the checks `basalt serve` runs first: what the machine is asked
// (the driver, the GPUs, cuBLAS) and the Python half, serve/doctor.py. The judgements are in doctor.cpp.
#include "doctor.hpp"
#include "serve.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/cublas_library.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/gpu_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace basalt::program::cli {

namespace {

// The driver's own version ("610.57.04"), from its management library; empty when it does not say.
std::string driver_version_name() {
    const basalt::platform::DynLib lib = basalt::platform::DynLib::open_nvml();
    if (!lib) return {};
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto version = lib.sym<int (*)(char*, unsigned)>("nvmlSystemGetDriverVersion");
    if (!init || !version || init() != 0) return {};
    char buf[96] = {0};
    const std::string out = version(buf, sizeof buf) == 0 ? std::string(buf) : std::string();
    if (shut) shut();
    return out;
}

Finding check_cublas() {
    const basalt::platform::CublasLibrary& lib = basalt::platform::cublas_library();
    if (!lib.loaded) return {true, basalt::platform::cublas_missing_line(lib)};
    return {false, "cuBLAS " + std::to_string(lib.major) + "." + std::to_string(lib.minor) + "." +
                       std::to_string(lib.patch) + " (" + (lib.path.empty() ? lib.file : lib.path) + ")"};
}

constexpr int kPythonProblems = 3;   // serve/doctor.py's PROBLEMS

bool says(const std::vector<std::string>& args, const char* word) {
    return std::find(args.begin(), args.end(), word) != args.end();
}

}  // namespace

namespace {

void add_ram(MachineReport& r) {
    r.ram_total_mib = basalt::platform::total_physical_memory() >> 20;
    r.ram_available_mib = basalt::platform::process_memory().avail_mib;
    r.findings.push_back(check_ram(r.ram_total_mib, r.ram_available_mib));
    r.findings.back().id = "ram";
}

}  // namespace

MachineReport machine_report() {
    MachineReport r;
    int driver = 0;
    if (cudaDriverGetVersion(&driver) != cudaSuccess) driver = 0;
    r.driver_cuda = driver;
    r.driver_name = driver_version_name();
    r.findings.push_back(check_driver(driver, r.driver_name, CUDART_VERSION / 1000));
    r.findings.back().id = "driver";
    for (const GpuCard& c : visible_gpus(r.cards_known))
        r.cards.push_back({c.smi, c.name, c.cc_major, c.cc_minor, (unsigned long long) (c.vram >> 20)});
    r.findings.push_back(check_gpus(r.cards, r.cards_known, BASALT_CUDA_CC));
    r.findings.back().id = "gpu";
    r.findings.push_back(check_cublas());
    r.findings.back().id = "cublas";
    const basalt::platform::CublasLibrary& lib = basalt::platform::cublas_library();
    r.cublas_loaded = lib.loaded;
    if (lib.loaded) {
        r.cublas_path = lib.path.empty() ? lib.file : lib.path;
        r.cublas_version = std::to_string(lib.major) + "." + std::to_string(lib.minor) + "." + std::to_string(lib.patch);
    }
    add_ram(r);
    if (Finding w = check_wsl(basalt::platform::host_os_name()); !w.text.empty()) r.findings.push_back(w);
    return r;
}

std::vector<Finding> machine_findings() { return machine_report().findings; }

bool run_checks(const char* tag, const std::string& exe, const std::string& root, const ServerArgs& sa, bool quiet) {
    std::vector<Finding> found;
    // the server's mock engine needs no GPU, driver or cuBLAS
    if (!says(sa.args, "--mock-engine")) found = machine_findings();
    else {
        MachineReport r;
        add_ram(r);
        found = r.findings;
    }
    for (const std::string& p : sa.problems) found.push_back({true, p});
    bool ok = true;
    for (const Finding& f : found) {
        if (f.problem) basalt::log::error(tag, "%s", f.text.c_str());
        else if (f.warn) { if (!quiet) basalt::log::warn(tag, "%s", f.text.c_str()); }
        else if (!quiet) basalt::log::info(tag, "%s", f.text.c_str());
        ok = ok && !f.problem;
    }
    // The Python half writes its own lines in the same form; 0 is no problem, kPythonProblems is problems it has named,
    // anything else that it did not run to the end.
    std::vector<std::string> py = {
        sa.python, "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)",
        root, "serve.doctor", "--tag", tag,
    };
    if (quiet) py.push_back("--quiet");
    py.insert(py.end(), {"--engine-bin", exe});
    py.insert(py.end(), sa.args.begin(), sa.args.end());
    const int code = basalt::platform::spawn_and_wait(py);
    const std::string fix = "run `uv sync` in " + root + " (uv: https://docs.astral.sh/uv/getting-started/installation/), "
                            "or name an interpreter with --python";
    if (code == -1) {
        basalt::log::error(tag, "%s", ("Python (" + sa.python + ") was not found: " + fix).c_str());
        return false;
    }
    if (code != 0 && code != kPythonProblems) {
        basalt::log::error(tag, "%s", (sa.python + " did not run serve/doctor.py (exit code " + std::to_string(code) +
                                       "): " + fix).c_str());
        return false;
    }
    return ok && code == 0;
}

namespace {

// `basalt doctor --json`: the machine's facts and findings go to serve/doctor.py, which adds its own, prints the one
// JSON object and says by its exit code (kPythonProblems) whether a check failed.
int doctor_json(const std::string& exe, const std::string& root, const ServerArgs& sa) {
    MachineReport r;
    r.queried = !says(sa.args, "--mock-engine");   // the mock engine needs no GPU, driver or cuBLAS
    if (r.queried) r = machine_report();
    else add_ram(r);
    for (const std::string& p : sa.problems) r.findings.push_back({true, p, false, "arguments"});
    std::vector<std::string> py = {
        sa.python, "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)",
        root, "serve.doctor", "--tag", "basalt doctor", "--json",
        "--machine", machine_json(r), "--engine-bin", exe,
    };
    py.insert(py.end(), sa.args.begin(), sa.args.end());
    const int code = basalt::platform::spawn_and_wait(py);
    if (code == 0) return 0;
    if (code == kPythonProblems) return 1;
    // Python did not run to the end, so it printed nothing: say so in the same shape
    r.findings.push_back({true, code == -1 ? "Python (" + sa.python + ") was not found: run `uv sync` in " + root +
                                                ", or name an interpreter with --python"
                                          : sa.python + " did not run serve/doctor.py (exit code " + std::to_string(code) +
                                                "): run `uv sync` in " + root + ", or name an interpreter with --python",
                          false, "python"});
    std::string doc = machine_json(r);
    doc = "{\"schema\":1,\"ok\":false," + doc.substr(1);
    std::fwrite(doc.data(), 1, doc.size(), stdout);
    std::fputc('\n', stdout);
    return 1;
}

}  // namespace

int doctor_subcommand(int argc, char** argv) {
    ServerArgs sa;
    if (!read_server_args(argc, argv, sa)) return 2;
    if (says(sa.args, "--help") || says(sa.args, "-h")) {
        std::fputs(
            "usage: basalt doctor [--config FILE | MODEL.basalt|HF_DIR] [--python PY] [--json] [--models-dir DIR] [server args...]\n"
            "    checks what serving needs: the NVIDIA driver (CUDA 13), a Blackwell GPU, cuBLAS, the Python\n"
            "    environment against uv.lock, the model files named in the settings, and the server's port.\n"
            "    --json writes one JSON object to standard output; --models-dir names the folder whose free disk\n"
            "    space is checked when no model file is named.\n",
            stdout);
        return 0;
    }
    auto is_tilde = [](const std::string& p) {
        return p == "~" || (p.size() >= 2 && p[0] == '~' && (p[1] == '/' || p[1] == '\\'));
    };
    for (size_t i = 0; i < sa.args.size(); ++i) {
        if (sa.args[i] == "--models-dir" && i + 1 < sa.args.size()) {
            if (!is_tilde(sa.args[i + 1])) {
                std::string real;
                if (basalt::platform::absolute_path(sa.args[i + 1], real)) sa.args[i + 1] = real;
                else sa.problems.push_back("the path '" + sa.args[i + 1] + "' (--models-dir) cannot be made absolute: give the path of a folder");
            }
            ++i;
        } else if (sa.args[i].compare(0, 13, "--models-dir=") == 0) {
            const std::string val = sa.args[i].substr(13);
            if (val.empty()) {
                sa.problems.push_back("--models-dir needs a folder path");
            } else if (!is_tilde(val)) {
                std::string real;
                if (basalt::platform::absolute_path(val, real)) sa.args[i] = "--models-dir=" + real;
                else sa.problems.push_back("the path '" + val + "' (--models-dir) cannot be made absolute: give the path of a folder");
            }
        }
    }
    const std::string exe = basalt::platform::module_path();
    const std::string root = basalt::platform::install_root();
    if (exe.empty() || root.empty()) {
        basalt::log::error("basalt doctor", "cannot find this binary and the directory above it");
        return 1;
    }
    if (sa.python.empty()) sa.python = basalt::platform::python_interpreter(root);
    if (says(sa.args, "--json")) return doctor_json(exe, root, sa);
    const bool ok = run_checks("basalt doctor", exe, root, sa, /*quiet=*/false);
    if (ok) basalt::log::info("basalt doctor", "no problems found");
    else basalt::log::error("basalt doctor", "a problem above stops `basalt serve`");
    return ok ? 0 : 1;
}

}  // namespace basalt::program::cli
