// src/program/cli/config_check.cpp - `basalt config check FILE`: the server's own reader of a --config file (serve/config.py),
// run by serve/config_check.py without starting the server.
#include "doctor.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace basalt::program::cli {

int config_subcommand(int argc, char** argv) {
    constexpr const char* kTag = "basalt config";
    const char* usage = "usage: basalt config check FILE [--json] [--python PY]";
    if (argc < 4 || std::strcmp(argv[2], "check") != 0) {
        basalt::log::error(kTag, "%s", usage);
        return 2;
    }
    std::string file, python;
    bool json = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json") json = true;
        else if (a == "--python" && i + 1 < argc) python = argv[++i];
        else if (a.compare(0, 9, "--python=") == 0) {
            python = a.substr(9);
            if (python.empty()) {
                basalt::log::error(kTag, "--python needs a value");
                return 2;
            }
        }
        else if (!a.empty() && a[0] != '-' && file.empty()) file = a;
        else {
            basalt::log::error(kTag, "%s", usage);
            return 2;
        }
    }
    if (file.empty()) {
        basalt::log::error(kTag, "%s", usage);
        return 2;
    }
    const bool is_tilde = file == "~" || (file.size() >= 2 && file[0] == '~' && (file[1] == '/' || file[1] == '\\'));
    std::string real = file;
    if (!is_tilde && !basalt::platform::absolute_path(file, real)) {
        basalt::log::error(kTag, "the path '%s' cannot be made absolute: give the path of a basalt_config.json", file.c_str());
        return 2;
    }
    const std::string exe = basalt::platform::module_path();
    const std::string root = basalt::platform::install_root();
    if (exe.empty() || root.empty()) {
        basalt::log::error(kTag, "cannot find this binary and the directory above it");
        return 2;
    }
    if (python.empty()) python = basalt::platform::python_interpreter(root);
    std::vector<std::string> py = {
        python, "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)",
        root, "serve.config_check", real, "--engine-bin", exe,
    };
    if (json) py.push_back("--json");
    const int code = basalt::platform::spawn_and_wait(py);
    if (code == -1) {
        basalt::log::error(kTag, "Python (%s) was not found: run `uv sync` in %s, or name an interpreter with --python",
                           python.c_str(), root.c_str());
        return 2;
    }
    if (code != 0 && code != 1) {
        basalt::log::error(kTag, "%s did not run serve/config_check.py (exit code %d): run `uv sync` in %s, or name an interpreter with --python",
                           python.c_str(), code, root.c_str());
        return 2;
    }
    return code;
}

}  // namespace basalt::program::cli
