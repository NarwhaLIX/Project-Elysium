#include "serve.hpp"
#include "doctor.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::program::cli {

namespace {
bool ends_with_ci(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        char a = s[s.size() - n + i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (a != suf[i]) return false;
    }
    return true;
}
bool looks_like_explicit_path(const std::string& p) {
    if (p.empty()) return false;
    const char c0 = p[0];
    if (c0 == '.' || c0 == '/' || c0 == '\\' || c0 == '~') return true;
    if (p.size() >= 2 && ((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z')) && p[1] == ':') return true;
    size_t slashes = 0;
    for (char c : p) if (c == '\\' || (c == '/' && ++slashes > 1)) return true;
    return ends_with_ci(p, ".basalt") || ends_with_ci(p, ".safetensors");
}
bool path_exists(const std::string& p) {
    uint64_t sz = 0;
    std::vector<basalt::platform::DirFile> entries;
    return basalt::platform::file_size(p, sz) || basalt::platform::list_files(p, entries);
}
bool starts_with_tilde(const std::string& p) {
    return p == "~" || (p.size() >= 2 && p[0] == '~' && (p[1] == '/' || p[1] == '\\'));
}
}  // namespace

bool read_server_args(int argc, char** argv, ServerArgs& out) {
    bool have_model = false;
    const std::string tag = std::string("basalt ") + (argc >= 2 ? argv[1] : "serve");
    // paths passed to the server are made absolute when they are not ~/ home references
    auto path_arg = [&](const char* flag, const std::string& path) {
        if (starts_with_tilde(path)) {
            out.args.insert(out.args.end(), {flag, path});
            return;
        }
        const bool model = std::strcmp(flag, "--model") == 0;
        std::string real;
        if (basalt::platform::absolute_path(path, real)) {
            if (model && !path_exists(real) && !looks_like_explicit_path(path)) {
                for (const std::string& cand : {std::string("models/") + path, std::string("models/") + path + ".basalt"}) {
                    std::string abs_cand;
                    if (basalt::platform::absolute_path(cand, abs_cand) && path_exists(abs_cand)) { out.args.insert(out.args.end(), {flag, abs_cand}); return; }
                }
                out.args.insert(out.args.end(), {flag, path});
                return;
            }
            out.args.insert(out.args.end(), {flag, real});
            return;
        }
        out.problems.push_back("the path '" + path + "' (" + flag + ") cannot be made absolute: give the path of " +
                               (model ? "a .basalt model file or HF .safetensors directory" : "a basalt_config.json"));
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        // the `--config=FILE` and `--model=FILE` spellings take the same path handling as the two-word forms
        auto joined = [&](const char* flag) -> const char* {
            const size_t n = std::strlen(flag);
            return a.size() > n && a.compare(0, n, flag) == 0 && a[n] == '=' ? a.c_str() + n + 1 : nullptr;
        };
        const bool takes_value = a == "--python" || a == "--model" || a == "--config";
        if (takes_value && i + 1 >= argc) {
            basalt::log::error(tag.c_str(), "%s needs a value", a.c_str());
            return false;
        }
        if (const char* v = joined("--model")) { path_arg("--model", v); have_model = true; }
        else if (const char* v = joined("--config")) path_arg("--config", v);
        else if (const char* v = joined("--python")) {
            if (*v == '\0') {
                basalt::log::error(tag.c_str(), "--python needs a value");
                return false;
            }
            out.python = v;
        }
        else if (a == "--python") out.python = value();
        else if (a == "--model") { path_arg("--model", value()); have_model = true; }
        else if (a == "--config") path_arg("--config", value());
        // only the first argument can be MODEL.basalt; a later bare word is the value of the option before it
        else if (i == 2 && !have_model && !a.empty() && a[0] != '-') { path_arg("--model", a); have_model = true; }
        else out.args.push_back(a);
    }
    return true;
}

/// `basalt serve --config FILE` or `basalt serve MODEL.basalt [--python PY] [server args...]`: runs the Python server
/// over this binary.  The server gets `--engine-bin` and the arguments with their model and config paths made absolute;
/// a MODEL.basalt argument stands for `--model MODEL.basalt`. The checks of `basalt doctor` run first, and a problem
/// stops it with their lines. Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    ServerArgs sa;
    if (!read_server_args(argc, argv, sa)) return 2;
    const std::string exe = basalt::platform::module_path();
    if (exe.empty()) { basalt::log::error("basalt serve", "cannot find this binary"); return 1; }
    const std::string src_dir = basalt::platform::install_root();
    if (src_dir.empty()) { basalt::log::error("basalt serve", "cannot find the directory above this binary"); return 1; }
    if (sa.python.empty()) sa.python = basalt::platform::python_interpreter(src_dir);
    // a request for the server's help needs nothing of the machine
    bool help = false;
    for (const std::string& a : sa.args) help = help || a == "--help" || a == "-h";
    if (!help && !run_checks("basalt serve", exe, src_dir, sa, /*quiet=*/true)) return 1;
    std::vector<std::string> args = {
        sa.python, "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)",
        src_dir, "serve.server", "--engine-bin", exe,
    };
    args.insert(args.end(), sa.args.begin(), sa.args.end());
    // Does not return when it works. Windows has no exec, so this process waits for the server and ends with the
    // server's exit code. Reaching the line below means the server never started, and errno says why.
    basalt::platform::exec_replacing(args);
    basalt::log::error("basalt serve", "cannot run %s: %s", sa.python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace basalt::program::cli
