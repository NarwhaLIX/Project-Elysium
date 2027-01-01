#!/usr/bin/env bash
# Zero-root Linux installer for Project Elysium (x64 & Arm64).
# Downloads a SHA-256-verified release archive, validates Tar-Slip and archive members,
# extracts into a user-owned folder with app-local bin/ cuBLAS libraries, bootstraps
# pinned SHA-256-verified uv 0.12.19 if absent, syncs .venv, writes safely quoted
# ~/.local/bin wrappers, and runs doctor.
set -euo pipefail

TAG="latest"
REPO="NarwhaLIX/Project-Elysium"
INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/project-elysium"
BIN_DIR="$HOME/.local/bin"
NO_PATH=0
DRY_RUN=0
TMP_DIR=""
BACKUP=""
HAD_PREV=0
SWAPPED=0
MODELS_MOVED=0
INSTALL_DONE=0

die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }
cleanup() {
  trap '' INT TERM
  if [ "$INSTALL_DONE" -eq 0 ] && [ "$SWAPPED" -eq 1 ] && [ "$HAD_PREV" -eq 1 ] && [ -n "$BACKUP" ] && [ -e "$BACKUP" ]; then
    if [ "$MODELS_MOVED" -eq 1 ] && [ -e "$INSTALL_DIR/models" ] && [ ! -e "$BACKUP/models" ]; then
      if ! mv -- "$INSTALL_DIR/models" "$BACKUP/models"; then
        printf 'install.sh: WARNING: rollback could not restore models/; preserving %s and %s\n' "$INSTALL_DIR" "$BACKUP" >&2
        return 0
      fi
    fi
    if [ -e "$INSTALL_DIR" ]; then
      mv -- "$INSTALL_DIR" "$TMP_DIR/failed" 2>/dev/null || rm -rf -- "$INSTALL_DIR" 2>/dev/null || true
    fi
    if [ -e "$INSTALL_DIR" ] || ! mv -- "$BACKUP" "$INSTALL_DIR"; then
      printf 'install.sh: WARNING: rollback failed; backup preserved at %s\n' "$BACKUP" >&2
      return 0
    fi
  fi
  if [ -n "${TMP_DIR:-}" ]; then rm -rf -- "$TMP_DIR" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

while [ "$#" -gt 0 ]; do
  case "$1" in
    --tag) [ "$#" -ge 2 ] || die "--tag requires a value"; TAG="$2"; shift 2 ;;
    --install-dir) [ "$#" -ge 2 ] || die "--install-dir requires a value"; INSTALL_DIR="$2"; shift 2 ;;
    --repo) [ "$#" -ge 2 ] || die "--repo requires a value"; REPO="$2"; shift 2 ;;
    --no-path) NO_PATH=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) printf 'Usage: install.sh [--tag TAG] [--install-dir DIR] [--repo OWNER/REPO] [--no-path] [--dry-run]\n'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

# 1. Fail-closed input validation & platform selection
[[ "$REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "invalid --repo: $REPO"
[[ "$TAG" =~ ^(latest|v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?)$ ]] || die "invalid --tag: $TAG"
[ -n "$INSTALL_DIR" ] && [[ "$INSTALL_DIR" == /* ]] || die "--install-dir must be a non-empty absolute path"
case "/$INSTALL_DIR/" in *"/../"*|*"/./"*) die "refusing relative traversal in --install-dir: $INSTALL_DIR" ;; esac
while [ "$INSTALL_DIR" != "/" ] && [ "${INSTALL_DIR%/}" != "$INSTALL_DIR" ]; do INSTALL_DIR="${INSTALL_DIR%/}"; done
HOME_CLEAN="${HOME%/}"
case "$INSTALL_DIR" in
  /|"$HOME_CLEAN"|/usr|/usr/*|/etc|/etc/*|/bin|/bin/*|/lib|/lib/*|/lib64|/lib64/*|/sbin|/sbin/*)
    die "refusing root, home, or system --install-dir: $INSTALL_DIR" ;;
esac

[ "$(uname -s)" = "Linux" ] || die "unsupported OS: $(uname -s) (Linux required)"
case "$(uname -m)" in
  x86_64) PLATFORM="linux-x64"; UV_TRIPLE="x86_64-unknown-linux-gnu"; UV_SHA256="23bf5552d220e0842b65c862097b2ebaeba0064b74eda5e565e77fd25969d8c8" ;;
  aarch64|arm64) PLATFORM="linux-arm64"; UV_TRIPLE="aarch64-unknown-linux-gnu"; UV_SHA256="0804e9b164c64b6914182d5920c08551958a095986f10a3731056df701126436" ;;
  *) die "unsupported Linux architecture: $(uname -m)" ;;
esac

for req in curl tar sha256sum awk; do
  command -v "$req" >/dev/null 2>&1 || die "required tool not found on PATH: $req"
done

parse_manifest_awk() {
  local json_path="$1" plat="$2"
  awk -v plat="$plat" '
    function getv(s, k,    m) {
      if (match(s, "\"" k "\"[[:space:]]*:[[:space:]]*\"[^\"]*\"")) {
        m = substr(s, RSTART, RLENGTH); sub(/^[^:]*:[[:space:]]*"/, "", m); sub(/"$/, "", m); return m
      }
      return ""
    }
    BEGIN { in_assets = 0; in_obj = 0; tag = ""; out_n = ""; out_s = ""; matches = 0 }
    {
      if (!in_assets) {
        v = getv($0, "tag"); if (v != "") tag = v
        if ($0 ~ /"assets"[[:space:]]*:[[:space:]]*\[/) in_assets = 1
        next
      }
      if ($0 ~ /\{/) { in_obj = 1; n = ""; p = ""; s = "" }
      if (in_obj) {
        v = getv($0, "name"); if (v != "") n = v
        v = getv($0, "platform"); if (v != "") p = v
        v = getv($0, "sha256"); if (v != "") s = v
        if ($0 ~ /\}/) {
          if (p == plat && n != "" && s != "") { out_n = n; out_s = s; matches++ }
          in_obj = 0
        }
      }
      if ($0 ~ /\]/) in_assets = 0
    }
    END { if (tag == "" || matches != 1 || out_n == "" || out_s == "") exit 1; printf "%s\n%s\n%s\n", tag, out_n, out_s }
  ' "$json_path"
}

parse_manifest() {
  local json_path="$1" plat="$2" py=""
  if command -v python3 >/dev/null 2>&1; then py="python3"
  elif command -v python >/dev/null 2>&1; then py="python"
  fi
  if [ -n "$py" ]; then
    "$py" -c 'import json,sys; d=json.load(open(sys.argv[1],encoding="utf-8")); h=[a for a in d.get("assets",[]) if a.get("platform")==sys.argv[2]]; assert len(h)==1 and isinstance(d.get("tag"),str); print(d["tag"]); print(h[0]["name"]); print(h[0]["sha256"])' "$json_path" "$plat"
  else
    parse_manifest_awk "$json_path" "$plat"
  fi
}

verify_sha256() {
  local file="$1" expected="$2" actual
  actual="$(sha256sum -- "$file" | awk '{print tolower($1)}')"
  [ "$actual" = "$expected" ] || die "SHA-256 mismatch for $file: expected $expected, got $actual"
}

validate_tar_archive() {
  local archive="$1" check_forbidden="$2" listing paths line path base lower
  listing="$(tar -tzvf "$archive")" || die "failed to list archive: $archive"
  [ -n "$listing" ] || die "archive is empty: $archive"
  while IFS= read -r line; do
    case "$line" in -*|d*) ;; *) die "refusing non-regular tar entry: $line" ;; esac
  done <<< "$listing"
  paths="$(tar -tzf "$archive")" || die "failed to read archive paths: $archive"
  [ -n "$paths" ] || die "archive is empty: $archive"
  while IFS= read -r path; do
    [ -n "$path" ] || die "empty path in archive: $archive"
    [[ "$path" != /* ]] || die "refusing absolute path in archive: $path"
    case "/$path/" in *"/../"*) die "refusing tar-slip path in archive: $path" ;; esac
    if [ "$check_forbidden" -eq 1 ]; then
      base="${path##*/}"; lower="${base,,}"
      if [[ "$lower" =~ ^(libcuda\.so.*|libnvidia-ml\.so.*|libcudart\.so.*|nvcuda\.dll|nvml\.dll|cudart64_.*\.dll)$ ]]; then
        die "refusing forbidden binary in release archive: $path"
      fi
    fi
  done <<< "$paths"
}

# 2. Staging dir (never touches INSTALL_DIR under --dry-run)
if [ "$DRY_RUN" -eq 1 ]; then
  TMP_DIR="$(mktemp -d)"
else
  INSTALL_PARENT="$(dirname -- "$INSTALL_DIR")"
  mkdir -p -- "$INSTALL_PARENT"
  TMP_DIR="$(mktemp -d "$INSTALL_PARENT/.elysium-install.XXXXXX")"
fi

# 3. Fetch & validate release.json
if [ "$TAG" = "latest" ]; then MANIFEST_URL="https://github.com/$REPO/releases/latest/download/release.json"
else MANIFEST_URL="https://github.com/$REPO/releases/download/$TAG/release.json"; fi
printf '[Project Elysium] Fetching release manifest: %s\n' "$MANIFEST_URL"
curl -fsSL --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 120 -o "$TMP_DIR/release.json" "$MANIFEST_URL"

PARSED="$(parse_manifest "$TMP_DIR/release.json" "$PLATFORM")" || die "failed to resolve $PLATFORM asset from release.json"
MANIFEST_TAG="$(printf '%s\n' "$PARSED" | sed -n '1p')"
ASSET_NAME="$(printf '%s\n' "$PARSED" | sed -n '2p')"
ASSET_SHA="$(printf '%s\n' "$PARSED" | sed -n '3p')"

[[ "$MANIFEST_TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || die "invalid tag in release.json: $MANIFEST_TAG"
if [ "$TAG" != "latest" ] && [ "$MANIFEST_TAG" != "$TAG" ]; then die "manifest tag $MANIFEST_TAG does not match --tag $TAG"; fi
[[ "$ASSET_NAME" =~ ^basalt-v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?-linux-(x64|arm64)\.tar\.gz$ ]] || die "invalid asset name: $ASSET_NAME"
[[ "$ASSET_SHA" =~ ^[0-9a-f]{64}$ ]] || die "invalid SHA-256 in release.json: $ASSET_SHA"
ARCHIVE_URL="https://github.com/$REPO/releases/download/$MANIFEST_TAG/$ASSET_NAME"

if [ "$DRY_RUN" -eq 1 ]; then
  printf 'Platform   : %s\nTag        : %s\nAsset      : %s\nURL        : %s\nSHA-256    : %s\nInstallDir : %s\n' \
    "$PLATFORM" "$MANIFEST_TAG" "$ASSET_NAME" "$ARCHIVE_URL" "$ASSET_SHA" "$INSTALL_DIR"
  exit 0
fi

# 4. Download, fail-closed SHA-256 verify, Tar-Slip validate & extract
ARCHIVE="$TMP_DIR/$ASSET_NAME"
printf '[Project Elysium] Downloading %s...\n' "$ASSET_NAME"
curl -fsSL --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 600 -o "$ARCHIVE" "$ARCHIVE_URL"
verify_sha256 "$ARCHIVE" "$ASSET_SHA"
validate_tar_archive "$ARCHIVE" 1

mkdir -p -- "$TMP_DIR/stage"
tar --no-same-owner -xzf "$ARCHIVE" -C "$TMP_DIR/stage"

STAGED_ROOT=""; top_count=0
for entry in "$TMP_DIR/stage"/*; do
  [ -e "$entry" ] || continue
  top_count=$((top_count + 1))
  if [ -d "$entry" ]; then STAGED_ROOT="$entry"; fi
done
[ "$top_count" -eq 1 ] && [ -n "$STAGED_ROOT" ] || die "release archive must contain exactly one top-level folder"
[ -x "$STAGED_ROOT/bin/basalt" ] || die "staged release is missing executable bin/basalt"
[ -f "$STAGED_ROOT/THIRD_PARTY_LICENSES" ] || die "staged release is missing THIRD_PARTY_LICENSES"

cb_count=0; lt_count=0; cb_maj=""; lt_maj=""
for f in "$STAGED_ROOT/bin"/*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  base="${f##*/}"
  if [[ "$base" =~ ^libcublas\.so\.([0-9]+)$ ]]; then cb_count=$((cb_count + 1)); cb_maj="${BASH_REMATCH[1]}"
  elif [[ "$base" =~ ^libcublasLt\.so\.([0-9]+)$ ]]; then lt_count=$((lt_count + 1)); lt_maj="${BASH_REMATCH[1]}"
  fi
done
[ "$cb_count" -eq 1 ] && [ "$lt_count" -eq 1 ] && [ "$cb_maj" = "$lt_maj" ] || die "staged release must include matching app-local bin/libcublas.so.<M> and bin/libcublasLt.so.<M>"

# 5. Atomic swap preserving user config
BACKUP="$TMP_DIR/prev"; HAD_PREV=0; SWAPPED=0
if [ -L "$INSTALL_DIR" ] || { [ -e "$INSTALL_DIR" ] && [ ! -d "$INSTALL_DIR" ]; }; then die "refusing to replace non-directory or symlink at $INSTALL_DIR"; fi
if [ -e "$INSTALL_DIR" ]; then
  for cfg in basalt_config.json basalt_config.prev.json; do
    if [ -f "$INSTALL_DIR/$cfg" ] && [ ! -L "$INSTALL_DIR/$cfg" ]; then cp -p -- "$INSTALL_DIR/$cfg" "$STAGED_ROOT/$cfg"; fi
  done
  for tf in "$INSTALL_DIR"/basalt_config.totals*.json; do
    if [ -f "$tf" ] && [ ! -L "$tf" ]; then cp -p -- "$tf" "$STAGED_ROOT/${tf##*/}"; fi
  done
  mv -- "$INSTALL_DIR" "$BACKUP"; HAD_PREV=1; SWAPPED=1
fi
mv -- "$STAGED_ROOT" "$INSTALL_DIR" || die "failed to install into $INSTALL_DIR"

# 6. Pinned SHA-256-verified uv 0.12.19 bootstrap (zero remote script piping)
if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
else
  UV_ARCHIVE="$TMP_DIR/uv-$UV_TRIPLE.tar.gz"
  printf '[Project Elysium] Downloading pinned uv 0.12.19 (%s)...\n' "$UV_TRIPLE"
  curl -fsSL --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 300 -o "$UV_ARCHIVE" \
    "https://github.com/astral-sh/uv/releases/download/0.12.19/uv-$UV_TRIPLE.tar.gz"
  verify_sha256 "$UV_ARCHIVE" "$UV_SHA256"
  validate_tar_archive "$UV_ARCHIVE" 0
  mkdir -p -- "$TMP_DIR/uv"
  tar --no-same-owner -xzf "$UV_ARCHIVE" -C "$TMP_DIR/uv"
  SRC_UV="$TMP_DIR/uv/uv-$UV_TRIPLE/uv"
  [ -f "$SRC_UV" ] && [ ! -L "$SRC_UV" ] || die "uv binary missing in pinned uv archive"
  mkdir -p -- "$INSTALL_DIR/tools/uv"
  cp -- "$SRC_UV" "$INSTALL_DIR/tools/uv/uv"
  chmod 0755 -- "$INSTALL_DIR/tools/uv/uv"
  UV_BIN="$INSTALL_DIR/tools/uv/uv"
fi

printf '[Project Elysium] Syncing Python server environment (.venv)...\n'
(cd -- "$INSTALL_DIR" && env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV "$UV_BIN" sync --locked --inexact --no-dev)

# 7. Safe shell-escaped app-local cuBLAS dynamic-loader wrappers & doctor check
write_wrapper() {
  local name="$1" target="$2"
  local dst="$BIN_DIR/$name"
  local tmp_wrap
  tmp_wrap="$(mktemp "$BIN_DIR/.${name}.XXXXXX")"
  {
    printf '#!/usr/bin/env bash\nset -euo pipefail\n'
    printf 'BASE=%q\n' "$INSTALL_DIR"
    printf 'export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$BASE/bin"\n'
    printf 'exec "$BASE/bin/%s" "$@"\n' "$target"
  } > "$tmp_wrap"
  chmod 0755 -- "$tmp_wrap"
  mv -f -- "$tmp_wrap" "$dst"
}

NEED_PATH_HINT=0
if [ "$NO_PATH" -eq 0 ]; then
  mkdir -p -- "$BIN_DIR"
  write_wrapper basalt basalt
  write_wrapper basalt-bench basalt-bench
  case ":$PATH:" in *":$BIN_DIR:"*) ;; *) NEED_PATH_HINT=1 ;; esac
fi
if [ "$HAD_PREV" -eq 1 ] && [ -d "$BACKUP/models" ] && [ ! -L "$BACKUP/models" ] && [ ! -e "$INSTALL_DIR/models" ]; then
  MODELS_MOVED=1
  mv -- "$BACKUP/models" "$INSTALL_DIR/models"
fi
INSTALL_DONE=1
if [ "$NO_PATH" -eq 0 ]; then
  "$BIN_DIR/basalt" doctor || true
else
  LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$INSTALL_DIR/bin" "$INSTALL_DIR/bin/basalt" doctor || true
fi

printf '\n[Project Elysium] Installed to %s\n' "$INSTALL_DIR"
if [ "$NEED_PATH_HINT" -eq 1 ]; then
  printf 'Add to PATH first (and your shell profile):\n  export PATH="%s:$PATH"\n' "$BIN_DIR"
fi
if [ "$NO_PATH" -eq 0 ]; then
  printf 'Next steps:\n  basalt serve --open\n  basalt models\n  basalt connect claude --exec\n'
else
  printf 'Next steps:\n  %s/bin/basalt serve --open\n  %s/bin/basalt models\n  %s/bin/basalt connect claude --exec\n' \
    "$INSTALL_DIR" "$INSTALL_DIR" "$INSTALL_DIR"
fi
