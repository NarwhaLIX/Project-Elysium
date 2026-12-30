#!/usr/bin/env bash
# Zero-build Linux launcher for Project Elysium (packed at archive root as start-here.sh).
set -euo pipefail

export PYTHONUTF8=1
BASE="$(cd -- "$(dirname -- "$0")" && pwd)"

if [ ! -x "$BASE/bin/basalt" ]; then
  printf '[Project Elysium] Error: %s/bin/basalt was not found or is not executable.\n' "$BASE" >&2
  printf 'Download a prebuilt release archive or build from source before running start-here.sh.\n' >&2
  exit 1
fi

export LD_LIBRARY_PATH="$BASE/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ ! -x "$BASE/.venv/bin/python" ]; then
  UV=""
  if [ -x "$BASE/tools/uv/uv" ]; then
    UV="$BASE/tools/uv/uv"
  elif command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
  else
    printf '[Project Elysium] Error: uv was not found on PATH and %s/tools/uv/uv is absent.\n' "$BASE" >&2
    printf 'Install Project Elysium (with pinned uv 0.12.19):\n' >&2
    printf '  curl -fsSL --proto '\''=https'\'' --tlsv1.2 https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh -o /tmp/elysium-install.sh && bash /tmp/elysium-install.sh\n' >&2
    printf 'Or install uv from https://docs.astral.sh/uv/getting-started/installation/ and re-run start-here.sh.\n' >&2
    exit 1
  fi
  printf '[Project Elysium] First launch: setting up Python server environment (.venv)...\n'
  (cd -- "$BASE" && env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV "$UV" sync --locked --inexact --no-dev)
fi

exec "$BASE/bin/basalt" serve --open "$@"
