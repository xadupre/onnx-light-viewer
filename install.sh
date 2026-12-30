#!/usr/bin/env bash
# Builds and installs this checkout into VS Code.
set -euo pipefail

usage() {
  printf 'Usage: %s [--local] [--help]\n' "${0##*/}"
  printf '%s\n' \
    'Build and install this checkout with the SDK versions pinned in CMakeLists.txt.' \
    '--local  link the SDKs already built in ../onnx-light and ../onnx-light-cpu' \
    '         without compiling them again.' \
    'Set CODE to select the VS Code CLI (default: code).'
}

local_sdk=0
if (( $# == 1 )); then
  case "$1" in
    --help | -h)
      usage
      exit 0
      ;;
    --local)
      local_sdk=1
      ;;
  esac
fi
if (( $# > 0 && ! local_sdk )); then
  printf 'Unexpected argument: %s\n' "$1" >&2
  usage >&2
  exit 2
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$ROOT"
unset ONNX_LIGHT_VIEWER_SDK_VERSION
if (( local_sdk )); then
  source "$ROOT/scripts/local-sdks.sh"
  require_local_sdks "$ROOT"
else
  unset ONNX_LIGHT_VIEWER_USE_LOCAL_SDK
fi

CODE="${CODE:-code}"

for tool in node npm cmake "$CODE"; do
  if ! command -v "$tool" > /dev/null 2>&1; then
    printf 'Required command not found: %s\n' "$tool" >&2
    exit 1
  fi
done

case "$(uname -s)" in
  Linux) platform=linux ;;
  Darwin) platform=darwin ;;
  MINGW* | MSYS* | CYGWIN*) platform=win32 ;;
  *) echo "Unsupported operating system: $(uname -s)" >&2; exit 1 ;;
esac

case "$(uname -m)" in
  x86_64 | amd64) arch=x64 ;;
  aarch64 | arm64) arch=arm64 ;;
  *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

if [[ ! -d node_modules || ! -f node_modules/cmake-js/bin/cmake-js ||
      ! -f node_modules/node-addon-api/napi.h || ! -x node_modules/.bin/vsce ||
      ! -d node_modules/esbuild || ! -d node_modules/@xadupre/onnx-graph-viewer ]]; then
  npm ci --cache "$ROOT/build/npm-cache"
fi

mkdir -p "$ROOT/build"
asset="$ROOT/build/onnx-light-viewer-${platform}-${arch}.vsix"
"$ROOT/node_modules/.bin/vsce" package --target "${platform}-${arch}" --out "$asset"
"$CODE" --install-extension "$asset" --force
