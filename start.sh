#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s [--local | --version VERSION] [--help]\n' "${0##*/}"
    printf '%s\n' \
        'Build with the SDK versions pinned in CMakeLists.txt, then launch desktop VS Code.' \
        '--local  link the SDKs already built in ../onnx-light and ../onnx-light-cpu' \
        '         without compiling them again.' \
        '--version VERSION  use the prebuilt C++ GitHub releases of both SDKs.'
}

local_sdk=0
sdk_version=""
invalid_arguments() {
    printf 'Unexpected argument: %s\n' "$1" >&2
    usage >&2
    exit 2
}

case $# in
    0) ;;
    1)
        case "$1" in
            --help | -h)
                usage
                exit 0
                ;;
            --local) local_sdk=1 ;;
            --version)
                printf '%s\n' '--version requires a GitHub release version.' >&2
                usage >&2
                exit 2
                ;;
            *) invalid_arguments "$1" ;;
        esac
        ;;
    2)
        [[ "$1" == "--version" ]] || invalid_arguments "$2"
        sdk_version="$2"
        if [[ ! "$sdk_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)*([-+][0-9A-Za-z._-]+)?$ ]]; then
            printf 'Invalid GitHub release version: %s\n' "$sdk_version" >&2
            exit 2
        fi
        ;;
    *) invalid_arguments "$1" ;;
esac

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$ROOT"
if [[ -n "$sdk_version" ]]; then
    export ONNX_LIGHT_VIEWER_SDK_VERSION="$sdk_version"
else
    unset ONNX_LIGHT_VIEWER_SDK_VERSION
fi
if (( local_sdk )); then
    source "$ROOT/scripts/local-sdks.sh"
    require_local_sdks "$ROOT"
else
    unset ONNX_LIGHT_VIEWER_USE_LOCAL_SDK
fi

for tool in node npm cmake code; do
    if ! command -v "$tool" > /dev/null 2>&1; then
        printf 'Required command not found: %s\n' "$tool" >&2
        exit 1
    fi
done

CODE=""
while IFS= read -r candidate; do
    if [[ "$candidate" != */remote-cli/* ]]; then
        CODE="$candidate"
        break
    fi
done < <(type -a -p code)

if [[ -z "$CODE" ]]; then
    printf '%s\n' \
        'The remote VS Code CLI cannot launch an extension development window.' \
        'Add the desktop VS Code bin directory to PATH, or run from a local terminal.' >&2
    exit 1
fi

if [[ ! -d node_modules || ! -f node_modules/cmake-js/bin/cmake-js ||
      ! -f node_modules/node-addon-api/napi.h || ! -d node_modules/esbuild ||
      ! -d node_modules/@xadupre/onnx-graph-viewer ]]; then
    npm ci --cache "$ROOT/build/npm-cache"
fi
npm run compile

exec env -u VSCODE_IPC_HOOK_CLI "$CODE" \
    --new-window --disable-extensions --extensionDevelopmentPath="$ROOT" \
    "$ROOT/.vscode/development.code-workspace" "$ROOT/test/models/relu.onnx"
