#!/usr/bin/env bash

require_local_sdks() {
    local root="$1" sdk
    for sdk in onnx-light onnx-light-cpu; do
        if [[ ! -f "$root/../$sdk/CMakeLists.txt" ]]; then
            printf 'Required local SDK not found: %s/../%s\n' "$root" "$sdk" >&2
            return 1
        fi
    done
    export ONNX_LIGHT_VIEWER_USE_LOCAL_SDK=1
}
