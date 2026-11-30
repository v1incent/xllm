#!/usr/bin/env bash
set -euo pipefail
tool_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
library=${1:?Usage: build_runner.sh LIBXLLM OUTPUT_DIR ENVIRONMENT_ID XLLM_ROOT [rec|fixed_prefix]}
output=${2:?An unused absolute output directory is required}
environment_id=${3:?Environment identity is required}
repo=${4:-${XLLM_ROOT:-}}
[[ -n "$repo" ]] || { printf 'Explicit XLLM_ROOT is required for the standalone framework\n' >&2; exit 2; }
repo=$(cd -- "$repo" && pwd)
runner_kind=${5:-rec}
case "$runner_kind" in
  rec) runner_name=rec_runner ;;
  fixed_prefix) runner_name=fixed_prefix_runner ;;
  *) printf 'Unsupported runner kind: %s\n' "$runner_kind" >&2; exit 2 ;;
esac
[[ "$output" == /* ]] || { printf 'Output must be absolute\n' >&2; exit 2; }
[[ ! -e "$output" ]] || { printf 'Output already exists\n' >&2; exit 2; }
test -f "$library"
library_dir=$(cd -- "$(dirname -- "$library")" && pwd)
json_include=${JSON_INCLUDE:-"$repo/third_party/xllm_ops/third_party/json/single_include"}
test -f "$json_include/nlohmann/json.hpp"
mkdir -p "$output"
export LD_LIBRARY_PATH="$library_dir:${LD_LIBRARY_PATH:-}"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror \
  -pthread -I"$repo" -I"$json_include" "$tool_root/cpp/$runner_name.cpp" \
  -L"$library_dir" -Wl,-rpath,"$library_dir" \
  -Wl,-rpath-link,"$LD_LIBRARY_PATH" -lxllm -o "$output/$runner_name" \
  > "$output/build.log" 2>&1
bash "$tool_root/run_regression.sh" bundle-register \
  --library "$library" --runner "$output/$runner_name" --runner-kind "$runner_kind" \
  --headers "$repo/xllm/c_api" --environment-id "$environment_id" \
  --out "$output/bundle.json" > "$output/bundle_register.log"
