#!/usr/bin/env bash
set -euo pipefail
sim_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$sim_project/scripts/hero_openvino.sh"
hero_resolve_openvino "$sim_project"
if [[ -n "$hero_openvino_lib_dir" ]]; then
  export LD_LIBRARY_PATH="$hero_openvino_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
cd "$sim_project"
if [[ ! -x ./build-hero-sim/hero_sim ]]; then
  echo 'Build first: ./scripts/build_hero_sim.sh' >&2
  exit 1
fi
sim_dependencies="$(ldd ./build-hero-sim/hero_sim 2>&1)"
if [[ "$sim_dependencies" == *"not found"* ]]; then
  printf 'hero_sim 缺少动态库：\n%s\n' "$sim_dependencies" >&2
  printf '请恢复本工程 .deps/openvino-cpp，或设置 HERO_OPENVINO_DIR 指向兼容的 OpenVINO C++ Runtime，再执行 scripts/build_hero_sim.sh。\n' >&2
  exit 1
fi
exec ./build-hero-sim/hero_sim "$@"
