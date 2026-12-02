#!/usr/bin/env bash
set -euo pipefail
sim_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$sim_project/scripts/hero_openvino.sh"
hero_resolve_openvino "$sim_project"
sim_ov_args=()
if [[ -n "$hero_openvino_cmake_dir" ]]; then
  sim_ov_args+=("-DOpenVINO_DIR=$hero_openvino_cmake_dir")
fi
sim_build="$sim_project/build-hero-sim"
if [[ -f "$sim_build/CMakeCache.txt" ]]; then
  sim_cached_source="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$sim_build/CMakeCache.txt")"
  if [[ -n "$sim_cached_source" && "$sim_cached_source" != "$sim_project" ]]; then
    sim_previous="$(mktemp -d "$sim_project/build-hero-sim-before-relocation-XXXXXXXX")"
    mv -- "$sim_build" "$sim_previous/build-hero-sim"
    printf 'Preserved build cache from previous location: %s\n' "$sim_previous/build-hero-sim"
  fi
fi
cmake -S "$sim_project" -B "$sim_build" -DSP_HERO_SIM_ONLY=ON \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release "${sim_ov_args[@]}" "$@"
cmake --build "$sim_build" -j "${HERO_BUILD_JOBS:-2}"
ctest --test-dir "$sim_build" --output-on-failure
