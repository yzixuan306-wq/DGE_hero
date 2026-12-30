#!/usr/bin/env bash
# Shared by the build and launch scripts. Do not depend on a sibling project's name.
hero_resolve_openvino() {
  local hero_root="$1"
  local hero_config hero_lib
  local -a hero_configs=()
  if [[ -n "${HERO_OPENVINO_DIR:-}" ]]; then
    # Accept either the CMake directory, runtime directory, or archive root.
    hero_configs+=("$HERO_OPENVINO_DIR/OpenVINOConfig.cmake"
      "$HERO_OPENVINO_DIR/cmake/OpenVINOConfig.cmake"
      "$HERO_OPENVINO_DIR/runtime/cmake/OpenVINOConfig.cmake")
  else
    hero_configs+=("$hero_root/.deps/openvino-cpp/runtime/cmake/OpenVINOConfig.cmake")
    for hero_config in "$hero_root"/../*/.deps/openvino-cpp/runtime/cmake/OpenVINOConfig.cmake; do
      [[ -f "$hero_config" ]] && hero_configs+=("$hero_config")
    done
  fi
  hero_openvino_cmake_dir=""
  hero_openvino_lib_dir=""
  for hero_config in "${hero_configs[@]}"; do
    [[ -f "$hero_config" ]] || continue
    for hero_lib in "$(dirname -- "$hero_config")/../lib/intel64" \
                    "$(dirname -- "$hero_config")/../lib" \
                    "$(dirname -- "$hero_config")/../libs"; do
      if [[ -f "$hero_lib/libopenvino.so" ]]; then
        hero_openvino_cmake_dir="$(cd -- "$(dirname -- "$hero_config")" && pwd -P)"
        hero_openvino_lib_dir="$(cd -- "$hero_lib" && pwd -P)"
        return 0
      fi
    done
  done
  if [[ -n "${HERO_OPENVINO_DIR:-}" ]]; then
    printf 'OpenVINO CMake package or runtime library not found under HERO_OPENVINO_DIR=%s\n' "$HERO_OPENVINO_DIR" >&2
    return 1
  fi
  # A system installation may already be discoverable by CMake and the dynamic loader.
  return 0
}
