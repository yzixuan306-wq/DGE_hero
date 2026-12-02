#!/usr/bin/env bash
set -euo pipefail
sim_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
sim_host="${HERO_SIM_HOST_DIR:-$HOME/Demo/simulation/simualation_demo/DGE_hero}"
sim_directory="${DAEDALUS_DIR:-$HOME/Demo/simulation/bevy_robomaster_simulator-master}"
sim_binary="${HERO_SIM_BINARY:-$sim_host/build/daedalus/release/dge-hero-daedalus}"
if [[ ! -x "$sim_binary" ]]; then
  printf 'Set HERO_SIM_BINARY to the existing dge-hero-daedalus executable.\n' >&2
  exit 1
fi
sim_binary_dir="$(cd -- "$(dirname -- "$sim_binary")" && pwd -P)"
sim_rust_lib="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/lib"
export LD_LIBRARY_PATH="$sim_binary_dir/deps:$sim_rust_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DAEDALUS_CONFIG="${DAEDALUS_CONFIG:-$sim_project/configs/hero_sim.toml}"
cd "$sim_directory"
exec "$sim_binary" "$@"
