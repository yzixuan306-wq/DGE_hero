#!/usr/bin/env bash
set -euo pipefail
sim_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
sim_host="${HERO_SIM_HOST_DIR:-$HOME/Demo/simulation/simualation_demo/DGE_hero}"
sim_directory="${DAEDALUS_DIR:-$HOME/Demo/simulation/bevy_robomaster_simulator-master}"
sim_binary="${HERO_SIM_BINARY:-}"
export DAEDALUS_CONFIG="${DAEDALUS_CONFIG:-$sim_project/configs/hero_sim.toml}"
DAEDALUS_CONFIG="$(realpath -- "$DAEDALUS_CONFIG")"
sim_visibility="$(python3 - "$DAEDALUS_CONFIG" <<'PY'
from pathlib import Path
import sys
try:
    import tomllib
except ModuleNotFoundError:
    import toml as tomllib
config = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("true" if config.get("projectile", {}).get("visible", True) else "false")
PY
)"
supports_projectile_visibility() {
  # Older Bevy executables silently ignore unknown TOML keys.
  LC_ALL=C grep -aqF 'projectile.visible = ' "$1"
}
if [[ -n "$sim_binary" ]]; then
  if [[ "$sim_visibility" == false ]] && ! supports_projectile_visibility "$sim_binary"; then
    printf 'HERO_SIM_BINARY 不支持隐藏弹丸。请取消该环境变量或指定新版本。\n' >&2
    exit 1
  fi
else
  # Keep the old host layout compatible, then look in the simulator's own build.
  for sim_candidate in \
    "$sim_project/build/daedalus/release/dge-hero-daedalus" \
    "$sim_host/build/daedalus/release/dge-hero-daedalus" \
    "$sim_directory/target/release/dge-hero-daedalus" \
    "$sim_directory/target/debug/dge-hero-daedalus" \
    "$sim_host/build/daedalus/debug/dge-hero-daedalus" \
    "$sim_directory/target/release/daedalus" \
    "$sim_directory/target/debug/daedalus"; do
    [[ -x "$sim_candidate" ]] || continue
    if [[ "$sim_visibility" == true ]] || supports_projectile_visibility "$sim_candidate"; then
      sim_binary="$sim_candidate"
      break
    fi
  done
fi
if [[ ! -x "$sim_binary" ]]; then
  printf '未找到符合当前弹丸显示设置的仿真程序。请检查 HERO_SIM_BINARY 或在 %s 中执行 cargo build --bin daedalus\n' "$sim_directory" >&2
  exit 1
fi
if [[ ! -d "$sim_directory/assets" ]]; then
  printf '找不到仿真资源目录：%s/assets；请设置 DAEDALUS_DIR 为仿真工程根目录。\n' "$sim_directory" >&2
  exit 1
fi
sim_binary_dir="$(cd -- "$(dirname -- "$sim_binary")" && pwd -P)"
sim_binary="$sim_binary_dir/$(basename -- "$sim_binary")"
sim_rust_lib="$(rustc --print target-libdir)"
export LD_LIBRARY_PATH="$sim_binary_dir/deps:$sim_rust_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sim_dependencies="$(ldd "$sim_binary" 2>&1)"
if [[ "$sim_dependencies" == *"not found"* ]]; then
  printf '仿真器缺少动态库：\n%s\n' "$sim_dependencies" >&2
  exit 1
fi
printf '启动仿真器：%s\n场景配置 projectile.visible = %s\n' "$sim_binary" "$sim_visibility" >&2
if [[ "${sim_binary##*/}" == daedalus ]]; then
  printf '通用 Bevy 版本没有 Hero 预测叠加。如需检测预览，请使用 ./scripts/run_hero_sim.sh --display\n' >&2
fi
cd "$sim_directory"
motion_start_ns="$(date +%s%N)"
python3 "$sim_project/scripts/sim_motion_log.py" "$$" "$motion_start_ns" "$sim_project/logs/motion" &
# Older Hero builds ignore the per-plate fields. Keep the original overlay binary
# and expose the adjusted blue infantry asset only to this simulator process.
if ! LC_ALL=C grep -aqF 'blue_infantry_armor_height_offsets_m' "$sim_binary"; then
  exec python3 "$sim_project/scripts/legacy_blue3_height.py" "$sim_binary" "$@"
fi
exec "$sim_binary" "$@"
