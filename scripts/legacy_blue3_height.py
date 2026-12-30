"""Apply blue infantry plate offsets for Hero builds predating TargetArmorHeightOffsets."""

import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import toml as tomllib


def adjust_vehicle(data, offsets):
    magic, version, length, size, kind = struct.unpack_from("<4sIII4s", data)
    if (magic, version, length, kind) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected a GLB 2.0 vehicle with a JSON first chunk")
    model = json.loads(data[20:20 + size])
    # vehicle.glb uses Y-up. The child order differs from the TOML order.
    slots = ("1_ARMOR_ROOT", "3_ARMOR_ROOT", "2_ARMOR_ROOT", "_ARMOR_ROOT")
    nodes = {n["name"]: n for n in model["nodes"] if n.get("name") in slots}
    for name, offset in zip(slots, offsets, strict=True):
        nodes[name]["translation"][1] += offset
    chunk = json.dumps(model, separators=(",", ":"), ensure_ascii=False).encode()
    chunk += b" " * (-len(chunk) % 4)
    payload = data[20 + size:]
    header = struct.pack("<4sIII4s", magic, version, 20 + len(chunk) + len(payload), len(chunk), kind)
    return header + chunk + payload


def main(command):
    profile = Path(os.environ["DAEDALUS_CONFIG"])
    player = tomllib.loads(profile.read_text(encoding="utf-8")).get("player", {})
    offsets = player.get("blue_infantry_armor_height_offsets_m", [0.0] * 4)
    if len(offsets) != 4 or not all(math.isfinite(v) for v in offsets):
        raise ValueError("Expected four finite blue infantry plate offsets")
    # A controlled infantry would share vehicle.glb with the target.
    if not any(offsets) or player.get("model") != "hero":
        os.execv(command[0], command)

    vehicle = Path("assets/vehicle.glb").resolve(strict=True)
    with tempfile.TemporaryFile() as asset:
        asset.write(adjust_vehicle(vehicle.read_bytes(), offsets))
        asset.seek(0)
        os.set_inheritable(asset.fileno(), True)
        print(f"蓝三装甲高度偏移（前右后左，米）{offsets}，仅本次仿真生效", file=sys.stderr)
        os.execvp("bwrap", [
            "bwrap", "--bind", "/", "/", "--dev-bind", "/dev", "/dev",
            "--ro-bind-data", str(asset.fileno()), str(vehicle), "--", *command,
        ])


if __name__ == "__main__":
    main(sys.argv[1:])
