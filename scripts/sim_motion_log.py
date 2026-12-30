"""Record coarse chassis motion from the simulator's read-only Talos v2 world data."""

import math
import os
from pathlib import Path
import struct
import sys
import time
from datetime import datetime


# crates/talos-ipc/src/layout.rs: ShmMetaRegion, GroundTruthBatch, GroundTruthTarget
META = Path("/tmp/talos_ipc_meta")
HEADER = struct.Struct("<IIQ")
BATCH = struct.Struct("<QQII8x")
ROBOT = struct.Struct("<QQBB2x4f28x")
WORLD_OFFSET = 1984
MAX_ROBOTS = 16
MAX_GAP_NS = 1_000_000_000


def world_sample(meta, started_ns):
    try:
        with meta.open("rb", buffering=0) as f:
            if os.fstat(f.fileno()).st_size != 3712:
                return None
            header = os.pread(f.fileno(), HEADER.size, 0)
            if len(header) != HEADER.size:
                return None
            magic, version, created = HEADER.unpack(header)
            if (magic, version) != (0x54414C05, 2) or created < started_ns:
                return None
            size = BATCH.size + MAX_ROBOTS * ROBOT.size
            data = os.pread(f.fileno(), size, WORLD_OFFSET)
            # The publisher copies the batch in place, without a read lock.
            if len(data) != size or data != os.pread(f.fileno(), size, WORLD_OFFSET):
                return None
    except FileNotFoundError:
        return None

    seq, stamp, count, _ = BATCH.unpack_from(data)
    if count > MAX_ROBOTS or stamp < created or not 0 <= time.time_ns() - stamp <= MAX_GAP_NS:
        return None
    robots = {}
    for i in range(count):
        frame, ts, team, label, x, y, _, yaw_rate = ROBOT.unpack_from(data, BATCH.size + i * ROBOT.size)
        if (frame, ts) != (seq, stamp):
            return None
        key = (team, label)
        # A repeated team/number has no unique identity in this protocol.
        valid = key not in robots and all(map(math.isfinite, (x, y, yaw_rate)))
        robots[key] = (x, y, yaw_rate) if valid else None
    return stamp, {k: v for k, v in robots.items() if v is not None}


def motion(previous, current, dt):
    speed = math.hypot(current[0] - previous[0], current[1] - previous[1]) / dt
    translating = speed >= 0.02
    turning = abs(current[2]) >= 0.05
    if translating:
        return "moving_and_turning" if turning else "moving"
    return "turning_in_place" if turning else "stationary"


def record(meta, log, parent, started_ns):
    previous, states = {}, {}
    last_stamp = 0

    def emit(stamp, key, state):
        tick = datetime.fromtimestamp(stamp // 1_000_000_000)
        ms = stamp // 1_000_000 % 1000
        team, label = key
        print(f"[{tick:%Y-%m-%d %H:%M:%S}.{ms:03d}] team={team} robot={label} state={state}",
              file=log, flush=True)

    while os.getppid() == parent:
        sample = world_sample(meta, started_ns)
        if last_stamp and time.time_ns() - last_stamp > MAX_GAP_NS:
            for key in states:
                emit(last_stamp + MAX_GAP_NS, key, "unknown")
            previous, states, last_stamp = {}, {}, 0
        if sample and sample[0] > last_stamp:
            stamp, robots = sample
            for key in states.keys() - robots.keys():
                emit(stamp, key, "unknown")
                del states[key]
            dt = (stamp - last_stamp) / 1e9
            for key in robots.keys() & previous.keys():
                state = motion(previous[key], robots[key], dt)
                if states.get(key) != state:
                    emit(stamp, key, state)
                    states[key] = state
            previous, last_stamp = robots, stamp
        time.sleep(0.1)


if __name__ == "__main__":
    parent, started = map(int, sys.argv[1:3])
    directory = Path(sys.argv[3])
    try:
        directory.mkdir(parents=True, exist_ok=True)
        name = datetime.fromtimestamp(started / 1e9).strftime("%Y-%m-%d_%H-%M-%S")
        path = directory / f"{name}_{parent}.log"
        with path.open("x", encoding="utf-8") as log:
            print(f"底盘运动日志：{path}", file=sys.stderr, flush=True)
            print("# team=0 red, team=1 blue; stationary: planar speed <0.02 m/s "
                  "and absolute yaw rate <0.05 rad/s", file=log, flush=True)
            record(META, log, parent, started)
    except OSError as error:
        print(f"底盘运动日志写入中止：{error}", file=sys.stderr)
    except KeyboardInterrupt:
        pass
