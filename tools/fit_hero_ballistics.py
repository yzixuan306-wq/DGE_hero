#!/usr/bin/env python3
"""Offline Hero 42mm ballistic & offset calibration tool (P1.2).

Matches the exact 2D quadratic-drag RK4 physics + muzzle offset model in tools/ballistics.cpp.
Given multi-distance shooting measurements in CSV format:
  distance,target_height,speed,gimbal_pitch_up,impact_dz[,impact_dy]
where:
  - distance: horizontal range to target (m)
  - target_height: target center height relative to gimbal pivot (m)
  - speed: measured muzzle speed (m/s)
  - gimbal_pitch_up: actual gimbal pitch upward positive (rad)
  - impact_dz: measured impact vertical error (actual_z - target_height, m)
  - impact_dy (optional): measured impact lateral error (m)

Fits (drag [1/m], pitch_offset [rad], yaw_offset [rad]) using zero-dependency Nelder-Mead.
Run with --self-test to verify recovery on synthetic noisy 42mm multi-range data.
"""

import argparse
import csv
import json
import math
from typing import List, Optional, Tuple


def rk4_crossing(
    speed: float,
    pitch: float,
    distance: float,
    gravity: float,
    drag: float,
    muzzle_length: float = 0.0,
    muzzle_offset_z: float = 0.0,
    step: float = 0.002,
    max_time: float = 3.0,
) -> Optional[Tuple[float, float]]:
    cos_p = math.cos(pitch)
    sin_p = math.sin(pitch)
    x = muzzle_length * cos_p
    z = muzzle_length * sin_p + muzzle_offset_z
    if x >= distance:
        return (z, 0.0)
    vx = speed * cos_p
    vz = speed * sin_p

    def deriv(s_vx: float, s_vz: float) -> Tuple[float, float, float, float]:
        v = math.hypot(s_vx, s_vz)
        return (s_vx, s_vz, -drag * v * s_vx, -gravity - drag * v * s_vz)

    steps = int(math.ceil(max_time / step))
    for i in range(steps):
        elapsed = i * step
        dt = min(step, max_time - elapsed)
        k1 = deriv(vx, vz)
        k2 = deriv(vx + 0.5 * dt * k1[2], vz + 0.5 * dt * k1[3])
        k3 = deriv(vx + 0.5 * dt * k2[2], vz + 0.5 * dt * k2[3])
        k4 = deriv(vx + dt * k3[2], vz + dt * k3[3])
        nx = x + dt * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0
        nz = z + dt * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0
        nvx = vx + dt * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6.0
        nvz = vz + dt * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) / 6.0
        if nvx <= 0:
            return None
        if nx >= distance:
            frac = (distance - x) / (nx - x)
            return (z + frac * (nz - z), elapsed + frac * dt)
        x, z, vx, vz = nx, nz, nvx, nvz
    return None


def nelder_mead_2d(fn, x0: Tuple[float, float], step=(0.005, 0.01), max_iter: int = 300, tol: float = 1e-10):
    simplex = [
        [x0[0], x0[1]],
        [x0[0] + step[0], x0[1]],
        [x0[0], x0[1] + step[1]],
    ]
    vals = [fn(p[0], p[1]) for p in simplex]
    for _ in range(max_iter):
        order = sorted(range(3), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if max(abs(vals[i] - vals[0]) for i in (1, 2)) < tol:
            break
        cx = 0.5 * (simplex[0][0] + simplex[1][0])
        cy = 0.5 * (simplex[0][1] + simplex[1][1])
        xr = [cx + (cx - simplex[2][0]), cy + (cy - simplex[2][1])]
        vr = fn(xr[0], xr[1])
        if vals[0] <= vr < vals[1]:
            simplex[2], vals[2] = xr, vr
        elif vr < vals[0]:
            xe = [cx + 2.0 * (xr[0] - cx), cy + 2.0 * (xr[1] - cy)]
            ve = fn(xe[0], xe[1])
            if ve < vr:
                simplex[2], vals[2] = xe, ve
            else:
                simplex[2], vals[2] = xr, vr
        else:
            xc = [cx + 0.5 * (simplex[2][0] - cx), cy + 0.5 * (simplex[2][1] - cy)]
            vc = fn(xc[0], xc[1])
            if vc < vals[2]:
                simplex[2], vals[2] = xc, vc
            else:
                for i in (1, 2):
                    simplex[i] = [
                        simplex[0][0] + 0.5 * (simplex[i][0] - simplex[0][0]),
                        simplex[0][1] + 0.5 * (simplex[i][1] - simplex[0][1]),
                    ]
                    vals[i] = fn(simplex[i][0], simplex[i][1])
    return simplex[0][0], simplex[0][1], vals[0]


def fit_shots(
    rows: List[dict],
    gravity: float = 9.7833,
    muzzle_length: float = 0.0,
    muzzle_offset_z: float = 0.0,
) -> dict:
    def loss(drag: float, pitch_bias: float) -> float:
        if drag < 0.0 or drag > 0.2 or abs(pitch_bias) > 0.3:
            return 1e9
        total = 0.0
        for r in rows:
            res = rk4_crossing(
                r["speed"],
                r["gimbal_pitch_up"] + pitch_bias,
                r["distance"],
                gravity,
                drag,
                muzzle_length,
                muzzle_offset_z,
            )
            if res is None:
                return 1e8
            pred_z = res[0]
            actual_z = r["target_height"] + r["impact_dz"]
            err = pred_z - actual_z
            total += err * err
        return total / len(rows)

    drag, pitch_bias, mse = nelder_mead_2d(loss, (0.01, 0.0))
    # pitch_bias is (true_barrel_pitch - gimbal_pitch); hero.pitch_offset compensates it with opposite sign.
    pitch_offset = -pitch_bias
    yaw_samples = [
        -math.atan2(r["impact_dy"], r["distance"])
        for r in rows
        if r.get("impact_dy") is not None and r["distance"] > 0.1
    ]
    yaw_offset = sum(yaw_samples) / len(yaw_samples) if yaw_samples else 0.0
    return {
        "drag": drag,
        "pitch_offset": pitch_offset,
        "yaw_offset": yaw_offset,
        "rmse_z_m": math.sqrt(mse),
        "samples": len(rows),
    }


def self_test() -> None:
    true_drag = 0.0115
    true_pitch_offset = 0.012  # barrel shoots 0.012 rad low -> pitch_offset = +0.012
    true_yaw_offset = -0.006
    muzzle_length = 0.42
    muzzle_offset_z = 0.04
    gravity = 9.7833

    rows = []
    for dist, speed, target_h, cmd_pitch in [
        (3.0, 15.2, 0.0, 0.08),
        (5.0, 15.0, 0.1, 0.15),
        (7.0, 14.8, 0.2, 0.22),
        (9.0, 15.1, -0.1, 0.28),
    ]:
        actual_barrel_pitch = cmd_pitch - true_pitch_offset
        crossing = rk4_crossing(
            speed, actual_barrel_pitch, dist, gravity, true_drag, muzzle_length, muzzle_offset_z
        )
        assert crossing is not None
        actual_z = crossing[0]
        rows.append(
            {
                "distance": dist,
                "target_height": target_h,
                "speed": speed,
                "gimbal_pitch_up": cmd_pitch,
                "impact_dz": actual_z - target_h,
                "impact_dy": -dist * math.tan(true_yaw_offset),
            }
        )

    fitted = fit_shots(rows, gravity=gravity, muzzle_length=muzzle_length, muzzle_offset_z=muzzle_offset_z)
    assert abs(fitted["drag"] - true_drag) < 1e-4, f"drag mismatch: {fitted}"
    assert abs(fitted["pitch_offset"] - true_pitch_offset) < 1e-4, f"pitch mismatch: {fitted}"
    assert abs(fitted["yaw_offset"] - true_yaw_offset) < 1e-4, f"yaw mismatch: {fitted}"
    assert fitted["rmse_z_m"] < 1e-4, f"rmse too high: {fitted}"
    print("fit_hero_ballistics self-test passed:", json.dumps(fitted, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Hero 42mm drag and pitch/yaw offsets from shot logs.")
    parser.add_argument("csv_path", nargs="?", help="Input CSV with shot measurements")
    parser.add_argument("--gravity", type=float, default=9.7833)
    parser.add_argument("--muzzle-length", type=float, default=0.0)
    parser.add_argument("--muzzle-offset-z", type=float, default=0.0)
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.csv_path:
        parser.error("Provide csv_path or --self-test")

    rows = []
    with open(args.csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "distance": float(row["distance"]),
                    "target_height": float(row["target_height"]),
                    "speed": float(row["speed"]),
                    "gimbal_pitch_up": float(row["gimbal_pitch_up"]),
                    "impact_dz": float(row["impact_dz"]),
                    "impact_dy": float(row["impact_dy"]) if row.get("impact_dy") else None,
                }
            )
    if len(rows) < 2:
        raise SystemExit("Need at least 2 shot rows at different distances to fit drag and pitch_offset")
    result = fit_shots(rows, args.gravity, args.muzzle_length, args.muzzle_offset_z)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
