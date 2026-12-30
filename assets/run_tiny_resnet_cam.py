#!/usr/bin/env python3
"""Run tiny_resnet.onnx live on the computer webcam using OpenCV DNN."""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_LABELS = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "outpost",
    "guard",
    "base",
    "negative",
]

PREPROCESS_MODES = [
    "Gray (raw)",
    "Gray (invert)",
    "Otsu binary",
    "Otsu binary (invert)",
]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def preprocess_roi(roi_bgr: np.ndarray, mode: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert BGR ROI to (1, 1, 32, 32) float32 blob and uint8 32x32 preview."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if mode == 0:  # Gray (raw): white pattern on dark background
        proc = gray
    elif mode == 1:  # Gray (invert): dark pattern on bright background
        proc = 255 - gray
    elif mode == 2:  # Otsu binary
        _, proc = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # Otsu binary (invert)
        _, proc = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    resized = cv2.resize(proc, (32, 32), interpolation=cv2.INTER_AREA)
    blob = (resized.astype(np.float32) / 255.0).reshape(1, 1, 32, 32)
    return blob, resized


def open_camera(cam_index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cam_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def draw_hud(
    frame: np.ndarray,
    probs: np.ndarray,
    labels: list[str],
    preview_32: np.ndarray,
    roi_rect: tuple[int, int, int, int] | None,
    mode: int,
    full_frame: bool,
    infer_ms: float,
    fps: float,
    cam_index: int,
) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]

    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    top_label = labels[top_idx] if top_idx < len(labels) else f"cls_{top_idx}"
    is_neg = top_idx == len(probs) - 1

    # Draw ROI box
    if roi_rect is not None and not full_frame:
        x1, y1, x2, y2 = roi_rect
        box_color = (160, 160, 160) if is_neg else (0, 255, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(
            vis,
            f"ROI {x2 - x1}x{y2 - y1}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2,
            cv2.LINE_AA,
        )

    # Semi-transparent panel on the left
    panel_w = min(330, w // 2)
    panel_h = min(h, 395)
    overlay = vis.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)

    # Top prediction header
    pred_color = (180, 180, 180) if is_neg else (0, 255, 120)
    cv2.putText(
        vis,
        f"Pred: [{top_idx}] {top_label} ({top_conf * 100:.1f}%)",
        (22, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        pred_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Mode: {PREPROCESS_MODES[mode]}",
        (22, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    region_str = "Full Frame" if full_frame else "Center ROI"
    cv2.putText(
        vis,
        f"Cam {cam_index} | {region_str} | {infer_ms:.1f}ms | {fps:.1f} FPS",
        (22, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 220, 255),
        1,
        cv2.LINE_AA,
    )

    # Probability bars for all 9 classes
    bar_x = 130
    bar_max_w = panel_w - 135
    for i, prob in enumerate(probs):
        y = 122 + i * 28
        lbl = labels[i] if i < len(labels) else f"cls_{i}"
        txt_color = (0, 255, 120) if i == top_idx else (210, 210, 210)
        cv2.putText(
            vis,
            f"[{i}] {lbl:<8s}",
            (22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            txt_color,
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(vis, (bar_x, y - 12), (bar_x + bar_max_w, y + 2), (60, 60, 60), -1)
        fill_w = int(bar_max_w * float(prob))
        bar_color = (0, 220, 100) if (i == top_idx and not is_neg) else (100, 170, 255)
        if i == len(probs) - 1 and i == top_idx:
            bar_color = (140, 140, 140)
        if fill_w > 0:
            cv2.rectangle(vis, (bar_x, y - 12), (bar_x + fill_w, y + 2), bar_color, -1)
        cv2.putText(
            vis,
            f"{prob * 100:4.1f}%",
            (bar_x + 4, y - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Top-right 32x32 model input preview
    prev_size = 160
    if w > prev_size + 30 and h > prev_size + 40:
        prev_big = cv2.resize(preview_32, (prev_size, prev_size), interpolation=cv2.INTER_NEAREST)
        prev_bgr = cv2.cvtColor(prev_big, cv2.COLOR_GRAY2BGR)
        px = w - prev_size - 16
        py = 34
        cv2.rectangle(vis, (px - 2, py - 24), (px + prev_size + 2, py + prev_size + 2), (20, 20, 20), -1)
        cv2.putText(
            vis,
            "Model Input (32x32)",
            (px + 2, py - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        vis[py : py + prev_size, px : px + prev_size] = prev_bgr
        cv2.rectangle(vis, (px, py), (px + prev_size, py + prev_size), (0, 255, 255), 1)

    # Bottom help bar
    help_text = "[m] Mode  [f] Full/ROI  [+/-] ROI Size  [Click] Move ROI  [r] Reset  [c] Cam  [q/ESC] Quit"
    cv2.rectangle(vis, (0, h - 30), (w, h), (20, 20, 20), -1)
    cv2.putText(
        vis,
        help_text,
        (12, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return vis


def main() -> int:
    default_model = Path(__file__).resolve().parent / "tiny_resnet.onnx"
    parser = argparse.ArgumentParser(description="Run tiny_resnet.onnx on webcam.")
    parser.add_argument("--model", type=str, default=str(default_model), help="Path to ONNX model")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height")
    parser.add_argument("--roi-size", type=int, default=240, help="Initial square ROI size in pixels")
    parser.add_argument("--mode", type=int, default=0, choices=range(len(PREPROCESS_MODES)), help="Initial preprocess mode")
    parser.add_argument("--full-frame", action="store_true", help="Run on full frame instead of ROI")
    parser.add_argument("--labels", type=str, default=",".join(DEFAULT_LABELS), help="Comma-separated 9 class labels")
    parser.add_argument("--headless", action="store_true", help="Print predictions to stdout without GUI window")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        return 1

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    net = cv2.dnn.readNetFromONNX(str(model_path))

    cam_index = args.camera
    cap = open_camera(cam_index, args.width, args.height)
    if not cap.isOpened():
        print(f"Error: failed to open camera {cam_index}", file=sys.stderr)
        return 1

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Loaded model: {model_path}")
    print(f"Opened camera {cam_index} ({actual_w}x{actual_h})")

    mode = args.mode
    full_frame = args.full_frame
    roi_size = max(32, args.roi_size)
    roi_center: list[int] | None = None

    win_name = "tiny_resnet.onnx - Webcam"
    if not args.headless:
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            print("Warning: DISPLAY/WAYLAND_DISPLAY is not set; GUI window may fail to open.", file=sys.stderr)
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, min(actual_w, 1280), min(actual_h, 720))

        def on_mouse(event, x, y, _flags, _param):
            nonlocal roi_center
            if event == cv2.EVENT_LBUTTONDOWN:
                roi_center = [x, y]

        cv2.setMouseCallback(win_name, on_mouse)

    frame_count = 0
    fps = 0.0
    t_prev = time.perf_counter()
    window_shown = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Error: failed to read frame from camera", file=sys.stderr)
                break

            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            if frame.shape[1] > 1280:
                scale = 1280.0 / frame.shape[1]
                frame = cv2.resize(
                    frame,
                    (1280, int(frame.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            h, w = frame.shape[:2]
            if roi_center is None:
                roi_center = [w // 2, h // 2]

            if full_frame:
                roi = frame
                roi_rect = None
            else:
                half = min(roi_size, min(w, h)) // 2
                cx = max(half, min(w - half, roi_center[0]))
                cy = max(half, min(h - half, roi_center[1]))
                roi_center = [cx, cy]
                x1, y1, x2, y2 = cx - half, cy - half, cx + half, cy + half
                roi = frame[y1:y2, x1:x2]
                roi_rect = (x1, y1, x2, y2)

            blob, preview_32 = preprocess_roi(roi, mode)
            t0 = time.perf_counter()
            net.setInput(blob)
            logits = net.forward()[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            probs = softmax(logits)

            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

            frame_count += 1
            if args.headless:
                top_idx = int(np.argmax(probs))
                top_lbl = labels[top_idx] if top_idx < len(labels) else f"cls_{top_idx}"
                print(
                    f"frame={frame_count:04d} pred=[{top_idx}] {top_lbl:<8s} "
                    f"conf={probs[top_idx]*100:5.1f}% infer={infer_ms:5.2f}ms fps={fps:5.1f}",
                    flush=True,
                )
            else:
                vis = draw_hud(
                    frame,
                    probs,
                    labels,
                    preview_32,
                    roi_rect,
                    mode,
                    full_frame,
                    infer_ms,
                    fps,
                    cam_index,
                )
                cv2.imshow(win_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("m"):
                    mode = (mode + 1) % len(PREPROCESS_MODES)
                elif key == ord("f"):
                    full_frame = not full_frame
                elif key in (ord("+"), ord("="), ord("]")):
                    roi_size = min(min(w, h), roi_size + 24)
                elif key in (ord("-"), ord("_"), ord("[")):
                    roi_size = max(48, roi_size - 24)
                elif key == ord("r"):
                    roi_center = [w // 2, h // 2]
                    roi_size = min(240, min(w, h))
                elif key == ord("c"):
                    for offset in range(1, 5):
                        next_idx = (cam_index + offset) % 5
                        test_cap = open_camera(next_idx, args.width, args.height)
                        if test_cap.isOpened():
                            ok_test, _ = test_cap.read()
                            if ok_test:
                                cap.release()
                                cap = test_cap
                                cam_index = next_idx
                                roi_center = None
                                print(f"Switched to camera {cam_index}")
                                break
                            test_cap.release()

                vis_prop = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE)
                if vis_prop >= 1:
                    window_shown = True
                elif window_shown and vis_prop < 1:
                    break

            if args.frames > 0 and frame_count >= args.frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
