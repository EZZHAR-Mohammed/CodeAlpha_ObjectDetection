"""
CodeAlpha Task 4 — Object Detection and Tracking
=================================================
Uses YOLOv8n + built-in ByteTrack (via model.track()) for real-time detection,
unique ID assignment, object counting, and video saving.

Usage:
    python app.py                   # webcam
    python app.py --source video.mp4  # video file
    python app.py --source 0          # explicit webcam index
"""

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ── Configuration ────────────────────────────────────────────────────────────

MODEL_NAME   = "yolov8n.pt"       # nano → best CPU performance
CONF_THRESH  = 0.40               # minimum confidence to keep a detection
IOU_THRESH   = 0.45               # IoU threshold for NMS
OUTPUT_DIR   = Path("outputs")
OUTPUT_FILE  = OUTPUT_DIR / "output.mp4"
FOURCC       = cv2.VideoWriter_fourcc(*"mp4v")
DISPLAY_W    = 1280               # resize display window (0 = no resize)
DISPLAY_H    = 720

# Colour palette (BGR): one colour per class id, auto-wraps
_PALETTE = [
    (56, 200, 56),   (56, 56, 200),  (200, 56, 56),  (200, 200, 56),
    (56, 200, 200),  (200, 56, 200), (128, 56, 200),  (56, 128, 200),
    (200, 128, 56),  (56, 200, 128),
]


def get_color(class_id: int):
    return _PALETTE[class_id % len(_PALETTE)]


# ── Drawing helpers ───────────────────────────────────────────────────────────

def draw_box(frame, x1, y1, x2, y2, label: str, color):
    """Draw a rounded-ish bounding box with a filled label pill."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label background
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ly1 = max(y1 - th - 10, 0)
    ly2 = y1
    lx2 = x1 + tw + 8
    cv2.rectangle(frame, (x1, ly1), (lx2, ly2), color, -1)
    cv2.putText(
        frame, label,
        (x1 + 4, ly2 - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (255, 255, 255), 2, cv2.LINE_AA,
    )


def draw_counters(frame, counts: dict, fps: float):
    """Overlay object-class counters and FPS in the top-left corner."""
    lines = [f"FPS: {fps:.1f}"] + [f"{cls}: {n}" for cls, n in sorted(counts.items())]
    pad, y0, dy = 10, 30, 28
    # Semi-transparent dark background
    overlay = frame.copy()
    box_h = dy * len(lines) + pad
    box_w = 200
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    for i, line in enumerate(lines):
        color = (0, 230, 0) if i == 0 else (255, 255, 255)
        cv2.putText(
            frame, line,
            (pad, y0 + i * dy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            color, 2, cv2.LINE_AA,
        )


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(source):
    # ── Load model ────────────────────────────────────────────────────────────
    print(f"[INFO] Loading {MODEL_NAME} …")
    model = YOLO(MODEL_NAME)
    print(f"[INFO] Model ready  |  Classes: {len(model.names)}")

    # ── Open video source ─────────────────────────────────────────────────────
    cap_source = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open source: {source}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[INFO] Source  {src_w}×{src_h}  @{src_fps:.1f} fps")

    # ── Video writer ──────────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUTPUT_FILE), FOURCC, src_fps, (src_w, src_h))

    # ── Tracking state ────────────────────────────────────────────────────────
    track_history: dict[int, list] = defaultdict(list)  # id → trail points

    frame_idx = 0
    t_start = time.time()

    print("[INFO] Running … press  Q  to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream.")
            break

        frame_idx += 1

        # ── YOLOv8 tracking (ByteTrack under the hood) ────────────────────────
        results = model.track(
            frame,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            persist=True,       # keep tracker state across frames
            tracker="bytetrack.yaml",
            verbose=False,
        )

        # ── Parse detections ──────────────────────────────────────────────────
        counts: dict[str, int] = defaultdict(int)

        if results and results[0].boxes is not None:
            boxes   = results[0].boxes
            has_ids = boxes.id is not None

            for i in range(len(boxes)):
                # Bounding box
                x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
                conf_val = float(boxes.conf[i])
                cls_id   = int(boxes.cls[i])
                cls_name = model.names[cls_id]
                color    = get_color(cls_id)

                # Tracking ID
                if has_ids:
                    track_id = int(boxes.id[i])
                    label = f"{cls_name} #{track_id}  {conf_val:.0%}"
                else:
                    track_id = None
                    label = f"{cls_name}  {conf_val:.0%}"

                draw_box(frame, x1, y1, x2, y2, label, color)

                # Count this class
                counts[cls_name] += 1

                # Motion trail (centre point)
                if track_id is not None:
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    trail = track_history[track_id]
                    trail.append((cx, cy))
                    if len(trail) > 30:
                        trail.pop(0)
                    for j in range(1, len(trail)):
                        alpha = j / len(trail)
                        tc = tuple(int(c * alpha) for c in color)
                        cv2.line(frame, trail[j - 1], trail[j], tc, 2)

        # ── FPS overlay ────────────────────────────────────────────────────────
        elapsed = time.time() - t_start
        fps = frame_idx / elapsed if elapsed > 0 else 0.0
        draw_counters(frame, counts, fps)

        # ── Save + display ─────────────────────────────────────────────────────
        writer.write(frame)

        if DISPLAY_W and DISPLAY_H:
            disp = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
        else:
            disp = frame
        cv2.imshow("CodeAlpha — Object Detection & Tracking  (Q to quit)", disp)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] User quit.")
            break

    # ── Cleanup ────────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Output saved → {OUTPUT_FILE.resolve()}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Object Detection & Tracking")
    parser.add_argument(
        "--source", default="0",
        help="Video source: 0 (webcam) or path to a video file (default: 0)",
    )
    args = parser.parse_args()
    run(args.source)
