"""
scripts/diagnose_referee.py
----------------------------
Measures the HSV saturation of every person detected in a frame
and saves a debug image with the value printed on each bounding box.

Run this BEFORE setting MAX_REF_SATURATION so you can see the actual
gap between referee and player saturation values in your footage.

Usage
-----
  python scripts/diagnose_referee.py data/test_inputs/clip.mp4

  # Check a specific frame (e.g. one where referees are clearly visible)
  python scripts/diagnose_referee.py data/test_inputs/clip.mp4 --frame 90

Output
------
  outputs/referee_diagnosis.png   — annotated frame with saturation values
  Prints a sorted table to terminal showing sat value per detection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


YOLO_CONF       = 0.35
YOLO_MODEL_PATH = "yolov8m.pt"
TOP_FRAC        = 0.15
BOTTOM_FRAC     = 0.50


def torso_crop(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    bh = y2 - y1
    bw = x2 - x1
    if bh <= 0 or bw <= 0:
        return None
    cy1 = max(0, y1 + int(bh * TOP_FRAC))
    cy2 = min(frame.shape[0], y1 + int(bh * BOTTOM_FRAC))
    cx1 = max(0, x1)
    cx2 = min(frame.shape[1], x2)
    crop = frame[cy1:cy2, cx1:cx2]
    return crop if crop.size > 0 else None


def mean_saturation(crop) -> float:
    if crop is None:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to clip")
    parser.add_argument("--frame", type=int, default=60,
                        help="Frame number to analyse (default: 60)")
    parser.add_argument("--output", default="outputs/referee_diagnosis.png")
    args = parser.parse_args()

    # ── Load frame ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Cannot open: {args.video}")
        sys.exit(1)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_n = min(args.frame, total - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_n)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("Could not read frame.")
        sys.exit(1)
    print(f"Analysing frame {frame_n}/{total}")

    # ── Detect persons ────────────────────────────────────────────────────────
    try:
        from ultralytics import YOLO
    except ImportError:
        print("pip install ultralytics")
        sys.exit(1)

    model   = YOLO(YOLO_MODEL_PATH)
    results = model(frame, classes=[0], conf=YOLO_CONF, verbose=False)[0]

    if results.boxes is None or len(results.boxes) == 0:
        print("No persons detected in this frame. Try a different --frame value.")
        sys.exit(0)

    boxes  = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()

    # ── Measure saturation per detection ─────────────────────────────────────
    measurements = []
    for i, (bbox, score) in enumerate(zip(boxes, scores)):
        crop = torso_crop(frame, bbox)
        sat  = mean_saturation(crop)
        measurements.append((sat, bbox, score, i))

    measurements.sort(key=lambda x: x[0])   # sort low → high saturation

    # ── Terminal report ───────────────────────────────────────────────────────
    print(f"\n{'#':>3}  {'Saturation':>10}  {'Conf':>6}  "
          f"{'BBox (x1,y1,x2,y2)':>30}  Likely")
    print("─" * 75)
    for sat, bbox, score, i in measurements:
        x1, y1, x2, y2 = map(int, bbox)
        likely = "REFEREE" if sat < 60 else "player"
        print(f"{i:>3}  {sat:>10.1f}  {score:>6.2f}  "
              f"({x1:4d},{y1:4d})→({x2:4d},{y2:4d})  {likely}")

    sats = [m[0] for m in measurements]
    print(f"\nMin sat: {min(sats):.1f}   Max sat: {max(sats):.1f}   "
          f"Mean sat: {sum(sats)/len(sats):.1f}")

    # Find natural gap
    sorted_sats = sorted(sats)
    gaps = [(sorted_sats[i+1] - sorted_sats[i], sorted_sats[i], sorted_sats[i+1])
            for i in range(len(sorted_sats)-1)]
    gaps.sort(reverse=True)
    if gaps:
        best_gap, lo, hi = gaps[0]
        suggested = round((lo + hi) / 2)
        print(f"\n→ Largest gap in saturation: {lo:.1f} → {hi:.1f}  "
              f"(gap = {best_gap:.1f})")
        print(f"→ Suggested MAX_REF_SATURATION = {suggested}")
        print(f"  Set this in basketball_demo.py:  MAX_REF_SATURATION = {suggested}")

    # ── Annotated image ───────────────────────────────────────────────────────
    annotated = frame.copy()
    for sat, bbox, score, i in measurements:
        x1, y1, x2, y2 = map(int, bbox)
        is_ref = sat < 60   # use 60 as broad initial guess for visualisation

        color = (0, 80, 255) if is_ref else (0, 220, 80)   # red=ref, green=player
        label = f"SAT:{sat:.0f} {'REF?' if is_ref else 'player'}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        # Draw torso crop region
        cy1 = y1 + int((y2 - y1) * TOP_FRAC)
        cy2 = y1 + int((y2 - y1) * BOTTOM_FRAC)
        cv2.rectangle(annotated, (x1, cy1), (x2, cy2), (255, 140, 0), 1)

    # Legend
    cv2.putText(annotated, "RED box = low saturation (referee?)",
                (20, annotated.shape[0] - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)
    cv2.putText(annotated, "GREEN box = higher saturation (player)",
                (20, annotated.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 80), 2)
    cv2.putText(annotated, "ORANGE outline = torso crop region measured",
                (20, annotated.shape[0] - 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.output, annotated)
    print(f"\nSaved → {args.output}")
    print("Open this image to visually confirm which detections are referees.")


if __name__ == "__main__":
    main()