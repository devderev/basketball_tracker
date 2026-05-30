"""
scripts/pick_court_polygon.py
------------------------------
One-time calibration tool.  Run once per camera angle; the polygon
is saved and reused for all clips from the same position.

Usage
-----
  python scripts/pick_court_polygon.py data/test_inputs/clip.mp4

Controls
--------
  Left-click        — add a polygon point
  Right-click       — remove last point
  S                 — save polygon and exit
  R                 — reset all points
  ESC               — exit without saving
  Any frame number  — type in terminal then press Enter to jump
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

OUTPUT_PATH = Path("data/court_polygon.json")
POINT_RADIUS = 6
LINE_COLOR   = (0, 255, 80)
POINT_COLOR  = (0, 200, 255)
FILL_ALPHA   = 0.15


# ── State ─────────────────────────────────────────────────────────────────────

points: list[tuple[int, int]] = []
base_frame: np.ndarray | None = None


def draw_overlay(frame: np.ndarray) -> np.ndarray:
    display = frame.copy()
    if len(points) >= 3:
        pts = np.array(points, dtype=np.int32)
        overlay = display.copy()
        cv2.fillPoly(overlay, [pts], LINE_COLOR)
        cv2.addWeighted(overlay, FILL_ALPHA, display, 1 - FILL_ALPHA, 0, display)
        cv2.polylines(display, [pts], isClosed=True, color=LINE_COLOR, thickness=2)
    elif len(points) == 2:
        cv2.line(display, points[0], points[1], LINE_COLOR, 2)

    for i, pt in enumerate(points):
        cv2.circle(display, pt, POINT_RADIUS, POINT_COLOR, -1)
        cv2.putText(
            display, str(i + 1), (pt[0] + 8, pt[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, POINT_COLOR, 1,
        )

    instructions = [
        "Left-click: add point",
        "Right-click: remove last",
        "S: save  R: reset  ESC: quit",
        f"Points: {len(points)}",
    ]
    for i, line in enumerate(instructions):
        cv2.putText(
            display, line, (12, 24 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
        )
        cv2.putText(
            display, line, (12, 24 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1,
        )
    return display


def mouse_callback(event, x, y, flags, _param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        vx, vy = display_to_video(x, y)   # scales back to 1920×1080
        points.append([vx, vy])
        refresh()
    elif event == cv2.EVENT_RBUTTONDOWN:
        if points:
            points.pop()
            refresh()


def refresh():
    if base_frame is not None:
        cv2.imshow("Court calibration", draw_overlay(base_frame))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global base_frame

    if len(sys.argv) < 2:
        print("Usage: python scripts/pick_court_polygon.py <video_path>")
        sys.exit(1)

    video_path = sys.argv[1]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Loaded: {video_path}  ({total_frames} frames)")
    print("Click the corners of the COURT (not the whole frame).")
    print("Aim for 6–10 points tracing the sidelines + baselines.")

    # Use the first frame by default; grab mid-clip for a populated frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(30, total_frames - 1))
    ok, frame = cap.read()
    cap.release()

    if not ok:
        print("Could not read frame.")
        sys.exit(1)

    base_frame = frame.copy()

    cv2.namedWindow("Court calibration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Court calibration", 1280, 720)
    cv2.setMouseCallback("Court calibration", mouse_callback)
    refresh()

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == ord('s'):
            if len(points) < 3:
                print("Need at least 3 points to define a polygon.")
                continue
            OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(OUTPUT_PATH, "w") as f:
                json.dump(points, f, indent=2)
            print(f"\nSaved {len(points)} points → {OUTPUT_PATH}")
            print("You can now run basketball_demo.py")
            break

        elif key == ord('r'):
            points.clear()
            refresh()
            print("Reset.")

        elif key == 27:  # ESC
            print("Exited without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
