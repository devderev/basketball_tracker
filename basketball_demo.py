"""
basketball_demo.py
------------------
Full basketball player tracking pipeline.

Phases
------
  Phase 1  Detect (YOLO person-only) → filter crowd via court mask + size
           → track (ByteTrack) → stable player IDs

  Phase 2  Crop torso → OCR jersey number per frame
           → accumulate votes across frames → confident number per ID

  Phase 3  Resolve jersey number → roster name
           → draw overlay → write output video

Usage
-----
  # First time: calibrate court polygon (run once per camera angle)
  python scripts/pick_court_polygon.py data/test_inputs/clip.mp4

  # Process a clip
  python basketball_demo.py --input  data/test_inputs/clip.mp4 \\
                             --output outputs/result.mp4 \\
                             --roster data/roster.json

  # Debug mode: show court polygon + crop windows + OCR stats
  python basketball_demo.py --input clip.mp4 --debug

  # Skip polygon (size filter only)
  python basketball_demo.py --input clip.mp4 --no-polygon
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ── Local imports ─────────────────────────────────────────────────────────────
# Adjust sys.path if running from outside the project root
sys.path.insert(0, str(Path(__file__).parent))

from inference.court_mask    import CourtMask
from inference.referee_filter import NonPlayerFilter
from inference.tracker       import PlayerTracker
from inference.jersey_cropper import JerseyCropper
from inference.ocr_reader    import JerseyOCR
from inference.number_voter  import NumberVoter
from inference.visualizer    import Visualizer
from roster.roster           import Roster


# ── Config defaults ───────────────────────────────────────────────────────────

DEFAULT_POLYGON   = "data/court_polygon.json"
DEFAULT_ROSTER    = "data/roster.json"
DEFAULT_OUTPUT    = "outputs/basketball_result.mp4"
MIN_PLAYER_HEIGHT = 110   # px — drop detections shorter than this

# -- Non-player filter (motion + OCR) ---------------------------------------
# Signal 1 -- Motion: spectators barely move; players constantly reposition.
# Signal 2 -- OCR:    referees/coaches have no jersey number.
# A confirmed player (number found) is NEVER excluded regardless of motion.
MIN_MOTION_FRAMES = 25    # frames to observe before judging motion
MIN_MOTION_PX     = 40.0  # min centroid path length (px) to count as player
MIN_OCR_ATTEMPTS  = 12    # OCR scans before declaring 'no number -> excluded'
GRACE_FRAMES      = 15    # frames before any exclusion check starts
YOLO_CONF         = 0.40  # detection confidence threshold
YOLO_MODEL_PATH   = "yolov8m.pt"   # downloaded automatically on first run


# ── YOLO wrapper (minimal — swap for your existing models/yolo_model.py) ─────

class YOLODetector:
    """
    Thin wrapper around Ultralytics YOLOv8.
    Returns (boxes, scores) numpy arrays for person-class detections only.
    """

    def __init__(self, model_path: str = YOLO_MODEL_PATH, conf: float = YOLO_CONF):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("Run: pip install ultralytics")
        self.model = YOLO(model_path)
        self.conf  = conf

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        boxes  : (N, 4) float32  [x1, y1, x2, y2]
        scores : (N,)   float32
        """
        results = self.model(
            frame,
            classes=[0],        # 0 = person — ignores ball, basket, etc.
            conf=self.conf,
            verbose=False,
        )[0]

        if results.boxes is None or len(results.boxes) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        boxes  = results.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = results.boxes.conf.cpu().numpy().astype(np.float32)
        return boxes, scores


# ── Pipeline ──────────────────────────────────────────────────────────────────

def _remux(tmp_path: str, output_path: str, fps: float) -> None:
    """
    Convert the lossless AVI temp file to a proper MP4 using FFmpeg.
    Falls back to renaming the AVI if FFmpeg is not installed.
    """
    import subprocess, shutil

    if shutil.which("ffmpeg"):
        print(f"Remuxing to MP4 via FFmpeg...")
        cmd = [
            "ffmpeg", "-y",
            "-i", tmp_path,
            "-r", str(fps),          # force correct frame rate
            "-c:v", "libx264",       # H.264 — universally playable
            "-preset", "fast",
            "-crf", "18",            # near-lossless quality
            "-pix_fmt", "yuv420p",   # required for QuickTime / mobile
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            Path(tmp_path).unlink(missing_ok=True)
            print(f"  FFmpeg remux OK")
        else:
            print(f"  [WARN] FFmpeg failed:\n{result.stderr[-400:]}")
            print(f"  Keeping AVI: {tmp_path}")
    else:
        # FFmpeg not found — rename AVI as the output
        avi_out = str(Path(output_path).with_suffix(".avi"))
        shutil.move(tmp_path, avi_out)
        print(f"  FFmpeg not found. Output saved as AVI: {avi_out}")
        print(f"  Install FFmpeg: https://ffmpeg.org/download.html")


def build_court_mask(
    polygon_path: str,
    use_polygon:  bool,
    frame_w:      int,
    frame_h:      int,
) -> CourtMask:
    """Load calibrated polygon or fall back to full-frame + size-only filter."""
    if use_polygon and Path(polygon_path).exists():
        print(f"  Court polygon: {polygon_path}")
        return CourtMask.from_json(polygon_path, min_player_height=MIN_PLAYER_HEIGHT)

    if use_polygon:
        print(
            f"  [WARN] Polygon not found at '{polygon_path}'.\n"
            f"  Run: python scripts/pick_court_polygon.py <video>\n"
            f"  Falling back to size-filter only."
        )
    else:
        print("  Court polygon disabled — size filter only.")

    return CourtMask.full_frame(frame_w, frame_h)


def process(
    input_path:   str,
    output_path:  str,
    roster_path:  str,
    polygon_path: str,
    use_polygon:  bool,
    debug:        bool,
    show_preview: bool,
) -> None:

    print("\n=== DocMind Basketball Tracker ===")
    print(f"  Input:  {input_path}")
    print(f"  Output: {output_path}")

    # ── Open video ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open '{input_path}'")
        sys.exit(1)

    fps        = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  Video:  {frame_w}×{frame_h} @ {fps:.1f} fps  ({total_frames} frames)")

    # ── Build output writer ───────────────────────────────────────────────────
    # Write to a lossless AVI temp file first.
    # cv2 mp4v inside .mp4 silently drops frames on many systems, producing
    # a shortened clip (e.g. 5 s from a 15 s source).
    # We remux to MP4 with FFmpeg after processing — zero quality loss.
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_path = str(Path(output_path).with_suffix(".tmp.avi"))
    fourcc   = cv2.VideoWriter_fourcc(*"XVID")
    writer   = cv2.VideoWriter(tmp_path, fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")   # fallback
        writer = cv2.VideoWriter(tmp_path, fourcc, fps, (frame_w, frame_h))
    print(f"  Temp output: {tmp_path}")

    # ── Initialise modules ────────────────────────────────────────────────────
    print("\nInitialising modules...")
    detector  = YOLODetector()
    court     = build_court_mask(polygon_path, use_polygon, frame_w, frame_h)
    tracker   = PlayerTracker(frame_rate=int(fps))
    cropper   = JerseyCropper()
    ocr       = JerseyOCR()
    voter     = NumberVoter(
        min_reading_confidence=0.55,
        lock_threshold=3.0,
        min_display_confidence=0.8,
    )
    nf  = NonPlayerFilter(
        min_motion_frames=MIN_MOTION_FRAMES,
        min_motion_px=MIN_MOTION_PX,
        min_ocr_attempts=MIN_OCR_ATTEMPTS,
        grace_frames=GRACE_FRAMES,
        debug=debug,
    )
    viz = Visualizer(show_track_id=debug, show_confidence=debug)
    roster    = Roster(roster_path)
    print(f"  Roster loaded: {len(roster)} players")

    # ── OCR sampling: run OCR every N frames to save compute ─────────────────
    # Once a player is locked, skip OCR for them entirely.
    OCR_EVERY_N_FRAMES = 3

    # ── Main loop ─────────────────────────────────────────────────────────────
    print("\nProcessing frames...")
    frame_num = 0
    t_start   = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_num += 1

        # ── Phase 1: Detect → filter crowd → track ────────────────────────────
        boxes, scores = detector.detect(frame)

        # Layer 1: court polygon + Layer 2: height filter
        boxes, scores = court.filter(boxes, scores)

        tracks = tracker.update(boxes, scores, (frame_h, frame_w))

        active_ids = set(
            int(tid) for tid in (tracks.tracker_id if tracks.tracker_id is not None else [])
        )

        # Tick every visible track -- pass bbox for motion measurement
        if tracks.tracker_id is not None:
            for tid, bbox in zip(tracks.tracker_id, tracks.xyxy):
                nf.tick(int(tid), bbox)

        # ── Phase 2: OCR jersey numbers (sampled) ─────────────────────────────
        run_ocr = (frame_num % OCR_EVERY_N_FRAMES == 0)

        if run_ocr and tracks.tracker_id is not None:
            for tid, bbox in zip(tracks.tracker_id, tracks.xyxy):
                tid = int(tid)
                if voter.is_locked(tid):
                    continue                         # already confident — skip
                crop   = cropper.crop(frame, bbox)
                number = None
                if crop is not None:
                    number, conf = ocr.read_number(crop)
                    voter.add_reading(tid, number, conf)
                # Always count the attempt even if crop failed --
                # spectators at the frame edge have tiny/None crops
                # but still need their attempt counter to advance
                # so they get excluded within the grace period.
                nf.record_ocr(tid, number)

        # ── Phase 3: Draw overlays ─────────────────────────────────────────────
        if debug:
            court.draw_polygon(frame, color=(0, 255, 80))

        if tracks.tracker_id is not None:
            for tid, bbox in zip(tracks.tracker_id, tracks.xyxy):
                tid = int(tid)

                # Skip referees / non-players
                if nf.is_excluded(tid):
                    continue

                # Use voter's live number; fall back to last confirmed
                # number when player faces away (confirmed_number persists)
                number = voter.get_number(tid) or nf.get_confirmed_number(tid)
                label  = roster.label(number)

                if debug:
                    label += nf.debug_label(tid)   # e.g. " [ocr:5]"
                    conf   = voter.stats(tid).get("best_conf") if number else None
                else:
                    conf = None

                viz.draw_player(frame, bbox, tid, label, conf)

        players_visible = sum(1 for tid in active_ids if not nf.is_excluded(tid))
        viz.draw_frame_info(frame, frame_num, players_visible)

        writer.write(frame)

        if show_preview:
            cv2.imshow("Basketball Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Preview closed by user.")
                break

        # Progress log every 30 frames
        if frame_num % 30 == 0:
            elapsed = time.perf_counter() - t_start
            pct     = frame_num / max(total_frames, 1) * 100
            print(f"  Frame {frame_num}/{total_frames} ({pct:.0f}%)  "
                  f"{elapsed:.1f}s  |  "
                  f"Players on court: {len(active_ids)}")

    # ── Teardown ──────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    if show_preview:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print(f"\nProcessing done in {elapsed:.1f}s")

    # ── Remux AVI → MP4 via FFmpeg (preserves every frame, correct duration) ──
    _remux(tmp_path, output_path, fps)
    print(f"Saved → {output_path}")

    # ── Final assignments summary ─────────────────────────────────────────────
    # Non-player summary
    nf_stats = nf.stats()
    excluded = [tid for tid, s in nf_stats.items() if s['excluded']]
    if excluded:
        print(f"\n── Excluded as non-players (no jersey number) ──────────")
        for tid in excluded:
            s = nf_stats[tid]
            print(f"  Track {tid:3d}  {s['ocr_attempts']} OCR scans, "
                  f"{s['frames_seen']} frames seen")

    assignments = voter.all_assignments()
    print("\n── Player assignments ──────────────────────────────────")
    if assignments:
        for tid, number in sorted(assignments.items()):
            label = roster.label(number)
            locked = "✓ locked" if voter.is_locked(tid) else "~ provisional"
            print(f"  Track {tid:3d}  {label:<30}  {locked}")
    else:
        print("  No jersey numbers detected.")
    print("────────────────────────────────────────────────────────\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Basketball player tracking + jersey OCR"
    )
    p.add_argument("--input",      required=True,           help="Path to input clip")
    p.add_argument("--output",     default=DEFAULT_OUTPUT,  help="Path to output video")
    p.add_argument("--roster",     default=DEFAULT_ROSTER,  help="Path to roster.json")
    p.add_argument("--polygon",    default=DEFAULT_POLYGON, help="Path to court_polygon.json")
    p.add_argument("--no-polygon", action="store_true",     help="Disable polygon, use size filter only")
    p.add_argument("--debug",      action="store_true",     help="Show court zone + OCR confidence")
    p.add_argument("--preview",    action="store_true",     help="Show live preview window")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process(
        input_path=args.input,
        output_path=args.output,
        roster_path=args.roster,
        polygon_path=args.polygon,
        use_polygon=not args.no_polygon,
        debug=args.debug,
        show_preview=args.preview,
    )