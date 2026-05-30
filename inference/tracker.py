"""
inference/tracker.py
---------------------
Wraps ByteTrack (via the `supervision` library) with a clean interface.

ByteTrack is preferred over DeepSORT for basketball because:
  - No re-ID model required (lighter, faster)
  - Handles occlusions well at typical NBA/college frame rates
  - Works with any YOLO confidence output

Returns supervision.Detections objects which carry .tracker_id alongside
.xyxy and .confidence — everything downstream needs in one place.
"""

from __future__ import annotations

import numpy as np

try:
    import supervision as sv
    _SV_AVAILABLE = True
except ImportError:
    _SV_AVAILABLE = False


class PlayerTracker:
    """
    Thin wrapper around ByteTrack that:
      1. Accepts raw numpy boxes + scores from the YOLO detector.
      2. Returns a supervision.Detections object with stable tracker IDs.

    Usage
    -----
      tracker = PlayerTracker()
      detections = tracker.update(boxes, scores, frame.shape[:2])
      for tid, bbox in zip(detections.tracker_id, detections.xyxy):
          ...
    """

    def __init__(
        self,
        frame_rate: int = 30,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        minimum_consecutive_frames: int = 1,
    ):
        if not _SV_AVAILABLE:
            raise ImportError(
                "supervision is not installed.\n"
                "Run: pip install supervision"
            )
        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
            frame_rate=frame_rate,
        )

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        frame_shape: tuple[int, int],
    ) -> "sv.Detections":
        """
        Parameters
        ----------
        boxes        : (N, 4) [x1, y1, x2, y2] float array (pixel coords)
        scores       : (N,)   confidence scores
        frame_shape  : (H, W) — used internally by ByteTrack for IoU calc

        Returns
        -------
        supervision.Detections with .tracker_id, .xyxy, .confidence populated.
        Empty Detections if no boxes given.
        """
        if len(boxes) == 0:
            return sv.Detections.empty()

        # class_id = 0 (person) for all detections
        class_ids = np.zeros(len(boxes), dtype=int)

        detections = sv.Detections(
            xyxy=boxes.astype(float),
            confidence=scores.astype(float),
            class_id=class_ids,
        )
        return self.tracker.update_with_detections(detections)

    def reset(self):
        """Call between clips to clear all active tracks."""
        self.tracker.reset()
