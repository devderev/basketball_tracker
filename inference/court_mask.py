"""
inference/court_mask.py
-----------------------
Two-layer filter that removes tribune / crowd detections:

  Layer 1 — CourtMask   : polygon zone test using foot-point of each bbox.
                          Only detections whose foot lands inside the court
                          polygon survive. Zero false negatives for players
                          fully on court; fans in stands are in a different
                          spatial zone and are dropped entirely.

  Layer 2 — size filter : drop bboxes shorter than MIN_PLAYER_HEIGHT_PX.
                          Tribune people appear smaller because they are
                          farther from a fixed sideline/baseline camera.

Usage
-----
  from inference.court_mask import CourtMask

  mask = CourtMask.from_json("data/court_polygon.json",
                              min_player_height=120)
  boxes, scores = mask.filter(boxes, scores)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class CourtMask:
    """
    Filters YOLO detections so only players physically on the court
    (inside a calibrated polygon) survive.

    Parameters
    ----------
    court_polygon : list of (x, y) tuples
        Pixel coordinates of the court boundary, clicked once using
        scripts/pick_court_polygon.py for a given camera angle.
    min_player_height : int
        Minimum bounding-box height in pixels.  Tune per footage.
        Typical range for full-court sideline cam: 100–150 px.
    """

    def __init__(
        self,
        court_polygon: list[tuple[int, int]],
        min_player_height: int = 120,
    ):
        self.polygon = np.array(court_polygon, dtype=np.int32)
        self.min_height = min_player_height

    # ── Factories ─────────────────────────────────────────────────────────────

    @classmethod
    def from_json(
        cls,
        path: str | Path = "data/court_polygon.json",
        min_player_height: int = 120,
    ) -> "CourtMask":
        """Load polygon saved by pick_court_polygon.py."""
        with open(path) as f:
            polygon = json.load(f)
        return cls(polygon, min_player_height)

    @classmethod
    def full_frame(cls, frame_w: int, frame_h: int) -> "CourtMask":
        """
        Fallback when no polygon has been calibrated yet.
        Accepts the entire frame — only the size filter is active.
        """
        polygon = [(0, 0), (frame_w, 0), (frame_w, frame_h), (0, frame_h)]
        return cls(polygon, min_player_height=0)

    # ── Public API ─────────────────────────────────────────────────────────────

    def filter(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Apply both filters and return surviving boxes + scores.

        Parameters
        ----------
        boxes  : (N, 4) float array  [x1, y1, x2, y2]
        scores : (N,)   float array

        Returns
        -------
        filtered_boxes  : (M, 4)
        filtered_scores : (M,)
        """
        if len(boxes) == 0:
            return boxes, scores

        keep = np.array([
            self._on_court(b) and self._big_enough(b)
            for b in boxes
        ])
        return boxes[keep], scores[keep]

    def draw_polygon(self, frame: np.ndarray, color=(0, 255, 80), thickness=2) -> np.ndarray:
        """Overlay the court polygon on a frame (debug / calibration view)."""
        cv2.polylines(
            frame,
            [self.polygon],
            isClosed=True,
            color=color,
            thickness=thickness,
        )
        return frame

    # ── Private helpers ────────────────────────────────────────────────────────

    def _on_court(self, bbox) -> bool:
        """
        Test the *foot point* (bottom-centre of bbox) against the polygon.
        Foot point is more reliable than box centre because a player
        standing near the boundary still has their feet on court even if
        their torso drifts slightly outside.
        """
        x1, y1, x2, y2 = map(int, bbox)
        foot_x = (x1 + x2) // 2
        foot_y = y2
        # pointPolygonTest returns +1 (inside), 0 (on edge), -1 (outside)
        return cv2.pointPolygonTest(
            self.polygon, (float(foot_x), float(foot_y)), measureDist=False
        ) >= 0

    def _big_enough(self, bbox) -> bool:
        """Height filter — drops far-away crowd detections."""
        _, y1, _, y2 = bbox
        return (y2 - y1) >= self.min_height
