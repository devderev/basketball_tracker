"""
inference/visualizer.py
------------------------
Draws tracking boxes, jersey number labels, and court polygon overlay.
Ported from the UAV system visualizer — extended with player name labels.
"""

from __future__ import annotations

import cv2
import numpy as np


# Palette: one colour per track ID (cycles after 20)
_PALETTE = [
    (0, 255, 100), (0, 180, 255), (255, 80,  0),  (200, 0, 255),
    (255, 220, 0), (0, 255, 220), (255, 0, 120),   (80, 255, 0),
    (0, 120, 255), (255, 160, 0), (160, 0, 255),   (0, 255, 160),
    (255, 60,  60),(60, 255, 60), (60, 60, 255),   (255, 200, 60),
    (60, 255, 200),(200, 60, 255),(255, 100, 180),  (100, 255, 100),
]


def _color(track_id: int) -> tuple[int, int, int]:
    return _PALETTE[int(track_id) % len(_PALETTE)]


class Visualizer:
    """
    Parameters
    ----------
    box_thickness  : thickness of bounding-box lines
    font_scale     : label font size
    show_track_id  : always show numeric track ID alongside roster name
    show_confidence: show OCR confidence score in label (debug mode)
    """

    def __init__(
        self,
        box_thickness:   int   = 2,
        font_scale:      float = 0.58,
        show_track_id:   bool  = False,
        show_confidence: bool  = False,
    ):
        self.box_thickness   = box_thickness
        self.font_scale      = font_scale
        self.show_track_id   = show_track_id
        self.show_confidence = show_confidence

    # ── Main draw call ────────────────────────────────────────────────────────

    def draw_player(
        self,
        frame:      np.ndarray,
        bbox:       tuple,
        track_id:   int,
        label:      str | None = None,
        confidence: float | None = None,
    ) -> np.ndarray:
        """
        Draw bounding box + name label for one player.

        Parameters
        ----------
        frame      : BGR frame to draw on (modified in place)
        bbox       : (x1, y1, x2, y2) pixel coords
        track_id   : stable ByteTrack integer ID
        label      : e.g. "#12 Jayden Smith" — if None, shows track ID only
        confidence : OCR confidence (shown only if show_confidence=True)
        """
        x1, y1, x2, y2 = map(int, bbox)
        color = _color(track_id)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.box_thickness)

        # Build label text
        if label:
            text = label
            if self.show_track_id:
                text = f"[{track_id}] {label}"
            if self.show_confidence and confidence is not None:
                text = f"{text} ({confidence:.0%})"
        else:
            text = f"ID:{track_id}"

        self._draw_label(frame, text, x1, y1, color)
        return frame

    def draw_court_polygon(
        self,
        frame:   np.ndarray,
        polygon: np.ndarray,
        color:   tuple = (0, 255, 80),
        alpha:   float = 0.12,
    ) -> np.ndarray:
        """Draw semi-transparent court zone polygon (debug / QA mode)."""
        if len(polygon) < 3:
            return frame
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon.astype(np.int32)], color)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.polylines(frame, [polygon.astype(np.int32)],
                      isClosed=True, color=color, thickness=2)
        return frame

    def draw_frame_info(
        self,
        frame:      np.ndarray,
        frame_num:  int,
        n_players:  int,
        backend:    str = "",
    ) -> np.ndarray:
        """Top-left HUD: frame number, active players, backend label."""
        lines = [
            f"Frame {frame_num}",
            f"Players on court: {n_players}",
        ]
        if backend:
            lines.append(backend)
        for i, line in enumerate(lines):
            y = 22 + i * 22
            cv2.putText(frame, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (20, 20, 20), 1, cv2.LINE_AA)
        return frame

    # ── Internal ──────────────────────────────────────────────────────────────

    def _draw_label(
        self,
        frame: np.ndarray,
        text:  str,
        x1:    int,
        y1:    int,
        color: tuple,
    ) -> None:
        font      = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(
            text, font, self.font_scale, thickness
        )
        pad = 4
        # Label box sits above the bounding box
        label_y1 = max(0, y1 - th - pad * 2)
        label_y2 = y1
        label_x2 = x1 + tw + pad * 2

        cv2.rectangle(frame, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            frame, text,
            (x1 + pad, y1 - pad),
            font, self.font_scale,
            (0, 0, 0), thickness, cv2.LINE_AA,
        )
