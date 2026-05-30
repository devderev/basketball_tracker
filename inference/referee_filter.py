"""
inference/referee_filter.py
----------------------------
Two independent signals to suppress non-player tracks:

  Signal 1 — Motion filter  (fast, ~0.5 s)
  -----------------------------------------
  Players constantly reposition on court.
  Spectators sitting in seats barely move.

  After MIN_MOTION_FRAMES frames we measure the total path length of
  each track's centroid.  If it is below MIN_MOTION_PX the track is
  flagged as stationary and excluded immediately -- before any OCR
  evidence is even needed.

  Typical values:
    Players on court  : 80-400 px of motion in 30 frames
    Seated spectator  : 0-15 px
    Standing referee  : 30-80 px  (moves less than players)

  Signal 2 — Jersey number absence  (slower, ~0.6 s, catches referees)
  ----------------------------------------------------------------------
  Players have jersey numbers.  Referees, coaches, spectators do not.
  After MIN_ATTEMPTS OCR scans with no digit found the track is excluded.

Both signals are OR-ed: either alone is enough to exclude a track.
A confirmed number (found_number=True) permanently prevents exclusion
regardless of motion level (handles a player standing still momentarily).
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class TrackRecord:
    # Motion tracking
    centroids:        list = field(default_factory=list)  # [(x,y), ...]
    total_motion:     float = 0.0
    motion_excluded:  bool  = False

    # OCR / number tracking
    ocr_attempts:     int       = 0
    found_number:     bool      = False
    ocr_excluded:     bool      = False
    confirmed_number: str|None  = None

    # Shared
    frames_seen:      int  = 0

    @property
    def excluded(self) -> bool:
        # A confirmed player is never excluded, regardless of motion
        if self.found_number:
            return False
        return self.motion_excluded or self.ocr_excluded


class NonPlayerFilter:
    """
    Combined motion + OCR filter.

    Parameters
    ----------
    min_motion_frames : int
        How many frames to observe before judging motion level.
    min_motion_px : float
        Minimum total centroid path length (pixels) over min_motion_frames.
        Tracks below this are considered stationary (spectator).
    min_ocr_attempts : int
        OCR scans before declaring "no number -> not a player".
    grace_frames : int
        Frames before any exclusion check starts.
    debug : bool
        Print exclusion decisions to terminal.
    """

    def __init__(
        self,
        min_motion_frames: int   = 25,
        min_motion_px:     float = 40.0,
        min_ocr_attempts:  int   = 12,
        grace_frames:      int   = 15,
        debug:             bool  = False,
    ):
        self.min_motion_frames = min_motion_frames
        self.min_motion_px     = min_motion_px
        self.min_ocr_attempts  = min_ocr_attempts
        self.grace_frames      = grace_frames
        self.debug             = debug
        self._tracks: dict[int, TrackRecord] = {}

    # ── Write ─────────────────────────────────────────────────────────────────

    def tick(self, track_id: int, bbox) -> None:
        """
        Call every frame for every active track.
        bbox: (x1, y1, x2, y2) -- used to compute centroid.
        """
        rec = self._get(track_id)
        rec.frames_seen += 1

        if rec.found_number:
            return   # confirmed player -- skip all exclusion logic

        # Track centroid
        x1, y1, x2, y2 = map(float, bbox)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        if rec.centroids:
            px, py = rec.centroids[-1]
            rec.total_motion += ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5

        # Keep only last N centroids to save memory
        rec.centroids.append((cx, cy))
        if len(rec.centroids) > self.min_motion_frames + 5:
            rec.centroids.pop(0)

        # Motion exclusion check
        if (
            not rec.motion_excluded
            and rec.frames_seen >= self.grace_frames
            and rec.frames_seen >= self.min_motion_frames
            and rec.total_motion < self.min_motion_px
        ):
            rec.motion_excluded = True
            if self.debug:
                print(f"  [MotionFilter] track {track_id} excluded -- "
                      f"total motion {rec.total_motion:.1f}px "
                      f"< {self.min_motion_px}px over {rec.frames_seen} frames")

    def record_ocr(self, track_id: int, number: str | None) -> None:
        """Call after every OCR cycle for this track (even if crop failed)."""
        rec = self._get(track_id)
        rec.ocr_attempts += 1

        if number is not None:
            rec.found_number     = True
            rec.confirmed_number = number
            # Un-exclude if we now have a number
            rec.motion_excluded = False
            rec.ocr_excluded    = False
            if self.debug:
                print(f"  [NonPlayerFilter] track {track_id} confirmed "
                      f"as player -- jersey #{number}")
            return

        # OCR exclusion check
        if (
            not rec.ocr_excluded
            and not rec.found_number
            and rec.frames_seen  >= self.grace_frames
            and rec.ocr_attempts >= self.min_ocr_attempts
        ):
            rec.ocr_excluded = True
            if self.debug:
                print(f"  [OCRFilter] track {track_id} excluded -- "
                      f"{rec.ocr_attempts} OCR scans, no number found")

    # ── Read ──────────────────────────────────────────────────────────────────

    def is_excluded(self, track_id: int) -> bool:
        rec = self._tracks.get(track_id)
        return rec is not None and rec.excluded

    def is_confirmed_player(self, track_id: int) -> bool:
        rec = self._tracks.get(track_id)
        return rec is not None and rec.confirmed_number is not None

    def get_confirmed_number(self, track_id: int) -> str | None:
        rec = self._tracks.get(track_id)
        return rec.confirmed_number if rec else None

    def debug_label(self, track_id: int) -> str:
        rec = self._tracks.get(track_id)
        if rec is None:
            return ""
        if rec.motion_excluded:
            return " [STILL]"
        if rec.ocr_excluded:
            return " [REF?]"
        if rec.found_number:
            return ""
        parts = []
        if rec.ocr_attempts > 0:
            parts.append(f"ocr:{rec.ocr_attempts}")
        parts.append(f"mv:{rec.total_motion:.0f}")
        return f" [{','.join(parts)}]"

    def stats(self) -> dict:
        return {
            tid: {
                "ocr_attempts":     r.ocr_attempts,
                "found_number":     r.found_number,
                "confirmed_number": r.confirmed_number,
                "total_motion":     round(r.total_motion, 1),
                "excluded":         r.excluded,
                "motion_excluded":  r.motion_excluded,
                "ocr_excluded":     r.ocr_excluded,
                "frames_seen":      r.frames_seen,
            }
            for tid, r in self._tracks.items()
        }

    def reset(self) -> None:
        self._tracks.clear()

    def _get(self, track_id: int) -> TrackRecord:
        if track_id not in self._tracks:
            self._tracks[track_id] = TrackRecord()
        return self._tracks[track_id]