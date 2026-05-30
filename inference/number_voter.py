"""
inference/number_voter.py
--------------------------
Accumulates per-frame OCR readings for each tracked player and votes
for the most confident jersey number.

Why voting matters
------------------
OCR on a single frame is noisy — motion blur, partial occlusion, odd
viewing angles, and lighting all cause misreads.  Accumulating readings
across 10–30 frames and picking the number with the highest cumulative
confidence score is dramatically more reliable than trusting any one frame.

Strategy:
  - Weighted vote  : each reading contributes `confidence` to its candidate.
  - Fallback       : if cumulative confidence is still below `min_total_score`,
                     the player is labelled "?" and flagged for human review.
  - Lock-in        : once a player accumulates enough votes, the number is
                     "locked" and OCR sampling can be reduced for that ID.

Usage
-----
  voter = NumberVoter()
  voter.add_reading(track_id=3, number="12", confidence=0.87)
  voter.get_number(3)   # → "12"
  voter.all_assignments()  # → {3: "12", 7: "4", ...}
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class PlayerVote:
    """Accumulated vote data for one tracked player."""
    scores:     dict[str, float] = field(default_factory=dict)   # {number: total_conf}
    readings:   int = 0
    locked:     bool = False
    locked_num: str | None = None

    def add(self, number: str, confidence: float) -> None:
        if self.locked:
            return
        self.scores[number] = self.scores.get(number, 0.0) + confidence
        self.readings += 1

    @property
    def best(self) -> tuple[str | None, float]:
        """(number, cumulative_confidence) for the leading candidate."""
        if not self.scores:
            return None, 0.0
        num = max(self.scores, key=self.scores.__getitem__)
        return num, self.scores[num]

    @property
    def total_confidence(self) -> float:
        return sum(self.scores.values())


class NumberVoter:
    """
    Parameters
    ----------
    min_reading_confidence : float
        Per-frame minimum — readings below this are discarded.
    lock_threshold         : float
        Cumulative confidence at which a number is considered "locked in".
        Higher → more frames needed before the label appears.
        Lower  → faster labels but more misreads.
    min_display_confidence : float
        Minimum total confidence to display a label at all.
        Below this the player shows "?" (for human review).
    """

    def __init__(
        self,
        min_reading_confidence: float = 0.55,
        lock_threshold:         float = 3.0,
        min_display_confidence: float = 0.8,
    ):
        self.min_reading_confidence = min_reading_confidence
        self.lock_threshold         = lock_threshold
        self.min_display_confidence = min_display_confidence
        self._players: dict[int, PlayerVote] = defaultdict(PlayerVote)

    # ── Write ─────────────────────────────────────────────────────────────────

    def add_reading(
        self,
        track_id:   int,
        number:     str | None,
        confidence: float,
    ) -> None:
        """Add one per-frame OCR reading for a given track."""
        if number is None or confidence < self.min_reading_confidence:
            return
        pv = self._players[track_id]
        pv.add(number, confidence)

        # Lock in once confident enough
        if not pv.locked and pv.best[1] >= self.lock_threshold:
            pv.locked     = True
            pv.locked_num = pv.best[0]

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_number(self, track_id: int) -> str | None:
        """
        Returns the best jersey number for this track, or None if not
        yet confident enough to display.
        """
        pv = self._players.get(track_id)
        if pv is None:
            return None
        if pv.locked:
            return pv.locked_num
        num, conf = pv.best
        if conf >= self.min_display_confidence:
            return num
        return None  # still accumulating evidence

    def is_locked(self, track_id: int) -> bool:
        pv = self._players.get(track_id)
        return pv is not None and pv.locked

    def all_assignments(self) -> dict[int, str | None]:
        """Return current best number for every tracked player."""
        return {tid: self.get_number(tid) for tid in self._players}

    def stats(self, track_id: int) -> dict:
        """Debug info for one track."""
        pv = self._players.get(track_id)
        if pv is None:
            return {}
        num, conf = pv.best
        return {
            "track_id":   track_id,
            "best_number": num,
            "best_conf":   round(conf, 2),
            "readings":    pv.readings,
            "locked":      pv.locked,
            "all_votes":   {k: round(v, 2) for k, v in pv.scores.items()},
        }

    def reset(self):
        """Clear all votes — call between clips."""
        self._players.clear()
