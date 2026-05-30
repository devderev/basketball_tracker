"""
roster/roster.py
-----------------
Loads a team roster from JSON and resolves jersey numbers → player names.

roster.json format
------------------
{
  "12": {"name": "Jayden Smith",  "position": "PG", "team": "Lakers"},
  "4":  {"name": "Marcus Lee",    "position": "SF", "team": "Lakers"},
  "7":  {"name": "Devon Price",   "position": "C",  "team": "Lakers"}
}
"""

from __future__ import annotations

import json
from pathlib import Path


class Roster:
    """
    Parameters
    ----------
    path : path to roster.json
    """

    def __init__(self, path: str | Path = "data/roster.json"):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Roster file not found: {path}\n"
                "Create data/roster.json — see data/roster.example.json"
            )
        with open(path) as f:
            self._data: dict[str, dict] = json.load(f)

    # ── Lookups ───────────────────────────────────────────────────────────────

    def lookup(self, number: str | int | None) -> dict | None:
        """Return player dict or None if not on roster."""
        if number is None:
            return None
        return self._data.get(str(number))

    def label(self, number: str | int | None) -> str:
        """
        Return overlay label string.
        "#12 Jayden Smith"  — if number is on roster
        "#12"               — if number read but not on roster
        "?"                 — if number is None (still accumulating)
        """
        if number is None:
            return "?"
        player = self.lookup(number)
        if player:
            return f"#{number} {player['name']}"
        return f"#{number}"

    def all_numbers(self) -> list[str]:
        return list(self._data.keys())

    def __len__(self) -> int:
        return len(self._data)
