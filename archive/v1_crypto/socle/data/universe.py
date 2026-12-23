"""Univers point-in-time deduit du panel (presence de barres).

``Universe.from_panel(panel)`` construit, par symbole, la premiere et la derniere
date observees ; ``members(date)`` renvoie les symboles listes a cette date
(premiere barre <= date <= derniere barre). Les paires delistees restent dans
l'univers tant que leur derniere barre n'est pas depassee.
"""
from __future__ import annotations

import pandas as pd


class Universe:
    def __init__(self, first: dict[str, pd.Timestamp], last: dict[str, pd.Timestamp]):
        self._first = dict(first)
        self._last = dict(last)

    @classmethod
    def from_panel(cls, panel: pd.DataFrame) -> "Universe":
        if panel.empty:
            return cls({}, {})
        ts = pd.to_datetime(panel["ts"], utc=True)
        df = pd.DataFrame({"symbol": panel["symbol"].astype(str).to_numpy(), "ts": ts})
        g = df.groupby("symbol")["ts"]
        return cls(g.min().to_dict(), g.max().to_dict())

    @property
    def symbols(self) -> list[str]:
        return sorted(self._first)

    def members(self, date) -> list[str]:
        t = pd.Timestamp(date)
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        return sorted(
            s for s in self._first
            if self._first[s] <= t <= self._last[s]
        )
