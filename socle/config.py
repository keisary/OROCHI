"""Constantes partagées OROCHI-FX (v2)."""

from __future__ import annotations

import pandas as pd

#: fin de la période de développement (hold-out = 2022-01-01 → 2026-12-18)
DEV_END = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
#: fin physique des panneaux
PANEL_END = pd.Timestamp("2026-12-18 23:59:59", tz="UTC")
#: barres par an (24 h × 5 j × 52 sem en 1h ; 6 barres/j en 4h)
BARS_PER_YEAR = {"1h": 6240, "4h": 1560}
#: volatilité cible annuelle des baselines / overlays
TARGET_VOL = 0.10
