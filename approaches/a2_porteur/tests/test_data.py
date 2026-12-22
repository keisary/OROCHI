"""Tests des donnees A2 : univers eligible, hold-out, masque OOS walk-forward."""
from __future__ import annotations

import pandas as pd

from approaches.a2_porteur.src.data import eligibility, oos_mask, truncate_development


def _volume_panel():
    dates = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    vols = {"A": 1000.0, "B": 500.0, "C": 100.0, "D": 50.0}
    rows = [{"ts": d, "symbol": s, "quote_volume": v, "close": 1.0}
            for d in dates for s, v in vols.items()]
    return dates, pd.DataFrame(rows)


def test_eligibility_top_n_and_history():
    """Top-N par volume median 30 j + historique >= 30 j (ici top=2, hist=3, lookback=3)."""
    dates, panel = _volume_panel()
    el = eligibility(panel, top=2, min_history=3, lookback=3)
    assert not el.iloc[1].any()  # pas encore 3 jours d'historique
    assert el.iloc[2]["A"] and el.iloc[2]["B"]
    assert not el.iloc[2]["C"] and not el.iloc[2]["D"]
    assert el.iloc[4]["A"] and not el.iloc[4]["C"]


def test_truncate_development_excludes_holdout():
    """Aucune barre >= 2026-06-01 n'est conservee (hold-out intact)."""
    panel = pd.DataFrame({
        "ts": pd.to_datetime(["2026-05-30", "2026-05-31", "2026-06-01", "2026-06-02"], utc=True),
        "symbol": ["A"] * 4,
        "close": [1.0, 2.0, 3.0, 4.0],
    })
    out = truncate_development(panel)
    assert list(out["ts"].dt.strftime("%Y-%m-%d")) == ["2026-05-30", "2026-05-31"]
    assert out["close"].max() == 2.0


def test_oos_mask_respects_purge_and_embargo():
    """Le masque OOS ne contient ni les blocs train ni les jours d'embargo."""
    m = oos_mask(700, train=100, test=50, embargo=5)
    assert not m[:100].any()      # train fold 1
    assert not m[100:105].any()   # embargo fold 1
    assert m[105:155].all()       # test fold 1
    assert m[155:205].all()       # test fold 2
    assert m[105:].all()          # union des fenetres test = [105, 700)
    # sur un panel long (train 365 / test 90 / embargo 7), l'OOS commence apres 372 j
    m2 = oos_mask(460)
    assert not m2[:365].any()
    assert not m2[365:372].any()
    assert m2[372:].all()
