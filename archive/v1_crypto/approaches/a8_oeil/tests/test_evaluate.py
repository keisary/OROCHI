"""A8 — tests protocole : univers eligible, walk-forward purge, troncature hold-out, verdict."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluate import (CUTOFF, eligibility, evaluate_weights, oos_mask,
                          truncate_cutoff, verdict_for)


def test_eligibility_rule_top_and_history():
    dates = pd.date_range("2023-01-01", periods=60, freq="D", tz="UTC")
    rows = []
    rng = np.random.default_rng(0)
    for sym, base in (("A", 1e9), ("B", 5e8), ("C", 1e7), ("NEW", 1e10)):
        for i, d in enumerate(dates):
            if sym == "NEW" and i < 45:  # historique 15 jours < 30
                continue
            rows.append({"ts": d, "symbol": sym, "quote_volume": base * rng.uniform(0.8, 1.2),
                         "close": 1.0})
    panel = pd.DataFrame(rows)
    elig = eligibility(panel, top=2, min_history=30, lookback=30)
    # les 30 premiers jours n'ont pas de mediane 30j -> personne n'est eligible
    assert not elig.iloc[:29].to_numpy().any()
    # apres warmup : NEW (hist 15j) exclu, top2 = A et B
    row = elig.loc[dates[50]]
    assert bool(row["A"]) and bool(row["B"])
    assert not bool(row["C"])
    assert not bool(row["NEW"])
    # avec top=3, NEW toujours exclu (historique)
    elig3 = eligibility(panel, top=3, min_history=30, lookback=30)
    assert not bool(elig3.loc[dates[50], "NEW"])
    assert bool(elig3.loc[dates[50], "C"])


def test_oos_mask_is_purged_union():
    n = 730
    m = oos_mask(n, 365, 90, 7)
    assert m.dtype == bool
    assert int(m.sum()) == n - (365 + 7)  # 358 jours
    assert int(np.argmax(m)) == 372
    assert m[365:372].sum() == 0  # embargo jamais dans OOS
    assert m[:365].sum() == 0     # train jamais dans OOS
    # chaque fenetre test est couverte et les fenetres sont disjointes
    from socle.backtest.walkforward import purged_splits
    covered = np.zeros(n, dtype=bool)
    for tr_s, tr_e, te_s, te_e in purged_splits(n, 365, 90, 7):
        assert te_s >= tr_e + 7
        assert not covered[te_s:te_e].any()
        covered[te_s:te_e] = True
    assert np.array_equal(covered, m)
    # serie trop courte -> aucun fold
    assert oos_mask(100, 365, 90, 7).sum() == 0


def test_truncate_cutoff_blocks_holdout():
    df = pd.DataFrame({"ts": pd.to_datetime(
        ["2026-05-30 00:00:00", "2026-05-31 00:00:00", "2026-06-01 00:00:00",
         "2026-12-21 00:00:00"], format="ISO8601", utc=True),
        "symbol": ["A"] * 4, "close": [1.0, 2.0, 3.0, 4.0]})
    out = truncate_cutoff(df)
    assert len(out) == 2
    assert (pd.to_datetime(out["ts"], utc=True) <= CUTOFF).all()
    # la date de hold-out 2026-06-01 est bien absente
    assert not (pd.to_datetime(out["ts"], utc=True) >= pd.Timestamp("2026-06-01", tz="UTC")).any()


def test_evaluate_weights_costs_and_funding_reduce_returns():
    dates = pd.date_range("2023-06-01", periods=40, freq="D", tz="UTC")
    rng = np.random.default_rng(1)
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (40, 2)), axis=0)),
                          index=dates, columns=["A", "B"])
    w = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    # rotation toutes les 10 jours -> turnover positif dans l'OOS
    for i in range(len(dates)):
        if (i // 10) % 2 == 0:
            w.iloc[i] = [0.5, -0.5]
        else:
            w.iloc[i] = [-0.5, 0.5]
    mask = np.zeros(40, dtype=bool)
    mask[10:] = True
    zero = {"taker_bps": 0.0, "slippage_bps": 0.0}
    rec0 = evaluate_weights(w, closes, None, mask, n_trials=1, costs=zero, stress=(1.0,))
    rec1 = evaluate_weights(w, closes, None, mask, n_trials=1,
                            costs={"taker_bps": 5.0, "slippage_bps": 1.0}, stress=(1.0, 2.0))
    assert rec1["turnover"] > 0.0
    assert rec0["total_return"] > rec1["total_return"]  # les couts mordent
    assert rec1["sharpe_x2"] <= rec1["sharpe_oos"] + 1e-9
    # le funding (positif sur A) facture aux poids longs diminue le rendement
    w_const = pd.DataFrame({"A": 0.5, "B": -0.5}, index=dates)
    fund = pd.DataFrame({"A": 0.001, "B": 0.0}, index=dates)
    rec_c0 = evaluate_weights(w_const, closes, None, mask, n_trials=1, costs=zero, stress=(1.0,))
    rec_c1 = evaluate_weights(w_const, closes, fund, mask, n_trials=1, costs=zero, stress=(1.0,))
    assert rec_c1["total_return"] < rec_c0["total_return"]


def test_oos_mask_excludes_holdout_period():
    """Sur les dates reelles d'evaluation, aucune date OOS n'est > 2026-05-31."""
    dates = pd.date_range("2023-06-01", "2026-05-31", freq="D", tz="UTC")
    m = oos_mask(len(dates), 365, 90, 7)
    assert len(dates) == 1096
    assert dates[m].max() == pd.Timestamp("2026-05-31", tz="UTC")
    assert (dates[m] <= CUTOFF).all()
    assert int(m.sum()) == 724


def test_verdict_requires_all_thresholds():
    good = {"sharpe_oos": 1.2, "t": 2.5, "dsr": 0.97, "max_drawdown": 0.1, "sharpe_x2": 0.9}
    tsm = {"sharpe_oos": 0.8, "t": 2.0}
    v, chk = verdict_for(good, tsm)
    assert v == "GO" and all(chk.values())
    for key, badval in (("sharpe_oos", 0.7), ("t", 1.9), ("dsr", 0.9),
                        ("max_drawdown", 0.3), ("sharpe_x2", 0.7)):
        bad = dict(good)
        bad[key] = badval
        v, _ = verdict_for(bad, tsm)
        assert v == "NO-GO", key
    # ne bat pas tsmom_30 -> NO-GO meme si tous les seuils passent
    v, _ = verdict_for(good, {"sharpe_oos": 1.5, "t": 3.0})
    assert v == "NO-GO"
