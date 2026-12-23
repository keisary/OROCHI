"""Tests du portefeuille, de la pré-enregistrement et de la logique de verdict."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a7_reseau.src.pipeline import compute_verdict, scores_to_weights
from socle.registry.trials import count_trials, load_chain, preregister, verify_chain


def test_scores_to_weights_continuous_is_dollar_neutral_gross_one():
    dates = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    syms = [f"S{i}" for i in range(6)]
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(3, 6)).astype(np.float32)
    sym_idx = np.tile(np.arange(6, dtype=np.int16), (3, 1))
    n_nodes = np.full(3, 6, dtype=np.int16)
    w = scores_to_weights(scores, sym_idx, n_nodes, dates, syms, mode="continuous")
    assert w.shape == (3, 6)
    assert np.allclose(w.sum(axis=1), 0.0, atol=1e-9)
    assert np.allclose(w.abs().sum(axis=1), 1.0, atol=1e-9)
    assert (w.iloc[0].to_numpy() >= 0).sum() >= 1 and (w.iloc[0].to_numpy() <= 0).sum() >= 1


def test_scores_to_weights_top10_and_too_few_nodes():
    dates = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    syms = [f"S{i}" for i in range(50)]
    scores = np.zeros((1, 50), dtype=np.float32)
    scores[0, :50] = np.arange(50, dtype=np.float32)  # les plus forts = indices élevés
    sym_idx = np.tile(np.arange(50, dtype=np.int16), (1, 1))
    n_nodes = np.full(1, 50, dtype=np.int16)
    w = scores_to_weights(scores, sym_idx, n_nodes, dates, syms, mode="top",
                          n_long=10, n_short=10).iloc[0]
    pos = w[w > 0]
    neg = w[w < 0]
    assert len(pos) == 10 and len(neg) == 10
    assert np.allclose(pos.to_numpy(), 0.05)
    assert np.allclose(neg.to_numpy(), -0.05)
    assert np.isclose(w.abs().sum(), 1.0)
    assert np.isclose(w.sum(), 0.0)
    assert (w.iloc[40:] > 0).all() and (w.iloc[:10] < 0).all()

    # moins de 4 nœuds -> aucun poids (pas de portefeuille exploitable)
    s2 = np.ones((1, 3), dtype=np.float32)
    w2 = scores_to_weights(s2, sym_idx[:, :3], np.array([3], dtype=np.int16),
                           dates, syms[:3], mode="continuous")
    assert np.allclose(w2.to_numpy(), 0.0)
    # scores constants -> denom nul -> poids nuls
    s3 = np.ones((1, 6), dtype=np.float32)
    w3 = scores_to_weights(s3, sym_idx[:, :6], np.array([6], dtype=np.int16),
                           dates, syms[:6], mode="continuous")
    assert np.allclose(w3.to_numpy(), 0.0)


def test_preregister_chain_counts_and_tamper_detection(tmp_path):
    p = tmp_path / "trials.jsonl"
    assert count_trials(p) == 0
    preregister(p, {"id": "T1", "hypothese": "h1", "modele": "gcn", "seuil": 0.8})
    preregister(p, {"id": "T2", "hypothese": "h2", "modele": "mlp", "seuil": 0.8})
    assert count_trials(p) == 2
    assert verify_chain(p)
    chain = load_chain(p)
    assert [e["id"] for e in chain["entries"]] == ["T1", "T2"]
    assert chain["entries"][1]["prev_hash"] == chain["entries"][0]["hash"]
    # falsification a posteriori détectée
    tampered = load_chain(p)
    tampered["entries"][0]["seuil"] = 0.1
    import json
    p.write_text(json.dumps(tampered), encoding="utf-8")
    assert not verify_chain(p)


def _fake_metrics(**kw):
    base = {"sharpe": 1.0, "t_stat": 2.5, "dsr": 0.97, "max_drawdown": 0.10}
    base.update(kw)
    return base


def test_reference_tsmom_30_runs_on_synthetic_data():
    from approaches.a7_reseau.src.panel import build_dataset
    from approaches.a7_reseau.src.pipeline import reference_tsmom_30
    from approaches.a7_reseau.tests.helpers import make_synthetic_panel
    panel, dates = make_synthetic_panel(n_days=130, n_symbols=12, seed=11)
    data = build_dataset(panel, dates, top=6, min_history=30, max_nodes=6,
                         corr_window=10, corr_min_periods=5)
    ref = reference_tsmom_30(data, n_trials=1)
    for k in ("sharpe", "t_stat", "dsr", "max_drawdown", "turnover"):
        assert np.isfinite(ref[k])


def test_verdict_requires_all_thresholds_and_gcn_gt_mlp():
    primary = {"metrics_x1": _fake_metrics(), "metrics_x2": _fake_metrics(sharpe=0.85)}
    mlp = {"metrics_x1": _fake_metrics(sharpe=0.70), "metrics_x2": _fake_metrics()}
    ok, checks = compute_verdict(primary, mlp)
    assert ok and all(checks.values())

    # GCN <= MLP -> NO-GO même si tous les seuils passent
    mlp_better = {"metrics_x1": _fake_metrics(sharpe=1.05), "metrics_x2": _fake_metrics()}
    ok2, checks2 = compute_verdict(primary, mlp_better)
    assert not ok2 and not checks2["gcn_gt_mlp"]

    # seuils : sharpe, t, dsr, maxdd, x2
    for field, val in [("sharpe", 0.79), ("t_stat", 1.99), ("dsr", 0.94),
                       ("max_drawdown", 0.251)]:
        bad = {"metrics_x1": _fake_metrics(**{field: val}),
               "metrics_x2": _fake_metrics(sharpe=0.85)}
        okb, cb = compute_verdict(bad, mlp)
        assert not okb, f"{field} sous le seuil doit donner NO-GO"
    bad_x2 = {"metrics_x1": _fake_metrics(), "metrics_x2": _fake_metrics(sharpe=0.70)}
    okx, cx = compute_verdict(bad_x2, mlp)
    assert not okx and not cx["sharpe_x2_ge_0.80"]
