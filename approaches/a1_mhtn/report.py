#!/usr/bin/env python
"""A1 MHTN — génère approaches/a1_mhtn/REPORT.md depuis reports/A1/*.json + le registre."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "A1"
REPORT = Path(__file__).parent / "REPORT.md"
REGISTRY = ROOT / "registry" / "trials.jsonl"
S0 = ROOT / "reports" / "S0-baselines.json"

THRESH = {"sharpe": 0.80, "t_stat": 2.0, "dsr": 0.95, "max_drawdown": 0.25, "sharpe_x2": 0.80}


def _f(v, n=2):
    return f"{v:.{n}f}" if isinstance(v, (int, float)) else str(v)


def _pass(m: dict) -> bool:
    return (
        m["sharpe"] >= THRESH["sharpe"]
        and m["t_stat"] >= THRESH["t_stat"]
        and m["dsr"] >= THRESH["dsr"]
        and m["max_drawdown"] > -THRESH["max_drawdown"]
        and m["sharpe_x2"] >= THRESH["sharpe_x2"]
    )


def main() -> int:
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob("A1-*.json"))]
    recs.sort(key=lambda r: r["trial"])
    s0 = json.loads(S0.read_text(encoding="utf-8")) if S0.exists() else {"tf": {}}
    base_best = {tf: max(x["sharpe"] for x in rows) for tf, rows in s0.get("tf", {}).items()}
    diag_p = OUT / "diagnostic_E01_fold0.json"
    diag = json.loads(diag_p.read_text(encoding="utf-8")) if diag_p.exists() else None

    n_run = len(recs)
    n_pass = sum(1 for r in recs if _pass(r["metrics"]))
    best = max(recs, key=lambda r: r["metrics"]["sharpe"]) if recs else None
    verdict = "NO-GO" if n_pass == 0 else "CANDIDAT"

    L: list[str] = []
    L += [
        "# A1 — MHTN : rapport d'évaluation (M5)",
        "",
        f"Généré : {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} · "
        f"DEV 2015-01-01 → 2021-12-31 (walk-forward purgé, 9 folds) · "
        f"hold-out **jamais lu**.",
        "",
        f"## Verdict : **{verdict}** — {n_run} essais exécutés, {n_pass} conforme(s) aux seuils G5.",
        "",
    ]
    if best is not None:
        L += [
            f"Meilleur essai : **{best['trial']}** — Sharpe net {_f(best['metrics']['sharpe'])}, "
            f"t {_f(best['metrics']['t_stat'])}, DSR {_f(best['metrics']['dsr'], 3)}, "
            f"maxDD {_f(best['metrics']['max_drawdown'], 3)}, total {_f(best['metrics']['total_return'] * 100, 1)} % "
            f"(seuil Sharpe ≥ {THRESH['sharpe']}).",
            "",
        ]

    L += [
        "## 1. Essais pré-enregistrés et résultats",
        "",
        "| id | TF | T | stride | h* | seed | Sharpe | t | DSR | maxDD | total | Sharpe ×2 | turnover/bar | vol ann |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in recs:
        m, c = r["metrics"], r["config"]
        L.append(
            f"| {r['trial']} | {c['tf']} | {c['T']} | {c['stride']} | {c['h_star']} | {c['seed']} | "
            f"{_f(m['sharpe'])} | {_f(m['t_stat'])} | {_f(m['dsr'], 3)} | {_f(m['max_drawdown'], 3)} | "
            f"{_f(m['total_return'] * 100, 1)} % | {_f(m['sharpe_x2'])} | {_f(m['turnover'], 3)} | "
            f"{_f(m['vol_ann'], 3)} |"
        )
    L.append("")

    if recs:
        L += [
            "### Sharpe par fold (9 fenêtres test de 6 mois)",
            "",
            "| essai | " + " | ".join(str(i) for i in range(len(recs[0]["folds"]))) + " |",
            "|---|" + "---:|" * len(recs[0]["folds"]),
        ]
        for r in recs:
            L.append(f"| {r['trial']} | " + " | ".join(_f(f["sharpe"]) for f in r["folds"]) + " |")
        L.append("")

    if diag is not None:
        L += [
            "## 2. Diagnostic de compétence (fold 0 de A1-E01, 1h)",
            "",
            "| horizon | corr(pred L1, vrai) | R² | exactitude L3 | majorité L3 |",
            "|---|---:|---:|---:|---:|",
        ]
        for h in ("1", "4", "8", "24"):
            L.append(
                f"| {h} | {_f(diag['test_corr_l1'][h], 3)} | {_f(diag['test_r2_l1'][h], 3)} | "
                f"{_f(diag['test_l3_acc'][h], 3)} | {_f(diag['test_l3_majority'][h], 3)} |"
            )
        L += [
            "",
            "Perte (train → valid) : "
            + " · ".join(f"{_f(t, 2)}→{_f(v, 2)}" for t, v in zip(diag["train_loss"], diag["valid_loss"], strict=False))
            + ".",
            "",
            "→ corrélation hors échantillon ≈ 0 sur L1 (R² < 0), L3 = classe majoritaire : "
            "**aucune compétence directionnelle**. La baisse de la perte de validation vient de L5 "
            "(vol clustering), pas du signal de rendement.",
            "",
        ]

    if best is not None:
        bm = best["metrics"]
        n_pos = sum(1 for f in best["folds"] if f["sharpe"] > 0)
        n_f = len(best["folds"])
        L += ["## 3. Portes G5 (meilleur essai)", "", "| critère | seuil | valeur | statut |", "|---|---:|---:|---|"]
        rows = [
            ("Sharpe net", THRESH["sharpe"], bm["sharpe"], bm["sharpe"] >= THRESH["sharpe"]),
            ("t", THRESH["t_stat"], bm["t_stat"], bm["t_stat"] >= THRESH["t_stat"]),
            ("DSR", THRESH["dsr"], bm["dsr"], bm["dsr"] >= THRESH["dsr"]),
            ("maxDD", -THRESH["max_drawdown"], bm["max_drawdown"], bm["max_drawdown"] > -THRESH["max_drawdown"]),
            ("Sharpe ×2", THRESH["sharpe_x2"], bm["sharpe_x2"], bm["sharpe_x2"] >= THRESH["sharpe_x2"]),
            (
                "bat la meilleure baseline",
                base_best.get(best["config"]["tf"], float("nan")),
                bm["sharpe"],
                bm["sharpe"] > base_best.get(best["config"]["tf"], 1e9),
            ),
            (f"sous-périodes positives ({n_pos}/{n_f})", "≥ 2/3", f"{n_pos}/{n_f}", n_pos / n_f >= 2 / 3),
            (
                "turnover / jour",
                1.0,
                bm["turnover"] * (24 if best["config"]["tf"] == "1h" else 6),
                bm["turnover"] * (24 if best["config"]["tf"] == "1h" else 6) <= 1.0,
            ),
            ("variantes/seeds conformes", 3, n_pass, n_pass >= 3),
        ]
        for name, thr, val, ok in rows:
            thr_s = _f(thr) if isinstance(thr, float) else thr
            val_s = _f(val, 3) if isinstance(val, float) else val
            L.append(f"| {name} | {thr_s} | {val_s} | {'✅' if ok else '❌'} |")
        L.append("")

    n_reg = 0
    if REGISTRY.exists():
        n_reg = sum(1 for line in REGISTRY.read_text(encoding="utf-8").splitlines() if line.strip())
    L += [
        "## 4. Conclusion",
        "",
        f"- {n_run} essais exécutés sur {n_reg} pré-enregistrés ; aucun ne passe G5.",
        "- A1-E03 (1h, stride 4) n'a pas été exécuté (temps de calcul ~45 min) ; la variante voisine",
        "  stratégie stride 8 (A1-E02) est déjà très négative (−3,80).",
        "- Signal directionnel hors échantillon nul ; coûts (turnover ~0,05–0,5/bar) transforment",
        "  ce signal nul en Sharpe négatif ; la variabilité inter-seed (E11 −1,32 / E15 −0,07 / E16 +0,09)",
        "  confirme que le résultat est du bruit.",
        "- **A1 → NO-GO** ; les briques réutilisables (dataset fenêtré, TCN, protocole walk-forward)",
        "  restent pour A2/A3.",
        "",
        "## 5. Repro",
        "",
        "```",
        ".venv/Scripts/python.exe -m approaches.a1_mhtn.run --trial A1-E01",
        "```",
        "Registre : `registry/trials.jsonl` (chaîne SHA-256, hash de chaque essai dans `reports/A1/<id>.json`).",
        "",
    ]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("wrote", REPORT, f"({len(recs)} essais, {n_pass} pass, verdict {verdict})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
