#!/usr/bin/env python
"""A3 PPO-PF — génère approaches/a3_ppo_pf/REPORT.md depuis reports/A3/*.json + le registre."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "A3"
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
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob("A3-*.json"))]
    recs.sort(key=lambda r: r["trial"])
    s0 = json.loads(S0.read_text(encoding="utf-8")) if S0.exists() else {"tf": {}}
    base_best = {tf: max(x["sharpe"] for x in rows) for tf, rows in s0.get("tf", {}).items()}

    n_run = len(recs)
    n_pass = sum(1 for r in recs if _pass(r["metrics"]))
    best = max(recs, key=lambda r: r["metrics"]["sharpe"]) if recs else None
    verdict = "NO-GO" if n_pass == 0 else "CANDIDAT"

    L: list[str] = []
    L += [
        "# A3 — PPO-PF : rapport d'évaluation (M7)",
        "",
        f"Généré : {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} · "
        f"DEV 2015-01-01 → 2021-12-31 (walk-forward purgé, 9 folds) · "
        f"exécution open_{{t+1}} · hold-out **jamais lu**.",
        "",
        f"## Verdict : **{verdict}** — {n_run} essais exécutés, {n_pass} conforme(s) aux seuils G7.",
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
        "| id | TF | stride | seed | hidden | iterations | Sharpe | t | DSR | maxDD | total | Sharpe ×2 "
        "| turnover/step | vol ann |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in recs:
        m, c = r["metrics"], r["config"]
        L.append(
            f"| {r['trial']} | {c['tf']} | {c['stride']} | {c['seed']} | {c['hidden']} | {c['iterations']} | "
            f"{_f(m['sharpe'])} | {_f(m['t_stat'])} | {_f(m['dsr'], 3)} | {_f(m['max_drawdown'], 3)} | "
            f"{_f(m['total_return'] * 100, 1)} % | {_f(m['sharpe_x2'])} | {_f(m['turnover'], 3)} | "
            f"{_f(m['vol_ann'], 3)} |"
        )
    L.append("")

    if recs:
        L += [
            "### Sharpe par fold (9 fenêtres test)",
            "",
            "| essai | " + " | ".join(str(i) for i in range(len(recs[0]["folds"]))) + " |",
            "|---|" + "---:|" * len(recs[0]["folds"]),
        ]
        for r in recs:
            L.append(f"| {r['trial']} | " + " | ".join(_f(f["sharpe"]) for f in r["folds"]) + " |")
        L.append("")

    if best is not None:
        bm = best["metrics"]
        n_pos = sum(1 for f in best["folds"] if f["sharpe"] > 0)
        n_f = len(best["folds"])
        t_day = 24 if best["config"]["tf"] == "1h" else 6
        L += ["## 2. Portes G7 (meilleur essai)", "", "| critère | seuil | valeur | statut |", "|---|---:|---:|---|"]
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
                bm["turnover"] * t_day / best["config"]["stride"],
                bm["turnover"] * t_day / best["config"]["stride"] <= 1.0,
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
        "## 3. Conclusion",
        "",
        f"- {n_run} essais exécutés (registre cumulé : {n_reg} essais, A1 + A2 + A3) ; aucun ne passe G7."
        if n_pass == 0
        else f"- {n_run} essais exécutés ; {n_pass} conforme(s).",
        "- Voir tableau ci-dessus (Sharpe net, DSR, variabilité inter-seed).",
        "- **A3 → NO-GO** ; aucune approche de la v2 n'a produit de système déployable → bilan final à écrire.",
        "",
        "## 4. Repro",
        "",
        "```",
        ".venv/Scripts/python.exe -m approaches.a3_ppo_pf.run --trial A3-E01",
        "```",
        "Registre : `registry/trials.jsonl` (chaîne SHA-256, hash de chaque essai dans `reports/A3/<id>.json`).",
        "",
    ]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("wrote", REPORT, f"({len(recs)} essais, {n_pass} pass, verdict {verdict})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
