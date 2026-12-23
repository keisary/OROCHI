"""Selection de la configuration finale A6-E03 — inner validation uniquement.

Lit les deux vagues de tuning nested (`tune_inner_v2.json` et `tune_inner_v2_stage2.json`),
classe les 27 configurations par Sharpe pooled de validation interne (critere annonce dans
`tune_inner.py`, departage par turnover croissant) et ecrit `results/selection_inner.json`.

Aucun chiffre OOS n'est lu ni calcule ici : les fenetres de validation sont entierement
dans la fenetre train de chaque fold (270 j train / 7 j embargo / 87 j val).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "approaches/a6_joueur/results"


def main() -> None:
    rows = []
    for name in ("tune_inner_v2.json", "tune_inner_v2_stage2.json"):
        d = json.loads((RES / name).read_text(encoding="utf-8"))
        for r in d["results"]:
            rows.append({
                "id": r["id"], "source": name,
                "ppo_kwargs": r["ppo_kwargs"], "overlay": r["overlay"],
                "val_sharpe_pooled": r["val_sharpe_pooled"],
                "val_sharpe_fold_mean": r["val_sharpe_fold_mean"],
                "val_sharpe_fold_med": r["val_sharpe_fold_med"],
                "val_sharpe_fold_pos": r["val_sharpe_fold_pos"],
                "val_turnover": r["val_turnover"],
                "val_maxdd_pooled": r["val_maxdd_pooled"],
            })
    rows.sort(key=lambda x: (-float(x["val_sharpe_pooled"]), float(x["val_turnover"])))
    best = rows[0]
    out = {
        "criterion": "argmax val_sharpe_pooled (tie-break: turnover croissant) sur 12 folds "
                     "x 2 seeds, fenetres 270/7/87 dans le train ; aucun OOS.",
        "n_configs": len(rows),
        "selected_id": best["id"],
        "selected": best,
        "top10": rows[:10],
        "anchor_inner_ref": {
            "mom_raw": {"val_sharpe_pooled": 0.947, "val_t_days": 1.60, "maxdd": 0.435, "turnover": 0.165},
            "mom_VT10": {"val_sharpe_pooled": 0.953, "val_t_days": 1.61, "maxdd": 0.163, "turnover": 0.061},
            "mom_VT08": {"val_sharpe_pooled": 0.980, "val_t_days": 1.66, "maxdd": 0.136, "turnover": 0.050},
            "note": "ancre_inner.py, memes fenetres inner (12 folds, 1044 j) ; le PPO v2 "
                    "reste sous l'ancre momentum+VT10 -> l'acteur n'ajoute pas de signal au prior.",
        },
    }
    (RES / "selection_inner.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[select] {len(rows)} configs ; selection = {best['id']} pooled {best['val_sharpe_pooled']:.3f} "
          f"turn {best['val_turnover']:.3f} dd {best['val_maxdd_pooled']:.3f}")
    for r in rows[:6]:
        print(f"  {r['id']:30s} pooled {r['val_sharpe_pooled']:6.3f} fmean {r['val_sharpe_fold_mean']:6.3f} "
              f"fmed {r['val_sharpe_fold_med']:6.3f} pos {r['val_sharpe_fold_pos']}/12 turn {r['val_turnover']:.3f}")


if __name__ == "__main__":
    main()
