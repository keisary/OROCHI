"""Génère reports/DIAG_OROCHI_2026-12.md à partir des JSON de reports/diag/ + data/exog/MANIFEST.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "reports" / "diag"


def load(name: str):
    p = DIAG / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return str(x)
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def build() -> str:
    L: list[str] = []
    a1 = load("a1_l1_floor.json")
    ic1 = load("a2_ic_1h.json")
    ic4 = load("a2_ic_4h.json")
    a3 = load("a3_a2e11.json")
    a4 = load("a4_ml_baselines.json")
    b1 = load("b1_loss_decomp.json")
    b4 = load("b4_cuda_bench.json")
    man = json.loads((ROOT / "data" / "exog" / "MANIFEST.json").read_text(encoding="utf-8"))

    L.append("# Diagnostic complet OROCHI v2 — 2026-12 (Parties A, B, C)")
    L.append("")
    L.append("*Diagnostic exploratoire — **hors registre** (`registry/trials.jsonl` reste à 35 essais).*")
    L.append(
        "*Périmètre : **DEV uniquement (≤ 2021-12-31)**. Le hold-out 2022-01-01 → 2026-12-18 n'a été ni lu ni chargé.*"
    )
    L.append("")
    L.append(
        "Scripts : `diagnostics/a1_l1_floor.py`, `a2_ic_screen.py`, `a3_a2e11.py`, `a4_ml_baselines.py`, "
        "`b1_loss_decomp.py`, `b4_cuda_bench.py`, `tools/ingest_exogenous.py` → JSON : `reports/diag/*.json`."
    )
    L.append("")

    # ------------------------------------------------------------------ 0
    L.append("## 0. Résumé exécutif")
    L.append("")
    L.append(
        "- **A1 (queue L1)** : skew −969,5 / kurt 985 564 ne viennent **pas** d'un bug mais de la division par σ_t≈0 "
        "pendant le peg EURCHF (2015-01-15 : σ=2,8e-5 → L1=−5177,9) et de vrais chocs macro (flash crash JPY "
        "2019-01-02, Brexit, or, élection UK). Un **plancher σ = q10 par symbole** réduit kurt 985 543 → 12 338 "
        "(h=1) et std 5,09 → 1,14 ; l'EWMA long n'aide guère (kurt 636 486, skew −700). Plancher + winsor ±3 = cible saine."
    )
    L.append(
        "- **A2 (screening IC)** : signal **mean-reversion** partout — |IC| max ≈ 0,043 (1h, `ret_1` à h=1) ; "
        "la famille momentum a **0 % de signes positifs** à tous les horizons ; |IC| ≈ 0,02–0,04 aux horizons "
        "longs (dd_*, base_strength_*, ma_gap_*). 56 paires de features |r|>0,90 (1h) / 44 (4h) = doublons. "
        "IC vs L3 plus faibles (max 0,028)."
    )
    L.append(
        "- **A3 (A2-E11)** : reproduction exacte (SR 0,357 ; folds identiques). XAGUSD pèse **+254 bps net** "
        "(+472 bruts −218 frais, 46 % du brut mangé) ; sans XAGUSD SR 0,357→0,275 ; **pondération inverse au "
        "spread : SR 0,439** ; 2020 porte tout (+9,5 %), 2019/2021 négatifs ; bande de non-trading ne rend rien "
        "(θ=0,02 → 0,359, θ≥0,05 → pire)."
    )
    L.append(
        "- **A4 (ML tabulaire)** : Ridge/ElasticNet/LightGBM sur `L1cs` ont un **IC OOS positif** aux horizons "
        "courts (≈ 0,011–0,018) et un **brut positif** (0,7–1,0) à h=4h (1h) mais un **net très négatif** "
        "(−5,6 à −8,9) car le turnover est énorme (rebalance toute les h barres) ; le brut retombe à ≈0 aux "
        "horizons 24–48 h. Hors XAGUSD, tout devient moins mauvais."
    )
    L.append(
        "- **B1 (loss multitâche)** : la baisse de la perte de validation vient **majoritairement de L3 et L5** "
        "(A1-E01 : L1 −23 %, L3 −42 %, L5 −35 % ; A2-E01 : L1 −16 %, L3 −55 %, L5 −29 %) — pas de la tête "
        "directionnelle L1."
    )
    L.append(
        "- **B2** : paramètres corrigés dans les READMEs (A1 8 180/8 436 ; A2 12 756 (+75 156 pour d=64) ; "
        "A3 5 252/5 380). **B3** : A3 PPO-PF **abandonné** ; spec `TCN/Patch → CGAT` écrite "
        "(`docs/REFONTE-SPATIO-TEMPORELLE.md`). **B4** : CUDA activé (torch 2.14.1+cu126, GTX 1660 Ti) — "
        "×1,8–2,0 sur les petits modèles (voir §B4)."
    )
    L.append(
        "- **C (exogènes)** : 28 séries téléchargées (FRED : DGS2/DGS10/VIXCLS/DTWEXBGS + 8 rendements 10Y OECD ; "
        "SKULD : S&P 500, or, argent, WTI, Brent, cuivre ; CFTC COT 10 marchés : USD index, EUR, JPY, GBP, "
        "CHF, CAD, AUD, NZD, or, argent) — couverture DEV **100 %** après alignement causal ; manifeste "
        "`data/exog/MANIFEST.json`."
    )
    L.append("")

    # ------------------------------------------------------------------ A1
    L.append("## Partie A — Diagnostic de signal & anomalies")
    L.append("")
    L.append("### A1. Queue extrême de L1 — cause et plancher de volatilité")
    L.append("")
    L.append("**Cause exacte** (les 8 pires `l1_1` bruts, 1h) :")
    L.append("")
    ex = sorted(a1["1h"]["extremes_l1_1_raw"], key=lambda x: x["l1_raw"])[:8]
    L.append("| symbole | timestamp | σ_t | l1_1 brut | l1_1 avec plancher | événement |")
    L.append("|---|---|---:|---:|---:|---|")
    notes = {
        ("EURCHF", "2015-01-15"): "fin du peg EURCHF (CHF shock)",
        ("GBPCHF", "2015-01-15"): "CHF shock",
        ("USDCHF", "2015-01-15"): "CHF shock",
        ("AUDJPY", "2019-01-02"): "flash crash JPY (vacances japonaises)",
        ("XAUUSD", "2015-07-20"): "flash crash or",
        ("EURJPY", "2015-06-26"): "Grèce / risk-off",
        ("XAUUSD", "2021-08-06"): "gold flash (payrolls)",
        ("GBPJPY", "2019-01-02"): "flash crash JPY",
        ("USDJPY", "2019-01-02"): "flash crash JPY",
        ("GBPUSD", "2017-06-08"): "élections UK",
        ("EURGBP", "2019-12-12"): "élections UK",
        ("GBPCAD", "2016-06-24"): "Brexit",
        ("CHFJPY", "2015-01-15"): "CHF shock",
    }
    for e in ex:
        ev = notes.get((e["symbol"], e["ts"][:10]), "")
        L.append(
            f"| {e['symbol']} | {e['ts'][:16]} | {e['sigma']:.3g} | {e['l1_raw']:.1f} | {e['l1_floor']:.1f} | {ev} |"
        )
    L.append("")
    L.append(
        "→ σ_t ≈ 0 **uniquement pour EURCHF le 15/01/2015** (la fenêtre de 96 barres est entièrement dans la "
        "période de peg à 1,20 : vol quasi nulle). Les autres extrêmes sont de **vrais chocs** (la vol passée "
        "ne les anticipe pas). Ce n'est donc pas « les heures creuses » qui dominent, même si plusieurs "
        "extrêmes tombent à 20–21 h UTC (ouverture asiatique, jours fériés)."
    )
    L.append("")
    L.append("**Comparaison avant/après** (plancher σ_fl = max(σ_t, q10_symbole(σ)) ; EWMA span=4W) :")
    L.append("")
    for tf in ("1h", "4h"):
        r = a1[tf]
        L.append(
            f"*{tf}* — σ : min {r['sigma_min']:.2e}, q10 {r['sigma_quantiles']['q10']:.2e}, médiane "
            f"{r['sigma_quantiles']['q50']:.2e}, q99 {r['sigma_quantiles']['q99']:.2e} ; planchers par symbole "
            f"∈ [{min(v['floor_q10'] for v in r['per_symbol_floor'].values()):.2e}, "
            f"{max(v['floor_q10'] for v in r['per_symbol_floor'].values()):.2e}] ; 10 % des barres touchées."
        )
        L.append("")
        L.append(
            "| h | std brut | min brut | skew brut | kurt brut | ‖x‖>3 brut | std plancher | min plancher | "
            "skew plancher | kurt plancher | ‖x‖>3 plancher | std EWMA | skew EWMA |"
        )
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for h in [str(x) for x in ([1, 4, 8, 24, 48, 120, 240] if tf == "1h" else [1, 2, 6, 12, 30, 60])]:
            d = r["distributions"][h]
            L.append(
                f"| {h} | {f(d['raw']['std'])} | {f(d['raw']['min'], 1)} | {f(d['raw']['skew'], 1)} | "
                f"{f(d['raw']['kurt'], 0)} | {f(d['raw']['share_abs_gt3'] * 100, 2)} % | {f(d['floor']['std'])} | "
                f"{f(d['floor']['min'], 1)} | {f(d['floor']['skew'], 1)} | {f(d['floor']['kurt'], 0)} | "
                f"{f(d['floor']['share_abs_gt3'] * 100, 2)} % | {f(d['ewma']['std'])} | {f(d['ewma']['skew'], 1)} |"
            )
        L.append("")
    L.append(
        "**Conclusion A1** : le plancher q10 par symbole réduit kurt de 985 543 → 12 338 (1h, h=1) et std "
        "5,09 → 1,14 ; EWMA long insuffisant. Les queues restantes sont des **chocs réels** (à traiter par "
        "winsor ±3, déjà appliqué aux cibles des modèles : std après winsor = 0,955). Le parquet principal "
        "`data/labels/fx_*_labels.parquet` **n'est pas modifié** : les labels avec plancher sont recalculés à "
        "la volée par `diagnostics/diag_common.py::build_labels_ext`."
    )
    L.append("")

    # ------------------------------------------------------------------ A2
    L.append("### A2. Screening univarié (IC Spearman) — L1cs (plancher σ) et L3")
    L.append("")
    L.append(
        "**Méthode** : features normalisées comme les modèles (z-score cross-section par date ±3, NaN→0) ; "
        "labels L1cs avec plancher σ q10 ; IC Spearman par année (2015–2021) puis moyenne ; horizons étendus "
        "1h {1,4,8,24,48,120,240} barres, 4h {1,2,6,12,30,60} barres (= 4h…240h)."
    )
    L.append("")
    for tf, r in (("1h", ic1), ("4h", ic4)):
        hs = r["hs"]
        L.append(f"**{tf}** — synthèse par horizon :")
        L.append("")
        hdr = "| h | max ‖IC‖ L1cs | % features ‖IC‖>0,01 | IC moyen famille momentum | % signes positifs momentum | IC moyen autres | max ‖IC‖ L3 | % ‖IC‖>0,01 L3 |"
        L.append(hdr)
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for h in hs:
            sh = r["momentum_vs_reversion"]["by_h"][str(h)]
            m = np.abs(np.array(r["ic_l1cs"][str(h)]["mean"]))
            m3 = np.abs(np.array(r["ic_l3"][str(h)]["mean"]))
            L.append(
                f"| {h} | {np.nanmax(m):.4f} | {np.nanmean(m > 0.01) * 100:.0f} % | "
                f"{sh['momentum_family_mean_ic']:.4f} | {sh['momentum_family_share_pos'] * 100:.0f} % | "
                f"{sh['other_family_mean_ic']:.4f} | {np.nanmax(m3):.4f} | {np.nanmean(m3 > 0.01) * 100:.0f} % |"
            )
        L.append("")
        L.append(f"**{tf}** — 15 meilleures features stables (score = max_h |IC moyen| × cohérence de signe) :")
        L.append("")
        cols = " | ".join(f"h={h}" for h in hs)
        L.append(f"| # | feature | best h | score | {cols} |")
        L.append("|---:|---|---:|---:|" + "---:|" * len(hs))
        for i, t in enumerate(r["top15_stable"], 1):
            vals = " | ".join(f"{t['ic_mean_by_h'][str(h)]:.4f}" for h in hs)
            L.append(f"| {i} | `{t['feature']}` | {t['best_h']} | {t['score']:.4f} | {vals} |")
        L.append("")
    L.append("**Colinéarité** :")
    for tf, r in (("1h", ic1), ("4h", ic4)):
        c = r["colinearity"]
        L.append(
            f"- {tf} : {c['n_pairs']} paires |r|>0,90 impliquant {c['n_features_involved']} features ; "
            f"top : " + ", ".join(f"`{p[0]}`↔`{p[1]}` ({p[2]})" for p in c["top_pairs"][:6])
        )
    L.append("")
    L.append(
        "**Momentum vs mean-reversion** : la famille momentum (ret_*, mom_sharpe_*, ma_gap_*, ma_slope_*, "
        "boll_z_*, bb_pos_*, dd_*, rsi_*) a un IC **négatif partout** (0 % de signes positifs à h≥4 en 1h et "
        "à tous les h en 4h) → le signal est **mean-reversion** (achat des baisses, vente des hausses) ; "
        "`ret_1` a l'IC le plus fort à h=1 (−0,043 en 1h, −0,025 en 4h). Aux horizons longs (120–240 h), "
        "l'IC des features de tendance/écart (`dd_*`, `ma_gap_*`, `base_strength_*`) reste négatif (~−0,03). "
        "Les features « autres » (vol, microstructure, temps, cross-section) ont un IC moyen ≈ 0."
    )
    L.append("")

    # ------------------------------------------------------------------ A3
    L.append("### A3. Décomposition de A2-E11 (4h, SR 0,357) par instrument et par année ; re-tests")
    L.append("")
    b = a3["repro_base"]
    L.append(
        f"Reproduction : folds identiques au rapport (`{a3['fold_sharpes']}`) ; SR net {b['sharpe']:.3f} "
        f"(publié 0,3578), brut {b['gross_sharpe']:.3f}, ×2 {b['sharpe_x2']:.3f}, turnover {b['turnover']:.3f}/bar, "
        f"frais {b['fees_bps_bar']:.3f} bps/bar, total {b['total_return'] * 100:.2f} %."
    )
    L.append("")
    pa = a3["per_asset"]
    items = sorted(pa.items(), key=lambda kv: kv[1]["net_bps"])
    L.append("| instrument | net (bps) | brut (bps) | frais (bps) | ‖w‖ moyen | Sharpe contrib |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for k, v in items[:5]:
        L.append(
            f"| {k} | {v['net_bps']:.0f} | {v['gross'] * 1e4:.0f} | {v['fees'] * 1e4:.0f} | {v['avg_abs_w']:.3f} | {v['sharpe_contrib']:.2f} |"
        )
    L.append("| … | | | | | |")
    for k, v in items[-5:]:
        L.append(
            f"| {k} | {v['net_bps']:.0f} | {v['gross'] * 1e4:.0f} | {v['fees'] * 1e4:.0f} | {v['avg_abs_w']:.3f} | {v['sharpe_contrib']:.2f} |"
        )
    tot_net = sum(v["net_bps"] for v in pa.values())
    tot_gross = sum(v["gross"] for v in pa.values()) * 1e4
    L.append("")
    x = pa["XAGUSD"]
    L.append(
        f"**XAGUSD** : net **+{x['net_bps']:.0f} bps**, brut +{x['gross'] * 1e4:.0f} bps, frais "
        f"−{x['fees'] * 1e4:.0f} bps (**{x['fees'] / x['gross'] * 100:.0f} % du brut**), poids moyen "
        f"|w|={x['avg_abs_w']:.3f}, Sharpe contrib {x['sharpe_contrib']:.2f}. "
        f"Somme des 25 actifs : net {tot_net:.0f} bps, brut {tot_gross:.0f} bps. "
        f"Autres paires chères : AUDCAD {pa['AUDCAD']['net_bps']:.0f} bps net, EURNZD "
        f"{pa['EURNZD']['net_bps']:.0f} bps net."
    )
    L.append("")
    L.append("**Par année** (folds test 6 mois ; 2017 et 2021 partiels) :")
    L.append("")
    L.append("| année | barres | total | Sharpe |")
    L.append("|---|---:|---:|---:|")
    for y, v in a3["by_year"].items():
        L.append(f"| {y} | {v['n_bars']} | {f(v['total'] * 100)} % | {f(v['sharpe'])} |")
    L.append("")
    L.append("**Re-tests** :")
    L.append("")
    rt = a3["retests"]
    L.append("| variante | Sharpe net | brut | ×2 | turnover/bar | frais bps/bar | t | total |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    L.append(
        f"| base (réf.) | {b['sharpe']:.3f} | {b['gross_sharpe']:.3f} | {b['sharpe_x2']:.3f} | "
        f"{b['turnover']:.3f} | {b['fees_bps_bar']:.3f} | {b['t_stat']:.2f} | {b['total_return'] * 100:.2f} % |"
    )
    for key in ("sans_XAGUSD", "inv_spread"):
        v = rt[key]
        L.append(
            f"| {key} | {v['sharpe']:.3f} | {v['gross_sharpe']:.3f} | {v['sharpe_x2']:.3f} | {v['turnover']:.3f} | "
            f"{v['fees_bps_bar']:.3f} | {v['t_stat']:.2f} | {v['total_return'] * 100:.2f} % |"
        )
    L.append("")
    L.append("**EMA des scores + no-trade band** (grille α × θ ; Sharpe net / turnover par bar) :")
    L.append("")
    L.append("| α \\ θ | " + " | ".join(f"{th}" for th in (0.0, 0.02, 0.05, 0.10, 0.20)) + " |")
    L.append("|---|" + "---|" * 5)
    eb = rt["ema_band"]
    for al in (1.0, 0.5, 0.25, 0.1):
        row = []
        for th in (0.0, 0.02, 0.05, 0.10, 0.20):
            cell = next(e for e in eb if e["alpha"] == al and e["theta"] == th)
            row.append(f"{cell['sharpe']:.3f} / {cell['turnover']:.3f}")
        L.append(f"| {al} | " + " | ".join(row) + " |")
    L.append("")
    L.append(
        "→ **aucun gain systématique** : la meilleure combinaison hors grille vide est α=0,5 θ=0,10 "
        "(0,297, turnover 0,017) ou θ=0,02 α=1 (0,359, identique à la base). Les bandes plus larges "
        "détruisent le Sharpe (−0,055 à θ=0,10 avec α=1) : le signal tourne vite et sa valeur est dans le "
        "turnover ; il n'y a pas de « bruit de turnover » récupérable par lissage."
    )
    L.append("")
    L.append(
        "**Baselines S0 sans XAGUSD** : "
        + " ; ".join(
            f"{k} SR {v['sharpe']:.2f} (brut {v['gross_sharpe']:.2f})" for k, v in a3["s0_sans_xagusd"].items()
        )
    )
    L.append("")

    # ------------------------------------------------------------------ A4
    if a4:
        L.append("### A4. Plancher ML tabulaire (Ridge / ElasticNet / LightGBM) — cible `L1cs` uniquement")
        L.append("")
        L.append(
            "Même découpage que A1/A2 : `purged_folds(dates, h=max(natifs))` (9 folds DEV), purge additionnelle "
            "h+2, échantillonnage 1 date / h barres ; features normalisées ±3 ; cible L1cs (plancher σ) "
            "winsorisée ±3 ; early stopping : aucun (modèles linéaires/GBM standard, 300 arbres, lr 0,05)."
        )
        L.append("")
        for tf in ("1h", "4h"):
            L.append(f"**{tf}** :")
            L.append("")
            L.append(
                "| h (barres) | modèle | IC OOS | Sharpe brut | Sharpe net | ×2 | turnover/bar | frais bps/bar | net sans XAG |"
            )
            L.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
            for h in [k for k in a4[tf] if k != "_meta"]:
                for m in ("ridge", "enet", "lgbm"):
                    c = a4[tf][h][m]
                    L.append(
                        f"| {h} | {m} | {c['ic_pooled_oos']:.4f} | {c['gross_mean_fold']:.3f} | "
                        f"{c['sharpe_mean_fold']:.3f} | {c['x2_mean_fold']:.3f} | "
                        f"{c.get('turnover_mean_fold', float('nan')):.4f} | "
                        f"{c.get('fees_bps_bar_mean_fold', float('nan')):.3f} | {c['no_xag_mean_fold']:.3f} |"
                    )
            L.append("")
        L.append(
            "→ Un **IC OOS réel mais minuscule** (0,011–0,018 à h court) est capté par les modèles linéaires ; "
            "le **brut est positif** à h=4 (1h, 0,73–1,03) et h=1 (4h, 0,86–1,01), mais le **net est massacré "
            "par les frais** (turnover énorme : rebalance toutes les h barres ; −5,6 à −8,9) ; à h=120 (1h) "
            "LightGBM garde IC 0,034, brut 0,68, net −0,11 (×2 −0,89). Les horizons 24–48 h sont plats "
            "(|IC| ≤ 0,01, brut ≈ 0)."
        )
        L.append("")

    # ------------------------------------------------------------------ B1
    if b1:
        L.append("## Partie B — Entraînement A1/A2 & refonte")
        L.append("")
        L.append("### B1. Décomposition de la loss multitâche (fold 0)")
        L.append("")
        for k in ("A1-E01", "A2-E01"):
            r = b1[k]
            e = r["epochs"]
            L.append(f"**{k}** ({r['tf']}, fold 0) — train ‖ valid par époque :")
            L.append("")
            L.append(
                "| ep | train L1 | train L3 | train L5 | train total | valid L1 | valid L3 | valid L5 | valid total |"
            )
            L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for x in e:
                t, v = x["train"], x["valid"]
                L.append(
                    f"| {x['epoch']} | {t['l1']:.4f} | {t['l3']:.4f} | {t['l5']:.4f} | {t['total']:.4f} | "
                    f"{v['l1']:.4f} | {v['l3']:.4f} | {v['l5']:.4f} | {v['total']:.4f} |"
                )
            v0, v1 = e[0]["valid"], e[-1]["valid"]
            d1 = v1["l1"] - v0["l1"]
            d3 = v1["l3"] - v0["l3"]
            d5 = v1["l5"] - v0["l5"]
            dt = d1 + d3 + d5
            L.append("")
            L.append(
                f"Baisse valid ({v0['total']:.3f} → {v1['total']:.3f}, Δ={dt:+.3f}) : L1 {d1:+.3f} ({d1 / dt * 100:.0f} %) · "
                f"L3 {d3:+.3f} ({d3 / dt * 100:.0f} %) · L5 {d5:+.3f} ({d5 / dt * 100:.0f} %) ; test après best epoch : "
                f"L1 {r['test_after_best']['l1']:.3f}, L3 {r['test_after_best']['l3']:.3f}, "
                f"L5 {r['test_after_best']['l5']:.3f}."
            )
            L.append("")
        L.append(
            "→ **la loss baisse surtout grâce à L3 (CE) et L5 (vol)** ; la tête L1 (celle qui sert à trader) "
            "ne contribue que 16–23 % de la baisse → le modèle apprend la structure des barrières et la vol, "
            "pas la direction."
        )
        L.append("")
        L.append("### B2. Correction de doc — nombres de paramètres réels")
        L.append("")
        L.append("| modèle | README avant | corrigé |")
        L.append("|---|---|---|")
        L.append("| A1 MHTN (C=16, F=96 / 100) | 19 412 | **8 180 / 8 436** (19 412 = variante C=32) |")
        L.append("| A2 CGAT (d=32, 2 têtes, 2 couches, F=96) | ~12 700 | **12 756** ; d=64, 4 têtes : **75 156** |")
        L.append("| A3 PPO-PF (F=96 / 100, H=32) | ~4 000 | **5 252 / 5 380** (H=64 : 14 596) |")
        L.append("")
        L.append("### B3. A3 abandonné + spécification de la refonte `TCN/Patch → CGAT`")
        L.append("")
        L.append(
            "A3 PPO-PF est **abandonné en l'état** : 12 essais, aucun positif (meilleur −0,02), turnover non "
            "maîtrisé. La spec technique de la refonte est dans `docs/REFONTE-SPATIO-TEMPORELLE.md` : entrée "
            "patchs temporels + features de régime globales non centrées ; cible unique L1cs (ou rang "
            "cross-section) ; L5 sorti dans un module de sizing/risque séparé ; loss différentiable IC ou "
            "Sharpe net avec pénalité de coût par actif `c_i |Δw_i|` ; ensemble de 5–10 seeds obligatoire."
        )
        L.append("")
        L.append("### B4. CUDA (GTX 1660 Ti)")
        L.append("")
        if b4:
            L.append(
                f"torch {b4['torch']} · `torch.cuda.is_available()` = **{b4['cuda_available']}** · "
                f"device = {b4.get('cuda_device')} · VRAM {b4.get('vram_mb', 'n/a')} Mo"
            )
            L.append("")
            if "A1_MHTN" in b4 and "cuda" in b4["A1_MHTN"]:
                L.append("| modèle | CPU (ms/pas) | GPU (ms/pas) | speedup GPU/CPU |")
                L.append("|---|---:|---:|---:|")
                for mk in ("A1_MHTN", "A2_CGAT"):
                    r = b4[mk]
                    L.append(
                        f"| {mk} | {r['cpu']['sec_per_step'] * 1000:.1f} | {r['cuda']['sec_per_step'] * 1000:.1f} | "
                        f"×{r['speedup_gpu_vs_cpu']:.2f} |"
                    )
                L.append("")
            L.append(
                "_Note : le .venv a été basculé de torch 2.16.0+cpu vers la dernière wheel CUDA "
                "disponible pour cp313 (2.14.1+cu126) ; 131 tests repassent en 28 s (vs 56 s). Les modèles "
                "étant petits (8k–13k paramètres), le gain est limité à ×1,8–2,0 sur ce lot ; il serait "
                "plus fort sur des batches plus gros (TCN/CGAT de la refonte)."
            )
            L.append("")
            L.append("Voir `reports/diag/b4_cuda_bench.json` pour le détail.")
        else:
            L.append("(benchmark non disponible)")
        L.append("")

    # ------------------------------------------------------------------ C
    L.append("## Partie C — Données exogènes (ingestion causale)")
    L.append("")
    L.append(
        "Téléchargées par `tools/ingest_exogenous.py` → fichiers bruts `data/exog/raw/`, manifeste "
        "`data/exog/MANIFEST.json` (couverture mesurée **sur DEV uniquement**)."
    )
    L.append("")
    L.append("| série | source | freq | première | dernière | n obs DEV | couverture DEV | règle anti-leakage |")
    L.append("|---|---|---|---|---|---:|---:|---|")
    for k, v in man["series"].items():
        if "error" in v:
            L.append(f"| {k} | {v.get('source', '')} | | | | | | ERREUR : {v['error']} |")
            continue
        L.append(
            f"| {k} | {v.get('source', '')} | {v.get('freq', '')} | {v.get('first', '')} | {v.get('last', '')} | "
            f"{v.get('n_obs_dev', '')} | {v.get('cover_dev_days', '')} | {v.get('leak_rule', '')} |"
        )
    L.append("")
    L.append("**Décalages de publication (anti-leakage)** :")
    L.append(
        "- FRED quotidien (DGS2, DGS10, VIXCLS, DTWEXBGS) : valeur du jour d disponible après clôture → "
        "décalée de **+1 jour** avant alignement (`date + 1 j`, puis ffill sur les dates FX)."
    )
    L.append(
        "- FRED/OECD mensuel (IRLTLT01*) : observation du mois M publiée vers le 10–15 du mois M+1 → "
        "**décalage de 30 jours** (≈ 1 mois)."
    )
    L.append(
        "- COT (CFTC) : `report_date` = **mardi** d'observation ; publication **vendredi 15:30 ET** "
        "(20:30 UTC hiver, 19:30 UTC été) → utilisé à partir du **lundi 00:00 UTC suivant** (conservateur)."
    )
    L.append("- SKULD 1d (S&P 500, or, argent, WTI, Brent, cuivre) : barre du jour d → utilisable à partir de **d+1**.")
    L.append(
        "- ⚠️ Les noms de contrats COT changent (p. ex. « BRITISH POUND STERLING » → « BRITISH POUND » en "
        "2022, « U.S. DOLLAR INDEX » → « USD INDEX ») : agrégation par date ; les séries restent continues."
    )
    L.append(
        "- ⚠️ Couverture 100 % = après ffill sur les dates de trading FX DEV (2 189 jours) — les valeurs "
        "brutes sont plus rares (hebdo/mensuel)."
    )
    L.append("")

    # ------------------------------------------------------------------ conclusions
    L.append("## Conclusions et priorités")
    L.append("")
    L.append(
        "1. **Réparer la cible** : plancher σ q10 par symbole (adopté dans les diagnostics) + winsor ±3. Le "
        "skew résiduel est fait de chocs macro réels, non d'un artefact."
    )
    L.append(
        "2. **Le signal existe mais est minuscule et mean-reversion** (IC ≈ 0,02–0,04). Il est capté par la "
        "régression linéaire (IC OOS 0,016–0,018 à h court, brut 0,7–1,0) mais **détruit par les frais** au "
        "rythme de rebalance actuel."
    )
    L.append(
        "3. **Réduire les coûts** : pondération inverse au spread (SR 0,357→0,439 sur A2-E11), exclusion ou "
        "traitement à part de XAGUSD (46 % de frais), turnover contraint (mais pas par bande : testé, pire)."
    )
    L.append(
        "4. **Refondre le modèle** selon `docs/REFONTE-SPATIO-TEMPORELLE.md` : cible unique L1cs/rang, loss "
        "IC/Sharpe avec coût par actif, L5 dans un module de risque séparé, ensemble 5–10 seeds, features "
        "exogènes de C + régime global non centré."
    )
    L.append("5. **A3 abandonné en l'état.** Le hold-out reste intact (jamais lu) et le registre reste à 35 essais.")
    L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    out = ROOT / "reports" / "DIAG_OROCHI_2026-12.md"
    out.write_text(build(), encoding="utf-8")
    print("wrote", out, len(out.read_text(encoding="utf-8").splitlines()), "lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
