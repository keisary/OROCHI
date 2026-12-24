#!/usr/bin/env python
"""Ingestion causale des données exogènes OROCHI v2 (Partie C du diagnostic 2026-12).

Sources :
  - FRED (CSV public, sans clé) : taux souverains US 2Y/10Y (DGS2, DGS10), VIX (VIXCLS),
    indice dollar large (DTWEXBGS), rendements longs 10Y OECD pour DE/JP/GB/CH/CA/AU/NZ/EA
    (IRLTLT01***M156N, mensuel).
  - SKULD (Dukascopy 1d, déjà local) : S&P 500 (USA500.IDX-USD), or (XAU-USD), argent (XAG-USD),
    pétrole WTI (LIGHT.CMD-USD), Brent (BRENT.CMD-USD), cuivre (COPPER.CMD-USD).
  - CFTC COT (Socrata publicreporting.cftc.gov, dataset 6dca-aqww « futures only ») :
    positionnement non-commercial net des devises (USD index, EUR, JPY, GBP, CHF, CAD, AUD, NZD)
    + or + argent, hebdomadaire (mardi), publié le vendredi 15:30 ET.

RÈGLE ANTI-LEAKAGE (documentée dans le manifeste) :
  - FRED quotidien : valeur du jour d disponible après la clôture → utilisable à partir de d+1
    (décalage 1 jour calendaire appliqué au moment de l'alignement).
  - FRED mensuel : observation du mois M publiée vers le 10–15 du mois M+1 → utilisable à partir
    du 1er jour du mois M+2 (décalage 1 mois).
  - COT : report_date = mardi d'observation ; publication le vendredi 15:30 ET (= 20:30 UTC hiver,
    19:30 UTC été) → utilisable au plus tôt le lundi 00:00 UTC suivant (conservateur).

Les fichiers bruts sont écrits dans data/exog/raw/ ; le manifeste (couverture DEV, décalages)
dans data/exog/MANIFEST.json. AUCUN calcul sur 2022+ n'est fait ici (la couverture est mesurée
sur DEV uniquement).
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.config import DEV_END  # noqa: E402

RAW = ROOT / "data" / "exog" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

FRED = {
    "DGS2": ("US Treasury 2Y yield (daily, %)", "daily", 1, "FRED DGS2"),
    "DGS10": ("US Treasury 10Y yield (daily, %)", "daily", 1, "FRED DGS10"),
    "VIXCLS": ("CBOE VIX close (daily)", "daily", 1, "FRED VIXCLS"),
    "DTWEXBGS": ("Nominal Broad U.S. Dollar Index (daily)", "daily", 1, "FRED DTWEXBGS"),
    "IRLTLT01DEM156N": ("Long-term gov bond yield 10Y - Germany (monthly)", "monthly", 30, "FRED/OECD"),
    "IRLTLT01JPM156N": ("Long-term gov bond yield 10Y - Japan (monthly)", "monthly", 30, "FRED/OECD"),
    "IRLTLT01GBM156N": ("Long-term gov bond yield 10Y - United Kingdom (monthly)", "monthly", 30, "FRED/OECD"),
    "IRLTLT01CHM156N": ("Long-term gov bond yield 10Y - Switzerland (monthly)", "monthly", 30, "FRED/OECD"),
    "IRLTLT01CAM156N": ("Long-term gov bond yield 10Y - Canada (monthly)", "monthly", 30, "FRED/OECD"),
    "IRLTLT01AUM156N": ("Long-term gov bond yield 10Y - Australia (monthly)", "monthly", 30, "FRED/OECD"),
    "IRLTLT01NZM156N": ("Long-term gov bond yield 10Y - New Zealand (monthly)", "monthly", 30, "FRED/OECD"),
    "IRLTLT01EZM156N": ("Long-term gov bond yield 10Y - Euro area (monthly)", "monthly", 30, "FRED/OECD"),
}

SKULD = {
    "USA500.IDX-USD": ("SP500_proxy", "S&P 500 index (Dukascopy 1d)", 1),
    "XAU-USD": ("GOLD", "Gold vs USD (Dukascopy 1d)", 1),
    "XAG-USD": ("SILVER", "Silver vs USD (Dukascopy 1d)", 1),
    "LIGHT.CMD-USD": ("WTI", "WTI crude (Dukascopy 1d)", 1),
    "BRENT.CMD-USD": ("BRENT", "Brent crude (Dukascopy 1d)", 1),
    "COPPER.CMD-USD": ("COPPER", "Copper (Dukascopy 1d)", 1),
}

COT_KEYS = {
    "USD_INDEX": ["U.S. DOLLAR INDEX", "USD INDEX"],
    "EUR": ["EURO FX - CHICAGO"],
    "JPY": ["JAPANESE YEN - CHICAGO"],
    "GBP": ["BRITISH POUND STERLING", "BRITISH POUND - CHICAGO"],
    "CHF": ["SWISS FRANC"],
    "CAD": ["CANADIAN DOLLAR"],
    "AUD": ["AUSTRALIAN DOLLAR"],
    "NZD": ["NEW ZEALAND DOLLAR"],
    "GOLD": ["GOLD - COMMODITY EXCHANGE"],
    "SILVER": ["SILVER - COMMODITY EXCHANGE"],
}
COT_BASE = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"


def fetch(url: str, timeout: int = 60) -> bytes:
    """Téléchargement via curl (urllib time-out sur FRED)."""
    import subprocess

    r = subprocess.run(
        ["curl", "-sS", "-L", "-m", str(timeout), "-A", "Mozilla/5.0 (OROCHI diag)", url],
        capture_output=True,
        timeout=timeout + 30,
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace")[:300])
    return r.stdout


def fetch_fred(sid: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    raw = fetch(url)
    (RAW / f"fred_{sid}.csv").write_bytes(raw)
    df = pd.read_csv(io.BytesIO(raw))
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: "date", sid: "value"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"]).reset_index(drop=True)


def fetch_cot() -> pd.DataFrame:
    like = " OR ".join(
        f"upper(market_and_exchange_names) like '%{k}%'"
        for ks in COT_KEYS.values()
        for k in ks
    )
    where = f"report_date_as_yyyy_mm_dd between '2014-12-01' and '2026-12-31' AND ({like})"
    cols = (
        "market_and_exchange_names,report_date_as_yyyy_mm_dd,"
        "noncomm_positions_long_all,noncomm_positions_short_all,open_interest_all,"
        "comm_positions_long_all,comm_positions_short_all"
    )
    params = {"$select": cols, "$where": where, "$order": "report_date_as_yyyy_mm_dd", "$limit": "50000"}
    url = COT_BASE + "?" + urllib.parse.urlencode(params)
    raw = fetch(url, timeout=120)
    (RAW / "cftc_cot_futures_only.json").write_bytes(raw)
    d = json.loads(raw)
    df = pd.DataFrame(d)
    df = df.rename(columns={"report_date_as_yyyy_mm_dd": "report_date"})
    df["report_date"] = pd.to_datetime(df["report_date"])
    for c in (
        "noncomm_positions_long_all",
        "noncomm_positions_short_all",
        "open_interest_all",
        "comm_positions_long_all",
        "comm_positions_short_all",
    ):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # rattachement aux clés
    def key_of(n: str) -> str | None:
        for k, pats in COT_KEYS.items():
            if any(p in n for p in pats):
                return k
        return None

    df["key"] = df["market_and_exchange_names"].map(key_of)
    df = df.dropna(subset=["key"])
    # agrégation par (report_date, key) : somme des positions (le nom du contrat peut changer)
    g = (
        df.groupby(["report_date", "key"], as_index=False)
        .agg(
            noncomm_long=("noncomm_positions_long_all", "sum"),
            noncomm_short=("noncomm_positions_short_all", "sum"),
            open_interest=("open_interest_all", "sum"),
            comm_long=("comm_positions_long_all", "sum"),
            comm_short=("comm_positions_short_all", "sum"),
            n_contracts=("market_and_exchange_names", "nunique"),
        )
        .sort_values(["key", "report_date"])
    )
    g["noncomm_net"] = g["noncomm_long"] - g["noncomm_short"]
    g["noncomm_net_oi"] = g["noncomm_net"] / g["open_interest"].replace(0, np.nan)
    # disponibilité : vendredi 15:30 ET = 20:30 UTC (hiver) / 19:30 UTC (été) → lundi 00:00 UTC
    rd = g["report_date"]
    # jour de semaine du mardi + 3 jours = vendredi ; on arrondit au lundi suivant
    fri = rd + pd.Timedelta(days=3)
    # lundi suivant = fri + 3 jours (vendredi → lundi)
    g["available_at"] = (fri + pd.Timedelta(days=3)).dt.normalize() + pd.Timedelta(hours=0)
    return g


def main() -> int:
    manifest: dict = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "series": {}}
    # --- référence calendrier FX (dates de trading du panneau 4h DEV)
    p4 = pd.read_parquet(ROOT / "data/panels/fx_4h.parquet", columns=["ts"])
    p4 = p4[p4["ts"] <= DEV_END]
    fx_dates = pd.DatetimeIndex(
        pd.DatetimeIndex(p4["ts"]).tz_convert("UTC").tz_localize(None).normalize().unique()
    ).sort_values()
    fx_dates_dev = fx_dates[fx_dates <= pd.Timestamp("2021-12-31")]
    n_dev_days = len(fx_dates_dev)
    print("FX trading dates DEV:", n_dev_days, flush=True)

    # --- FRED
    for sid, (desc, freq, lag_days, src) in FRED.items():
        try:
            df = fetch_fred(sid)
        except Exception as e:  # réseau
            manifest["series"][sid] = {"desc": desc, "source": src, "error": str(e)}
            print("FAIL", sid, e, flush=True)
            continue
        d = df[["date", "value"]].copy()
        dev = d[d["date"] <= pd.Timestamp("2021-12-31")]
        # couverture DEV après alignement causal (décalage lag_days) + ffill sur les jours FX
        shift = pd.Timedelta(days=lag_days)
        av = (d["date"] + shift).to_numpy()
        s = pd.Series(d["value"].to_numpy(), index=pd.DatetimeIndex(av))
        s = s[~s.index.duplicated(keep="last")].sort_index()
        aligned = s.reindex(fx_dates_dev, method="ffill")
        manifest["series"][f"fred_{sid}"] = {
            "desc": desc,
            "source": src,
            "freq": freq,
            "n_obs_total": int(len(d)),
            "first": str(df["date"].min().date()),
            "last": str(df["date"].max().date()),
            "n_obs_dev": int(len(dev)),
            "dev_first": str(dev["date"].min().date()) if len(dev) else None,
            "dev_last": str(dev["date"].max().date()) if len(dev) else None,
            "cover_dev_days": round(float(aligned.notna().mean()), 4),
            "lag_days_keyed": lag_days,
            "leak_rule": "disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant)",
        }
        print(sid, "n", len(d), "cover", manifest["series"][f"fred_{sid}"]["cover_dev_days"], flush=True)

    # --- SKULD (1d Dukascopy)
    for code, (name, desc, lag) in SKULD.items():
        p = Path(f"D:/SKULD/data/panel/1d/{code}.parquet")
        if not p.exists():
            manifest["series"][f"skuld_{name}"] = {"desc": desc, "error": "absent"}
            continue
        d = pd.read_parquet(p, columns=["ts", "close"]).rename(columns={"ts": "date", "close": "value"})
        d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
        d = d.dropna().sort_values("date")
        d.to_csv(RAW / f"skuld_{name}.csv", index=False)
        dev = d[d["date"] <= pd.Timestamp("2021-12-31")]
        s = pd.Series(d["value"].to_numpy(), index=pd.DatetimeIndex(d["date"] + pd.Timedelta(days=lag)))
        s = s[~s.index.duplicated(keep="last")].sort_index()
        aligned = s.reindex(fx_dates_dev, method="ffill")
        manifest["series"][f"skuld_{name}"] = {
            "desc": desc,
            "source": f"SKULD 1d {code}",
            "freq": "daily",
            "n_obs_total": int(len(d)),
            "first": str(d["date"].min().date()),
            "last": str(d["date"].max().date()),
            "n_obs_dev": int(len(dev)),
            "dev_first": str(dev["date"].min().date()) if len(dev) else None,
            "dev_last": str(dev["date"].max().date()) if len(dev) else None,
            "cover_dev_days": round(float(aligned.notna().mean()), 4),
            "lag_days_keyed": lag,
            "leak_rule": "barre quotidienne du jour d → utilisable à partir de d+1",
        }
        print(name, len(d), manifest["series"][f"skuld_{name}"]["cover_dev_days"], flush=True)

    # --- COT
    try:
        g = fetch_cot()
        g.to_parquet(RAW / "cot_currencies.parquet", index=False)
        for k in COT_KEYS:
            gk = g[g["key"] == k]
            gdev = gk[gk["available_at"] <= pd.Timestamp("2021-12-31 23:59:59")]
            s = pd.Series(gk["noncomm_net_oi"].to_numpy(), index=pd.DatetimeIndex(gk["available_at"]))
            s = s[~s.index.duplicated(keep="last")].sort_index()
            aligned = s.reindex(fx_dates_dev, method="ffill")
            manifest["series"][f"cot_{k}"] = {
                "desc": f"CFTC COT futures-only non-commercial net / OI — {k} (weekly)",
                "source": "CFTC Socrata 6dca-aqww",
                "freq": "weekly",
                "n_obs_total": int(len(gk)),
                "first": str(gk["report_date"].min().date()),
                "last": str(gk["report_date"].max().date()),
                "n_obs_dev": int(len(gdev)),
                "cover_dev_days": round(float(aligned.notna().mean()), 4),
                "leak_rule": "observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant",
            }
            print("cot", k, len(gk), manifest["series"][f"cot_{k}"]["cover_dev_days"], flush=True)
    except Exception as e:
        manifest["cot_error"] = str(e)
        print("cot FAIL", e, flush=True)

    (ROOT / "data" / "exog" / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("wrote MANIFEST")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
