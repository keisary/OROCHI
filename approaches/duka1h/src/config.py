"""DUKA1H — constantes pré-enregistrées (DEV seule, coûts, sessions, univers)."""
from __future__ import annotations

import pandas as pd

DEV_START = "2015-01-01"
DEV_END = "2020-12-31"
DEV_END_TS = pd.Timestamp("2020-12-31 23:59:59", tz="UTC")
HOLDOUT_START = "2021-01-01"
DEFAULT_STORE = "D:/OROCHI/data"

# DEV : 2 192 jours calendaires (2015-01-01 -> 2020-12-31)
CAL_DAYS = pd.date_range(DEV_START, DEV_END, freq="D", tz="UTC")

# Coûts (pré-enregistrés) : c_i = 0.5*spread_median_bps_i + 0.5 bp ; stress x2
SPREAD_FACTOR = 0.5
SLIPPAGE_BPS = 0.5
STRESS_MULT = 2.0

# Nettoyage des barres
MAX_RANGE = 0.50
MAX_ABS_RET = 0.20
JUMP_REANCHOR = 3

# Métriques
PERIODS_PER_YEAR = 252
N_TRIALS_PROJECT = 139
N_TRIALS_CHANTIER = 23
N_TRIALS_TOTAL = N_TRIALS_PROJECT + N_TRIALS_CHANTIER  # 162

SUBPERIODS = (
    ("2015-2016", "2015-01-01", "2016-12-31"),
    ("2017-2018", "2017-01-01", "2018-12-31"),
    ("2019-2020", "2019-01-01", "2020-12-31"),
)

THRESHOLDS = {
    "sharpe": 0.80,
    "t_stat": 2.0,
    "dsr": 0.95,
    "max_drawdown": 0.25,
    "sharpe_x2": 0.80,
    "turnover": 1.0,
}

# Univers
US_INDEX = ["USA500.IDXUSD", "USA30.IDXUSD", "USATECH.IDXUSD", "USSC2000.IDXUSD"]
INDEX14 = [
    "USA500.IDXUSD", "USA30.IDXUSD", "USATECH.IDXUSD", "USSC2000.IDXUSD",
    "DEU.IDXEUR", "FRA.IDXEUR", "GBR.IDXGBP", "JPN.IDXJPY", "HKG.IDXHKD",
    "AUS.IDXAUD", "CHE.IDXCHF", "EUS.IDXEUR", "ESP.IDXEUR", "ITA.IDXEUR",
]
FX_MAJORS = [
    "EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCHF",
    "USDCAD", "NZDUSD", "EURGBP", "EURJPY", "GBPJPY",
]

# Sessions locales (heure de début de barre) : (timezone, h0, h1) -> barres h0..h1
SESSIONS = {
    "USA500.IDXUSD": ("America/New_York", 9, 15),
    "USA30.IDXUSD": ("America/New_York", 9, 15),
    "USATECH.IDXUSD": ("America/New_York", 9, 15),
    "USSC2000.IDXUSD": ("America/New_York", 9, 15),
    "XAUUSD": ("America/New_York", 9, 15),
    "DEU.IDXEUR": ("Europe/Berlin", 9, 17),
    "FRA.IDXEUR": ("Europe/Berlin", 9, 17),
    "EUS.IDXEUR": ("Europe/Berlin", 9, 17),
    "ESP.IDXEUR": ("Europe/Berlin", 9, 17),
    "ITA.IDXEUR": ("Europe/Berlin", 9, 17),
    "CHE.IDXCHF": ("Europe/Zurich", 9, 17),
    "GBR.IDXGBP": ("Europe/London", 8, 16),
    "JPN.IDXJPY": ("Asia/Tokyo", 9, 15),
    "HKG.IDXHKD": ("Asia/Hong_Kong", 9, 16),
    "AUS.IDXAUD": ("Australia/Sydney", 10, 16),
}

# Ancre quotidienne commune (clôture de la dernière barre dont la fin <= 22:00 UTC)
DAILY_ANCHOR_HOUR_UTC = 22
