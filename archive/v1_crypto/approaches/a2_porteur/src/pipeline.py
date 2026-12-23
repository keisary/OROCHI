"""Pipeline v2 : parametres d'essai -> poids et convention de funding facture.

Une entree de ``trials.jsonl`` porte ``params``. Les entrees v0 (sans
``funding_convention``) gardent la convention du moteur (``w_t · f_t``) pour etre
reproductibles a l'identique ; les entrees deep utilisent la convention realiste
``w_t · f_{t+1}`` (``funding_convention = "next"``).
"""
from __future__ import annotations

import pandas as pd

from .signals import strategy_weights_v2

# parametres reconnus par strategy_weights_v2
_STR_KEYS = ("scheme", "agg", "funding_convention")
_INT_KEYS = ("window", "lag_funding", "mom_lookback", "rebal", "vol_window", "min_age",
             "squeeze_lookback", "vt_window", "quantile_decimals")
_FLOAT_KEYS = ("quantile", "threshold", "exclude_abs", "squeeze_cap", "band", "cap",
               "vol_target", "vt_max_leverage")
_BOOL_KEYS = ("residualize", "invvol")


def funding_convention(params: dict) -> str:
    """Convention de facturation du funding : 'same' (moteur) ou 'next' (realiste)."""
    conv = str(params.get("funding_convention", "same"))
    if conv not in ("same", "next"):
        raise ValueError(f"funding_convention inconnu: {conv!r}")
    return conv


def billed_funding(funding: pd.DataFrame, convention: str) -> pd.DataFrame:
    """Matrice de funding facturee aux poids : f_t ('same') ou f_{t+1} ('next')."""
    return funding.shift(-1) if convention == "next" else funding


def build_weights(params: dict, funding: pd.DataFrame, closes: pd.DataFrame,
                  elig: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construit (poids, funding facture) pour une entree de trials.jsonl."""
    p = dict(params)
    conv = funding_convention(p)
    billed = billed_funding(funding, conv)
    kwargs: dict = {"funding_billed": billed}
    for k in _STR_KEYS:
        if k in p and k != "funding_convention":
            kwargs[k] = str(p[k])
    for k in _INT_KEYS:
        if k in p and k != "quantile_decimals":
            # v0 : lag_funding ; v2 accepte aussi lag
            kwargs["lag" if k == "lag_funding" else k] = int(p[k])
    if "lag" in p and "lag_funding" not in p:
        kwargs["lag"] = int(p["lag"])
    for k in _FLOAT_KEYS:
        if k in p and p[k] is not None:
            kwargs[k] = float(p[k])
    for k in _BOOL_KEYS:
        if k in p:
            kwargs[k] = bool(p[k])
    # defauts v0
    kwargs.setdefault("scheme", "quantile")
    kwargs.setdefault("quantile", 0.2)
    w = strategy_weights_v2(funding, closes, elig, **kwargs)
    return w, billed
