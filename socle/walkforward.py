"""Walk-forward purgé OROCHI-FX : folds chronologiques train 2 ans / valid 3 mois / test 6 mois,
embargo = h barres (+1 de marge) entre chaque phase (cf. labels.fx_labels.purge_last_train_pos).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    i_train: np.ndarray
    i_valid: np.ndarray
    i_test: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def purged_folds(
    dates: pd.DatetimeIndex | pd.Series,
    h: int,
    train_years: float = 2,
    valid_months: int = 3,
    test_months: int = 6,
) -> list[Fold]:
    """Folds walk-forward sur la grille chronologique `dates` (unique, triée).

    - fold k : train [a, a+train_years) ; valid [+valid_months) ; test [+test_months) ;
      a_{k+1} = a_k + test_months ;
    - purge : dernière ligne train <= pos(valid_start) − h − 2 (idem valid/test) ;
    - les plages des tests successifs ne se chevauchent pas.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates).unique())).sort_values()
    if len(dates) == 0:
        return []
    folds: list[Fold] = []
    anchor = dates[0]
    last = dates[-1]
    while True:
        t_tr_end = anchor + pd.DateOffset(years=int(train_years), months=round((train_years - int(train_years)) * 12))
        t_va_end = t_tr_end + pd.DateOffset(months=valid_months)
        t_te_end = t_va_end + pd.DateOffset(months=test_months)
        if t_te_end > last:
            break
        p_tr0 = int(dates.searchsorted(anchor, side="left"))
        p_va0 = int(dates.searchsorted(t_tr_end, side="left"))
        p_te0 = int(dates.searchsorted(t_va_end, side="left"))
        p_end = int(dates.searchsorted(t_te_end, side="left"))
        tr_last = p_va0 - h - 2
        va_last = p_te0 - h - 2
        i_train = np.arange(p_tr0, max(p_tr0, tr_last + 1))
        i_valid = np.arange(p_va0, max(p_va0, va_last + 1))
        i_test = np.arange(p_te0, p_end)
        if len(i_train) > 0 and len(i_test) > 0:
            folds.append(Fold(i_train, i_valid, i_test, dates[p_te0], dates[p_end - 1]))
        anchor = anchor + pd.DateOffset(months=test_months)
    return folds
