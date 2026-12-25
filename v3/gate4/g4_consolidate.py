"""OROCHI v3 — consolidation Gate 4 : correction d'alignement du spillover + gate4_results.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import V3_REPORTS, save_json  # noqa: E402
from v3.event_studies.common import load_closes_ends  # noqa: E402
from v3.event_studies.study_itsm import local_hour_wide  # noqa: E402


def alignment_block() -> dict:
    cl, sp = load_closes_ends()
    us = local_hour_wide(cl["USA500.IDX-USD"], "ny")
    eu = local_hour_wide(cl["DEU.IDX-EUR"], "berlin")
    se = local_hour_wide(sp["DEU.IDX-EUR"], "berlin")
    r_us = us[16] / us[10] - 1.0
    r_eu = eu[10] / eu[8] - 1.0
    loc = pd.DatetimeIndex(eu.index).sort_values()
    nxt = np.clip(loc.searchsorted(pd.DatetimeIndex(r_us.index), side="right"), 0, len(loc) - 1)
    nd = loc[nxt]
    d = pd.concat(
        [
            r_us.rename("us"),
            pd.Series(r_eu.reindex(nd).to_numpy(), index=r_us.index).rename("eu"),
            pd.Series(se[8].reindex(nd).to_numpy(), index=r_us.index).rename("s8"),
            pd.Series(se[10].reindex(nd).to_numpy(), index=r_us.index).rename("s10"),
        ],
        axis=1,
    ).dropna()
    d["dow"] = d.index.day_of_week
    by_dow = {}
    for k, grp in d.groupby("dow"):
        by_dow[int(k)] = {"n": len(grp), "corr": round(float(grp["us"].corr(grp["eu"])), 4)}
    g = np.sign(d["us"]) * d["eu"] * 1e4
    c = 0.5 * (d["s8"] + d["s10"]) + 1.0
    nets = {}
    for nm, m in (("all", np.ones(len(d), bool)), ("mon_thu", d["dow"] <= 3), ("fri", d["dow"] == 4)):
        nets[nm] = {
            "n": int(m.sum()),
            "gross_bps": round(float(g[m].mean()), 2),
            "cost_bps": round(float(c[m].mean()), 2),
            "net_bps": round(float((g[m] - c[m]).mean()), 2),
        }
    return {
        "corr_all": round(float(d["us"].corr(d["eu"])), 4),
        "n_all": len(d),
        "corr_by_dow": by_dow,
        "deu_0810_net": nets,
        "note": "study_leadlag utilisait shift(-1) sur un index union (jours calendaires) : les paires "
        "ven->lun (vendredi US) étaient exclues ; alignement propre = prochaine date de bourse "
        "berlinoise : corr chute de 0,1612 (n=764) à 0,0738 (n=959).",
    }


def main() -> int:
    rep = V3_REPORTS
    out = {
        "assainissement": json.loads((rep / "gate4_assainissement.json").read_text()),
        "spillover": json.loads((rep / "gate4_spillover.json").read_text()),
        "walkforward": json.loads((rep / "gate4_walkforward.json").read_text()),
        "models": json.loads((rep / "gate4_models.json").read_text()),
        "verdict": json.loads((rep / "gate4_verdict.json").read_text()),
        "spillover_alignment_correction": alignment_block(),
    }
    save_json("gate4_results.json", out)
    print(json.dumps(out["spillover_alignment_correction"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
