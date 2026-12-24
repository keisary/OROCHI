"""A2 CGAT — graphe biparti instruments (25) ↔ devises (11, + self-loops style GAT).

Chaque instrument XXXYYY est relié à ses deux devises XXX (base) et YYY (quote).
XAUUSD relie XAU et USD ; XAGUSD relie XAG et USD. Aucun lien instrument–instrument ni
devise–devise.
"""

from __future__ import annotations

import numpy as np


def build_graph(symbols: list[str], self_loops: bool = True) -> dict:
    """Construit l'adjacence (n_nodes × n_nodes, bool) du graphe biparti + métadonnées.

    Retourne : adj, currencies (liste triée), base / quote (indices de nœuds devises par
    instrument), n_inst, n_nodes.
    """
    currencies = sorted({s[:3] for s in symbols} | {s[3:] for s in symbols})
    n_inst = len(symbols)
    cidx = {c: n_inst + i for i, c in enumerate(currencies)}
    n_nodes = n_inst + len(currencies)
    base = np.array([cidx[s[:3]] for s in symbols], dtype=np.int64)
    quote = np.array([cidx[s[3:]] for s in symbols], dtype=np.int64)
    adj = np.zeros((n_nodes, n_nodes), dtype=bool)
    for i in range(n_inst):
        adj[i, base[i]] = True
        adj[base[i], i] = True
        adj[i, quote[i]] = True
        adj[quote[i], i] = True
    if self_loops:
        np.fill_diagonal(adj, True)
    return {
        "adj": adj,
        "currencies": currencies,
        "base": base,
        "quote": quote,
        "n_inst": n_inst,
        "n_nodes": n_nodes,
    }
