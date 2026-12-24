"""Tests A2 CGAT — graphe biparti instruments ↔ devises (sans torch)."""

from __future__ import annotations

import numpy as np

from approaches.a2_cgat.src.graph import build_graph

SYMBOLS = [
    "EURUSD",
    "USDJPY",
    "GBPUSD",
    "EURJPY",
    "USDCHF",
    "EURCHF",
    "USDCAD",
    "GBPJPY",
    "AUDUSD",
    "EURGBP",
    "EURAUD",
    "AUDJPY",
    "EURCAD",
    "NZDUSD",
    "CHFJPY",
    "CADJPY",
    "USDSGD",
    "GBPCHF",
    "GBPAUD",
    "GBPCAD",
    "AUDCAD",
    "AUDNZD",
    "EURNZD",
    "XAUUSD",
    "XAGUSD",
]


def test_graph_small_structure():
    syms = ["EURUSD", "USDJPY", "XAUUSD"]
    g = build_graph(syms)
    assert g["currencies"] == ["EUR", "JPY", "USD", "XAU"]
    assert g["n_inst"] == 3
    assert g["n_nodes"] == 7
    adj = g["adj"]
    assert adj.shape == (7, 7)
    cidx = {c: 3 + j for j, c in enumerate(g["currencies"])}
    for i, s in enumerate(syms):
        neigh = set(np.where(adj[i])[0].tolist())
        assert neigh == {i, cidx[s[:3]], cidx[s[3:]]}


def test_graph_25_symbols_shape():
    g = build_graph(SYMBOLS)
    assert g["n_inst"] == 25
    assert len(g["currencies"]) == 11
    assert g["n_nodes"] == 36
    assert g["adj"].shape == (36, 36)


def test_graph_symmetric_self_loops():
    g = build_graph(SYMBOLS)
    adj = g["adj"]
    assert np.array_equal(adj, adj.T)
    assert np.all(np.diag(adj))


def test_graph_bipartite_no_instrument_instrument_edges():
    g = build_graph(SYMBOLS, self_loops=False)
    adj = g["adj"]
    inst = adj[:25, :25]
    assert not inst.any()  # aucune arête instrument–instrument
    curr = adj[25:, 25:]
    assert not curr.any()  # aucune arête devise–devise


def test_graph_each_instrument_two_currencies():
    g = build_graph(SYMBOLS, self_loops=False)
    adj = g["adj"]
    for i in range(25):
        assert adj[i].sum() == 2
    # EURUSD → EUR (base) et USD (quote)
    ci = {c: 25 + j for j, c in enumerate(g["currencies"])}
    i = SYMBOLS.index("EURUSD")
    assert adj[i, ci["EUR"]] and adj[i, ci["USD"]]
    i = SYMBOLS.index("XAUUSD")
    assert adj[i, ci["XAU"]] and adj[i, ci["USD"]]


def test_graph_usd_degree():
    g = build_graph(SYMBOLS, self_loops=False)
    ci = {c: 25 + j for j, c in enumerate(g["currencies"])}
    assert g["adj"][ci["USD"]].sum() == 10


def test_graph_every_currency_connected():
    g = build_graph(SYMBOLS, self_loops=False)
    assert g["adj"][25:].sum(axis=1).min() >= 1
