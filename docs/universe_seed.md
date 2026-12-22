# OROCHI — univers et biais de survie (universe seed)

## Ce que contient le panel `crypto_1d`
- Source : `GET https://fapi.binance.com/fapi/v1/exchangeInfo` — filtre `status == TRADING`,
  `quoteAsset == USDT`, `contractType == PERPETUAL` — photographie au 2026-12-22.
- 517 symboles (507 500 barres quotidiennes), 2019-09-08 → 2026-12-22.
- Chaque symbole commence à sa première barre disponible (date de listing).

## Biais de survie (à connaître avant de lire les résultats)
- `exchangeInfo` ne renvoie QUE les contrats actuellement en TRADING : les paires
  délistées (ex. LUNAUSDT, FTTUSDT, …) n'y figurent pas → le panel est **survivant**.
- Conséquence : les backtests sur ce panel surestiment un peu les performances
  (pas de perte catastrophique lors d'un délistage), surtout pour les stratégies long-only.
- Atténuation retenue : filtre de liquidité top-50 par volume quote médian 30 j
  (les délistages frappent surtout les small caps) + l'univers est recalculé chaque jour
  (un symbole qui se vide sort naturellement).

## Comment reconstituer les délistés (plus tard, si besoin)
- Archives Binance `data.binance.vision/data/futures/um/monthly/klines/` : lister les
  symboles présents historiquement, comparer à l'exchangeInfo courant.
- Alternative payante : Kaiko, CoinGecko Pro.

## Autres limites des données
- `funding` : somme des 3 fixings 8 h (00 h, 08 h, 16 h UTC) par jour ; jour partiel
  possible sur la dernière date observée.
- Dukascopy (`duka_1d`) : bid + ask (spread réel), volume FX = proxy (pas de volume réel
  sur le marché spot FX), pas de funding.
- Pas de flux d'ordres ni de carnet → A8 reconstruit des proxies d'order-flow via les
  klines intraday (taker_buy_base, trades).
