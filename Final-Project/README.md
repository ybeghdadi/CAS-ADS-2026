# Final project: Forecasting China's Crude Oil Import Basket

**Status:** planned. The final project is expected to build on the project defined in the
[module 1 Conceptual Design Report](../M1/README.md), analysed in
[module 2](../M2/README.md) and modelled in [module 3](../M3/README.md).

## Research question

Can machine learning predict the composition of China's crude oil import basket one
month ahead, by region of origin and crude quality (API gravity and sulfur content)?
A reliable forecast would give physical crude traders an early signal of changes in
Chinese sourcing, useful for inventory management, vessel chartering and positioning
cargoes toward China or alternative destinations.

## Data

Monthly data from March 2017 onward, from commercially licensed providers (Kpler crude
flows, S&P Global market data). **The data is not published.**

- Chinese crude imports by region and crude quality, expressed as shares of total
  monthly imports (`BasketShare`)
- Global crude supply by region and quality, at loading month M−1
- Brent, WTI and Dubai benchmark prices and their spreads

## Starting point (modules 1–3)

- The basket is concentrated in a few origins and qualities, and is strongly
  persistent from one month to the next.
- Random Forest and XGBoost reach a test mean absolute error of about 0.43 pp, slightly
  better than ARIMAX and a naive "same as last month" benchmark (about 0.45 pp).
- Regional supply is the most informative exogenous variable. Prices and spreads add
  little so far.

## Planned work

- **Fair benchmark comparison**: evaluate all models against the naive M−1 forecast on
  exactly the same test months.
- **Ablation study**: measure the value of supply and market variables beyond the
  historical shares.
- **Additional features** where available: freight costs, crude differentials, refinery
  margins, official selling prices and forward prices instead of spot prices.
- **Operational feasibility**: check that M−1 data is published early enough for a
  real forecast.
- **Focus on large categories**, where forecast errors matter most for trading
  decisions.

## Folder content

| File / folder | Description |
|---|---|
| `README.md` | This project description (code and results will be added as the project progresses) |
