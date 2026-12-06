# Module 1: Data Acquisition and Management

Understanding different data sources and how to manage them (acquisition, storage,
preparation).

## Project: Forecasting China's Crude Oil Import Basket – Conceptual Design Report

The module 1 assessment is a **Conceptual Design Report** for the data
science project carried through the CAS. It defines the question, the data, the data
model and the first exploratory results. The modelling itself is done in
[module 3](../M3/README.md).

### Objective

China is one of the world's largest crude oil importers. Crude grades differ in quality
(API gravity and sulfur content) and origin, and refineries differ in which qualities
they can process. The project investigates whether machine learning can predict the
**composition of China's crude oil import basket one month ahead**, by geographical
region and crude quality. Such a forecast could support physical trading decisions:
inventory management, vessel chartering and positioning cargoes toward China or
alternative destinations.

### Data

Monthly data from March 2017 onward (January and February 2017 are excluded because
coverage is incomplete), from commercially licensed providers (Kpler crude flows,
S&P Global market data). **The raw data is not published.** The full report in this
folder contains aggregated statistics and charts derived from it.

Three groups of variables:

- **Chinese crude imports**, aggregated monthly by region and crude quality and
  converted into shares of total imports (`BasketShare`, summing to 100% per month).
- **Global crude supply** for the same quality, lagged by one month (loading month):
  `Supply_Bbls`, `GlobalSameQualitySupply`, `OtherRegionsSameQualitySupply`.
- **Crude oil benchmarks**: Brent, WTI and Dubai monthly averages and their spreads
  (`Brent_Dubai_Spread`, `WTI_Dubai_Spread`, `Brent_WTI_Spread`), aligned so that
  month M conditions predict month M+1 imports.

#### Crude quality classification

| Crude quality | API gravity | Sulfur content |
|---|---|---|
| Light Sweet | > 31.1° | < 0.5% |
| Light Sour | > 31.1° | ≥ 0.5% |
| Medium Sweet | > 22.3° and ≤ 31.1° | < 0.5% |
| Medium Sour | > 22.3° and ≤ 31.1° | ≥ 0.5% |
| Heavy Sweet | ≤ 22.3° | < 0.5% |
| Heavy Sour | ≤ 22.3° | ≥ 0.5% |
| Condensate | from grade description | n/a |
| Unknown | missing information | missing information |

#### Regions of origin

Middle East, West Africa, North Africa, East & Southern Africa, Caspian & Central Asia,
North Sea, Europe & Mediterranean, North America, Latin America, Caribbean & Atlantic,
Asia Pacific, Russia.

### Data flow

```text
Data collection (Kpler crude flows + S&P Global market data, SQL)
        ▼
Data preparation (monthly aggregation, 100% shares, quality and region
                  classification, supply and market variables)
        ├──► Descriptive statistics (distributions, correlations, time series)
        ▼
Modelling (supervised ML: sktime, XGBoost, regression) ◄──► Model assessment
        ▼
Result: one-month-ahead basket forecast
```

### Preliminary findings

- `BasketShare` is strongly right-skewed and not normally distributed
  (Shapiro–Wilk W = 0.380, p < 0.001). The other numerical features are not normal
  either.
- Strong positive correlation between `BasketShare` and regional supply (r = 0.914),
  which may partly reflect structural differences between categories. Correlations
  with price spreads are close to zero.
- Friedman test: significant differences between regions and crude qualities
  (p < 0.001).
- Ljung–Box: significant autocorrelation at lag 12 in 53 of 68 Region × Quality series.
- Harmonic regression: no robust evidence of annual seasonality.

### Limitations and risks

- Only about 115 monthly observations per series.
- Missing drivers: freight, crude differentials, refinery margins, term contracts,
  official selling prices, inventories, sanctions and geopolitics.
- Spot prices are used, whereas buyers often decide on forward prices.
- Dependence on external data providers and on the company's data infrastructure.

## Folder content

| File / folder | Description |
|---|---|
| `README.md` | This summary of the Conceptual Design Report |
| `CDR-CAS-ADS-M1-Yassin Beghdadi.pdf` | Full Conceptual Design Report (signed) |
