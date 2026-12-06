# Module 2: Statistical Inference for Data Science

Block module: recall or become familiar with typical statistical inference methods.

## Project: China's crude oil import basket – statistical patterns and one-month-ahead predictability

The module 2 deliverable is an exploratory statistical analysis of the dataset defined
in [module 1](../M1/README.md), presented as a slide deck and backed by a Python script.
Its purpose is to understand the structure of the data before choosing forecasting
models in [module 3](../M3/README.md).

### Questions investigated

1. **Composition**: which regions and crude qualities dominate China's imports?
2. **Variability**: how widely do volumes and shares fluctuate?
3. **Group differences**: do regions and qualities have systematically different
   within-month ranks?
4. **Temporal structure**: do shares show serial dependence or an annual cycle?

### Methods and results

| Question | Method | Result (α = 0.05) |
|---|---|---|
| Distribution of `BasketShare` | Histogram, Q–Q plot, Shapiro–Wilk | Strongly right-skewed, not normal (W = 0.380, p < 0.001) |
| Relationship with features | Pearson correlation matrix, scatter plots | Strong association with regional supply (r = 0.914), likely partly a category-size effect; near-zero correlation with price spreads |
| Differences between regions | Friedman test (months as blocks) | Reject H0: within-month ranks differ across the 12 regions |
| Differences between qualities | Friedman test | Reject H0: within-month ranks differ across the 8 qualities |
| Serial dependence | Ljung–Box at lags 1, 3, 6, 12, 24, 60 per Region × Quality series | Significant autocorrelation in 53 of 68 series at lags 1 to 12 |
| Annual seasonality | Harmonic regression (12-month sine/cosine plus trend, HAC errors) | Only 2 of 68 series significant: no robust annual seasonality |

### Friedman test details

| Grouping | Months (blocks) | Groups | χ² statistic | p-value |
|---|---|---|---|---|
| Region | 114 | 12 | 1,087.55 | 2.7 × 10⁻²²⁶ |
| Crude quality | 114 | 8 | 687.60 | < 0.001 |

### Temporal dependence

![Ljung–Box test results by lag](figures/ljung_box_results.svg)

Serial dependence is widespread: at lags 1 to 12, 78% of the series reject the
no-autocorrelation hypothesis. Lag 60 is large compared with about 114 monthly
observations and should be read with caution. A significant lag-12 test does not prove
seasonality on its own, which is why the harmonic regression was added (only 2 of 68
series significant).

### Conclusions for forecasting

- The basket is concentrated in a few origins and qualities.
- Past `BasketShare` values look like promising predictors, which motivates lagged
  features and autoregressive models in module 3.
- Supply may add predictive information. The contribution of price spreads has to be
  evaluated in the models.
- No seasonal component is needed.

## Folder content

| File / folder | Description |
|---|---|
| `figures/ljung_box_results.svg` | Chart of the Ljung–Box results by lag (test results only) |
| `src/descriptive_statistics.py` | Descriptive statistics, box plots, histograms, correlations, Shapiro–Wilk, Friedman, Ljung–Box and harmonic regression tests |
| `README.md` | This summary |

The slide deck itself is not included because its charts and figures are derived from
licensed data.

## Data and running the script

The script reads data through two private extraction modules (`extract_kpler`,
`extract_market_spreads`) that query licensed Kpler and S&P Global data. These modules
and the data are **not** part of this repository. The code is shared to document the
analysis.

Required packages: `pandas`, `numpy`, `matplotlib`, `scipy`, `statsmodels`, `ipython`.
