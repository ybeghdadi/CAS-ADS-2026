# M2/src

Python code of the module 2 exploratory statistical analysis.

| Script | Purpose |
|---|---|
| `descriptive_statistics.py` | Loads monthly imports and market prices, then produces descriptive statistics, box plots by region and quality, histograms, the correlation matrix, and the Shapiro–Wilk, Friedman, Ljung–Box and harmonic regression tests |

The script is split into `# %%` cells and is meant to be run interactively (VS Code,
Jupyter). It imports two private extraction modules, `extract_kpler` and
`extract_market_spreads`, which query licensed data and are not part of this repository.
