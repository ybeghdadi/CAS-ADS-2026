---
layout: default
title: Home
---

# My journey through the CAS in Applied Data Science

This page gives an overview of the CAS modules and the common thread running through my
projects. Code and detailed material are in the
[GitHub repository](https://github.com/ybeghdadi/CAS-ADS-2026).

## The common thread

My work focuses on **oil markets**, specifically the composition of China's crude oil
imports: which regions does the crude come from, and of what quality? The question is
whether the evolution of this "basket" can be anticipated from global supply and market
prices (WTI, Brent, Dubai).

## Modules

| Module | Topic | What I did |
|---|---|---|
| [Module 1](M1/) | Data Acquisition and Management | Conceptual Design Report: research question, data sources, quality and region classification, data model and exploratory statistics |
| [Module 2](M2/) | Statistical Inference for Data Science | Exploratory statistical analysis: distributions, correlations, Friedman, Ljung–Box and seasonality tests, presented as a slide deck |
| [Module 3](M3/) | Data Analysis and Machine Learning | One-month-ahead forecast of each crude category's share with ARIMAX, Random Forest, XGBoost and ROCKET, using rolling validation |
| [Module 4](M4/) | Ethics and Best Practices | This repository, its READMEs, this website and the [Sphinx documentation of module 3](https://cas-ads-2026.readthedocs.io/) |
| [Module 5](M5/) | Consolidations | *(to be completed)* |
| [Module 6](M6/) | Deep Learning | *(to be completed)* |
| [Final project](Final-Project/) | Forecasting China's crude oil import basket | Planned continuation of the M1–M3 work: fair comparison with a naive benchmark, ablation study and additional features |

## Module 3 at a glance

- **Target**: monthly share (`BasketShare`) of each region × crude quality pair in
  China's imports. Shares sum to 100% every month.
- **Features**: supply by region and quality in the loading month, global supply of the
  same quality, WTI / Brent / Dubai prices and spreads.
- **Evaluation**: chronological split, monthly refit and one-month-ahead forecast, with
  MAE and RMSE in percentage points.
- **Results**: Random Forest and XGBoost reach a test mean absolute error of about
  0.43 pp of basket share (R² ≈ 0.91), slightly ahead of ARIMAX (0.49 pp) and clearly
  ahead of ROCKET (0.77 pp). Regional supply is the most important feature; prices and
  spreads add little. The basket is very persistent: simply repeating last month's
  basket already gives about 0.45 pp, so the models gain mostly on large errors. Details
  and charts are in the [module 3 README](M3/).
- **Data**: licensed sources, **not published**. Only the methodology and modelling code
  are shared.

## Links

- Repository: <https://github.com/ybeghdadi/CAS-ADS-2026>
- Code documentation (Read the Docs): <https://cas-ads-2026.readthedocs.io/>
