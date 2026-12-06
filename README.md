# Applied Data Science – Yassin Beghdadi

My personal workspace for the **CAS in Applied Data Science** (University of Bern,
2026). It brings together the deliverables I produce throughout the programme, from the
first project proposal to the final project. The common thread is an energy-market
question: can machine learning anticipate where China will source its crude oil next
month?

| | |
|---|---|
| **Author** | Yassin Beghdadi |
| **Project website** | <https://ybeghdadi.github.io/CAS-ADS-2026/> |
| **Module 3 code reference (Read the Docs)** | <https://cas-ads-2026.readthedocs.io/en/latest/> |

## Programme overview

| Folder | Course topic | My work | Deliverable | Date |
|---|---|---|---|---|
| [M1](M1/README.md) | Data Acquisition and Management | Defined the China crude import basket project: sources, quality and region classification, data model, first statistics | Conceptual Design Report | Aug 2026 |
| [M2](M2/README.md) | Statistical Inference for Data Science | Descriptive statistics and hypothesis tests on the basket data: distributions, normality, correlations, Friedman, Ljung–Box, seasonality | PowerPoint presentation, descriptive statistics code | Aug 2026 |
| [M3](M3/README.md) | Data Analysis and Machine Learning | Compared ARIMAX, Random Forest, XGBoost and ROCKET for a rolling one-month-ahead forecast of the basket | Python scripts, live notebook presentation | Sep 2026 |
| [M4](M4/README.md) | Ethics and Best Practices | Published this repository with READMEs, a GitHub Pages site and Sphinx documentation | Repository link on ILIAS | Oct–Nov 2026 |
| [M5](M5/README.md) | Consolidations | – | – | Dec 2026 |
| [M6](M6/README.md) | Deep Learning | – | – | pending |
| [Final-Project](Final-Project/README.md) | Final project | Planned continuation of the Conceptual Design Report project: ablation study, additional features | Final project report | pending |

## Folder layout

```text
CAS-ADS-2026/
├── M1 … M6/         one folder per module, each with a README describing its content
├── M2/src/          Python code of the exploratory statistical analysis
├── M3/src/          Python code of the forecasting project
├── Final-Project/   final CAS project
├── docs/            Sphinx sources of the code reference, built by Read the Docs
├── index.md         home page of the GitHub Pages website
└── _config.yml      Jekyll settings of the website
```

## Running the code

Modules [M2](M2/README.md) and [M3](M3/README.md) contain code. Their READMEs list the
required packages and explain how each script is run. To browse the code reference offline:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -b html docs docs/_build/html
```

then open `docs/_build/html/index.html`.

## Data policy

The projects rely on commercially licensed market data (Kpler, S&P Global) accessed
through my employer. The raw data is not stored here: no datasets, model outputs,
executed notebooks, database connections or SQL queries. The `.gitignore` file enforces
this, and each module README states which data it uses. The only exception is the signed
Conceptual Design Report in [M1](M1/README.md), published as submitted, which contains
aggregated statistics and charts derived from this data.

## Copyright and usage

© 2026 Yassin Beghdadi. All rights reserved.

This repository is shared for **educational purposes only**, as CAS coursework and for
assessment by the course instructors. Its content may **not be copied, reused,
modified or distributed**, in whole or in part, without my prior written permission.
See [LICENSE](LICENSE).
