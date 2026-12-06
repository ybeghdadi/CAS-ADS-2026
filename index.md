---
layout: default
title: CAS in Applied Data Science
---

# Reading the market through data

## It starts with a tanker

Somewhere in the Persian Gulf, a tanker loads two million barrels of crude oil. Five weeks
later it will discharge in a Chinese port. In between, traders all over the world ask the
same questions: who will buy the next cargo, from which region, and at what price? The
answers move freight rates and the spreads between benchmarks. In commodity trading,
decisions are taken weeks ahead, with incomplete information.

## Why data science

Reading those signals used to be mostly a matter of experience. Today there is more data
than anyone can read: cargo tracking follows almost every ship, prices update every second,
and years of history are available. Analysing data has become fundamental across the
business, not only for analysts and traders. That is what led me to join the
**CAS in Applied Data Science** at the University of Bern. Market analysis is not my
day-to-day role, but I wanted to understand how data is collected, tested and turned into
decisions, and to be able to do it myself.

## My project: where will China buy its crude next month?

China is the world's largest crude oil importer. When the mix of origins and qualities it
buys shifts, freight routes, regional grades and benchmark spreads move with it. My project
asks whether machine learning can forecast, one month ahead, the share of each region and
crude quality in China's imports.

I first turned raw cargo flows into a monthly basket by origin and crude quality
([Module 1](M1/)), then tested what it really shows ([Module 2](M2/)): the basket is
concentrated, highly persistent from one month to the next, and barely linked to prices. In
[Module 3](M3/), four models (ARIMAX, Random Forest, XGBoost and ROCKET) forecast each month
using only past data, as a trader would in real time. Random Forest and XGBoost did best,
with an average error of about **0.43 percentage points** of basket share (R² ≈ 0.91).

The data comes from licensed providers, so [Module 4](M4/) taught me to share the work
responsibly: this site shows the method, the code and aggregated results, but no raw data.
The code is documented on [Read the Docs](https://cas-ads-2026.readthedocs.io/en/latest/).

## What comes next

The [final project](Final-Project/) would test new signals such as freight, refinery margins
and forward prices, and ask whether this kind of forecast could support real trading
decisions. Neural networks, introduced in the deep learning module, could also bring a new
perspective to the problem. The tanker in the Gulf will keep loading; the goal is to understand a little better
where it is likely to sail.

---

*Repository: <https://github.com/ybeghdadi/CAS-ADS-2026> ·
Code documentation: <https://cas-ads-2026.readthedocs.io/en/latest/>*
