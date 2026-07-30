# Clash Royale Win Rate Analysis

Predicting deck win rates among the top 1000 Clash Royale players using card mechanics, K-means clustering, TF-IDF, and XGBoost regression.

**Live report:** https://jtoast65.github.io/Clash-Royale-Win-Rate-Analysis/

---

## Overview

Clash Royale decks with identical card compositions can produce very different outcomes depending on opponent, skill, and match context — making raw win counts a poor proxy for deck quality. This project builds a machine learning pipeline that predicts deck win rates from card attributes alone, validating the community hypothesis that medium-elixir decks (3.0–3.5 avg cost) outperform both cycle and heavy beatdown strategies.

---

## Key Results

- **XGBoost model achieves 5-fold CV RMSE ≈ 0.03** on win rate prediction — meaningfully better than a shuffled baseline
- **Top-performing decks cluster at 3.4–3.5 average elixir cost**, confirming the hypothesis that the meta rewards balanced cycle speed over raw power
- **Feature importance analysis** reveals which card attributes (DPS, hit speed, elixir cost, cluster membership) most strongly drive win rate — actionable insight for deck building ahead of balance patches

---

## Methods

| Step | Technique |
|---|---|
| Card representation | Aggregated stats (avg elixir, DPS, hit speed) + card type counts |
| Card clustering | K-means on numeric + boolean attributes, silhouette score selection |
| Deck text features | TF-IDF vectorization of card names per deck |
| Low-sample handling | Bayesian smoothing toward 0.5 prior for decks with few games |
| Model | XGBoost regression, 5-fold cross-validation |
| Evaluation | RMSE vs. shuffled-label baseline |

---

## Notebooks

| Notebook | Contents |
|---|---|
| `00-ProjectProposal.ipynb` | Research question, hypothesis, prior work |
| `01-DataCheckpoint.ipynb` | Data sources, schema, initial cleaning |
| `02-EDACheckpoint.ipynb` | Elixir distribution, card type breakdowns, win rate distributions |
| `03-FinalProject.ipynb` | Full pipeline: feature engineering → XGBoost → results |
| `04-ModelExploration.ipynb` | Hyperparameter search, alternative models, feature importance |
| `05-Simulation.ipynb` | Deck simulation and meta predictions |

---

## Data

- **Clash Royale card attributes** — 138 cards × 34 features: elixir cost, hit speed, DPS, AOE radius, type flags (troop/spell/building), evolution/ability indicators
- **Top 1000 player matchups** — deck compositions and win/loss outcomes scraped from the Clash Royale API

---

## Tech Stack

`Python` · `pandas` · `NumPy` · `XGBoost` · `scikit-learn` · `Matplotlib` · `Seaborn`

---

## Authors

- **Joey Sandoval** — Analysis, methodology, data curation
- Scarlett Scott — Background research, visualization, analysis
- Marcelo Arcos — Data curation, analysis, conceptualization
- Zinadine Asuncion — Project administration, writing, methodology

UCSD COGS 108 — Data Science in Practice
