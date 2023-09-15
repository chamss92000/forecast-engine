# ForecastEngine — Retail Demand AI

> Automated demand forecasting for a 1,200+ SKU French hypermarket network.  
> **+18% forecast accuracy · ~40% pipeline time reduction · Daily cadence · Full retail stack**

---

## Overview

ForecastEngine is a stacking ensemble that combines classical time-series decomposition with tree-based and neural models to produce daily demand forecasts at SKU × store level. The system was built to replace a fragmented Excel-based forecasting process used by category managers and operates fully unattended via Apache Airflow.

```
Historical Sales Data (BigQuery)
          │
          ▼
┌───────────────────────┐
│   STL Decomposition    │  → Trend · Seasonality · Residual isolation
└───────────────────────┘
          │
    ┌─────┼──────┐
    ▼     ▼      ▼
 ARIMA  Random  Neural
(trend) Forest  Net
        (feat.) (resid.)
    │     │      │
    └─────┼──────┘
          ▼
   Stacking Meta-Learner (Ridge)
          │
          ▼
   Walk-Forward Cross-Validation
          │
          ▼
    BigQuery (Forecasts)  →  R Shiny (Business Interface)
```

## Architecture

| Component | Technology |
|-----------|-----------|
| Orchestration | Apache Airflow (daily 05:00 UTC) |
| Decomposition | statsmodels STL |
| Base model 1 | Auto-ARIMA (pmdarima) |
| Base model 2 | Random Forest (scikit-learn) |
| Base model 3 | Shallow Neural Net (PyTorch) |
| Meta-learner | Ridge Regression |
| Cross-validation | Walk-forward expanding window |
| Data warehouse | GCP BigQuery |
| Business UI | R Shiny (override interface) |
| Infrastructure | GCP Compute Engine + Airflow Composer |

## Results

| Metric | Before | After |
|--------|--------|-------|
| MAPE (mean) | 18.4% | **15.1%** (+18% accuracy) |
| Bias | +7.2% over-forecast | **+0.3%** |
| Pipeline run time | ~85 min (manual) | **~50 min** (automated) |
| SKUs covered | 340 (manual) | **1,247** (full catalog) |
| Forecast horizon | 7 days | **28 days** |

## Repository Structure

```
forecast-engine/
├── src/
│   ├── decomposition/
│   │   └── stl.py              # STL decomposition wrapper
│   ├── models/
│   │   ├── arima_model.py      # Auto-ARIMA per SKU
│   │   ├── random_forest.py    # Feature-rich RF regressor
│   │   ├── neural_net.py       # PyTorch residual model
│   │   └── stacking.py        # Ridge meta-learner
│   ├── features/
│   │   └── engineering.py     # Calendar, promo, weather features
│   ├── validation/
│   │   └── walk_forward.py    # Walk-forward CV framework
│   └── pipeline/
│       ├── forecast_pipeline.py
│       └── airflow_dag.py
├── r/
│   └── shiny_app.R            # Category manager override UI
├── sql/
│   ├── schema.sql
│   └── feature_queries.sql
├── config/
│   └── config.yaml
├── requirements.txt
└── README.md
```

## Key Design Decisions

**Why stacking over a single model?**  
ARIMA captures linear trend and seasonality reliably but fails on promotional spikes. Random Forest handles non-linear feature interactions (weather, day-of-week × category) but struggles with long-run trends. The neural net corrects systematic residuals. Ridge meta-learning on out-of-fold predictions combines these without overfitting.

**Walk-forward validation**  
Standard k-fold cross-validation is invalid for time series (data leakage). The walk-forward scheme simulates production: train on weeks 1–N, predict week N+1, advance. 52 folds over 2 years of history give robust MAPE estimates per SKU × category.

**R Shiny override interface**  
Category managers needed a way to inject business knowledge (planned promotions, supplier shortages) without touching the ML pipeline. The Shiny app surfaces the raw forecast, lets managers apply percentage adjustments per SKU, and writes overrides back to BigQuery before the supply chain system reads final forecasts.

## Stack

`Python 3.11` · `statsmodels` · `pmdarima` · `scikit-learn` · `PyTorch` · `Pandas` · `NumPy` · `Apache Airflow` · `GCP BigQuery` · `R` · `R Shiny`

---

*Portfolio project · Architecture and models are fully functional · SKU data and metrics are illustrative examples.*
