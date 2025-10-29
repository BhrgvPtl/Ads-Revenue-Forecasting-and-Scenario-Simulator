# Ads Revenue Forecasting & Scenario Simulator

This repository contains an end-to-end workflow for forecasting digital ads revenue and testing ROI-focused scenarios. The toolkit combines automated feature engineering, a Prophet + XGBoost ensemble, and a scenario engine that models funnel adjustments.

## Project Structure

```
ads-forecasting/
├─ src/
│  ├─ forecast_model.py        # Forecast ensemble and KPI evaluation
│  └─ scenario_engine.py       # Scenario simulation utilities
├─ dashboards/
│  └─ revenue_forecast.twb     # Tableau workbook template for CFO dashboard
└─ docs/
   └─ revenue_strategy.pdf     # Strategy overview notes
```

## Getting Started

1. Install dependencies:

   ```bash
   pip install pandas numpy prophet xgboost
   ```

2. Load and train the model:

   ```python
   import pandas as pd
   from src.forecast_model import AdsForecastModel

   df = pd.read_csv("data/ads_revenue.csv", parse_dates=["date"])
   model = AdsForecastModel(forecast_horizon=14)
   model.fit(df)
   forecast_df = model.forecast()
   metrics = model.evaluate()
   print(metrics.as_dict())
   ```

3. Run scenario analysis:

   ```python
   from src.scenario_engine import ScenarioEngine, ScenarioInput

   engine = ScenarioEngine(forecast_df)
   scenario = ScenarioInput(impression_uplift=0.05, ctr_shift=0.01, incremental_cost=5000)
   scenario_df = engine.run_scenario(scenario)
   scenario_metrics = engine.compare_to_baseline(scenario_df, incremental_cost=5000)
   print(scenario_metrics.as_dict())
   ```

4. Visualise in Tableau using `dashboards/revenue_forecast.twb` by connecting it to the exported forecast CSV.

## KPIs Tracked

- **Revenue** – point forecasts and aggregated horizon totals.
- **MAPE & RMSE** – accuracy diagnostics for the ensemble.
- **CTR, CPM, Fill-rate** – funnel health metrics.
- **Revenue at Risk** – downside exposure relative to the baseline.
- **Scenario ROI Gain** – profitability of the simulated adjustments.

## Backtesting

Use the built-in walk-forward backtesting helper to understand historical performance:

```python
backtest_results = model.backtest(folds=4, test_size=7)
for fold_metrics in backtest_results:
    print(fold_metrics.as_dict())
```

## Documentation

The `docs/revenue_strategy.pdf` file summarises strategic pillars for the revenue organisation and highlights how to interpret the dashboard outputs.
