"""Forecasting utilities for ads revenue with Prophet and XGBoost ensembles.

This module implements a feature engineering pipeline, model training routines,
ensemble forecasting, and evaluation metrics that align with the KPIs outlined
in the project brief. The goal is to provide an end-to-end workflow that can be
orchestrated from notebooks, scheduled jobs, or analytics dashboards.

Typical usage example:

    from pathlib import Path
    import pandas as pd

    from src.forecast_model import AdsForecastModel

    data = pd.read_csv(Path("data/ads_revenue.csv"), parse_dates=["date"])
    model = AdsForecastModel(forecast_horizon=14)
    model.fit(data)
    forecast_df = model.forecast()
    metrics = model.evaluate()

The module expects the input dataframe to contain the following columns:

```
- date: pandas.Timestamp column representing the observation timestamp
- revenue: float representing revenue for the interval
- impressions: int representing the number of ad impressions
- clicks: int representing the number of clicks
- spend (optional): float representing spend for ROI analysis
```

Additional covariates can be added and will be propagated through the feature
engineering pipeline for the gradient boosted tree model. Prophet consumes only
`date` and `revenue`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from prophet import Prophet
from xgboost import XGBRegressor


@dataclass
class ForecastMetrics:
    """Container for the KPIs tracked by the analytics stakeholders."""

    mape: float
    rmse: float
    ctr: float
    cpm: float
    fill_rate: float
    revenue_at_risk: float
    scenario_roi_gain: Optional[float] = None

    def as_dict(self) -> Dict[str, float]:
        """Return the metrics as a serialisable dictionary."""

        payload: Dict[str, float] = {
            "MAPE": self.mape,
            "RMSE": self.rmse,
            "CTR": self.ctr,
            "CPM": self.cpm,
            "FillRate": self.fill_rate,
            "RevenueAtRisk": self.revenue_at_risk,
        }
        if self.scenario_roi_gain is not None:
            payload["ScenarioROIGain"] = self.scenario_roi_gain
        return payload


@dataclass
class AdsForecastModel:
    """Train and serve an ensemble forecast built from Prophet + XGBoost.

    Parameters
    ----------
    forecast_horizon:
        Number of future periods to forecast.
    frequency:
        Pandas offset alias describing the sampling cadence (defaults to daily).
    xgb_params:
        Optional parameter overrides for the XGBRegressor model.
    target_col:
        Name of the revenue column. Defaults to "revenue".
    """

    forecast_horizon: int = 14
    frequency: str = "D"
    xgb_params: Optional[Dict[str, float]] = None
    target_col: str = "revenue"

    raw_data_: Optional[pd.DataFrame] = field(default=None, init=False, repr=False)
    features_: Optional[pd.DataFrame] = field(default=None, init=False, repr=False)
    prophet_model_: Optional[Prophet] = field(default=None, init=False, repr=False)
    xgb_model_: Optional[XGBRegressor] = field(default=None, init=False, repr=False)
    forecast_: Optional[pd.DataFrame] = field(default=None, init=False, repr=False)
    metrics_: Optional[ForecastMetrics] = field(default=None, init=False, repr=False)

    def fit(self, data: pd.DataFrame) -> None:
        """Fit both the Prophet and XGBoost components.

        Parameters
        ----------
        data:
            Historical ads dataset containing at minimum the columns described in
            the module docstring. The dataframe must be indexed by, or contain a
            column named, `date`.
        """

        validated = self._validate_input(data)
        self.raw_data_ = validated.copy()

        prophet_ready = self._prepare_prophet_frame(validated)
        self.prophet_model_ = self._train_prophet(prophet_ready)

        feature_frame = self._build_feature_matrix(validated)
        self.features_ = feature_frame
        self.xgb_model_ = self._train_xgb(feature_frame)

    def forecast(self, include_history: bool = True) -> pd.DataFrame:
        """Generate a blended forecast from the fitted models."""

        if self.prophet_model_ is None or self.xgb_model_ is None:
            raise RuntimeError("Model must be fitted before forecasting.")

        future_prophet = self.prophet_model_.make_future_dataframe(
            periods=self.forecast_horizon, freq=self.frequency
        )
        future_prophet["is_weekend"] = future_prophet["ds"].dt.dayofweek.isin([5, 6]).astype(int)
        prophet_forecast = self.prophet_model_.predict(future_prophet)[["ds", "yhat"]]
        prophet_forecast = prophet_forecast.rename(columns={"ds": "date", "yhat": "prophet"})

        feature_future = self._build_feature_matrix(
            self.raw_data_, horizon=self.forecast_horizon, include_history=include_history
        )
        xgb_pred = self.xgb_model_.predict(feature_future.drop(columns=[self.target_col]))
        feature_future = feature_future.assign(xgb=xgb_pred)

        combined = prophet_forecast.merge(feature_future, on="date", how="outer")
        combined = combined.sort_values("date")
        combined["ensemble"] = combined[["prophet", "xgb"]].mean(axis=1)

        self.forecast_ = combined
        return combined

    def evaluate(self) -> ForecastMetrics:
        """Compute KPI metrics on the historical portion of the forecast."""

        if self.forecast_ is None or self.raw_data_ is None:
            raise RuntimeError("Call forecast() before evaluate().")

        merged = self.raw_data_.merge(self.forecast_, on="date", how="left")
        actual = merged[self.target_col]
        predicted = merged["ensemble"].clip(lower=0)

        mape = (np.abs((actual - predicted) / actual.replace(0, np.nan))).mean()
        rmse = np.sqrt(np.mean(np.square(actual - predicted)))

        ctr = (merged.get("clicks", pd.Series(dtype=float)) / merged.get("impressions", 1)).mean()
        cpm = (merged.get("spend", pd.Series(dtype=float)) / merged.get("impressions", 1) * 1000).mean()

        requests = merged.get("requests", merged.get("impressions", pd.Series(dtype=float)))
        fill_rate = (merged.get("impressions", pd.Series(dtype=float)) / requests).mean()

        revenue_gap = (actual - predicted).clip(lower=0)
        revenue_at_risk = float(revenue_gap.sum())

        metrics = ForecastMetrics(
            mape=float(mape),
            rmse=float(rmse),
            ctr=float(ctr) if not np.isnan(ctr) else 0.0,
            cpm=float(cpm) if not np.isnan(cpm) else 0.0,
            fill_rate=float(fill_rate) if not np.isnan(fill_rate) else 0.0,
            revenue_at_risk=revenue_at_risk,
        )

        self.metrics_ = metrics
        return metrics

    def _validate_input(self, data: pd.DataFrame) -> pd.DataFrame:
        """Sanity checks for the input schema."""

        if "date" not in data.columns:
            raise ValueError("Input dataframe must contain a 'date' column.")
        if self.target_col not in data.columns:
            raise ValueError(f"Input dataframe must contain a '{self.target_col}' column.")

        frame = data.copy()
        frame["date"] = pd.to_datetime(frame["date"], utc=False)
        frame = frame.sort_values("date").reset_index(drop=True)
        return frame

    def _prepare_prophet_frame(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare dataframe for Prophet consumption."""

        frame = data.copy()
        frame['is_weekend'] = frame['date'].dt.dayofweek.isin([5, 6]).astype(int)
        return frame.rename(columns={"date": "ds", self.target_col: "y"})[["ds", "y", "is_weekend"]]

    def _build_feature_matrix(
        self,
        data: pd.DataFrame,
        horizon: Optional[int] = None,
        include_history: bool = True,
    ) -> pd.DataFrame:
        """Create lagged features and future timestamps for tree-based models."""

        horizon = horizon or 0
        base = data.copy()
        base = base.set_index("date").asfreq(self.frequency)

        feature_frame = base.copy()
        for lag in (1, 7, 14, 28):
            feature_frame[f"lag_{lag}"] = feature_frame[self.target_col].shift(lag)
        feature_frame["rolling_7"] = feature_frame[self.target_col].rolling(window=7).mean()
        feature_frame["rolling_28"] = feature_frame[self.target_col].rolling(window=28).mean()

        feature_frame["day_of_week"] = feature_frame.index.dayofweek
        feature_frame["is_weekend"] = feature_frame["day_of_week"].isin([5, 6]).astype(int)

        future_index = pd.date_range(
            start=feature_frame.index[-1] + pd.tseries.frequencies.to_offset(self.frequency),
            periods=horizon,
            freq=self.frequency,
        )
        future_features = pd.DataFrame(index=future_index)
        future_features["day_of_week"] = future_features.index.dayofweek
        future_features["is_weekend"] = future_features["day_of_week"].isin([5, 6]).astype(int)

        if include_history:
            combined = pd.concat([feature_frame, future_features], axis=0)
        else:
            combined = future_features

        combined = combined.reset_index().rename(columns={"index": "date"})
        combined = combined.fillna(method="ffill").fillna(method="bfill")
        if self.target_col not in combined.columns:
            combined[self.target_col] = np.nan
        return combined

    def _train_prophet(self, data: pd.DataFrame) -> Prophet:
        """Configure and fit a Prophet model."""

        model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
        model.add_regressor("is_weekend", mode="additive")
        model.fit(data)
        return model

    def _train_xgb(self, data: pd.DataFrame) -> XGBRegressor:
        """Fit an XGBoost regressor on engineered features."""

        defaults: Dict[str, float] = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
        params = {**defaults, **(self.xgb_params or {})}

        train = data.dropna(subset=[self.target_col])
        X = train.drop(columns=[self.target_col])
        y = train[self.target_col]

        model = XGBRegressor(**params)
        model.fit(X, y)
        return model

    def backtest(self, folds: int = 3, test_size: int = 14) -> List[ForecastMetrics]:
        """Walk-forward validation for the ensemble."""

        if self.raw_data_ is None:
            raise RuntimeError("Fit the model before running a backtest.")

        results: List[ForecastMetrics] = []
        data = self.raw_data_.copy()
        for fold in range(folds):
            split_point = len(data) - (fold + 1) * test_size
            if split_point <= 0:
                break
            train = data.iloc[:split_point]
            test = data.iloc[split_point : split_point + test_size]

            clone = AdsForecastModel(
                forecast_horizon=test_size,
                frequency=self.frequency,
                xgb_params=self.xgb_params,
                target_col=self.target_col,
            )
            clone.fit(train)
            forecast = clone.forecast(include_history=False)
            merged = test.merge(forecast, on="date", how="left")
            actual = merged[self.target_col]
            predicted = merged["ensemble"].clip(lower=0)

            mape = (np.abs((actual - predicted) / actual.replace(0, np.nan))).mean()
            rmse = np.sqrt(np.mean(np.square(actual - predicted)))

            ctr = (merged.get("clicks", pd.Series(dtype=float)) / merged.get("impressions", 1)).mean()
            cpm = (merged.get("spend", pd.Series(dtype=float)) / merged.get("impressions", 1) * 1000).mean()
            requests = merged.get("requests", merged.get("impressions", pd.Series(dtype=float)))
            fill_rate = (merged.get("impressions", pd.Series(dtype=float)) / requests).mean()
            revenue_gap = (actual - predicted).clip(lower=0)
            revenue_at_risk = float(revenue_gap.sum())

            metrics = ForecastMetrics(
                mape=float(mape),
                rmse=float(rmse),
                ctr=float(ctr) if not np.isnan(ctr) else 0.0,
                cpm=float(cpm) if not np.isnan(cpm) else 0.0,
                fill_rate=float(fill_rate) if not np.isnan(fill_rate) else 0.0,
                revenue_at_risk=revenue_at_risk,
            )
            results.append(metrics)

        return results


def train_and_forecast(
    data: pd.DataFrame,
    forecast_horizon: int = 14,
    frequency: str = "D",
    xgb_params: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, ForecastMetrics]:
    """Convenience function to execute the full pipeline in one call."""

    model = AdsForecastModel(
        forecast_horizon=forecast_horizon,
        frequency=frequency,
        xgb_params=xgb_params,
    )
    model.fit(data)
    forecast_df = model.forecast()
    metrics = model.evaluate()
    return forecast_df, metrics
