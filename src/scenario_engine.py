"""Scenario simulation utilities for ads revenue forecasts.

The scenario engine provides tooling to stress test the base forecast generated
by :mod:`src.forecast_model`. Analysts can project the impact of budget
adjustments, marketplace dynamics, and creative optimisation by applying
multipliers to core funnel metrics (impressions, CTR, CPM, fill-rate).

Example
-------
>>> import pandas as pd
>>> from src.scenario_engine import ScenarioEngine, ScenarioInput
>>> baseline = pd.DataFrame({
...     "date": pd.date_range("2024-01-01", periods=7, freq="D"),
...     "ensemble": [1000, 1100, 1050, 1200, 1250, 1300, 1400],
...     "impressions": [100_000] * 7,
...     "ctr": [0.02] * 7,
...     "cpm": [8.5] * 7,
... })
>>> engine = ScenarioEngine(baseline)
>>> scenario = ScenarioInput(impression_uplift=0.05, ctr_shift=0.01)
>>> adjusted = engine.run_scenario(scenario)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .forecast_model import ForecastMetrics


@dataclass
class ScenarioInput:
    """Parameters describing the stress scenario."""

    impression_uplift: float = 0.0
    ctr_shift: float = 0.0
    cpm_shift: float = 0.0
    fill_rate_shift: float = 0.0
    incremental_cost: float = 0.0

    def to_multiplier(self) -> Dict[str, float]:
        """Return multiplicative adjustments for funnel metrics."""

        return {
            "impressions": 1.0 + self.impression_uplift,
            "ctr": 1.0 + self.ctr_shift,
            "cpm": 1.0 + self.cpm_shift,
            "fill_rate": 1.0 + self.fill_rate_shift,
        }


class ScenarioEngine:
    """Apply scenario assumptions to a baseline forecast."""

    def __init__(self, forecast: pd.DataFrame) -> None:
        if "ensemble" not in forecast.columns:
            raise ValueError("Forecast dataframe must contain an 'ensemble' column.")

        frame = forecast.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        self.baseline = frame.set_index("date")

    def _ensure_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        defaults = {
            "impressions": np.nan,
            "ctr": np.nan,
            "cpm": np.nan,
            "fill_rate": np.nan,
        }
        for col, default in defaults.items():
            if col not in frame.columns:
                frame[col] = default
        return frame

    def run_scenario(self, scenario: ScenarioInput) -> pd.DataFrame:
        """Return a dataframe with adjusted revenue under the scenario assumptions."""

        multipliers = scenario.to_multiplier()
        frame = self._ensure_columns(self.baseline.copy())

        impressions = frame["impressions"].fillna(method="ffill").fillna(method="bfill")
        ctr = frame["ctr"].fillna(frame.get("clicks", 0) / impressions).fillna(0.01)
        cpm = frame["cpm"].fillna((frame.get("spend", 0) / impressions) * 1000).fillna(5.0)
        fill_rate = frame["fill_rate"].fillna(frame.get("impressions", impressions) / frame.get("requests", impressions)).fillna(0.9)

        adjusted_impressions = impressions * multipliers["impressions"]
        adjusted_ctr = ctr * multipliers["ctr"]
        adjusted_cpm = cpm * multipliers["cpm"]
        adjusted_fill = fill_rate * multipliers["fill_rate"]

        clicks = adjusted_impressions * adjusted_ctr
        revenue = (adjusted_impressions / 1000) * adjusted_cpm
        revenue *= adjusted_fill.clip(upper=1.0)

        scenario_df = frame.copy()
        scenario_df["scenario_revenue"] = revenue
        scenario_df["scenario_clicks"] = clicks
        scenario_df["scenario_fill_rate"] = adjusted_fill.clip(upper=1.0)
        scenario_df["scenario_cpm"] = adjusted_cpm
        scenario_df["scenario_ctr"] = adjusted_ctr
        scenario_df["incremental_revenue"] = scenario_df["scenario_revenue"] - frame["ensemble"].fillna(0)
        scenario_df["incremental_cost"] = scenario.incremental_cost
        scenario_df["roi_gain"] = np.where(
            scenario.incremental_cost == 0,
            np.nan,
            scenario_df["incremental_revenue"] / scenario.incremental_cost,
        )
        return scenario_df

    def compare_to_baseline(
        self, scenario_df: pd.DataFrame, incremental_cost: Optional[float] = None
    ) -> ForecastMetrics:
        """Summarise KPI deltas between scenario and baseline."""

        baseline_revenue = self.baseline["ensemble"].fillna(0)
        scenario_revenue = scenario_df["scenario_revenue"].fillna(0)
        incremental_revenue = scenario_revenue - baseline_revenue
        revenue_at_risk = float((baseline_revenue - scenario_revenue).clip(lower=0).sum())

        ctr = float(scenario_df["scenario_ctr"].mean())
        cpm = float(scenario_df["scenario_cpm"].mean())
        fill_rate = float(scenario_df["scenario_fill_rate"].mean())

        mape = float((np.abs(incremental_revenue) / baseline_revenue.replace(0, np.nan)).mean())
        rmse = float(np.sqrt(np.mean(np.square(incremental_revenue))))

        if incremental_cost is None:
            incremental_cost_series = scenario_df.get("incremental_cost")
            incremental_cost = float(incremental_cost_series.dropna().iloc[0]) if incremental_cost_series is not None and not incremental_cost_series.dropna().empty else 0.0

        total_incremental_revenue = float(incremental_revenue.sum())
        roi_gain = (total_incremental_revenue / incremental_cost) if incremental_cost else None

        metrics = ForecastMetrics(
            mape=mape,
            rmse=rmse,
            ctr=ctr,
            cpm=cpm,
            fill_rate=fill_rate,
            revenue_at_risk=revenue_at_risk,
            scenario_roi_gain=roi_gain,
        )
        return metrics
