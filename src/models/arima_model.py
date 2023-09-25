"""
Auto-ARIMA wrapper for trend component forecasting.
Uses pmdarima for automatic order selection with STL-based seasonality handling.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import pmdarima as pm
from statsmodels.tsa.seasonal import STL


class ARIMAForecaster:
    """Per-SKU ARIMA fitted on STL trend component."""

    def __init__(
        self,
        horizon: int = 28,
        seasonal_period: int = 7,
        max_p: int = 3,
        max_q: int = 3,
        information_criterion: str = "aic",
    ):
        self.horizon = horizon
        self.seasonal_period = seasonal_period
        self.max_p = max_p
        self.max_q = max_q
        self.information_criterion = information_criterion
        self._model: pm.ARIMA | None = None
        self._seasonal: np.ndarray | None = None

    def _decompose(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        stl = STL(y, period=self.seasonal_period, robust=True)
        res = stl.fit()
        return res.trend, res.seasonal

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ARIMAForecaster:
        values = y.values.astype(float)
        trend, seasonal = self._decompose(values)
        self._seasonal = seasonal[-self.seasonal_period:]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model = pm.auto_arima(
                trend,
                max_p=self.max_p,
                max_q=self.max_q,
                seasonal=False,
                information_criterion=self.information_criterion,
                error_action="ignore",
                suppress_warnings=True,
            )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        trend_forecast = self._model.predict(n_periods=n)
        seasonal_pattern = np.tile(self._seasonal, (n // self.seasonal_period) + 1)[:n]
        return np.maximum(trend_forecast + seasonal_pattern, 0)
