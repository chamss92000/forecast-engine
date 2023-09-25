"""
Stacking ensemble for retail demand forecasting.
Meta-learner (Ridge) trained on out-of-fold predictions from ARIMA, RF, and neural net.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from src.models.arima_model import ARIMAForecaster
from src.models.random_forest import RFForecaster
from src.models.neural_net import NeuralForecaster


class StackingEnsemble:
    """
    Two-level stacking:
      Level 1: ARIMA (trend) + Random Forest (features) + Neural Net (residuals)
      Level 2: Ridge meta-learner on out-of-fold level-1 predictions
    """

    def __init__(self, horizon: int = 28, n_splits: int = 8):
        self.horizon = horizon
        self.n_splits = n_splits
        self.arima = ARIMAForecaster(horizon=horizon)
        self.rf = RFForecaster(horizon=horizon)
        self.neural = NeuralForecaster(horizon=horizon)
        self.meta = Ridge(alpha=1.0, fit_intercept=True)
        self._fitted = False

    def _get_oof_predictions(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Walk-forward cross-validation to generate out-of-fold level-1 preds."""
        tscv = TimeSeriesSplit(n_splits=self.n_splits, gap=self.horizon)
        oof = np.zeros((len(y), 3))

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            self.arima.fit(X_tr, y_tr)
            self.rf.fit(X_tr, y_tr)
            self.neural.fit(X_tr, y_tr)

            oof[val_idx, 0] = self.arima.predict(X_val)
            oof[val_idx, 1] = self.rf.predict(X_val)
            oof[val_idx, 2] = self.neural.predict(X_val)

        return oof

    def fit(self, X: pd.DataFrame, y: pd.Series) -> StackingEnsemble:
        oof = self._get_oof_predictions(X, y)
        self.meta.fit(oof, y)

        # Refit base learners on full data
        self.arima.fit(X, y)
        self.rf.fit(X, y)
        self.neural.fit(X, y)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self._fitted, "Call .fit() before .predict()"
        level1 = np.column_stack([
            self.arima.predict(X),
            self.rf.predict(X),
            self.neural.predict(X),
        ])
        return np.maximum(self.meta.predict(level1), 0)

    def mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = y_true > 0
        return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
