"""LightGBM quantile regression wrapper (Week 3 baseline)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DEFAULT_TARGET_ENCODING_SMOOTHING,
    HOUR_SEASON_COL,
    QUANTILES,
    RANDOM_SEED,
    TARGET_COL,
)
from features.target_encoding import CatEncoding, apply_target_encoding, target_encoding_column
from models.quantile_order import enforce_quantile_order

DEFAULT_LIGHTGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "verbosity": -1,
}


class QuantileGBM:
    """Train LightGBM quantile models using pinball loss."""

    def __init__(
        self,
        quantiles: list[float] | None = None,
        random_seed: int = RANDOM_SEED,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        """Configure a LightGBM quantile wrapper."""
        self.quantiles = list(quantiles or QUANTILES)
        self.random_seed = random_seed
        self.model_params = dict(model_params or {})
        self._models: dict[float, object] = {}
        self._feature_names: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> QuantileGBM:
        """Fit one LightGBM regressor per quantile."""
        import lightgbm as lgb

        if isinstance(X, pd.DataFrame):
            self._feature_names = list(X.columns)
        else:
            self._feature_names = None

        y_arr = np.asarray(y, dtype=float)
        self._models = {}
        params = {**DEFAULT_LIGHTGBM_PARAMS, **self.model_params}
        for q in self.quantiles:
            estimator = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                random_state=self.random_seed,
                **params,
            )
            estimator.fit(X, y_arr)
            self._models[q] = estimator
        return self

    def predict(
        self,
        X: pd.DataFrame,
        *,
        enforce_monotonic: bool = True,
    ) -> dict[float, np.ndarray]:
        """Predict all quantiles for new observations."""
        if not self._models:
            msg = "QuantileGBM must be fitted before predict"
            raise ValueError(msg)

        if self._feature_names is not None and isinstance(X, pd.DataFrame):
            X = X[self._feature_names]

        preds = {
            q: np.asarray(self._models[q].predict(X), dtype=float) for q in self.quantiles
        }
        if enforce_monotonic:
            return enforce_quantile_order(preds, self.quantiles)
        return preds


def _resolve_model_columns(
    feature_cols: Sequence[str],
    cat_col: str | None,
    encoding: CatEncoding,
) -> list[str]:
    """Map modeling columns per categorical encoding mode."""
    cols = list(feature_cols)
    if cat_col is None or encoding == "none" or cat_col not in cols:
        return cols
    if encoding == "target":
        encoded = target_encoding_column(cat_col)
        return [encoded if c == cat_col else c for c in cols]
    msg = f"unsupported encoding mode for LightGBM: {encoding!r}"
    raise ValueError(msg)


def make_quantile_predict_fold(
    feature_cols: Sequence[str],
    *,
    target_col: str = TARGET_COL,
    quantiles: Sequence[float] | None = None,
    random_seed: int = RANDOM_SEED,
    model_params: dict[str, Any] | None = None,
    cat_col: str | None = HOUR_SEASON_COL,
    cat_encoding: CatEncoding = "target",
    encoding_smoothing: float = DEFAULT_TARGET_ENCODING_SMOOTHING,
    enforce_monotonic: bool = True,
) -> Callable[[pd.DataFrame, pd.DataFrame], dict[float, np.ndarray]]:
    """Build a ``predict_fold`` callback for :func:`evaluate_quantile_origin_cv`."""
    model_cols = _resolve_model_columns(feature_cols, cat_col, cat_encoding)
    q_list = list(quantiles or QUANTILES)

    def predict_fold(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> dict[float, np.ndarray]:
        tr = train_df
        te = test_df
        cols = list(model_cols)

        if cat_col is not None and cat_encoding == "target" and cat_col in feature_cols:
            tr, te, encoded_col = apply_target_encoding(
                train_df,
                test_df,
                cat_col,
                target_col,
                smoothing=encoding_smoothing,
            )
            cols = [encoded_col if c == cat_col else c for c in model_cols]

        model = QuantileGBM(
            quantiles=q_list,
            random_seed=random_seed,
            model_params=model_params,
        )
        model.fit(tr[cols], tr[target_col])
        return model.predict(te[cols], enforce_monotonic=enforce_monotonic)

    return predict_fold
