"""Machine-learning (KNN) strategy from '151 Trading Strategies'.

Implements:
- KNNStrategy (Section 3.17): Use K-nearest-neighbours on feature vectors of
  past returns / technical indicators to predict the next-period direction.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.moving_averages import sma


class KNNStrategyConfig(Config):
    symbols: list[str]
    k: int = 10
    feature_lookback: int = 10
    training_window: int = 504
    prediction_horizon: int = 5
    long_threshold: float = 0.005
    short_threshold: float = -0.005
    distance_metric: str = "euclidean"
    use_volume_features: bool = True


class KNNStrategy(Strategy[KNNStrategyConfig]):
    """K-Nearest Neighbours single-stock prediction (Section 3.17).

    For each stock, construct a feature vector at each point in time from
    lagged returns, volatility, and basic technical indicators.  Search
    the historical feature space for the K most similar past observations
    and predict the next-period return as the (weighted) average of
    outcomes that followed those neighbours.

    The strategy uses scikit-learn's KNeighborsRegressor under the hood.

    Parameters
    ----------
    symbols : list[str]
    k : int
        Number of neighbours (default 10).
    feature_lookback : int
        Number of lag periods used to build each feature vector (default 10).
    training_window : int
        Sliding training window in bars (default 504, ~2 years).
    prediction_horizon : int
        Bars ahead to predict (default 5).
    long_threshold : float
        Predicted return above this => long (default 0.005).
    short_threshold : float
        Predicted return below this => short (default -0.005).
    distance_metric : str
        "euclidean", "manhattan", or "cosine" (default "euclidean").
    use_volume_features : bool
        Include volume-based features (default True).
    """

    name: str = "KNN Prediction (3.17)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build feature matrix from OHLCV data.

        Features per row (at time t):
        - Lagged returns: r(t), r(t-1), ..., r(t-feature_lookback+1)
        - Rolling volatility (21-day)
        - Price relative to SMA-20 and SMA-50
        - Volume z-score (if enabled)
        - High-Low range ratio
        """
        close = df["Close"]
        ret = close.pct_change()

        features: dict[str, pd.Series] = {}

        # Lagged returns
        for lag in range(self.config.feature_lookback):
            features[f"ret_lag_{lag}"] = ret.shift(lag)

        # Rolling volatility
        features["vol_21"] = ret.rolling(21).std()

        # Price relative to SMAs
        sma20 = sma(close, 20)
        sma50 = sma(close, 50)
        features["price_sma20_ratio"] = close / sma20 - 1.0
        features["price_sma50_ratio"] = close / sma50 - 1.0

        # High-Low range
        features["hl_range"] = (df["High"] - df["Low"]) / close

        # Volume features
        if self.config.use_volume_features:
            vol = df["Volume"].astype(float)
            vol_ma = vol.rolling(20).mean()
            features["vol_ratio"] = vol / vol_ma
            features["vol_change"] = vol.pct_change()

        feat_df = pd.DataFrame(features, index=df.index)
        return feat_df

    def _build_target(self, df: pd.DataFrame) -> pd.Series:
        """Build the prediction target: forward N-bar return."""
        close = df["Close"]
        fwd_ret = close.shift(-self.config.prediction_horizon) / close - 1.0
        return fwd_ret

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.preprocessing import StandardScaler

        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if (
                df is None
                or len(df)
                < self.config.training_window + self.config.prediction_horizon + 50
            ):
                continue

            features = self._build_features(df)
            target = self._build_target(df)

            # Combine and drop NaNs for training set
            combined = pd.concat([features, target.rename("target")], axis=1).dropna()
            if len(combined) < self.config.training_window:
                continue

            # Training set: all except the last prediction_horizon rows
            # (target is NaN for the most recent rows because it uses forward returns)
            # Use the most recent training_window rows that have a valid target.
            train = combined.iloc[
                -self.config.training_window
                - self.config.prediction_horizon : -self.config.prediction_horizon
            ]
            if len(train) < self.config.k * 2:
                continue

            X_train = train.drop(columns=["target"]).values
            y_train = train["target"].values

            # Current feature vector (most recent row with features available)
            current_features = features.iloc[-1:]
            if current_features.isna().any(axis=1).iloc[0]:
                continue
            X_current = current_features.values

            # Scale
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_current_scaled = scaler.transform(X_current)

            # Map distance metric
            metric = self.config.distance_metric
            if metric == "cosine":
                # scikit-learn KNN does not support cosine by name;
                # use the metric callable or fall back.
                metric = "minkowski"

            knn = KNeighborsRegressor(
                n_neighbors=min(self.config.k, len(X_train)),
                metric=metric,
                weights="distance",
            )
            knn.fit(X_train_scaled, y_train)
            prediction = float(knn.predict(X_current_scaled)[0])

            # Also compute a simple confidence measure: std of the K neighbours' targets
            distances, indices = knn.kneighbors(X_current_scaled)
            neighbour_targets = y_train[indices[0]]
            pred_std = float(np.std(neighbour_targets))
            if pred_std > 0:
                confidence = min(abs(prediction) / pred_std, 1.0)
            else:
                confidence = 1.0

            if prediction > self.config.long_threshold:
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=confidence,
                        metadata={
                            "predicted_return": prediction,
                            "prediction_std": pred_std,
                            "k_used": min(self.config.k, len(X_train)),
                            "horizon": self.config.prediction_horizon,
                        },
                    )
                )
            elif prediction < self.config.short_threshold:
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=confidence,
                        metadata={
                            "predicted_return": prediction,
                            "prediction_std": pred_std,
                            "k_used": min(self.config.k, len(X_train)),
                            "horizon": self.config.prediction_horizon,
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.training_window
            + self.config.prediction_horizon
            + 60,
        )
