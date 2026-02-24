"""Artificial Neural Network (ANN) strategy for Crypto (Section 18.2).

Use a Multi-Layer Perceptron (MLPClassifier from sklearn) to predict next-day
return direction from features including past returns, volume changes,
volatility, and technical indicators.  The model is trained on a rolling
window of historical data and produces probabilistic predictions used to
generate trading signals.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class ANNCryptoStrategyConfig(Config):
    symbols: list[str]
    train_window: int = 252
    retrain_interval: int = 21
    hidden_layers: tuple[int, ...] = (64, 32)
    probability_threshold: float = 0.55
    max_iter: int = 500


class ANNCryptoStrategy(Strategy[ANNCryptoStrategyConfig]):
    """ANN Crypto Strategy (Section 18.2).

    Features engineered from OHLCV data:
    - Lagged returns (1, 2, 3, 5, 10, 21 days).
    - Rolling volatility (5, 10, 21 days).
    - Volume change ratios.
    - RSI-like momentum indicator.
    - High-low range ratio.

    Target: binary classification -- next-day return > 0 (class 1) or <= 0 (class 0).

    Signal strength is the model's predicted probability for the positive class.

    Parameters
    ----------
    symbols : list[str]
        Crypto symbols (e.g., ["BTC-USD", "ETH-USD"]).
    train_window : int
        Number of days for training data (default 252).
    retrain_interval : int
        Retrain the model every N calls (default 21 = monthly).
    hidden_layers : tuple[int, ...]
        MLP hidden layer sizes (default (64, 32)).
    probability_threshold : float
        Minimum predicted probability to generate a signal (default 0.55).
    """

    name: str = "ANN Crypto (18.2)"
    asset_classes: list[AssetClass] = [AssetClass.CRYPTO]

    def __init__(self, config: ANNCryptoStrategyConfig) -> None:
        super().__init__(config)
        self._models: dict[str, Any] = {}
        self._call_count = 0

    @staticmethod
    def _build_features(df: pd.DataFrame) -> pd.DataFrame:
        """Construct feature matrix from OHLCV data."""
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        features = pd.DataFrame(index=df.index)

        # Lagged returns
        for lag in [1, 2, 3, 5, 10, 21]:
            features[f"ret_{lag}d"] = close.pct_change(lag)

        # Rolling volatility
        log_rets = np.log(close / close.shift(1))
        for w in [5, 10, 21]:
            features[f"vol_{w}d"] = log_rets.rolling(w).std()

        # Volume features
        features["vol_change_1d"] = volume.pct_change(1)
        features["vol_ratio_5d"] = volume / volume.rolling(5).mean()
        features["vol_ratio_21d"] = volume / volume.rolling(21).mean()

        # RSI-like indicator (14-day)
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        features["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

        # High-low range ratio
        features["hl_range"] = (high - low) / close
        features["hl_range_5d"] = features["hl_range"].rolling(5).mean()

        # Moving average distance
        features["ma_dist_10"] = close / close.rolling(10).mean() - 1.0
        features["ma_dist_21"] = close / close.rolling(21).mean() - 1.0

        return features

    def _train_model(self, df: pd.DataFrame) -> Any:
        """Train an MLPClassifier on historical data."""
        try:
            from sklearn.neural_network import MLPClassifier
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return None

        features = self._build_features(df)
        target = (df["Close"].pct_change().shift(-1) > 0).astype(int)

        # Align and drop NaN
        combined = pd.concat([features, target.rename("target")], axis=1).dropna()
        if len(combined) < 60:
            return None

        X = combined.drop("target", axis=1).values
        y = combined["target"].values

        # Use the last train_window rows for training
        X_train = X[-self.config.train_window :]
        y_train = y[-self.config.train_window :]

        if len(X_train) < 50:
            return None

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)

        model = MLPClassifier(
            hidden_layer_sizes=self.config.hidden_layers,
            max_iter=self.config.max_iter,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15,
        )
        model.fit(X_scaled, y_train)

        return {
            "model": model,
            "scaler": scaler,
            "feature_names": list(features.columns),
        }

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()
        self._call_count += 1

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.train_window + 30:
                continue

            # Retrain periodically
            need_retrain = (
                symbol not in self._models
                or self._call_count % self.config.retrain_interval == 0
            )
            if need_retrain:
                result = self._train_model(df)
                if result is not None:
                    self._models[symbol] = result

            model_data = self._models.get(symbol)
            if model_data is None:
                continue

            model = model_data["model"]
            scaler = model_data["scaler"]

            # Build current features
            features = self._build_features(df)
            latest_features = features.iloc[[-1]].dropna(axis=1)

            # Ensure feature alignment
            expected_features = model_data["feature_names"]
            available = [f for f in expected_features if f in latest_features.columns]
            if len(available) < len(expected_features) * 0.8:
                continue

            # Fill missing features with 0
            X_current = np.zeros((1, len(expected_features)))
            for i, feat in enumerate(expected_features):
                if feat in latest_features.columns:
                    val = latest_features[feat].iloc[0]
                    X_current[0, i] = val if not np.isnan(val) else 0.0

            X_scaled = scaler.transform(X_current)
            prob = model.predict_proba(X_scaled)[0]

            # prob[1] = probability of positive return
            prob_up = float(prob[1]) if len(prob) > 1 else float(prob[0])
            prob_down = 1.0 - prob_up

            if prob_up > self.config.probability_threshold:
                strength = float((prob_up - 0.5) / 0.5)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        metadata={
                            "strategy": "ann_crypto",
                            "probability_up": prob_up,
                            "probability_down": prob_down,
                        },
                    )
                )
            elif prob_down > self.config.probability_threshold:
                strength = float((prob_down - 0.5) / 0.5)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        metadata={
                            "strategy": "ann_crypto",
                            "probability_up": prob_up,
                            "probability_down": prob_down,
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.train_window + 60,
        )
