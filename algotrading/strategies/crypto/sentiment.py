"""Naive Bayes Sentiment strategy for Crypto (Section 18.3).

Use Bernoulli Naive Bayes on binary sentiment features to predict crypto
price direction.  Sentiment features are derived from external data
(social media metrics, news sentiment scores) or approximated from
market microstructure signals (volume spikes, bid-ask patterns).
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class NaiveBayesSentimentStrategyConfig(Config):
    symbols: list[str]
    train_window: int = 252
    retrain_interval: int = 21
    probability_threshold: float = 0.55


class NaiveBayesSentimentStrategy(Strategy[NaiveBayesSentimentStrategyConfig]):
    """Naive Bayes Sentiment Crypto Strategy (Section 18.3).

    Constructs binary sentiment features from market data and optional
    external sentiment scores.  Features include:
    - Volume spike indicator (volume > 2x 20-day average).
    - Positive momentum indicator (5-day return > 0).
    - High volatility indicator (5-day vol > 20-day vol).
    - Positive trend indicator (price > 20-day SMA).
    - External sentiment positive (if provided).

    A Bernoulli Naive Bayes classifier is trained to predict next-day
    return direction from these binary features.

    Data expectations:
        kwargs["sentiment_scores"]: dict[str, pd.DataFrame] mapping symbol
            to DataFrame with columns like "sentiment" (float, -1 to 1),
            "social_volume" (int), etc.  Optional.

    Parameters
    ----------
    symbols : list[str]
        Crypto symbols.
    train_window : int
        Training data window (default 252).
    retrain_interval : int
        Retrain every N calls (default 21).
    probability_threshold : float
        Min predicted probability to signal (default 0.55).
    """

    name: str = "Naive Bayes Sentiment Crypto (18.3)"
    asset_classes: list[AssetClass] = [AssetClass.CRYPTO]

    def __init__(self, config: NaiveBayesSentimentStrategyConfig) -> None:
        super().__init__(config)
        self._models: dict[str, Any] = {}
        self._call_count = 0

    @staticmethod
    def _build_binary_features(
        df: pd.DataFrame,
        sentiment_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Construct binary (0/1) feature matrix."""
        close = df["Close"]
        volume = df["Volume"]

        features = pd.DataFrame(index=df.index)

        # Volume spike: volume > 2x 20-day mean
        vol_mean_20 = volume.rolling(20).mean()
        features["volume_spike"] = (volume > 2.0 * vol_mean_20).astype(int)

        # Positive momentum: 5-day return > 0
        features["positive_mom_5d"] = (close.pct_change(5) > 0).astype(int)

        # Positive momentum: 1-day return > 0
        features["positive_mom_1d"] = (close.pct_change(1) > 0).astype(int)

        # High volatility: 5-day vol > 20-day vol
        log_rets = np.log(close / close.shift(1))
        vol_5d = log_rets.rolling(5).std()
        vol_20d = log_rets.rolling(20).std()
        features["high_vol"] = (vol_5d > vol_20d).astype(int)

        # Price above 20-day SMA
        sma_20 = close.rolling(20).mean()
        features["above_sma20"] = (close > sma_20).astype(int)

        # Price above 50-day SMA
        sma_50 = close.rolling(50).mean()
        features["above_sma50"] = (close > sma_50).astype(int)

        # Large up day: daily return > 1 std
        daily_ret = close.pct_change()
        ret_std = daily_ret.rolling(20).std()
        features["large_up_day"] = (daily_ret > ret_std).astype(int)

        # Volume increasing: 5-day volume trend > 0
        vol_change_5d = volume.pct_change(5)
        features["vol_increasing"] = (vol_change_5d > 0).astype(int)

        # External sentiment (if available)
        if sentiment_df is not None:
            if "sentiment" in sentiment_df.columns:
                # Align indices
                sent = sentiment_df["sentiment"].reindex(df.index, method="ffill")
                features["sentiment_positive"] = (sent > 0).astype(int)
                features["sentiment_strong_pos"] = (sent > 0.5).astype(int)

            if "social_volume" in sentiment_df.columns:
                sv = sentiment_df["social_volume"].reindex(df.index, method="ffill")
                sv_mean = sv.rolling(20).mean()
                features["social_vol_spike"] = (sv > 1.5 * sv_mean).astype(int)

        return features

    def _train_model(
        self, df: pd.DataFrame, sentiment_df: pd.DataFrame | None = None
    ) -> Any:
        """Train a Bernoulli Naive Bayes classifier."""
        try:
            from sklearn.naive_bayes import BernoulliNB
        except ImportError:
            return None

        features = self._build_binary_features(df, sentiment_df)
        target = (df["Close"].pct_change().shift(-1) > 0).astype(int)

        combined = pd.concat([features, target.rename("target")], axis=1).dropna()
        if len(combined) < 60:
            return None

        X = combined.drop("target", axis=1).values
        y = combined["target"].values

        X_train = X[-self.config.train_window :]
        y_train = y[-self.config.train_window :]

        if len(X_train) < 50 or len(np.unique(y_train)) < 2:
            return None

        model = BernoulliNB(alpha=1.0)
        model.fit(X_train, y_train)

        return {"model": model, "feature_names": list(features.columns)}

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()
        self._call_count += 1

        sentiment_data: dict[str, pd.DataFrame] | None = kwargs.get("sentiment_scores")

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.train_window + 60:
                continue

            sentiment_df = None
            if sentiment_data and symbol in sentiment_data:
                sentiment_df = sentiment_data[symbol]

            # Retrain periodically
            need_retrain = (
                symbol not in self._models
                or self._call_count % self.config.retrain_interval == 0
            )
            if need_retrain:
                result = self._train_model(df, sentiment_df)
                if result is not None:
                    self._models[symbol] = result

            model_data = self._models.get(symbol)
            if model_data is None:
                continue

            model = model_data["model"]
            expected_features = model_data["feature_names"]

            # Build current features
            features = self._build_binary_features(df, sentiment_df)
            latest = features.iloc[[-1]]

            # Align features
            X_current = np.zeros((1, len(expected_features)))
            for i, feat in enumerate(expected_features):
                if feat in latest.columns:
                    val = latest[feat].iloc[0]
                    X_current[0, i] = val if not np.isnan(val) else 0

            prob = model.predict_proba(X_current)[0]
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
                            "strategy": "naive_bayes_sentiment",
                            "probability_up": prob_up,
                            "probability_down": prob_down,
                            "active_features": int(X_current.sum()),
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
                            "strategy": "naive_bayes_sentiment",
                            "probability_up": prob_up,
                            "probability_down": prob_down,
                            "active_features": int(X_current.sum()),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.train_window + 60,
            extra={"sentiment_scores": True},
        )
