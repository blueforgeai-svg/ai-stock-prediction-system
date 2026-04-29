"""
FeatureSmith Agent (Phase 2)
Fundamental redesign: predicts PERCENTAGE RETURN (not absolute price).
Uses only scale-invariant features (ratios, oscillators, returns) to avoid
distribution shift between training and live data. Includes feature
correlation filter and lagged returns for temporal patterns.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ML_FEATURES = [
    "RSI_14", "Stoch_K", "Stoch_D", "Williams_R", "CCI_20", "ROC_10",
    "Price_to_SMA20", "Price_to_SMA50", "Price_to_SMA200", "SMA20_to_SMA50",
    "MACD_Pct", "MACD_Hist_Pct",
    "BB_Width", "BB_Pct",
    "ATR_Pct", "Volatility_20",
    "Volume_Ratio", "Volume_Change",
    "Daily_Return", "Return_Lag_1", "Return_Lag_2", "Return_Lag_3", "Return_Lag_5",
    "Return_5d", "Return_20d",
    "High_Low_Range", "Close_Open_Range",
]


class FeatureSmith:
    """Creates ML-ready scale-invariant features. Target = next-day % return."""

    TRAIN_RATIO = 0.80
    CORR_THRESHOLD = 0.95

    def engineer_features(self, df: pd.DataFrame) -> dict:
        """
        Build features, define % return target, filter correlated features,
        and split temporally.
        """
        logger.info("FeatureSmith: Engineering features from %d rows...", len(df))

        featured = self._build_all_indicators(df)
        current_price = float(df["Close"].iloc[-1])
        recent_data = featured.tail(30).copy()

        latest_row = featured.iloc[[-1]].copy()

        featured["Target"] = (featured["Close"].shift(-1) - featured["Close"]) / featured["Close"]
        featured = featured.iloc[:-1]

        available = [f for f in ML_FEATURES if f in featured.columns]
        ml_df = featured[available + ["Target"]].copy()
        ml_df = ml_df.replace([np.inf, -np.inf], np.nan).dropna()

        logger.info(
            "FeatureSmith: %d usable rows after cleanup (dropped %d)",
            len(ml_df), len(featured) - len(ml_df),
        )
        if len(ml_df) < 100:
            raise ValueError(f"Only {len(ml_df)} usable rows — need at least 100")

        target = ml_df.pop("Target")
        selected = self._drop_correlated(ml_df, self.CORR_THRESHOLD)
        feature_names = list(selected.columns)

        split_idx = int(len(selected) * self.TRAIN_RATIO)
        X_train = selected.iloc[:split_idx]
        X_test = selected.iloc[split_idx:]
        y_train = target.iloc[:split_idx]
        y_test = target.iloc[split_idx:]

        latest_features = latest_row.reindex(columns=feature_names)
        latest_features = latest_features.replace([np.inf, -np.inf], np.nan)
        if latest_features.isnull().any(axis=1).iloc[0]:
            latest_features = selected.iloc[[-1]]
            logger.warning("FeatureSmith: Latest row had NaN — using last complete row")

        logger.info(
            "FeatureSmith: Train=%d | Test=%d | Features=%d | Target=pct_return",
            len(X_train), len(X_test), len(feature_names),
        )

        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": feature_names,
            "latest_features": latest_features,
            "current_price": current_price,
            "recent_data": recent_data,
        }

    # ── Indicator Construction ─────────────────────────────────

    def _build_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build ALL indicators (for PatternDetector/ProphetAI) plus ML features."""
        df = df.copy()

        df["SMA_20"] = df["Close"].rolling(20).mean()
        df["SMA_50"] = df["Close"].rolling(50).mean()
        df["SMA_200"] = df["Close"].rolling(200).mean()
        df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
        df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()

        df["RSI_14"] = self._rsi(df["Close"], 14)

        df["MACD_Line"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_Signal"] = df["MACD_Line"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD_Line"] - df["MACD_Signal"]

        bb_sma = df["Close"].rolling(20).mean()
        bb_std = df["Close"].rolling(20).std()
        df["BB_Upper"] = bb_sma + 2 * bb_std
        df["BB_Middle"] = bb_sma
        df["BB_Lower"] = bb_sma - 2 * bb_std
        df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"]
        denom = df["BB_Upper"] - df["BB_Lower"]
        df["BB_Pct"] = np.where(denom != 0, (df["Close"] - df["BB_Lower"]) / denom, 0.5)

        prev_close = df["Close"].shift(1)
        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        df["ATR_14"] = tr.rolling(14).mean()

        low_14 = df["Low"].rolling(14).min()
        high_14 = df["High"].rolling(14).max()
        hl_range = high_14 - low_14
        df["Stoch_K"] = np.where(hl_range != 0, ((df["Close"] - low_14) / hl_range) * 100, 50)
        df["Stoch_D"] = pd.Series(df["Stoch_K"], index=df.index).rolling(3).mean()
        df["Williams_R"] = np.where(hl_range != 0, ((high_14 - df["Close"]) / hl_range) * -100, -50)

        tp = (df["High"] + df["Low"] + df["Close"]) / 3
        tp_sma = tp.rolling(20).mean()
        tp_mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
        df["CCI_20"] = np.where(tp_mad != 0, (tp - tp_sma) / (0.015 * tp_mad), 0)

        close_diff = df["Close"].diff()
        vol_dir = np.where(close_diff > 0, df["Volume"],
                           np.where(close_diff < 0, -df["Volume"], 0))
        df["OBV"] = np.cumsum(vol_dir)

        # --- Scale-invariant ML features ---
        df["ATR_Pct"] = df["ATR_14"] / df["Close"]
        df["ROC_10"] = df["Close"].pct_change(10) * 100
        df["Price_to_SMA20"] = df["Close"] / df["SMA_20"]
        df["Price_to_SMA50"] = df["Close"] / df["SMA_50"]
        df["Price_to_SMA200"] = df["Close"] / df["SMA_200"]
        df["SMA20_to_SMA50"] = df["SMA_20"] / df["SMA_50"]
        df["MACD_Pct"] = df["MACD_Line"] / df["Close"] * 100
        df["MACD_Hist_Pct"] = df["MACD_Hist"] / df["Close"] * 100

        df["Daily_Return"] = df["Close"].pct_change()
        df["Return_Lag_1"] = df["Daily_Return"].shift(1)
        df["Return_Lag_2"] = df["Daily_Return"].shift(2)
        df["Return_Lag_3"] = df["Daily_Return"].shift(3)
        df["Return_Lag_5"] = df["Daily_Return"].shift(5)
        df["Return_5d"] = df["Close"].pct_change(5)
        df["Return_20d"] = df["Close"].pct_change(20)

        df["Volume_Change"] = df["Volume"].pct_change()
        vol_sma = df["Volume"].rolling(20).mean()
        df["Volume_Ratio"] = np.where(vol_sma != 0, df["Volume"] / vol_sma, 1)
        df["Volatility_20"] = df["Daily_Return"].rolling(20).std()
        df["High_Low_Range"] = (df["High"] - df["Low"]) / df["Close"]
        df["Close_Open_Range"] = (df["Close"] - df["Open"]) / df["Open"]
        df["SMA20_SMA50_Cross"] = df["SMA_20"] - df["SMA_50"]

        return df

    # ── Feature Selection ──────────────────────────────────────

    @staticmethod
    def _drop_correlated(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
        """Drop one of each pair of features with correlation above threshold."""
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
        if to_drop:
            logger.info("FeatureSmith: Dropping %d correlated features: %s", len(to_drop), to_drop)
        return df.drop(columns=to_drop)

    @staticmethod
    def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_miner import DataMiner
    result = FeatureSmith().engineer_features(DataMiner().fetch_historical_data("AAPL"))
    print(f"Features ({len(result['feature_names'])}): {result['feature_names']}")
    print(f"Target stats: mean={result['y_train'].mean():.4f}, std={result['y_train'].std():.4f}")
