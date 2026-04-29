"""
PatternDetector Agent
Role: Detect technical chart patterns and provide actionable trading signals.
Identifies trend, momentum, volatility, and volume patterns.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PatternDetector:
    """Detects chart patterns and technical signals from price data."""

    def detect(self, df: pd.DataFrame) -> list[dict]:
        """
        Scan DataFrame for chart patterns.

        Returns list of dicts with keys: name, signal, strength, description
        """
        logger.info("PatternDetector: Scanning for patterns (%d rows)...", len(df))
        patterns = []

        if len(df) < 200:
            logger.warning("PatternDetector: Insufficient data — need 200+ rows")
            return patterns

        close = df["Close"]
        sma20 = close.rolling(20).mean()
        sma50 = close.rolling(50).mean()
        sma200 = close.rolling(200).mean()

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()

        bb_sma = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = bb_sma + 2 * bb_std
        bb_lower = bb_sma - 2 * bb_std

        current = float(close.iloc[-1])
        curr_rsi = float(rsi.iloc[-1])
        curr_macd = float(macd.iloc[-1])
        curr_signal = float(signal.iloc[-1])
        prev_macd = float(macd.iloc[-2])
        prev_signal = float(signal.iloc[-2])
        curr_sma20 = float(sma20.iloc[-1])
        curr_sma50 = float(sma50.iloc[-1])
        curr_sma200 = float(sma200.iloc[-1])

        # --- 1. Golden Cross / Death Cross ---
        sma50_5ago = float(sma50.iloc[-5])
        sma200_5ago = float(sma200.iloc[-5])
        if sma50_5ago < sma200_5ago and curr_sma50 > curr_sma200:
            patterns.append({
                "name": "Golden Cross",
                "signal": "Bullish",
                "strength": "High",
                "description": "SMA(50) crossed above SMA(200) — strong buy signal",
            })
        elif sma50_5ago > sma200_5ago and curr_sma50 < curr_sma200:
            patterns.append({
                "name": "Death Cross",
                "signal": "Bearish",
                "strength": "High",
                "description": "SMA(50) crossed below SMA(200) — strong sell signal",
            })

        # --- 2. SMA Alignment ---
        if current > curr_sma20 > curr_sma50 > curr_sma200:
            patterns.append({
                "name": "Perfect Bullish Alignment",
                "signal": "Bullish",
                "strength": "High",
                "description": "Price > SMA(20) > SMA(50) > SMA(200) — uptrend confirmed",
            })
        elif current < curr_sma20 < curr_sma50 < curr_sma200:
            patterns.append({
                "name": "Perfect Bearish Alignment",
                "signal": "Bearish",
                "strength": "High",
                "description": "Price < SMA(20) < SMA(50) < SMA(200) — downtrend confirmed",
            })

        # --- 3. Price vs SMA(200) ---
        if current > curr_sma200:
            pct_above = ((current - curr_sma200) / curr_sma200) * 100
            patterns.append({
                "name": "Above SMA(200)",
                "signal": "Bullish",
                "strength": "Medium",
                "description": f"Price is {pct_above:.1f}% above long-term average",
            })
        else:
            pct_below = ((curr_sma200 - current) / curr_sma200) * 100
            patterns.append({
                "name": "Below SMA(200)",
                "signal": "Bearish",
                "strength": "Medium",
                "description": f"Price is {pct_below:.1f}% below long-term average",
            })

        # --- 4. RSI ---
        if curr_rsi > 70:
            patterns.append({
                "name": "RSI Overbought",
                "signal": "Bearish",
                "strength": "Medium",
                "description": f"RSI at {curr_rsi:.1f} — overbought, potential pullback",
            })
        elif curr_rsi < 30:
            patterns.append({
                "name": "RSI Oversold",
                "signal": "Bullish",
                "strength": "Medium",
                "description": f"RSI at {curr_rsi:.1f} — oversold, potential bounce",
            })
        else:
            lean = "bullish lean" if curr_rsi > 55 else ("bearish lean" if curr_rsi < 45 else "neutral")
            patterns.append({
                "name": f"RSI at {curr_rsi:.0f}",
                "signal": "Neutral",
                "strength": "Low",
                "description": f"RSI in normal range ({lean})",
            })

        # --- 5. MACD Crossover ---
        if prev_macd <= prev_signal and curr_macd > curr_signal:
            patterns.append({
                "name": "MACD Bullish Crossover",
                "signal": "Bullish",
                "strength": "High",
                "description": "MACD crossed above signal — momentum shifting up",
            })
        elif prev_macd >= prev_signal and curr_macd < curr_signal:
            patterns.append({
                "name": "MACD Bearish Crossover",
                "signal": "Bearish",
                "strength": "High",
                "description": "MACD crossed below signal — momentum shifting down",
            })

        # --- 6. Bollinger Bands ---
        curr_bb_upper = float(bb_upper.iloc[-1])
        curr_bb_lower = float(bb_lower.iloc[-1])
        curr_bb_sma = float(bb_sma.iloc[-1])
        bb_width = (curr_bb_upper - curr_bb_lower) / curr_bb_sma if curr_bb_sma > 0 else 0
        avg_bb_width = float(
            ((bb_upper - bb_lower) / bb_sma).tail(60).mean()
        )

        if bb_width < avg_bb_width * 0.6:
            patterns.append({
                "name": "Bollinger Squeeze",
                "signal": "Neutral",
                "strength": "High",
                "description": "Bands contracting — expect a significant move soon",
            })

        if current > curr_bb_upper:
            patterns.append({
                "name": "Above Upper Bollinger",
                "signal": "Bearish",
                "strength": "Low",
                "description": "Price above upper band — potentially overextended",
            })
        elif current < curr_bb_lower:
            patterns.append({
                "name": "Below Lower Bollinger",
                "signal": "Bullish",
                "strength": "Low",
                "description": "Price below lower band — potentially oversold",
            })

        # --- 7. Volume Analysis ---
        avg_vol = float(df["Volume"].tail(20).mean())
        last_vol = float(df["Volume"].iloc[-1])
        if avg_vol > 0:
            vol_ratio = last_vol / avg_vol
            if vol_ratio > 2.0:
                patterns.append({
                    "name": "Volume Spike",
                    "signal": "Neutral",
                    "strength": "High",
                    "description": f"Volume is {vol_ratio:.1f}x average — high conviction move",
                })
            elif vol_ratio < 0.5:
                patterns.append({
                    "name": "Low Volume",
                    "signal": "Neutral",
                    "strength": "Low",
                    "description": f"Volume is {vol_ratio:.1f}x average — weak conviction",
                })

        # --- 8. Consecutive Direction ---
        last_5 = close.tail(5).values
        if all(last_5[i] > last_5[i - 1] for i in range(1, len(last_5))):
            patterns.append({
                "name": "5-Day Winning Streak",
                "signal": "Bullish",
                "strength": "Medium",
                "description": "5 consecutive higher closes — strong short-term momentum",
            })
        elif all(last_5[i] < last_5[i - 1] for i in range(1, len(last_5))):
            patterns.append({
                "name": "5-Day Losing Streak",
                "signal": "Bearish",
                "strength": "Medium",
                "description": "5 consecutive lower closes — sustained selling pressure",
            })

        bullish = sum(1 for p in patterns if p["signal"] == "Bullish")
        bearish = sum(1 for p in patterns if p["signal"] == "Bearish")
        logger.info(
            "PatternDetector: %d patterns (%d bullish, %d bearish, %d neutral)",
            len(patterns), bullish, bearish, len(patterns) - bullish - bearish,
        )
        return patterns

    @staticmethod
    def summarize(patterns: list[dict]) -> dict:
        """Aggregate pattern signals into an overall directional score."""
        if not patterns:
            return {"overall": "Neutral", "score": 0.0, "pattern_count": 0,
                    "bullish_count": 0, "bearish_count": 0}

        weight = {"High": 3, "Medium": 2, "Low": 1}
        direction = {"Bullish": 1, "Bearish": -1, "Neutral": 0}

        total = sum(direction[p["signal"]] * weight[p["strength"]] for p in patterns)
        max_possible = len(patterns) * 3
        normalized = total / max_possible if max_possible > 0 else 0.0

        if normalized > 0.2:
            overall = "Bullish"
        elif normalized < -0.2:
            overall = "Bearish"
        else:
            overall = "Neutral"

        return {
            "overall": overall,
            "score": round(normalized, 3),
            "pattern_count": len(patterns),
            "bullish_count": sum(1 for p in patterns if p["signal"] == "Bullish"),
            "bearish_count": sum(1 for p in patterns if p["signal"] == "Bearish"),
        }


if __name__ == "__main__":
    print("PatternDetector: Run via AlphaOrchestrator or main.py")
