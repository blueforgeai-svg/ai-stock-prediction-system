"""
RiskManager Agent
Role: Assess risk, calculate support/resistance, stop-loss, take-profit,
ATR, max drawdown, Sharpe ratio, and overall risk classification.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RiskManager:
    """Computes risk metrics and actionable trading levels."""

    def assess(
        self,
        df: pd.DataFrame,
        current_price: float,
        predicted_price: float,
    ) -> dict:
        """
        Full risk assessment for a stock.

        Returns dict with support, resistance, stop_loss, take_profit,
        risk_reward_ratio, atr, volatility, max_drawdown, sharpe_ratio, etc.
        """
        logger.info("RiskManager: Computing risk assessment...")

        atr = self._atr(df)
        support = self._find_support(df, current_price)
        resistance = self._find_resistance(df, current_price)

        stop_loss = max(support, current_price - 2 * atr)
        take_profit = min(resistance * 1.02, current_price + 3 * atr)

        risk = current_price - stop_loss
        reward = take_profit - current_price
        risk_reward = round(reward / risk, 2) if risk > 0 else 0.0

        daily_returns = df["Close"].pct_change().dropna()
        annual_vol = float(daily_returns.std() * np.sqrt(252) * 100)
        avg_annual_ret = float(daily_returns.mean() * 252 * 100)
        sharpe = round((avg_annual_ret - 4.0) / annual_vol, 2) if annual_vol > 0 else 0.0

        max_dd = self._max_drawdown(df["Close"])
        risk_level = self._classify_risk(annual_vol, max_dd, atr / current_price)

        stop_loss_pct = ((stop_loss - current_price) / current_price) * 100
        take_profit_pct = ((take_profit - current_price) / current_price) * 100

        result = {
            "support": round(support, 2),
            "resistance": round(resistance, 2),
            "stop_loss": round(stop_loss, 2),
            "stop_loss_pct": round(stop_loss_pct, 1),
            "take_profit": round(take_profit, 2),
            "take_profit_pct": round(take_profit_pct, 1),
            "risk_reward_ratio": risk_reward,
            "atr_14": round(atr, 2),
            "annual_volatility_pct": round(annual_vol, 1),
            "max_drawdown_pct": round(max_dd, 1),
            "sharpe_ratio": sharpe,
            "avg_annual_return_pct": round(avg_annual_ret, 1),
            "risk_level": risk_level,
        }

        logger.info(
            "RiskManager: Risk=%s | S/R=%.2f/%.2f | SL=%.2f | TP=%.2f | R:R=1:%.1f",
            risk_level, support, resistance, stop_loss, take_profit, risk_reward,
        )
        return result

    @staticmethod
    def _atr(df: pd.DataFrame, period: int = 14) -> float:
        """Average True Range."""
        high = df["High"]
        low = df["Low"]
        prev_close = df["Close"].shift(1)

        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)

        return float(tr.rolling(window=period).mean().iloc[-1])

    @staticmethod
    def _find_support(df: pd.DataFrame, current_price: float) -> float:
        """Find nearest support level from recent swing lows."""
        recent = df.tail(60)
        lows = recent["Low"]

        below = lows[lows < current_price]
        if below.empty:
            return round(current_price * 0.95, 2)

        sorted_lows = below.sort_values()
        top_lows = sorted_lows.nlargest(5)
        return float(top_lows.mean())

    @staticmethod
    def _find_resistance(df: pd.DataFrame, current_price: float) -> float:
        """Find nearest resistance level from recent swing highs."""
        recent = df.tail(60)
        highs = recent["High"]

        above = highs[highs > current_price]
        if above.empty:
            return round(current_price * 1.05, 2)

        sorted_highs = above.sort_values()
        bottom_highs = sorted_highs.nsmallest(5)
        return float(bottom_highs.mean())

    @staticmethod
    def _max_drawdown(prices: pd.Series) -> float:
        """Maximum peak-to-trough drawdown as a percentage."""
        peak = prices.expanding().max()
        drawdown = (prices - peak) / peak * 100
        return float(drawdown.min())

    @staticmethod
    def _classify_risk(volatility: float, max_dd: float, atr_ratio: float) -> str:
        score = 0
        if volatility > 45:
            score += 3
        elif volatility > 30:
            score += 2
        elif volatility > 20:
            score += 1

        if abs(max_dd) > 40:
            score += 3
        elif abs(max_dd) > 25:
            score += 2
        elif abs(max_dd) > 15:
            score += 1

        if atr_ratio > 0.04:
            score += 2
        elif atr_ratio > 0.025:
            score += 1

        if score >= 6:
            return "Very High"
        elif score >= 4:
            return "High"
        elif score >= 2:
            return "Medium"
        else:
            return "Low"


if __name__ == "__main__":
    print("RiskManager: Run via AlphaOrchestrator or main.py")
