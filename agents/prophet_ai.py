"""
ProphetAI Agent (Phase 2)
Generates predictions from % return model output, converts back to price,
and calibrates confidence using actual backtest performance. Grading is
anchored to statistical edge (win rate, Sharpe) rather than arbitrary scores.
"""

import logging
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GRADE_TABLE = [
    (85, "A+", "STRONG BUY",           "Strong statistical edge with multi-signal confirmation"),
    (75, "A",  "BUY",                  "Solid edge across model, sentiment, and technicals"),
    (65, "B+", "BUY WITH CONFIDENCE",  "Good directional edge with supporting signals"),
    (55, "B",  "MODERATE BUY",         "Positive edge but some conflicting signals"),
    (45, "C+", "HOLD / CAUTIOUS BUY",  "Marginal edge — trade with tight risk management"),
    (35, "C",  "HOLD",                 "No clear edge — wait for better setup"),
    (25, "D",  "WEAK — CONSIDER EXIT", "Negative signals dominate — reduce exposure"),
    (0,  "F",  "AVOID / SELL",         "Strong negative signals — stay out"),
]


class ProphetAI:
    """Prediction engine calibrated by backtest performance."""

    def predict(
        self,
        model,
        scaler,
        latest_features: pd.DataFrame,
        current_price: float,
        metrics: dict,
        feature_names: list[str],
        recent_data: pd.DataFrame,
        ticker: str,
        company: str,
        currency: str = "USD",
        sentiment: dict | None = None,
        patterns: list[dict] | None = None,
        pattern_summary: dict | None = None,
        risk: dict | None = None,
        backtest: dict | None = None,
    ) -> dict:
        logger.info("ProphetAI: Generating prediction for %s...", ticker)

        features_scaled = scaler.transform(latest_features[feature_names])
        predicted_return = float(model.predict(features_scaled)[0])

        sentiment_nudge = 0.0
        if sentiment and sentiment.get("score"):
            sentiment_nudge = sentiment["score"] * 0.002

        adjusted_return = predicted_return + sentiment_nudge
        predicted_price = current_price * (1 + adjusted_return)
        price_change = predicted_price - current_price
        price_change_pct = adjusted_return * 100

        direction = "Bullish" if adjusted_return >= 0 else "Bearish"
        five_day = self._five_day_trend(recent_data, predicted_price, current_price)
        strength = self._strength(recent_data, price_change_pct)
        confidence = self._confidence(metrics, backtest, sentiment, pattern_summary)
        grade_pts = self._grade_points(confidence, backtest, sentiment, pattern_summary, risk, direction)
        grade, grade_label, grade_rationale = self._to_grade(grade_pts)

        result = {
            "ticker": ticker,
            "company": company,
            "currency": currency,
            "current_price": round(current_price, 2),
            "predicted_price": round(predicted_price, 2),
            "predicted_return_pct": round(adjusted_return * 100, 3),
            "price_change": round(price_change, 2),
            "price_change_pct": round(price_change_pct, 2),
            "direction": direction,
            "strength": strength,
            "confidence": round(confidence, 1),
            "five_day_trend": five_day,
            "model_used": None,
            "metrics": metrics,
            "grade": grade,
            "grade_label": grade_label,
            "grade_rationale": grade_rationale,
            "grade_points": round(grade_pts, 1),
            "sentiment_nudge": round(sentiment_nudge * 100, 4),
            "raw_predicted_return": round(predicted_return * 100, 4),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }

        logger.info(
            "ProphetAI: %s %.2f → %.2f (%+.2f%%) | %s | Conf %.1f%% | Grade %s",
            ticker, current_price, predicted_price, price_change_pct,
            direction, confidence, grade,
        )
        return result

    # ── Trend & Strength ───────────────────────────────────────

    def _five_day_trend(self, recent: pd.DataFrame, predicted: float, current: float) -> str:
        signals = []

        for col_a, col_b in [("SMA_20", "SMA_50")]:
            if col_a in recent.columns and col_b in recent.columns:
                a, b = recent[col_a].iloc[-1], recent[col_b].iloc[-1]
                if not (np.isnan(a) or np.isnan(b)):
                    signals.append(1 if a > b else -1)

        if "RSI_14" in recent.columns:
            rsi = recent["RSI_14"].iloc[-1]
            if not np.isnan(rsi):
                signals.append(1 if rsi < 30 else (-1 if rsi > 70 else 0))

        if "MACD_Hist" in recent.columns:
            mh = recent["MACD_Hist"].iloc[-1]
            if not np.isnan(mh):
                signals.append(1 if mh > 0 else -1)

        signals.append(1 if predicted > current else -1)

        if "Daily_Return" in recent.columns:
            ret = recent["Daily_Return"].dropna().tail(5)
            if len(ret):
                signals.append(1 if ret.mean() > 0 else -1)

        avg = np.mean(signals) if signals else 0
        if avg > 0.3:
            return "Bullish (Upward)"
        elif avg < -0.3:
            return "Bearish (Downward)"
        return "Neutral (Sideways)"

    @staticmethod
    def _strength(recent: pd.DataFrame, pct: float) -> str:
        vol = 1.0
        if "Volatility_20" in recent.columns:
            v = recent["Volatility_20"].iloc[-1]
            if not np.isnan(v) and v > 0:
                vol = v * 100
        rel = abs(pct) / max(vol, 0.01)
        if rel > 1.5 or abs(pct) > 2.0:
            return "Strong"
        elif rel > 0.5 or abs(pct) > 0.5:
            return "Moderate"
        return "Mild"

    # ── Confidence (calibrated from backtest) ──────────────────

    @staticmethod
    def _confidence(
        metrics: dict,
        backtest: dict | None,
        sentiment: dict | None,
        pattern_summary: dict | None,
    ) -> float:
        pts = 0.0

        if backtest:
            wr = backtest.get("win_rate", 0.5)
            pts += min(35, max(0, (wr - 0.45) * 200))

            sharpe = backtest.get("sharpe_ratio", 0)
            pts += min(15, max(0, sharpe * 5))

            pf = backtest.get("profit_factor", 0)
            if pf > 1.0:
                pts += min(10, (pf - 1.0) * 10)
        else:
            da = metrics.get("Directional_Accuracy", 0.5)
            pts += min(35, max(0, (da - 0.45) * 200))
            r2 = max(0, metrics.get("R2", 0))
            pts += r2 * 15

        if sentiment and sentiment.get("confidence"):
            pts += min(10, sentiment["confidence"] / 10)

        if pattern_summary and pattern_summary.get("score"):
            pts += min(10, abs(pattern_summary["score"]) * 10)

        return max(10.0, min(95.0, pts + 20))

    # ── Grading (anchored to statistical edge) ─────────────────

    @staticmethod
    def _grade_points(
        confidence: float,
        backtest: dict | None,
        sentiment: dict | None,
        pattern_summary: dict | None,
        risk: dict | None,
        direction: str,
    ) -> float:
        pts = 0.0

        # Model confidence contribution (0-25)
        pts += min(25, confidence * 0.3)

        # Backtest quality (0-25) — the most important component
        if backtest:
            wr = backtest.get("win_rate", 0.5)
            if wr > 0.55:
                pts += min(15, (wr - 0.5) * 100)
            sharpe = backtest.get("sharpe_ratio", 0)
            if sharpe > 0.5:
                pts += min(10, sharpe * 5)

        # Sentiment alignment (0-15)
        if sentiment and sentiment.get("score"):
            s = sentiment["score"]
            if (direction == "Bullish" and s > 0) or (direction == "Bearish" and s < 0):
                pts += min(15, abs(s) * 15)
            else:
                pts += max(0, 7 - abs(s) * 10)

        # Pattern alignment (0-15)
        if pattern_summary and pattern_summary.get("score"):
            ps = pattern_summary["score"]
            if (direction == "Bullish" and ps > 0) or (direction == "Bearish" and ps < 0):
                pts += min(15, abs(ps) * 15)
            else:
                pts += max(0, 7 - abs(ps) * 10)

        # Risk-reward (0-10)
        if risk:
            rr = risk.get("risk_reward_ratio", 0)
            if rr >= 2.0:
                pts += 10
            elif rr >= 1.5:
                pts += 7
            elif rr >= 1.0:
                pts += 3

        # Multi-signal agreement bonus (0-10)
        agreement = 0
        checks = 0
        model_dir = 1 if direction == "Bullish" else -1
        if sentiment and sentiment.get("score"):
            checks += 1
            if (sentiment["score"] > 0) == (model_dir > 0):
                agreement += 1
        if pattern_summary and pattern_summary.get("score"):
            checks += 1
            if (pattern_summary["score"] > 0) == (model_dir > 0):
                agreement += 1
        if checks > 0:
            pts += (agreement / checks) * 10

        return min(100, pts)

    @staticmethod
    def _to_grade(points: float) -> tuple[str, str, str]:
        for threshold, grade, label, rationale in GRADE_TABLE:
            if points >= threshold:
                return grade, label, rationale
        return "F", "AVOID / SELL", "Strong negative signals — stay out"


if __name__ == "__main__":
    print("ProphetAI: Run via AlphaOrchestrator or main.py")
