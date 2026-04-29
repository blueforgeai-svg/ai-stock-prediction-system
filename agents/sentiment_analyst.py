"""
SentimentAnalyst Agent
Role: Analyze news sentiment for stocks using NLP.
Uses VADER with a custom financial lexicon for accurate market sentiment scoring.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import yfinance as yf

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

logger = logging.getLogger(__name__)

FINANCIAL_LEXICON = {
    "beat": 1.5, "beats": 1.5, "exceeded": 1.5, "surpassed": 1.5,
    "outperform": 1.5, "outperforms": 1.5, "top": 0.8, "tops": 0.8,
    "miss": -1.5, "missed": -1.5, "misses": -1.5, "disappointing": -1.5,
    "underperform": -1.5, "underperforms": -1.5,
    "upgrade": 2.0, "upgraded": 2.0, "overweight": 1.0, "buy": 1.5,
    "downgrade": -2.0, "downgraded": -2.0, "underweight": -1.0, "sell": -1.5,
    "bullish": 2.0, "bearish": -2.0, "optimistic": 1.5, "pessimistic": -1.5,
    "growth": 1.0, "expansion": 1.0, "momentum": 0.8, "recovery": 1.0,
    "decline": -1.0, "contraction": -1.0, "slowdown": -0.8, "stagnation": -0.8,
    "surge": 2.5, "surges": 2.5, "soar": 2.5, "soars": 2.5, "skyrocket": 3.0,
    "rally": 2.0, "rallies": 2.0, "rebound": 1.5, "rebounds": 1.5,
    "plunge": -2.5, "plunges": -2.5, "crash": -3.0, "crashes": -3.0,
    "tumble": -2.0, "tumbles": -2.0, "slump": -2.0, "selloff": -2.0,
    "profit": 1.0, "revenue": 0.5, "earnings": 0.5, "dividend": 1.0,
    "loss": -1.0, "debt": -0.5, "deficit": -0.8, "writedown": -1.5,
    "bankruptcy": -3.0, "fraud": -3.0, "scandal": -2.5, "investigation": -1.0,
    "lawsuit": -1.5, "penalty": -1.0, "fine": -0.8, "recall": -1.0,
    "layoff": -1.5, "layoffs": -1.5, "restructuring": -0.5, "cutback": -1.0,
    "innovation": 1.5, "breakthrough": 2.0, "patent": 1.0, "launch": 1.0,
    "acquisition": 0.5, "merger": 0.5, "partnership": 1.0, "deal": 0.8,
    "record revenue": 2.5, "record profit": 2.5, "all-time high": 2.0,
    "guidance raised": 2.0, "guidance lowered": -2.0, "outlook cut": -2.0,
    "price target raised": 1.5, "price target lowered": -1.5,
    "strong buy": 2.5, "strong sell": -2.5, "hold": 0.3,
    "overvalued": -1.0, "undervalued": 1.0, "fair value": 0.5,
    "breakout": 1.5, "breakdown": -1.5, "resistance": -0.3, "support": 0.3,
}


class SentimentAnalyst:
    """Analyzes market news sentiment for stocks using NLP."""

    def __init__(self):
        if VADER_AVAILABLE:
            self.analyzer = SentimentIntensityAnalyzer()
            self.analyzer.lexicon.update(FINANCIAL_LEXICON)
            logger.info("SentimentAnalyst: VADER initialized with financial lexicon (%d custom terms)", len(FINANCIAL_LEXICON))
        else:
            self.analyzer = None
            logger.warning("SentimentAnalyst: VADER not available — using basic keyword scoring")

    def analyze(self, ticker: str) -> dict:
        """
        Full sentiment analysis for a single ticker.

        Returns:
            score: float (-1 to +1)
            label: Bullish / Bearish / Neutral
            confidence: float (0-100)
            articles_analyzed: int
            top_headlines: list of (headline, score) tuples
            summary: str
        """
        logger.info("SentimentAnalyst: Analyzing %s...", ticker)

        headlines = self._fetch_news(ticker)

        if not headlines:
            logger.info("SentimentAnalyst: No news found for %s", ticker)
            return self._neutral_result()

        scored = [(h, self._score_text(h)) for h in headlines]
        scores = [s for _, s in scored]
        avg_score = float(np.mean(scores))

        if avg_score > 0.15:
            label = "Bullish"
        elif avg_score < -0.15:
            label = "Bearish"
        else:
            label = "Neutral"

        confidence = min(90.0, abs(avg_score) * 80 + len(headlines) * 1.5)
        top = sorted(scored, key=lambda x: abs(x[1]), reverse=True)[:5]

        intensity = "strongly" if abs(avg_score) > 0.5 else ("moderately" if abs(avg_score) > 0.2 else "slightly")
        summary = (
            f"Based on {len(headlines)} recent article(s), sentiment is "
            f"{intensity} {label.lower()} (score: {avg_score:+.3f})."
        )

        logger.info("SentimentAnalyst: %s — %s (%.3f) from %d articles", ticker, label, avg_score, len(headlines))

        return {
            "score": round(avg_score, 3),
            "label": label,
            "confidence": round(confidence, 1),
            "articles_analyzed": len(headlines),
            "top_headlines": top,
            "summary": summary,
        }

    def quick_scan(self, tickers: list[str], max_workers: int = 5) -> dict[str, dict]:
        """
        Fast parallel sentiment scan for multiple tickers.
        Returns {ticker: {"score": float, "label": str}}.
        """
        logger.info("SentimentAnalyst: Quick-scanning %d tickers...", len(tickers))
        results = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._quick_score, t): t for t in tickers}
            for future in as_completed(futures):
                ticker = futures[future]
                try:
                    results[ticker] = future.result()
                except Exception as e:
                    logger.debug("Quick scan failed for %s: %s", ticker, e)
                    results[ticker] = {"score": 0.0, "label": "N/A"}

        return results

    def _quick_score(self, ticker: str) -> dict:
        """Lightweight sentiment score for one ticker."""
        headlines = self._fetch_news(ticker)
        if not headlines:
            return {"score": 0.0, "label": "N/A"}

        scores = [self._score_text(h) for h in headlines[:10]]
        avg = float(np.mean(scores))

        if avg > 0.15:
            label = "Bullish"
        elif avg < -0.15:
            label = "Bearish"
        else:
            label = "Neutral"

        return {"score": round(avg, 3), "label": label}

    def _fetch_news(self, ticker: str) -> list[str]:
        """Fetch news headlines via yfinance (handles multiple API formats)."""
        try:
            stock = yf.Ticker(ticker)
            news = stock.news

            if not news or not isinstance(news, list):
                return []

            headlines = []
            for item in news:
                title = self._extract_title(item)
                if title and len(title) > 10:
                    headlines.append(title)

            return headlines[:20]
        except Exception as e:
            logger.debug("News fetch failed for %s: %s", ticker, e)
            return []

    @staticmethod
    def _extract_title(item) -> str | None:
        """Extract the headline from a news item (supports old and new yfinance formats)."""
        if not isinstance(item, dict):
            return None

        # New format (yfinance >= 0.2.36): {"id": ..., "content": {"title": ...}}
        content = item.get("content")
        if isinstance(content, dict):
            title = content.get("title")
            if title:
                return str(title)

        # Old format: {"title": ...}
        title = item.get("title") or item.get("headline")
        if title:
            return str(title)

        return None

    def _score_text(self, text: str) -> float:
        """Score text for sentiment using VADER or fallback."""
        if self.analyzer:
            return self.analyzer.polarity_scores(text)["compound"]
        return self._basic_score(text)

    @staticmethod
    def _basic_score(text: str) -> float:
        """Keyword-based fallback when VADER is unavailable."""
        t = text.lower()
        score = 0.0
        for word, val in FINANCIAL_LEXICON.items():
            if word in t:
                score += val * 0.1
        return max(-1.0, min(1.0, score))

    @staticmethod
    def _neutral_result() -> dict:
        return {
            "score": 0.0,
            "label": "Neutral",
            "confidence": 0.0,
            "articles_analyzed": 0,
            "top_headlines": [],
            "summary": "No recent news available for sentiment analysis.",
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sa = SentimentAnalyst()
    result = sa.analyze("AAPL")
    print(f"Sentiment: {result['label']} ({result['score']:+.3f})")
    for h, s in result["top_headlines"]:
        print(f"  [{s:+.2f}] {h}")
