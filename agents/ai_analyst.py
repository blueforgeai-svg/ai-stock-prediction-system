"""
AIAnalyst Agent
Role: Provide AI-powered natural language market analysis and prediction
explanations using LLM providers (Groq free tier / OpenAI / local Ollama).
Works as an optional enhancement — the system operates fully without it.
"""

import json
import logging
import os

import requests

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a senior quantitative analyst at a top hedge fund. "
    "You analyze stocks using technical analysis, fundamentals, and sentiment. "
    "Your style: concise, data-driven, balanced (bull + bear case), actionable. "
    "Always mention risk. Frame as analysis, never financial advice. "
    "Use plain text only — no markdown, no bullet symbols, no headers."
)

PROVIDERS = {
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "llama-3.3-70b-versatile",
        "env_key": "GROQ_API_KEY",
    },
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "model": "gpt-4o-mini",
        "env_key": "OPENAI_API_KEY",
    },
}


class AIAnalyst:
    """Optional LLM-powered market analysis. Falls back gracefully when unavailable."""

    def __init__(self):
        self.provider: str | None = None
        self.api_key: str | None = None
        self.api_url: str | None = None
        self.model: str | None = None
        self.available: bool = self._setup()

        if self.available:
            logger.info("AIAnalyst: Ready (%s / %s)", self.provider, self.model)
        else:
            logger.info("AIAnalyst: No provider found — AI features disabled")

    # ── Setup ──────────────────────────────────────────────────

    def _setup(self) -> bool:
        if self._try_ollama():
            return True

        for name, cfg in PROVIDERS.items():
            key = os.environ.get(cfg["env_key"])
            if key:
                self.provider = name
                self.api_key = key
                self.api_url = cfg["url"]
                self.model = cfg["model"]
                return True

        return False

    def _try_ollama(self) -> bool:
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=2)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                if models:
                    self.provider = "ollama"
                    self.model = models[0].get("name", "llama3")
                    self.api_url = "http://localhost:11434/api/chat"
                    return True
        except Exception:
            pass
        return False

    # ── Core Generation ────────────────────────────────────────

    def _generate(self, prompt: str, max_tokens: int = 400) -> str | None:
        if not self.available:
            return None
        try:
            if self.provider == "ollama":
                return self._call_ollama(prompt, max_tokens)
            return self._call_cloud(prompt, max_tokens)
        except Exception as e:
            logger.debug("AIAnalyst generation failed: %s", e)
            return None

    def _call_cloud(self, prompt: str, max_tokens: int) -> str:
        resp = requests.post(
            self.api_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.3,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_ollama(self, prompt: str, max_tokens: int) -> str:
        resp = requests.post(
            self.api_url,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    # ── Analysis Methods ───────────────────────────────────────

    def market_overview(
        self,
        market_name: str,
        top_stocks: list[dict],
        bottom_stocks: list[dict],
        health: dict,
    ) -> str | None:
        """Generate a concise AI market overview."""
        top_lines = "\n".join(
            f"  {s['Ticker']}: {s['Change_Pct']:+.2f}% ({s['Company']})"
            for s in top_stocks[:5]
        )
        bottom_lines = "\n".join(
            f"  {s['Ticker']}: {s['Change_Pct']:+.2f}% ({s['Company']})"
            for s in bottom_stocks[:3]
        )

        prompt = (
            f"Analyze this {market_name} market snapshot and give a 3-4 sentence overview.\n\n"
            f"Market Health: {health.get('status', 'Unknown')}\n"
            f"Avg Change: {health.get('avg_change', 0):+.2f}%\n"
            f"Advancing: {health.get('advancing', '?')} | "
            f"Declining: {health.get('declining', '?')} | "
            f"Breadth: {health.get('breadth', 0):.0f}%\n\n"
            f"Top gainers:\n{top_lines}\n\n"
            f"Biggest decliners:\n{bottom_lines}\n\n"
            f"Cover: direction, sector themes, and one actionable observation."
        )
        return self._generate(prompt, max_tokens=250)

    def explain_prediction(
        self,
        prediction: dict,
        sentiment: dict,
        patterns: list[dict],
        risk: dict,
    ) -> str | None:
        """Generate AI explanation of a stock prediction."""
        pattern_text = "\n".join(
            f"  [{p['signal']}] {p['name']}: {p['description']}"
            for p in patterns[:6]
        )
        headlines = ""
        if sentiment.get("top_headlines"):
            headlines = "\n".join(
                f"  [{s:+.2f}] {h[:70]}"
                for h, s in sentiment["top_headlines"][:3]
            )

        prompt = (
            f"Give a 4-5 sentence trader briefing for this stock:\n\n"
            f"Stock: {prediction['ticker']} ({prediction['company']})\n"
            f"Price: {prediction['current_price']} -> {prediction['predicted_price']} "
            f"({prediction['price_change_pct']:+.2f}%)\n"
            f"Direction: {prediction['direction']} | Strength: {prediction['strength']}\n"
            f"Confidence: {prediction['confidence']:.1f}% | Grade: {prediction['grade']}\n\n"
            f"Sentiment: {sentiment['label']} ({sentiment['score']:+.3f})\n"
            f"Headlines:\n{headlines}\n\n"
            f"Risk: {risk['risk_level']} | R:R = 1:{risk['risk_reward_ratio']:.1f}\n"
            f"Support: {risk['support']} | Resistance: {risk['resistance']}\n\n"
            f"Patterns:\n{pattern_text}\n\n"
            f"Cover: what analysis suggests, supporting factors, risks, and timing."
        )
        return self._generate(prompt, max_tokens=350)

    def pick_best_stock(
        self,
        candidates: list[dict],
        market_name: str,
    ) -> str | None:
        """AI-powered stock recommendation from a list of candidates."""
        lines = "\n".join(
            f"  {s['Ticker']}: {s['Change_Pct']:+.2f}%, "
            f"Sentiment={s.get('Sentiment', 'N/A')}, "
            f"Score={s.get('Opp_Score', 'N/A')}"
            for s in candidates[:8]
        )

        prompt = (
            f"From these {market_name} stocks, which 1-2 have the best short-term "
            f"(1-5 day) potential and why? Be specific in 2-3 sentences.\n\n"
            f"Candidates:\n{lines}"
        )
        return self._generate(prompt, max_tokens=200)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ai = AIAnalyst()
    print(f"Available: {ai.available} | Provider: {ai.provider} | Model: {ai.model}")
