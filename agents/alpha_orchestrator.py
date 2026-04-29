"""
AlphaOrchestrator Agent (Phase 2 — Professional Trader Edition)
Coordinates all specialist agents, runs the full prediction + backtest pipeline,
and presents results in a professional terminal UI with ANSI colors.
This is the ONLY agent that communicates with the user.
"""

import logging
import os
import sys
import time
from datetime import datetime

import pandas as pd

from .ai_analyst import AIAnalyst
from .backtest_engine import BacktestEngine
from .data_miner import DataMiner
from .feature_smith import FeatureSmith
from .global_scanner import GlobalScanner
from .model_trainer import ModelTrainer
from .pattern_detector import PatternDetector
from .prophet_ai import ProphetAI
from .risk_manager import RiskManager
from .sentiment_analyst import SentimentAnalyst

logger = logging.getLogger(__name__)

# ── ANSI Color Support ────────────────────────────────────────

USE_COLOR = os.environ.get("NO_COLOR") is None
if USE_COLOR and sys.platform == "win32":
    os.system("")


class C:
    """Terminal color codes (disabled if NO_COLOR env var is set)."""
    if USE_COLOR:
        G = "\033[92m"    # green
        R = "\033[91m"    # red
        Y = "\033[93m"    # yellow
        B = "\033[96m"    # cyan
        W = "\033[97m"    # white
        M = "\033[95m"    # magenta
        BOLD = "\033[1m"
        DIM = "\033[2m"
        _R = "\033[0m"    # reset
    else:
        G = R = Y = B = W = M = BOLD = DIM = _R = ""


# ── Constants ─────────────────────────────────────────────────

W_FULL = 70
SEP = "═" * W_FULL
THIN = "─" * W_FULL

CURRENCY_SYM = {
    "USD": "$", "INR": "₹", "EUR": "€", "GBP": "£",
    "JPY": "¥", "HKD": "HK$", "AUD": "A$", "CAD": "C$",
}

MARKET_MENU = {
    "1": ("US", "US (NYSE / NASDAQ)"),
    "2": ("India", "India (NSE)"),
    "3": ("Europe", "Europe (LSE / XETRA / Euronext)"),
    "4": ("Asia-Pacific", "Asia-Pacific (TSE / HKEX / ASX)"),
    "5": ("__all__", "All Global Markets"),
    "6": ("__custom__", "Enter a custom ticker"),
}


def _fmt(price: float, currency: str) -> str:
    sym = CURRENCY_SYM.get(currency, currency + " ")
    return f"{sym}{price:,.2f}"


def _color_pct(pct: float) -> str:
    s = f"{pct:+.2f}%"
    return f"{C.G}{s}{C._R}" if pct >= 0 else f"{C.R}{s}{C._R}"


def _color_val(val: float, good_above: float = 0) -> str:
    if val > good_above:
        return f"{C.G}{val:.2f}{C._R}"
    elif val < -abs(good_above) if good_above != 0 else val < 0:
        return f"{C.R}{val:.2f}{C._R}"
    return f"{C.Y}{val:.2f}{C._R}"


def _bar(value: float, width: int = 20, max_val: float = 1.0) -> str:
    fill = int(max(0, min(width, (value / max_val) * width)))
    return f"{'█' * fill}{'░' * (width - fill)}"


# ══════════════════════════════════════════════════════════════

class AlphaOrchestrator:
    """Orchestrates the full global stock prediction pipeline."""

    def __init__(self):
        self.scanner = GlobalScanner()
        self.miner = DataMiner()
        self.smith = FeatureSmith()
        self.trainer = ModelTrainer()
        self.prophet = ProphetAI()
        self.sentiment = SentimentAnalyst()
        self.risk_mgr = RiskManager()
        self.pattern = PatternDetector()
        self.backtest = BacktestEngine()
        self.ai = AIAnalyst()

    def run(self) -> None:
        self._banner()

        try:
            mode, market_name = self._select_markets()

            if mode == "custom":
                ticker, company, currency = self._custom_ticker_flow()
            elif mode == "single_market":
                market_df, health = self._step_full_market(market_name)
                market_df = self._step_quick_sentiment(market_df)
                self._display_full_market(market_df, health, market_name)
                self._ai_market_insight(market_df, health, market_name)
                ticker, company, currency = self._get_choice(market_df)
            else:
                gainers = self._step_scan_global()
                gainers = self._step_quick_sentiment(gainers)
                self._display_gainers(gainers)
                ticker, company, currency = self._get_choice(gainers)

            self._run_deep_analysis(ticker, company, currency)

        except KeyboardInterrupt:
            print(f"\n  {C.Y}Session terminated by user.{C._R}\n")
        except Exception as e:
            logger.exception("Pipeline failed")
            print(f"\n  {C.R}ERROR: {e}{C._R}")
            print(f"  Check prediction_system.log for details.\n")

    # ═══════════════════════════════════════════════════════════
    #  PIPELINE: SCANNING
    # ═══════════════════════════════════════════════════════════

    def _step_full_market(self, market_name: str) -> tuple[pd.DataFrame, dict]:
        self._step_header("SCAN", f"GlobalScanner — full scan of {market_name}")
        t = time.time()
        df, health = self.scanner.scan_full_market(market_name)
        status_color = C.G if health["breadth"] > 50 else C.R
        print(f"  Scanned {C.BOLD}{len(df)}{C._R} stocks in {time.time()-t:.1f}s")
        print(f"  Market: {status_color}{health['status']}{C._R}"
              f" │ Avg: {_color_pct(health['avg_change'])}"
              f" │ Advancing: {C.G}{health['advancing']}{C._R} ({health['breadth']:.0f}%)"
              f" │ Declining: {C.R}{health['declining']}{C._R}\n")
        return df, health

    def _step_scan_global(self) -> pd.DataFrame:
        self._step_header("SCAN", "GlobalScanner scanning all markets")
        t = time.time()
        g = self.scanner.scan_top_gainers(markets=None, top_n=15)
        print(f"  {C.BOLD}{len(g)}{C._R} top global opportunities in {time.time()-t:.1f}s\n")
        return g

    def _step_quick_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        self._step_header("SENTIMENT", "Quick news sentiment scan")
        top_tickers = df["Ticker"].head(8).tolist()
        scores = self.sentiment.quick_scan(top_tickers)

        sent_scores, sent_labels = [], []
        for _, row in df.iterrows():
            t = row["Ticker"]
            if t in scores:
                s = scores[t]
                sent_scores.append(s["score"])
                sent_labels.append(s["label"])
                icon = {
                    "Bullish": f"{C.G}▲{C._R}",
                    "Bearish": f"{C.R}▼{C._R}",
                }.get(s["label"], f"{C.Y}─{C._R}")
                print(f"  {icon} {t:<14} {s['label']:<10} ({s['score']:+.3f})")
            else:
                sent_scores.append(0.0)
                sent_labels.append("")

        df = df.copy()
        df["Sentiment"] = sent_labels
        df["Sent_Score"] = sent_scores
        df["Opp_Score"] = round(
            df["Change_Pct"] * 0.6 + df["Sent_Score"] * 40 * 0.4, 2,
        )
        df = df.sort_values("Opp_Score", ascending=False).reset_index(drop=True)
        df.index = df.index + 1
        print()
        return df

    # ═══════════════════════════════════════════════════════════
    #  PIPELINE: DEEP ANALYSIS
    # ═══════════════════════════════════════════════════════════

    def _run_deep_analysis(self, ticker: str, company: str, currency: str):
        print(f"\n  {C.B}{C.BOLD}Starting deep analysis for {ticker} ({company})...{C._R}\n")

        raw = self._step_fetch(ticker)
        features = self._step_features(raw)
        model_result = self._step_train(features)
        bt = self._step_backtest(model_result, features)
        sent = self._step_sentiment(ticker)
        patterns = self._step_patterns(raw)
        risk = self._step_risk(raw, features["current_price"])
        prediction = self._step_predict(
            model_result, features, ticker, company, currency, sent, patterns, risk, bt,
        )

        self._report(prediction, model_result, bt, sent, patterns, risk)
        self._ai_prediction_insight(prediction, sent, patterns, risk, bt)

    def _step_fetch(self, ticker: str) -> pd.DataFrame:
        self._step_header("DATA", f"DataMiner fetching 3yr history for {ticker}")
        t = time.time()
        data = self.miner.fetch_historical_data(ticker, years=3)
        print(f"  {C.BOLD}{len(data)}{C._R} trading days"
              f" ({data.index[0].date()} → {data.index[-1].date()}) in {time.time()-t:.1f}s\n")
        return data

    def _step_features(self, raw) -> dict:
        self._step_header("FEATURES", "FeatureSmith — scale-invariant features + % return target")
        t = time.time()
        f = self.smith.engineer_features(raw)
        print(f"  {C.BOLD}{len(f['feature_names'])}{C._R} features"
              f" │ Train: {len(f['X_train'])} │ Test: {len(f['X_test'])}"
              f" │ Target: % return │ {time.time()-t:.1f}s\n")
        return f

    def _step_train(self, features: dict) -> dict:
        self._step_header("TRAIN", "ModelTrainer — 5-fold time-series CV")
        t = time.time()
        r = self.trainer.train_and_evaluate(
            features["X_train"], features["X_test"],
            features["y_train"], features["y_test"],
            features["feature_names"],
        )
        print(f"  {'Model':<28} {'DirAcc':>8} {'CV_DirAcc':>10} {'RMSE':>10}")
        print(f"  {'─' * 58}")
        for name, m in r["all_metrics"].items():
            is_best = name == r["best_model_name"]
            da = m["Directional_Accuracy"] * 100
            cv_da = m.get("CV_DirAcc", 0) * 100
            marker = f" {C.G}★{C._R}" if is_best else ""
            da_color = C.G if da > 52 else (C.R if da < 48 else C.Y)
            print(f"  {name[:26]:<28} {da_color}{da:>7.1f}%{C._R} {cv_da:>9.1f}% {m['RMSE']:>10.6f}{marker}")
        print(f"  Completed in {time.time()-t:.1f}s\n")
        return r

    def _step_backtest(self, model_result: dict, features: dict) -> dict:
        self._step_header("BACKTEST", "BacktestEngine — walk-forward simulation")
        t = time.time()
        bt = self.backtest.run(
            model_result["best_model"], model_result["scaler"],
            features["X_test"], features["y_test"],
            features["feature_names"],
        )
        wr = bt["win_rate"] * 100
        wr_color = C.G if wr > 52 else (C.R if wr < 48 else C.Y)
        pf_color = C.G if bt["profit_factor"] > 1.0 else C.R
        sh_color = C.G if bt["sharpe_ratio"] > 0.5 else (C.R if bt["sharpe_ratio"] < 0 else C.Y)

        print(f"  Win Rate:   {wr_color}{wr:.1f}%{C._R} ({bt['wins']}/{bt['total_trades']} trades)")
        print(f"  Profit:     {pf_color}PF {bt['profit_factor']:.2f}{C._R}"
              f" │ Avg Win: {C.G}{bt['avg_win_pct']:+.3f}%{C._R}"
              f" │ Avg Loss: {C.R}{bt['avg_loss_pct']:+.3f}%{C._R}")
        print(f"  Return:     {_color_pct(bt['total_return_pct'])}"
              f" │ Sharpe: {sh_color}{bt['sharpe_ratio']:.2f}{C._R}"
              f" │ MaxDD: {C.R}{bt['max_drawdown_pct']:.2f}%{C._R}")
        print(f"  Edge/Trade: {_color_pct(bt['edge_per_trade'])}"
              f" │ {time.time()-t:.1f}s\n")
        return bt

    def _step_sentiment(self, ticker: str) -> dict:
        self._step_header("SENTIMENT+", f"Detailed sentiment for {ticker}")
        s = self.sentiment.analyze(ticker)
        icon = {"Bullish": f"{C.G}▲{C._R}", "Bearish": f"{C.R}▼{C._R}"}.get(s["label"], f"{C.Y}─{C._R}")
        print(f"  {icon} {s['label']} ({s['score']:+.3f}) │ {s['articles_analyzed']} articles\n")
        return s

    def _step_patterns(self, raw) -> list[dict]:
        self._step_header("PATTERNS", "PatternDetector scanning chart signals")
        p = self.pattern.detect(raw)
        summary = self.pattern.summarize(p)
        print(f"  {summary['pattern_count']} patterns"
              f" │ {C.G}{summary['bullish_count']} bullish{C._R}"
              f" │ {C.R}{summary['bearish_count']} bearish{C._R}"
              f" │ Overall: {C.BOLD}{summary['overall']}{C._R}\n")
        return p

    def _step_risk(self, raw, price) -> dict:
        self._step_header("RISK", "RiskManager assessing risk levels")
        r = self.risk_mgr.assess(raw, price, price)
        lvl_color = {"Low": C.G, "Medium": C.Y, "High": C.R, "Very High": C.R}.get(r["risk_level"], C.Y)
        print(f"  Risk: {lvl_color}{r['risk_level'].upper()}{C._R}"
              f" │ R:R = 1:{r['risk_reward_ratio']:.1f}"
              f" │ Sharpe: {_color_val(r['sharpe_ratio'], 0.5)}"
              f" │ Vol: {r['annual_volatility_pct']:.1f}%\n")
        return r

    def _step_predict(self, model_result, features, ticker, company, currency, sent, patterns, risk, bt):
        pat_sum = self.pattern.summarize(patterns)
        pred = self.prophet.predict(
            model=model_result["best_model"], scaler=model_result["scaler"],
            latest_features=features["latest_features"],
            current_price=features["current_price"],
            metrics=model_result["best_metrics"],
            feature_names=features["feature_names"],
            recent_data=features["recent_data"],
            ticker=ticker, company=company, currency=currency,
            sentiment=sent, patterns=patterns,
            pattern_summary=pat_sum, risk=risk, backtest=bt,
        )
        pred["model_used"] = model_result["best_model_name"]
        return pred

    # ═══════════════════════════════════════════════════════════
    #  AI INSIGHTS (optional)
    # ═══════════════════════════════════════════════════════════

    def _ai_market_insight(self, df, health, market_name):
        if not self.ai.available:
            return
        self._step_header("AI", f"AI Analyst — {market_name} overview ({self.ai.provider})")
        top = df.head(5).to_dict("records")
        bottom = df.tail(3).to_dict("records")
        insight = self.ai.market_overview(market_name, top, bottom, health)
        if insight:
            for line in insight.strip().split("\n"):
                print(f"  {C.DIM}{line.strip()}{C._R}")
            print()
        rec = self.ai.pick_best_stock(df.head(8).to_dict("records"), market_name)
        if rec:
            print(f"  {C.B}AI Recommendation:{C._R}")
            for line in rec.strip().split("\n"):
                print(f"    {line.strip()}")
            print()

    def _ai_prediction_insight(self, prediction, sent, patterns, risk, bt):
        if not self.ai.available:
            return
        self._step_header("AI", f"AI Analyst — prediction briefing ({self.ai.provider})")
        insight = self.ai.explain_prediction(prediction, sent, patterns, risk)
        if insight:
            for line in insight.strip().split("\n"):
                print(f"  {C.DIM}{line.strip()}{C._R}")
        print()

    # ═══════════════════════════════════════════════════════════
    #  USER INTERACTION
    # ═══════════════════════════════════════════════════════════

    def _banner(self):
        print()
        print(f"  {C.B}{SEP}{C._R}")
        print(f"  {C.B}║{C._R}{C.BOLD}{'AI STOCK PREDICTION SYSTEM':^68}{C._R}{C.B}║{C._R}")
        print(f"  {C.B}║{C._R}{'Phase 2 — Professional Trader Edition':^68}{C.B}║{C._R}")
        print(f"  {C.B}║{C._R}{'Powered by AlphaOrchestrator Multi-Agent Engine':^68}{C.B}║{C._R}")
        print(f"  {C.B}{SEP}{C._R}")
        print()

        features = [
            f"{C.G}✓{C._R} % Return Prediction (not absolute price)",
            f"{C.G}✓{C._R} 5-Fold Time-Series Cross-Validation",
            f"{C.G}✓{C._R} Walk-Forward Backtest Engine",
            f"{C.G}✓{C._R} Scale-Invariant Feature Engineering",
            f"{C.G}✓{C._R} Sentiment + Patterns + Risk Analysis",
        ]
        for feat in features:
            print(f"  {feat}")

        if self.ai.available:
            print(f"  {C.G}✓{C._R} AI Analyst: {C.G}ACTIVE{C._R} ({self.ai.provider} / {self.ai.model})")
        else:
            print(f"  {C.Y}○{C._R} AI Analyst: {C.DIM}INACTIVE{C._R} (set GROQ_API_KEY or OPENAI_API_KEY to enable)")
        print()

    @staticmethod
    def _step_header(tag, text):
        colors = {
            "SCAN": C.B, "SENTIMENT": C.M, "SENTIMENT+": C.M,
            "DATA": C.B, "FEATURES": C.B, "TRAIN": C.Y,
            "BACKTEST": C.G, "PATTERNS": C.M, "RISK": C.R,
            "AI": C.B,
        }
        color = colors.get(tag, C.W)
        print(f"  {C.DIM}{THIN}{C._R}")
        print(f"  {color}[{tag}]{C._R} {C.BOLD}{text}{C._R}")
        print(f"  {C.DIM}{THIN}{C._R}")

    @staticmethod
    def _select_markets() -> tuple[str, str]:
        print(f"  {C.BOLD}Select a market to analyze:{C._R}\n")
        for key, (_, label) in MARKET_MENU.items():
            print(f"    {C.B}[{key}]{C._R} {label}")

        while True:
            choice = input(f"\n  {C.B}»{C._R} ").strip()
            if choice not in MARKET_MENU:
                print(f"  {C.Y}Enter 1-6.{C._R}")
                continue
            code, label = MARKET_MENU[choice]
            if code == "__custom__":
                return "custom", ""
            if code == "__all__":
                print(f"\n  Selected: {C.BOLD}{label}{C._R}\n")
                return "all", ""
            print(f"\n  Selected: {C.BOLD}{label}{C._R}\n")
            return "single_market", code

    def _custom_ticker_flow(self) -> tuple[str, str, str]:
        while True:
            print(f"\n  Enter a stock ticker (e.g., AAPL, RELIANCE.NS, SAP.DE):")
            raw = input(f"  {C.B}»{C._R} ").strip()
            if not raw:
                continue
            print(f"  Validating '{raw.upper()}'...")
            info = self.scanner.validate_ticker(raw)
            if info:
                print(f"  {C.G}✓{C._R} {info['Ticker']} ({info['Company']}) — {info['Market']}")
                return info["Ticker"], info["Company"], info["Currency"]
            print(f"  {C.R}✗{C._R} Could not find '{raw.upper()}'. Try again.")

    # ── Market Displays ───────────────────────────────────────

    def _display_full_market(self, df: pd.DataFrame, health: dict, market_name: str):
        has_opp = "Opp_Score" in df.columns

        print(f"\n  {C.B}{SEP}{C._R}")
        print(f"  {C.BOLD}  {market_name.upper()} — FULL MARKET VIEW ({len(df)} stocks){C._R}")
        hc = C.G if health["breadth"] > 50 else C.R
        print(f"    Health: {hc}{health['status']}{C._R}"
              f" │ Avg: {_color_pct(health['avg_change'])}"
              f" │ Breadth: {health['breadth']:.0f}%")
        print(f"  {C.B}{SEP}{C._R}")

        hdr = f"  {C.DIM}{'#':>3} {'Ticker':<14}{'Company':<24}{'Price':>12}{'Change':>9}{'Vol':>5}"
        if has_opp:
            hdr += f"{'Sent':>5}{'Score':>7}"
        print(hdr + C._R)
        print(f"  {C.DIM}{'─' * (67 + (12 if has_opp else 0))}{C._R}")

        for idx, row in df.iterrows():
            chg = row["Change_Pct"]
            chg_str = _color_pct(chg)
            price_str = _fmt(row["Price"], row["Currency"])
            company = str(row["Company"])[:22]
            vol = str(row.get("Volume", ""))[:4]
            line = f"  {idx:>3} {row['Ticker']:<14}{company:<24}{price_str:>12}{chg_str:>18}{vol:>5}"
            if has_opp:
                sent_icon = {"Bullish": f"{C.G}▲{C._R}", "Bearish": f"{C.R}▼{C._R}"}.get(
                    str(row.get("Sentiment", "")), f"{C.DIM}─{C._R}")
                line += f"  {sent_icon}{row.get('Opp_Score', 0):>6.1f}"
            print(line)

        if has_opp and not df.empty:
            top = df.iloc[0]
            print(f"\n  {C.G}★ Recommended:{C._R} {C.BOLD}{top['Ticker']}{C._R} ({top['Company']})"
                  f" │ Score: {top['Opp_Score']:.1f} │ {_color_pct(top['Change_Pct'])}")
        print()

    def _display_gainers(self, gainers: pd.DataFrame):
        has_opp = "Opp_Score" in gainers.columns

        print(f"\n  {C.B}{SEP}{C._R}")
        print(f"  {C.BOLD}  TOP GLOBAL OPPORTUNITIES{C._R}")
        print(f"  {C.B}{SEP}{C._R}")

        hdr = f"  {C.DIM}{'#':>3} {'Ticker':<14}{'Company':<22}{'Mkt':<6}{'Price':>12}{'Change':>9}"
        if has_opp:
            hdr += f"{'Sent':>5}{'Score':>7}"
        print(hdr + C._R)
        print(f"  {C.DIM}{'─' * (66 + (12 if has_opp else 0))}{C._R}")

        for idx, row in gainers.iterrows():
            chg_str = _color_pct(row["Change_Pct"])
            price_str = _fmt(row["Price"], row["Currency"])
            company = str(row["Company"])[:20]
            line = f"  {idx:>3} {row['Ticker']:<14}{company:<22}{row['Market']:<6}{price_str:>12}{chg_str:>18}"
            if has_opp:
                sent_icon = {"Bullish": f"{C.G}▲{C._R}", "Bearish": f"{C.R}▼{C._R}"}.get(
                    str(row.get("Sentiment", "")), f"{C.DIM}─{C._R}")
                line += f"  {sent_icon}{row.get('Opp_Score', 0):>6.1f}"
            print(line)

        if has_opp and not gainers.empty:
            top = gainers.iloc[0]
            print(f"\n  {C.G}★ Recommended:{C._R} {C.BOLD}{top['Ticker']}{C._R} ({top['Company']})")
        print()

    def _get_choice(self, df: pd.DataFrame) -> tuple[str, str, str]:
        n = len(df)
        print(f"  Enter {C.B}1-{n}{C._R} to select, type any ticker, or press {C.B}Enter{C._R} for recommendation:")
        while True:
            raw = input(f"\n  {C.B}»{C._R} ").strip()
            if not raw and not df.empty:
                row = df.iloc[0]
                print(f"\n  {C.G}→{C._R} Auto-selected: {C.BOLD}{row['Ticker']}{C._R} ({row['Company']})")
                return row["Ticker"], row["Company"], row["Currency"]
            if raw.isdigit():
                num = int(raw)
                if 1 <= num <= n:
                    row = df.loc[num]
                    print(f"\n  {C.G}→{C._R} Selected: {C.BOLD}{row['Ticker']}{C._R} ({row['Company']})")
                    return row["Ticker"], row["Company"], row["Currency"]
                print(f"  {C.Y}Enter 1-{n}.{C._R}")
            else:
                info = self.scanner.validate_ticker(raw)
                if info:
                    print(f"  {C.G}✓{C._R} {info['Ticker']} ({info['Company']})")
                    return info["Ticker"], info["Company"], info["Currency"]
                print(f"  {C.R}✗{C._R} '{raw.upper()}' not found. Try again.")

    # ═══════════════════════════════════════════════════════════
    #  COMPREHENSIVE REPORT
    # ═══════════════════════════════════════════════════════════

    def _report(self, pred, model_result, bt, sent, patterns, risk):
        cur = pred["currency"]
        bullish = pred["direction"] == "Bullish"
        dir_color = C.G if bullish else C.R
        arrow = "▲" if bullish else "▼"
        sign = "+" if pred["price_change"] >= 0 else ""
        now = datetime.now().strftime("%b %d, %Y %H:%M")

        # ── Report Header ──
        print(f"\n  {C.B}{SEP}{C._R}")
        print(f"  {C.B}║{C._R}{C.BOLD}{'COMPREHENSIVE ANALYSIS REPORT':^68}{C._R}{C.B}║{C._R}")
        print(f"  {C.B}{SEP}{C._R}")
        mkt = self.scanner._detect_market(pred["ticker"])
        print(f"  {C.BOLD}{pred['ticker']}{C._R} — {pred['company']}")
        print(f"  {mkt} │ {cur} │ {now}")
        print(f"  {C.DIM}{THIN}{C._R}")

        # ── Verdict ──
        print()
        print(f"  {C.BOLD}{'  VERDICT  ':─^68}{C._R}")
        print()
        print(f"    Direction:    {dir_color}{C.BOLD}{pred['direction'].upper()} {arrow}{C._R}"
              f"          Grade: {C.BOLD}{pred['grade']}{C._R} ({pred['grade_label']})")
        print()
        print(f"    Current:      {C.BOLD}{_fmt(pred['current_price'], cur)}{C._R}")
        print(f"    Predicted:    {dir_color}{C.BOLD}{_fmt(pred['predicted_price'], cur)}{C._R}"
              f"  ({sign}{pred['price_change_pct']:.2f}%)")
        print(f"    Confidence:   {pred['confidence']:.1f}%  {_bar(pred['confidence'] / 100, 20)}")
        print(f"    5-Day Trend:  {pred['five_day_trend']}")
        print(f"    Strength:     {pred['strength']}")
        print(f"    Model:        {C.DIM}{pred['model_used']}{C._R}")
        print()
        print(f"    {C.DIM}{pred['grade_rationale']}{C._R}")

        # ── Backtest Performance ──
        print(f"\n  {C.BOLD}{'  BACKTEST PERFORMANCE  ':─^68}{C._R}")
        print(f"    {C.DIM}Simulated trading on {bt['test_days']} days of held-out test data{C._R}\n")

        wr = bt["win_rate"] * 100
        wr_color = C.G if wr > 52 else (C.R if wr < 48 else C.Y)
        pf_color = C.G if bt["profit_factor"] > 1.0 else C.R

        col1_w, col2_w = 34, 34
        rows = [
            (f"Win Rate:     {wr_color}{wr:.1f}%{C._R} ({bt['wins']}/{bt['total_trades']})",
             f"Avg Win:      {C.G}{bt['avg_win_pct']:+.3f}%{C._R}"),
            (f"Profit Factor: {pf_color}{bt['profit_factor']:.2f}{C._R}",
             f"Avg Loss:     {C.R}{bt['avg_loss_pct']:+.3f}%{C._R}"),
            (f"Sharpe Ratio:  {_color_val(bt['sharpe_ratio'], 0.5)}",
             f"Max Drawdown: {C.R}{bt['max_drawdown_pct']:.2f}%{C._R}"),
            (f"Total Return:  {_color_pct(bt['total_return_pct'])}",
             f"Edge/Trade:   {_color_pct(bt['edge_per_trade'])}"),
        ]
        for left, right in rows:
            print(f"    {left}     {right}")

        # Equity curve
        equity_str = self.backtest.equity_curve_ascii(bt, width=50, height=8)
        if equity_str:
            print(f"\n    {C.DIM}Equity Curve (cumulative %){C._R}")
            print(equity_str)

        # ── Trading Levels ──
        print(f"\n  {C.BOLD}{'  TRADING LEVELS  ':─^68}{C._R}\n")
        print(f"    Resistance:    {C.R}{_fmt(risk['resistance'], cur)}{C._R}")
        print(f"    {'─' * 40}")
        print(f"    Current:       {C.BOLD}{_fmt(pred['current_price'], cur)}{C._R}")
        print(f"    {'─' * 40}")
        print(f"    Support:       {C.G}{_fmt(risk['support'], cur)}{C._R}")
        print()
        print(f"    Stop Loss:     {C.R}{_fmt(risk['stop_loss'], cur)}{C._R} ({risk['stop_loss_pct']:+.1f}%)")
        print(f"    Take Profit:   {C.G}{_fmt(risk['take_profit'], cur)}{C._R} ({risk['take_profit_pct']:+.1f}%)")
        print(f"    Risk-Reward:   {C.BOLD}1:{risk['risk_reward_ratio']:.1f}{C._R}")
        print(f"    ATR(14):       {_fmt(risk['atr_14'], cur)}")

        # ── Risk Assessment ──
        print(f"\n  {C.BOLD}{'  RISK PROFILE  ':─^68}{C._R}\n")
        lvl_color = {"Low": C.G, "Medium": C.Y, "High": C.R, "Very High": C.R}.get(risk["risk_level"], C.Y)
        print(f"    Risk Level:      {lvl_color}{C.BOLD}{risk['risk_level'].upper()}{C._R}")
        print(f"    Annual Vol:      {risk['annual_volatility_pct']:.1f}%")
        print(f"    Max Drawdown:    {risk['max_drawdown_pct']:.1f}% (3Y)")
        print(f"    Sharpe Ratio:    {_color_val(risk['sharpe_ratio'], 0.5)}")

        # ── Sentiment ──
        print(f"\n  {C.BOLD}{'  NEWS SENTIMENT  ':─^68}{C._R}\n")
        sent_color = C.G if sent["score"] > 0 else (C.R if sent["score"] < 0 else C.Y)
        sent_icon = {"Bullish": f"{C.G}▲{C._R}", "Bearish": f"{C.R}▼{C._R}"}.get(sent["label"], f"{C.Y}─{C._R}")
        print(f"    {sent_icon} {sent_color}{C.BOLD}{sent['label']}{C._R}"
              f" ({sent['score']:+.3f}) │ {sent['articles_analyzed']} articles"
              f" │ Confidence: {sent['confidence']:.0f}%")
        if sent.get("top_headlines"):
            print()
            for headline, score in sent["top_headlines"][:5]:
                tag_c = C.G if score > 0 else (C.R if score < 0 else C.DIM)
                print(f"    {tag_c}[{score:+.2f}]{C._R} {headline[:65]}")

        # ── Chart Patterns ──
        print(f"\n  {C.BOLD}{'  CHART PATTERNS  ':─^68}{C._R}\n")
        pat_sum = self.pattern.summarize(patterns)
        for p in patterns:
            sig_map = {
                "Bullish": (f"{C.G}▲ BULL{C._R}", C.G),
                "Bearish": (f"{C.R}▼ BEAR{C._R}", C.R),
                "Neutral": (f"{C.Y}─ NEUT{C._R}", C.Y),
            }
            sig_str, _ = sig_map.get(p["signal"], (f"{C.DIM}? {C._R}", C.DIM))
            print(f"    {sig_str}  {p['name']:<24} {C.DIM}{p['description']}{C._R}")
        print(f"\n    Summary: {C.BOLD}{pat_sum['overall']}{C._R}"
              f" ({C.G}{pat_sum['bullish_count']} bull{C._R} / {C.R}{pat_sum['bearish_count']} bear{C._R})")

        # ── Model Comparison ──
        print(f"\n  {C.BOLD}{'  MODEL COMPARISON  ':─^68}{C._R}\n")
        print(f"    {C.DIM}{'Model':<28}{'DirAcc':>8}{'RMSE':>10}{'MAE':>10}{'R²':>8}{C._R}")
        print(f"    {C.DIM}{'─' * 64}{C._R}")
        for name, m in model_result["all_metrics"].items():
            is_best = name == model_result["best_model_name"]
            da = m["Directional_Accuracy"] * 100
            da_c = C.G if da > 52 else (C.R if da < 48 else C.W)
            marker = f" {C.G}★{C._R}" if is_best else ""
            print(f"    {name[:26]:<28}{da_c}{da:>7.1f}%{C._R}"
                  f"{m['RMSE']:>10.6f}{m['MAE']:>10.6f}{m['R2']:>8.4f}{marker}")

        imp = model_result.get("feature_importance")
        if imp:
            print(f"\n    {C.DIM}Top 10 Features ({model_result['best_model_name']}):{C._R}")
            top_imp = list(imp.items())[:10]
            max_imp = max(v for _, v in top_imp) if top_imp else 1
            for i, (feat, val) in enumerate(top_imp, 1):
                bar_len = int((val / max_imp) * 15)
                bar_str = f"{C.B}{'█' * bar_len}{'░' * (15 - bar_len)}{C._R}"
                print(f"    {i:>2}. {feat:<22} {val:.4f}  {bar_str}")

        # ── Overall Assessment ──
        print(f"\n  {C.B}{SEP}{C._R}")
        grade_color = C.G if pred["grade_points"] >= 55 else (C.R if pred["grade_points"] < 35 else C.Y)
        print(f"  {C.B}║{C._R} {C.BOLD}GRADE: {grade_color}{pred['grade']}{C._R}"
              f"  {pred['grade_label']}"
              f"  │  Score: {grade_color}{pred['grade_points']:.0f}/100{C._R}"
              f"  │  Confidence: {pred['confidence']:.0f}%")
        print(f"  {C.B}{SEP}{C._R}")
        print()

        # Action recommendation
        if bt["win_rate"] > 0.55 and bullish and risk["risk_reward_ratio"] >= 1.5:
            print(f"  {C.G}► ACTION: CONSIDER ENTRY{C._R} near support at {_fmt(risk['support'], cur)}")
            print(f"    Stop: {_fmt(risk['stop_loss'], cur)} │ Target: {_fmt(risk['take_profit'], cur)}"
                  f" │ R:R 1:{risk['risk_reward_ratio']:.1f}")
        elif bt["win_rate"] > 0.52 and bullish:
            print(f"  {C.Y}► ACTION: CAUTIOUS ENTRY{C._R} — positive edge but manage risk tightly")
            print(f"    Stop: {_fmt(risk['stop_loss'], cur)} │ Target: {_fmt(risk['take_profit'], cur)}")
        elif not bullish:
            print(f"  {C.R}► ACTION: STAY OUT / SHORT{C._R} — bearish signals, wait for reversal")
        else:
            print(f"  {C.Y}► ACTION: HOLD / WAIT{C._R} — insufficient edge for new positions")
        print(f"  {C.DIM}  Timeline: Short-term (1-5 trading days){C._R}")

        # Disclaimer
        print(f"\n  {C.DIM}{'─' * 68}")
        print(f"  DISCLAIMER: For educational & research purposes only.")
        print(f"  NOT financial advice. Past performance ≠ future results.")
        print(f"  Always do your own research. Trade at your own risk.")
        print(f"  {'─' * 68}{C._R}\n")

    @staticmethod
    def _section(title):
        print(f"\n  {C.BOLD}{'  ' + title + '  ':─^68}{C._R}")
