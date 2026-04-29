# AI Multi-Agent Stock Prediction System

### Phase 2 — Professional Trader Edition

A modular, chat-based multi-agent system that predicts stock price direction using
machine learning, sentiment analysis, technical pattern detection, risk assessment,
and walk-forward backtesting. Covers 139+ stocks across US, India, Europe, and
Asia-Pacific markets. Outputs a comprehensive analysis report in a professional
color-coded terminal interface.

> **11 Agents | 25 Scale-Invariant Features | 5 ML Models | 5-Fold Time-Series CV
> Walk-Forward Backtesting | News Sentiment | Chart Patterns | Risk Management
> Optional AI/LLM Integration | Professional ANSI Terminal UI**

---

## Table of Contents

1. [How It Works](#how-it-works)
2. [System Architecture](#system-architecture)
3. [Complete Pipeline Flow](#complete-pipeline-flow)
4. [Installation & Setup](#installation--setup)
5. [Usage Guide](#usage-guide)
6. [Agent Details](#agent-details)
7. [Feature Engineering](#feature-engineering)
8. [Machine Learning Models](#machine-learning-models)
9. [Backtesting Engine](#backtesting-engine)
10. [Grading & Confidence System](#grading--confidence-system)
11. [Sentiment Analysis](#sentiment-analysis)
12. [Chart Pattern Detection](#chart-pattern-detection)
13. [Risk Management](#risk-management)
14. [AI/LLM Integration](#aillm-integration)
15. [Global Market Coverage](#global-market-coverage)
16. [Terminal UI & Colors](#terminal-ui--colors)
17. [File Structure](#file-structure)
18. [Technical Design Decisions](#technical-design-decisions)
19. [Limitations & Disclaimer](#limitations--disclaimer)

---

## How It Works

The system operates as a team of 11 specialized AI agents coordinated by a single
Team Manager (AlphaOrchestrator). Only the Team Manager communicates with the user.
Each agent has one job and does it independently.

**The core idea**: Instead of predicting tomorrow's absolute stock price (e.g., "$186.50"),
the system predicts tomorrow's **percentage return** (e.g., "+0.77%"). This is how
professional quant systems work — it prevents unrealistic predictions and makes the
model transferable across any price range.

**What makes it different from basic stock predictors:**

- **Walk-forward backtesting** proves whether predictions actually make money
- **Time-series cross-validation** prevents overfitting to historical patterns
- **Scale-invariant features** mean a model trained on $50 stocks works on $500 stocks
- **Confidence is calibrated** from actual backtest win rate, not arbitrary formulas
- **Grades are honest** — a "C" (HOLD) means the system found no real edge, rather
  than inflating everything to "BUY"

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    AlphaOrchestrator                            │
│                    (Team Manager)                               │
│                                                                 │
│    Coordinates all agents, manages pipeline, presents report    │
│    This is the ONLY agent that talks to the user                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ GlobalScanner│  │  DataMiner   │  │   FeatureSmith       │  │
│  │ 139+ tickers │  │ 3yr OHLCV   │  │ 25 scale-invariant   │  │
│  │ 4 markets    │  │ Yahoo Finance│  │ features + % target  │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ ModelTrainer │  │BacktestEngine│  │    ProphetAI         │  │
│  │ 5-fold CV    │  │ Walk-forward │  │ Calibrated prediction│  │
│  │ 5 models     │  │ P&L tracking │  │ A+ to F grading      │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │  Sentiment   │  │  Pattern     │  │   RiskManager        │  │
│  │  Analyst     │  │  Detector    │  │ Support/Resistance   │  │
│  │ VADER + news │  │ 10+ patterns │  │ Stop-Loss/Take-Profit│  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              AIAnalyst (Optional)                        │   │
│  │         Groq / OpenAI / Ollama LLM insights             │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Complete Pipeline Flow

When you run the system, it executes these steps in order:

### Step 1: Market Selection
The user chooses a market (US, India, Europe, Asia-Pacific, All, or Custom ticker).

### Step 2: Market Scanning `[SCAN]`
**GlobalScanner** downloads recent price data for all tickers in the chosen market
using `yfinance.download()`. Calculates percentage change and volume activity for
each stock. In single-market mode, also computes market health (breadth, average
change, advancing/declining ratio).

### Step 3: Quick Sentiment Scan `[SENTIMENT]`
**SentimentAnalyst** runs a parallel news sentiment scan on the top 8 candidates
using `ThreadPoolExecutor`. Each ticker gets a quick bullish/bearish/neutral label.
Results are combined with price change to compute an **Opportunity Score**:

```
Opportunity_Score = Price_Change% × 0.6 + Sentiment_Score × 40 × 0.4
```

Stocks are re-ranked by this score. The user selects a stock for deep analysis.

### Step 4: Historical Data Fetch `[DATA]`
**DataMiner** downloads 3 years of daily OHLCV (Open, High, Low, Close, Volume)
data from Yahoo Finance. Cleans the data: removes duplicates, filters zero-volume
days, forward-fills gaps, validates that High >= Low and all prices are positive.
Requires at least 252 trading days (1 year).

### Step 5: Feature Engineering `[FEATURES]`
**FeatureSmith** builds 27 candidate features (all scale-invariant — no raw prices),
then runs a correlation filter (drops one feature from any pair with >95% correlation),
leaving approximately 25 features. The target is set to next-day percentage return:

```
Target = (Close[tomorrow] - Close[today]) / Close[today]
```

Data is split 80% train / 20% test using a **temporal split** (not random — this
prevents future data from leaking into training).

### Step 6: Model Training `[TRAIN]`
**ModelTrainer** trains 4 base models + 1 ensemble using **5-fold expanding-window
time-series cross-validation** on the training set. Each fold expands the training
window while keeping a fixed-size validation window. Models are evaluated by
**directional accuracy** (percentage of days where the predicted direction matches
actual direction) — not RMSE — because predicting direction correctly is what
generates profit. After CV, all models are retrained on the full training set and
evaluated on the held-out test set. The ensemble averages predictions from the top 3
models, weighted by their CV directional accuracy.

### Step 7: Walk-Forward Backtest `[BACKTEST]`
**BacktestEngine** simulates actual trading on the held-out test data. For each day:
- If predicted return > 0 → go LONG (earn or lose the actual return)
- If predicted return < 0 → go SHORT (earn inverse of actual return)

Tracks: win rate, profit factor (gross wins / gross losses), Sharpe ratio
(risk-adjusted return, annualized), max drawdown (largest peak-to-trough decline),
average win/loss size, edge per trade, and total cumulative return. Generates an
ASCII equity curve for visualization.

### Step 8: Detailed Sentiment `[SENTIMENT+]`
**SentimentAnalyst** runs a full analysis on the selected stock — fetches all
available news headlines via `yfinance.Ticker.news`, scores each with VADER
(augmented with a 60+ term financial lexicon), and returns an overall sentiment
score, confidence level, and the top 5 most impactful headlines with individual
scores.

### Step 9: Chart Patterns `[PATTERNS]`
**PatternDetector** scans the 3-year price data for 10+ technical patterns including
Golden Cross, Death Cross, SMA alignment, RSI extremes, MACD crossovers, Bollinger
Band squeeze, volume spikes, and consecutive winning/losing streaks. Each pattern is
classified as Bullish/Bearish/Neutral with a strength level. Results are summarized
into an overall directional signal.

### Step 10: Risk Assessment `[RISK]`
**RiskManager** calculates support and resistance levels from recent swing highs/lows,
ATR-based stop-loss and take-profit levels, risk-reward ratio, annual volatility,
3-year max drawdown, and Sharpe ratio. Classifies overall risk as Low/Medium/High/Very
High based on a scoring system.

### Step 11: Prediction `[PREDICT]`
**ProphetAI** takes the model's predicted percentage return, applies a small sentiment
nudge (max ±0.2%), converts to a predicted price, and synthesizes all agent outputs
into a final verdict. Confidence is **calibrated from actual backtest performance**
(win rate, Sharpe, profit factor) — not arbitrary formulas. The grade (A+ to F) is
anchored to statistical edge with multi-signal confirmation.

### Step 12: Report
**AlphaOrchestrator** presents a comprehensive color-coded terminal report with
sections for: Verdict, Backtest Performance (with equity curve), Trading Levels,
Risk Profile, News Sentiment, Chart Patterns, Model Comparison, Feature Importance,
Overall Assessment, and Action Recommendation.

### Step 13: AI Insights (Optional) `[AI]`
If an LLM provider is configured, **AIAnalyst** generates natural language explanations
of the prediction, combining all data points into a hedge-fund-style briefing.

---

## Installation & Setup

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- Internet connection (for Yahoo Finance data)

### Install

```bash
# Clone or download the project
cd "path/to/New 1"

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| yfinance | >=0.2.31 | Stock data from Yahoo Finance |
| pandas | >=2.0.0 | Data manipulation and analysis |
| numpy | >=1.24.0 | Numerical computing |
| scikit-learn | >=1.3.0 | ML models, CV, preprocessing |
| xgboost | >=2.0.0 | XGBoost gradient boosting |
| vaderSentiment | >=3.3.2 | News sentiment analysis |
| requests | >=2.28.0 | HTTP requests (for AI APIs) |

### Optional: Enable AI Insights

The system works fully without AI. To enable LLM-powered natural language insights:

```bash
# Option 1: Groq (FREE tier — recommended)
# Sign up at https://console.groq.com, get API key
set GROQ_API_KEY=gsk_your_key_here        # Windows
export GROQ_API_KEY=gsk_your_key_here      # Linux/Mac

# Option 2: OpenAI
set OPENAI_API_KEY=sk-your_key_here        # Windows
export OPENAI_API_KEY=sk-your_key_here     # Linux/Mac

# Option 3: Local Ollama (no key needed)
# Install Ollama from https://ollama.ai, then:
ollama serve
ollama pull llama3.1
```

**Provider priority**: Ollama (local) → Groq (free cloud) → OpenAI (paid cloud)

---

## Usage Guide

### Run the System

```bash
python main.py
```

### Interactive Flow

1. **Market Selection** — Choose from 6 options:
   - `[1]` US (NYSE / NASDAQ)
   - `[2]` India (NSE)
   - `[3]` Europe (LSE / XETRA / Euronext)
   - `[4]` Asia-Pacific (TSE / HKEX / ASX)
   - `[5]` All Global Markets
   - `[6]` Enter a custom ticker

2. **Stock Selection** — After scanning, pick a stock by number, type a ticker, or
   press Enter to accept the top recommendation.

3. **Deep Analysis** — The system runs all 11 agents automatically and presents the
   full report. No further interaction needed.

### Scanning Modes

- **Single Market Mode** (options 1-4): Scans ALL stocks in the selected market,
  shows full market view with health statistics (breadth, advancing/declining,
  average change), volume activity, and sentiment indicators.

- **All Markets Mode** (option 5): Scans all 139+ tickers globally, returns the
  top 15 gainers ranked by Opportunity Score.

- **Custom Ticker Mode** (option 6): Enter any valid Yahoo Finance ticker directly
  (e.g., `AAPL`, `RELIANCE.NS`, `SAP.DE`, `7203.T`).

### Logging

All detailed logs are saved to `prediction_system.log` (recreated each run).
Console only shows warnings and errors.

### Disable Colors

If your terminal doesn't support ANSI colors:

```bash
set NO_COLOR=1
python main.py
```

---

## Agent Details

### 1. AlphaOrchestrator (alpha_orchestrator.py — 689 lines)

The Team Manager. Coordinates all other agents, manages the pipeline execution
order, handles all user interaction (input/output), and generates the final
formatted report. No other agent communicates with the user.

**Responsibilities:**
- Display the welcome banner with system capabilities
- Market selection menu and user input handling
- Pipeline orchestration (calling agents in correct order)
- Report generation with ANSI color formatting
- Opportunity Score calculation and stock ranking
- Action recommendations based on backtest results + risk-reward
- AI insight integration (when available)

---

### 2. GlobalScanner (global_scanner.py — 406 lines)

Scans stock markets worldwide to identify opportunities.

**Coverage:**
- **US**: 50 tickers — AAPL, MSFT, GOOGL, AMZN, META, TSLA, NVDA, JPM, V, JNJ,
  WMT, PG, MA, UNH, HD, DIS, BAC, XOM, PFE, KO, PEP, CSCO, INTC, NFLX, ADBE,
  CRM, AMD, QCOM, TXN, AVGO, COST, MRK, LLY, ORCL, NKE, MCD, GS, PYPL, PANW,
  CRWD, PLTR, UBER, ABNB, COIN, MSTR, HOOD, SOFI, SNAP, ROKU, DASH
- **India**: 43 tickers — RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS,
  HINDUNILVR.NS, ITC.NS, SBIN.NS, BHARTIARTL.NS, BAJFINANCE.NS, LT.NS, KOTAKBANK.NS,
  HCLTECH.NS, AXISBANK.NS, ASIANPAINT.NS, MARUTI.NS, TITAN.NS, SUNPHARMA.NS,
  ULTRACEMCO.NS, NESTLEIND.NS, WIPRO.NS, POWERGRID.NS, NTPC.NS, ONGC.NS, JSWSTEEL.NS,
  TATASTEEL.NS, ADANIGREEN.NS, ADANIENT.NS, TECHM.NS, HDFCLIFE.NS, BAJAJFINSV.NS,
  DRREDDY.NS, CIPLA.NS, DIVISLAB.NS, EICHERMOT.NS, HEROMOTOCO.NS, BPCL.NS, COALINDIA.NS,
  M&M.NS, INDUSINDBK.NS, SBILIFE.NS, and more
- **Europe**: 24 tickers — AZN.L, SHEL.L, HSBA.L, ULVR.L, GSK.L, RIO.L, BP.L, SAP.DE,
  SIE.DE, ALV.DE, BAS.DE, MBG.DE, MC.PA, OR.PA, SAN.PA, AI.PA, BNP.PA, SU.PA,
  ASML.AS, NOVN.SW, ROG.SW, NESN.SW, SAN.MC, IBE.MC
- **Asia-Pacific**: 22 tickers — 7203.T, 6758.T, 9984.T, 8306.T, 6861.T, 6501.T,
  0700.HK, 9988.HK, 0005.HK, 1299.HK, 0941.HK, BHP.AX, CBA.AX, CSL.AX, WBC.AX,
  NAB.AX, ANZ.AX, WDS.AX, 005930.KS, 000660.KS, 2330.TW, 2317.TW

**Market Health Calculation:**
- Strong Rally: avg change > +1.0% AND breadth > 70%
- Moderately Bullish: avg > +0.3% AND breadth > 55%
- Mixed/Neutral: everything else
- Moderately Bearish: avg < -0.3% AND breadth < 45%
- Sharp Decline: avg < -1.0% AND breadth < 30%

**Volume Activity:**
- High: current volume > 1.5× 20-day average
- Low: current volume < 0.7× 20-day average
- Avg: otherwise

**Market Detection** (by ticker suffix):
- `.NS`, `.BO` → India (INR)
- `.L` → Europe (GBP), `.DE` → Europe (EUR), `.PA` → Europe (EUR)
- `.T` → Asia-Pacific (JPY), `.HK` → (HKD), `.AX` → (AUD)
- No suffix → US (USD)

---

### 3. DataMiner (data_miner.py — 127 lines)

Fetches and cleans historical stock data.

**What it does:**
- Downloads 3 years of daily OHLCV data from Yahoo Finance
- Removes duplicate dates (keeps last)
- Filters out zero-volume days (non-trading days)
- Forward-fills small gaps in data
- Validates: minimum 252 rows, all required columns exist, no negative prices,
  High >= Low for all rows

**Configuration:**
- Default period: 3 years
- Required columns: Open, High, Low, Close, Volume
- Auto-adjust enabled (handles stock splits/dividends)

---

### 4. FeatureSmith (feature_smith.py — 203 lines)

The feature engineering engine. Builds only scale-invariant features (ratios,
oscillators, returns) and sets the prediction target to percentage return.

**Why scale-invariant features matter:**
Raw price columns (Open, High, Low, Close) change distribution over time. A model
trained when AAPL was $150 would make bad predictions when AAPL is $250 because the
input scale shifted. Scale-invariant features like RSI, Price/SMA ratios, and
percentage returns maintain consistent distributions regardless of price level.

**Target Variable:**
```
Target = (Close[t+1] - Close[t]) / Close[t]
```
This is the next-day percentage return. A value of 0.01 means +1%, -0.02 means -2%.

**27 Candidate Features** (before correlation filter):

| Category | Features | Description |
|----------|----------|-------------|
| Momentum Oscillators | RSI_14 | Relative Strength Index (0-100) |
| | Stoch_K, Stoch_D | Stochastic Oscillator K and D lines (0-100) |
| | Williams_R | Williams %R (-100 to 0) |
| | CCI_20 | Commodity Channel Index (20-period) |
| | ROC_10 | Rate of Change over 10 days (%) |
| Trend Ratios | Price_to_SMA20 | Current price / 20-day SMA |
| | Price_to_SMA50 | Current price / 50-day SMA |
| | Price_to_SMA200 | Current price / 200-day SMA |
| | SMA20_to_SMA50 | 20-day SMA / 50-day SMA |
| MACD (normalized) | MACD_Pct | MACD line / price × 100 |
| | MACD_Hist_Pct | MACD histogram / price × 100 |
| Bollinger Bands | BB_Width | (Upper - Lower) / Middle |
| | BB_Pct | (Price - Lower) / (Upper - Lower) |
| Volatility | ATR_Pct | ATR(14) / price |
| | Volatility_20 | 20-day standard deviation of daily returns |
| Volume | Volume_Ratio | Current volume / 20-day average volume |
| | Volume_Change | Day-over-day % change in volume |
| Returns (lagged) | Daily_Return | Today's % return |
| | Return_Lag_1 | Yesterday's % return |
| | Return_Lag_2 | 2 days ago % return |
| | Return_Lag_3 | 3 days ago % return |
| | Return_Lag_5 | 5 days ago % return |
| | Return_5d | 5-day cumulative return |
| | Return_20d | 20-day cumulative return |
| Price Action | High_Low_Range | (High - Low) / Close |
| | Close_Open_Range | (Close - Open) / Open |

**Correlation Filter:**
After building all 27 features, pairs with Pearson correlation > 0.95 are identified
and one feature from each pair is dropped. Typically removes 1-2 features (e.g.,
Williams_R is ~99% correlated with Stoch_K), leaving approximately 25 features.

**Train/Test Split:**
80/20 temporal split — the first 80% of days are training, the last 20% are testing.
This preserves time ordering and prevents future data from leaking into training.

---

### 5. ModelTrainer (model_trainer.py — 235 lines)

Trains machine learning models using time-series cross-validation and selects the
best by directional accuracy.

**Models Trained:**

| Model | Type | Key Hyperparameters |
|-------|------|---------------------|
| Ridge | Regularized Linear | alpha=1.0 |
| Random Forest | Tree Ensemble | 300 trees, depth 10, min_leaf 5 |
| XGBoost | Gradient Boosting | 300 rounds, depth 4, lr 0.03, L1=0.1, L2=1.0 |
| Gradient Boosting | Gradient Boosting | 200 rounds, depth 4, lr 0.03 |
| Ensemble | Weighted Average | Top 3 models, weighted by CV directional accuracy |

**Time-Series Cross-Validation (5-Fold Expanding Window):**
```
Fold 1: [TRAIN      |VAL ]                           
Fold 2: [TRAIN           |VAL ]                      
Fold 3: [TRAIN                |VAL ]                  
Fold 4: [TRAIN                     |VAL ]             
Fold 5: [TRAIN                          |VAL ]        
```
Each fold expands the training window. The validation window stays fixed size.
This mimics real-world conditions where you always train on all available past data
and predict the future.

**Model Selection:**
Models are ranked by **directional accuracy** (% of days where predicted direction
matches actual direction). This is the metric that matters for trading — a model
with 55% directional accuracy and high RMSE is more profitable than a model with
low RMSE but 50% directional accuracy.

**Feature Scaling:**
All features are standardized using `StandardScaler` (zero mean, unit variance)
before training. The same scaler is applied to test data and live predictions.

**Ensemble Construction:**
The top 3 models (by CV directional accuracy) are combined into a weighted ensemble.
Weights are proportional to each model's CV directional accuracy. This typically
outperforms any single model.

**Metrics Computed:**
- RMSE (Root Mean Squared Error) — in percentage return units
- MAE (Mean Absolute Error) — in percentage return units
- R² (Coefficient of Determination) — typically low for daily returns (this is normal)
- Directional Accuracy — % of correct direction predictions (>50% means positive edge)
- CV Directional Accuracy — average directional accuracy across 5 CV folds

---

### 6. BacktestEngine (backtest_engine.py — 153 lines)

Simulates actual trading on held-out historical data to prove whether the model
generates real profit.

**How the backtest works:**
For each day in the test period (typically ~150 trading days):
1. Model predicts tomorrow's percentage return
2. If predicted > 0 → go LONG (buy today, sell tomorrow)
3. If predicted < 0 → go SHORT (sell today, buy tomorrow)
4. Record actual P&L for that trade

**Metrics Calculated:**

| Metric | Formula | What It Means |
|--------|---------|---------------|
| Win Rate | correct_trades / total_trades | % of profitable trades |
| Profit Factor | gross_wins / gross_losses | >1.0 means net profitable |
| Sharpe Ratio | mean(daily_return) / std(daily_return) × √252 | Risk-adjusted return (annualized) |
| Max Drawdown | max(peak - trough) in cumulative returns | Worst losing streak |
| Edge Per Trade | mean(trade_returns) | Average profit per trade |
| Total Return | sum(all daily P&L) | Cumulative profit |
| Avg Win | mean(positive trade returns) | How much you make when right |
| Avg Loss | mean(negative trade returns) | How much you lose when wrong |

**Interpretation Guide:**
- Win Rate > 55%: Good directional edge
- Profit Factor > 1.2: Consistently profitable
- Sharpe > 1.0: Strong risk-adjusted returns
- Sharpe > 2.0: Excellent (hedge fund quality)
- Win Rate ~50%, Sharpe ~0: No edge, random noise

**Equity Curve:**
An ASCII chart showing cumulative P&L over the test period. Upward slope = profitable,
downward slope = losing money.

---

### 7. ProphetAI (prophet_ai.py — 263 lines)

The prediction synthesis engine. Takes the model's raw prediction and all other
agent outputs, and produces a final calibrated verdict.

**Prediction Process:**
1. Model predicts a raw percentage return (e.g., +0.0077 = +0.77%)
2. Small sentiment nudge applied (max ±0.2%): `nudge = sentiment_score × 0.002`
3. Adjusted return converted to price: `predicted_price = current_price × (1 + adjusted_return)`
4. 5-day trend assessed from SMA crossovers, RSI, MACD, recent returns
5. Strength classified as Strong/Moderate/Mild relative to volatility
6. Confidence and grade calculated

**Confidence Calculation (0-95%):**

| Component | Max Points | Based On |
|-----------|-----------|----------|
| Backtest Win Rate | 35 | (win_rate - 0.45) × 200 |
| Backtest Sharpe | 15 | sharpe × 5 |
| Backtest Profit Factor | 10 | (PF - 1.0) × 10 |
| Sentiment Confidence | 10 | sentiment_confidence / 10 |
| Pattern Score | 10 | abs(pattern_score) × 10 |
| Base | 20 | Always added |

**Grading System (A+ to F):**

| Grade | Score | Label | Meaning |
|-------|-------|-------|---------|
| A+ | 85+ | STRONG BUY | Strong statistical edge with multi-signal confirmation |
| A | 75+ | BUY | Solid edge across model, sentiment, and technicals |
| B+ | 65+ | BUY WITH CONFIDENCE | Good directional edge with supporting signals |
| B | 55+ | MODERATE BUY | Positive edge but some conflicting signals |
| C+ | 45+ | HOLD / CAUTIOUS BUY | Marginal edge — trade with tight risk management |
| C | 35+ | HOLD | No clear edge — wait for better setup |
| D | 25+ | WEAK — CONSIDER EXIT | Negative signals dominate — reduce exposure |
| F | 0+ | AVOID / SELL | Strong negative signals — stay out |

**Grade Points Breakdown (0-100):**

| Component | Max Points | Logic |
|-----------|-----------|-------|
| Model Confidence | 25 | confidence × 0.3 |
| Backtest Quality | 25 | Win rate bonus (0-15) + Sharpe bonus (0-10) |
| Sentiment Alignment | 15 | Full points if sentiment agrees with direction |
| Pattern Alignment | 15 | Full points if patterns agree with direction |
| Risk-Reward | 10 | 10 if R:R ≥ 2.0, 7 if ≥ 1.5, 3 if ≥ 1.0 |
| Multi-Signal Agreement | 10 | Bonus when all signals point same direction |

---

### 8. SentimentAnalyst (sentiment_analyst.py — 227 lines)

Analyzes news sentiment for stocks using VADER augmented with a custom financial lexicon.

**How it works:**
1. Fetches news headlines from `yfinance.Ticker.news` API
2. Scores each headline using VADER sentiment analyzer
3. Custom financial lexicon adds domain-specific scoring

**Financial Lexicon (60+ terms):**

| Category | Terms | Score |
|----------|-------|-------|
| Strong Positive | surge, soar, breakout, dividend | +2.0 to +2.5 |
| Moderate Positive | beat, upgrade, bullish, rally, growth | +1.5 to +2.0 |
| Mild Positive | buy, positive, gain, profit, expand | +1.0 to +1.5 |
| Mild Negative | sell, negative, loss, decline, weak | -1.0 to -1.5 |
| Moderate Negative | miss, downgrade, bearish, plunge, default | -1.5 to -2.0 |
| Strong Negative | crash, bankruptcy, fraud, scandal, collapse | -2.5 to -3.0 |

**Scoring:**
- Overall score: average compound score across all articles (-1.0 to +1.0)
- Label: Bullish (score > 0.15), Bearish (score < -0.15), Neutral (otherwise)
- Confidence: `min(90, abs(score) × 80 + article_count × 1.5)`

**Quick Scan Mode:**
For batch scanning, uses `ThreadPoolExecutor` to analyze up to 8 tickers in parallel,
scoring only the title of each article for speed.

**Full Analysis Mode:**
Analyzes all available articles for a single ticker, returns top 5 most impactful
headlines with individual sentiment scores.

---

### 9. PatternDetector (pattern_detector.py — 263 lines)

Scans historical price data for technical chart patterns and trading signals.

**Patterns Detected:**

| Pattern | Signal | Detection Logic |
|---------|--------|-----------------|
| Golden Cross | Bullish (High) | SMA(50) crosses above SMA(200) in last 5 days |
| Death Cross | Bearish (High) | SMA(50) crosses below SMA(200) in last 5 days |
| Bullish Alignment | Bullish (Medium) | Price > SMA(20) > SMA(50) > SMA(200) |
| Bearish Alignment | Bearish (Medium) | Price < SMA(20) < SMA(50) < SMA(200) |
| Above SMA(200) | Bullish (Low) | Price is above 200-day moving average |
| Below SMA(200) | Bearish (Low) | Price is below 200-day moving average |
| RSI Oversold | Bullish (Medium) | RSI(14) < 30 |
| RSI Overbought | Bearish (Medium) | RSI(14) > 70 |
| MACD Bull Cross | Bullish (Medium) | MACD crosses above signal line |
| MACD Bear Cross | Bearish (Medium) | MACD crosses below signal line |
| Bollinger Squeeze | Neutral (Low) | BB width at 20-day low (volatility contraction) |
| Above Upper BB | Bearish (Low) | Price above upper Bollinger Band |
| Below Lower BB | Bullish (Low) | Price below lower Bollinger Band |
| Volume Spike | Neutral (Medium) | Volume > 2× 20-day average |
| Low Volume | Neutral (Low) | Volume < 0.5× 20-day average |
| Winning Streak | Bullish (Medium) | 5+ consecutive positive-close days |
| Losing Streak | Bearish (Medium) | 5+ consecutive negative-close days |

**Pattern Summarization:**
Strength weights: High = 3, Medium = 2, Low = 1.
Each pattern's weighted score is summed and normalized.
Overall: Bullish (score > 0.2), Bearish (score < -0.2), Neutral (otherwise).

---

### 10. RiskManager (risk_manager.py — 160 lines)

Calculates risk metrics and trading levels.

**Metrics Calculated:**

| Metric | How It's Calculated |
|--------|---------------------|
| Support | Mean of top 5 swing lows below current price (last 60 days) |
| Resistance | Mean of bottom 5 swing highs above current price (last 60 days) |
| Stop Loss | max(support, current_price - 2 × ATR) |
| Take Profit | min(resistance × 1.02, current_price + 3 × ATR) |
| Risk-Reward Ratio | (take_profit - current) / (current - stop_loss) |
| ATR(14) | 14-day Average True Range |
| Annual Volatility | std(daily_returns) × √252 × 100 |
| Max Drawdown | Largest peak-to-trough decline over 3 years |
| Sharpe Ratio | (avg_annual_return - 4.0%) / annual_volatility |

**Risk Classification (score-based):**

| Factor | Condition | Score |
|--------|-----------|-------|
| Volatility | > 45% annual | +3 |
| Volatility | > 30% annual | +2 |
| Volatility | > 20% annual | +1 |
| Max Drawdown | > 40% | +3 |
| Max Drawdown | > 25% | +2 |
| Max Drawdown | > 15% | +1 |
| ATR Ratio | > 4% of price | +2 |
| ATR Ratio | > 2.5% of price | +1 |

| Total Score | Risk Level |
|-------------|------------|
| ≥ 6 | Very High |
| ≥ 4 | High |
| ≥ 2 | Medium |
| < 2 | Low |

---

### 11. AIAnalyst (ai_analyst.py — 227 lines)

Optional LLM-powered natural language analysis. The system works fully without it.

**Capabilities:**
- `market_overview()` — Natural language summary of market conditions
- `explain_prediction()` — Hedge-fund-style briefing on a stock prediction
- `pick_best_stock()` — AI recommendation from candidate stocks

**Supported Providers:**

| Provider | Model | Cost | Setup |
|----------|-------|------|-------|
| Ollama | llama3.1 (local) | Free | `ollama serve` |
| Groq | llama-3.3-70b-versatile | Free tier | Set `GROQ_API_KEY` |
| OpenAI | gpt-4o-mini | Paid | Set `OPENAI_API_KEY` |

**System Prompt:**
The AI is instructed to act as a "senior quantitative analyst at a top hedge fund"
with a concise, data-driven, balanced style. Always mentions risk and frames output
as analysis, not financial advice.

**Graceful Degradation:**
If no provider is configured, the `available` property returns `False` and all
methods return `None`. The orchestrator checks this before calling any AI methods.

---

## Global Market Coverage

| Market | Exchange | Currency | Tickers | Example Stocks |
|--------|----------|----------|---------|----------------|
| US | NYSE / NASDAQ | USD ($) | ~50 | AAPL, MSFT, GOOGL, TSLA, NVDA |
| India | NSE | INR (₹) | ~43 | RELIANCE, TCS, HDFCBANK, INFY, ITC |
| Europe | LSE / XETRA / Euronext | GBP (£) / EUR (€) | ~24 | AZN, SAP, ASML, NESN, MC |
| Asia-Pacific | TSE / HKEX / ASX / KRX | JPY (¥) / HKD / AUD | ~22 | Toyota, Sony, Tencent, BHP, Samsung |

**Total: 139+ stocks across 4 regions and 8+ exchanges**

---

## Terminal UI & Colors

The report uses ANSI escape codes for professional color-coded output:

| Color | Usage |
|-------|-------|
| Green | Bullish signals, positive numbers, wins, support levels |
| Red | Bearish signals, negative numbers, losses, resistance levels |
| Yellow | Warnings, neutral signals, marginal metrics |
| Cyan | Headers, section titles, system info |
| Magenta | Sentiment and pattern sections |
| Bold | Important values, stock names, grades |
| Dim | Secondary information, timestamps, disclaimers |

**Special Characters:**
- ▲ (up arrow) — Bullish indicator
- ▼ (down arrow) — Bearish indicator
- ★ — Best model / recommended stock
- █░ — Bar charts for confidence and feature importance
- ═ ─ — Section separators
- ✓ ✗ — Validation success/failure

**Disable Colors:**
Set the `NO_COLOR` environment variable to disable all ANSI codes:
```bash
set NO_COLOR=1
python main.py
```

---

## File Structure

```
New 1/
├── main.py ........................ Entry point (54 lines)
├── requirements.txt ............... 7 dependencies
├── README.md ...................... This file
├── prediction_system.log .......... Generated at runtime (DEBUG level)
│
└── agents/
    ├── __init__.py ................ Package init — exports 11 agents (26 lines)
    ├── alpha_orchestrator.py ...... Team Manager + terminal UI (689 lines)
    ├── global_scanner.py .......... Market scanner — 139+ tickers (406 lines)
    ├── data_miner.py .............. Historical data fetcher (127 lines)
    ├── feature_smith.py ........... 25 scale-invariant features (203 lines)
    ├── model_trainer.py ........... 5-fold time-series CV (235 lines)
    ├── backtest_engine.py ......... Walk-forward backtester (153 lines)
    ├── prophet_ai.py .............. Calibrated prediction engine (263 lines)
    ├── sentiment_analyst.py ....... VADER + financial lexicon (227 lines)
    ├── pattern_detector.py ........ 10+ chart patterns (263 lines)
    ├── risk_manager.py ............ Risk assessment (160 lines)
    └── ai_analyst.py .............. Optional LLM integration (227 lines)

Total: ~3,200+ lines of Python across 13 files
```

---

## Technical Design Decisions

### Why predict % return instead of absolute price?
A model trained when a stock was $100 would predict values near $100. When the stock
moves to $200, the model's predictions are anchored to the wrong range. Predicting
% return eliminates this — the model always predicts small numbers like +0.5% or -1.2%,
which are valid regardless of the stock's price level.

### Why select models by directional accuracy, not RMSE?
A model with RMSE of 1.0% that predicts direction correctly 55% of the time is
more profitable than a model with RMSE of 0.8% that only gets direction right 50%
of the time. In trading, you profit from correct direction, not from precise magnitude.

### Why time-series CV instead of random k-fold?
Random k-fold would allow future data points into the training set, creating an
unrealistically optimistic evaluation. Time-series CV (expanding window) ensures
the model is always trained on past data and tested on future data, exactly like
real-world trading.

### Why scale-invariant features?
Raw price columns (Open, High, Low, Close) change distribution over time as the
stock price moves. RSI is always 0-100, Price/SMA20 is always near 1.0, and
Daily_Return is always a small percentage — regardless of whether the stock costs
$10 or $1000.

### Why is R² low (often negative)?
This is normal and expected. Daily stock returns are mostly random noise with a
tiny signal. An R² of 0.02 for daily return prediction is actually impressive.
What matters is directional accuracy > 50%.

### Why use VADER instead of FinBERT for sentiment?
VADER is lightweight, requires no GPU, and runs instantly. With the custom 60+ term
financial lexicon, it performs well enough for headline-level sentiment. FinBERT would
be more accurate but requires a large model download and GPU resources, making it
impractical for a chat-based tool.

### Why is the ensemble weighted by CV directional accuracy?
Models that predicted direction more accurately in cross-validation deserve more
influence in the ensemble. This outperforms simple averaging, especially when one
model significantly outperforms others on directional prediction.

---

## Limitations & Disclaimer

**Known Limitations:**
- Daily returns are inherently noisy; even 55-60% directional accuracy is a strong edge
- Sentiment analysis is headline-level only (no full article text)
- Historical patterns may not predict future performance
- The ticker lists are hardcoded; new IPOs or delistings require manual updates
- yfinance data may have gaps or delays
- No real-time data — analysis is based on end-of-day prices
- Single-timeframe only (daily bars) — no intraday or weekly features
- No fundamental analysis (P/E, earnings, revenue)

**Disclaimer:**
This system is for **educational and research purposes only**. It is NOT financial
advice. Past performance does not guarantee future results. The predictions,
grades, and recommendations are generated by statistical models that can and will
be wrong. Always do your own research before making any investment decisions.
Trade at your own risk.
