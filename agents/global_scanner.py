"""
GlobalScanner Agent
Role: Scan stocks across worldwide markets to identify top gainers.
Covers US (NYSE/NASDAQ), India (NSE), Europe (LSE/XETRA/Euronext), Asia-Pacific (TSE/HKEX/ASX).
Returns structured data only — no analysis, no predictions.
"""

import logging
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class GlobalScanner:
    """Scans global stock markets and identifies top performing stocks."""

    MARKETS = {
        "US": {
            "currency": "USD",
            "exchange": "NYSE/NASDAQ",
            "tickers": [
                "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA", "JPM",
                "V", "JNJ", "WMT", "PG", "MA", "UNH", "HD", "DIS", "BAC", "XOM",
                "PFE", "KO", "PEP", "CSCO", "INTC", "NFLX", "ADBE", "CRM", "AMD",
                "QCOM", "TXN", "AVGO", "COST", "MRK", "LLY", "ORCL", "NKE", "MCD",
                "GS", "PYPL", "PANW", "CRWD", "PLTR", "UBER", "ABNB", "COIN",
                "MSTR", "HOOD", "SOFI", "SNAP", "ROKU", "DASH",
            ],
        },
        "India": {
            "currency": "INR",
            "exchange": "NSE",
            "tickers": [
                "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
                "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "BAJFINANCE.NS",
                "KOTAKBANK.NS", "LT.NS", "HCLTECH.NS", "AXISBANK.NS", "ASIANPAINT.NS",
                "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "WIPRO.NS", "ONGC.NS",
                "NTPC.NS", "POWERGRID.NS", "JSWSTEEL.NS",
                "TATASTEEL.NS", "COALINDIA.NS", "NESTLEIND.NS", "CIPLA.NS",
                "DRREDDY.NS", "APOLLOHOSP.NS", "DIVISLAB.NS", "BPCL.NS",
                "TATACONSUM.NS", "TECHM.NS", "ADANIENT.NS", "ADANIPORTS.NS",
                "BAJAJ-AUTO.NS", "EICHERMOT.NS", "HEROMOTOCO.NS", "BRITANNIA.NS",
                "M&M.NS", "INDUSINDBK.NS", "SBILIFE.NS", "HDFCLIFE.NS",
            ],
        },
        "Europe": {
            "currency": "Multi",
            "exchange": "LSE/XETRA/Euronext",
            "tickers": [
                "AZN.L", "SHEL.L", "HSBA.L", "BP.L", "GSK.L", "ULVR.L",
                "RIO.L", "DGE.L", "LLOY.L", "BARC.L", "VOD.L",
                "SAP.DE", "SIE.DE", "ALV.DE", "BAS.DE", "BMW.DE",
                "MBG.DE", "ADS.DE", "DTE.DE",
                "MC.PA", "OR.PA", "SAN.PA", "AI.PA", "BN.PA",
            ],
        },
        "Asia-Pacific": {
            "currency": "Multi",
            "exchange": "TSE/HKEX/ASX",
            "tickers": [
                "7203.T", "6758.T", "9984.T", "6861.T", "8306.T",
                "9432.T", "4502.T", "8035.T", "6902.T",
                "0700.HK", "9988.HK", "0005.HK", "1299.HK", "2318.HK",
                "0388.HK", "3690.HK",
                "BHP.AX", "CBA.AX", "CSL.AX", "NAB.AX", "WBC.AX", "FMG.AX",
            ],
        },
    }

    COMPANY_NAMES = {
        # US
        "AAPL": "Apple Inc.", "MSFT": "Microsoft Corporation",
        "GOOGL": "Alphabet Inc.", "AMZN": "Amazon.com Inc.",
        "META": "Meta Platforms Inc.", "TSLA": "Tesla Inc.",
        "NVDA": "NVIDIA Corporation", "JPM": "JPMorgan Chase & Co.",
        "V": "Visa Inc.", "JNJ": "Johnson & Johnson",
        "WMT": "Walmart Inc.", "PG": "Procter & Gamble Co.",
        "MA": "Mastercard Inc.", "UNH": "UnitedHealth Group Inc.",
        "HD": "The Home Depot Inc.", "DIS": "The Walt Disney Company",
        "BAC": "Bank of America Corp.", "XOM": "Exxon Mobil Corporation",
        "PFE": "Pfizer Inc.", "KO": "The Coca-Cola Company",
        "PEP": "PepsiCo Inc.", "CSCO": "Cisco Systems Inc.",
        "INTC": "Intel Corporation", "NFLX": "Netflix Inc.",
        "ADBE": "Adobe Inc.", "CRM": "Salesforce Inc.",
        "AMD": "Advanced Micro Devices", "QCOM": "Qualcomm Inc.",
        "TXN": "Texas Instruments Inc.", "AVGO": "Broadcom Inc.",
        "COST": "Costco Wholesale Corp.", "MRK": "Merck & Co. Inc.",
        "LLY": "Eli Lilly and Company", "ORCL": "Oracle Corporation",
        "NKE": "NIKE Inc.", "MCD": "McDonald's Corporation",
        "GS": "Goldman Sachs Group Inc.", "PYPL": "PayPal Holdings Inc.",
        "PANW": "Palo Alto Networks Inc.", "CRWD": "CrowdStrike Holdings",
        "PLTR": "Palantir Technologies", "UBER": "Uber Technologies Inc.",
        "ABNB": "Airbnb Inc.", "COIN": "Coinbase Global Inc.",
        "MSTR": "Strategy (MicroStrategy)", "HOOD": "Robinhood Markets Inc.",
        "SOFI": "SoFi Technologies Inc.", "SNAP": "Snap Inc.",
        "ROKU": "Roku Inc.", "DASH": "DoorDash Inc.",
        # India (NSE)
        "RELIANCE.NS": "Reliance Industries", "TCS.NS": "Tata Consultancy",
        "HDFCBANK.NS": "HDFC Bank Ltd.", "INFY.NS": "Infosys Ltd.",
        "ICICIBANK.NS": "ICICI Bank Ltd.", "HINDUNILVR.NS": "Hindustan Unilever",
        "ITC.NS": "ITC Ltd.", "SBIN.NS": "State Bank of India",
        "BHARTIARTL.NS": "Bharti Airtel Ltd.", "BAJFINANCE.NS": "Bajaj Finance Ltd.",
        "KOTAKBANK.NS": "Kotak Mahindra Bank", "LT.NS": "Larsen & Toubro",
        "HCLTECH.NS": "HCL Technologies", "AXISBANK.NS": "Axis Bank Ltd.",
        "ASIANPAINT.NS": "Asian Paints Ltd.", "MARUTI.NS": "Maruti Suzuki India",
        "SUNPHARMA.NS": "Sun Pharmaceutical", "TITAN.NS": "Titan Company Ltd.",
        "WIPRO.NS": "Wipro Ltd.", "ONGC.NS": "Oil & Natural Gas Corp.",
        "NTPC.NS": "NTPC Ltd.", "POWERGRID.NS": "Power Grid Corp.",
        "JSWSTEEL.NS": "JSW Steel Ltd.", "TATAMOTORS.NS": "Tata Motors Ltd.",
        "TATASTEEL.NS": "Tata Steel Ltd.", "COALINDIA.NS": "Coal India Ltd.",
        "NESTLEIND.NS": "Nestle India Ltd.", "CIPLA.NS": "Cipla Ltd.",
        "DRREDDY.NS": "Dr. Reddy's Labs", "APOLLOHOSP.NS": "Apollo Hospitals",
        "DIVISLAB.NS": "Divi's Laboratories", "BPCL.NS": "Bharat Petroleum",
        "TATACONSUM.NS": "Tata Consumer Products", "TECHM.NS": "Tech Mahindra",
        "ADANIENT.NS": "Adani Enterprises", "ADANIPORTS.NS": "Adani Ports & SEZ",
        "BAJAJ-AUTO.NS": "Bajaj Auto Ltd.", "EICHERMOT.NS": "Eicher Motors",
        "HEROMOTOCO.NS": "Hero MotoCorp", "BRITANNIA.NS": "Britannia Industries",
        "M&M.NS": "Mahindra & Mahindra", "INDUSINDBK.NS": "IndusInd Bank",
        "SBILIFE.NS": "SBI Life Insurance", "HDFCLIFE.NS": "HDFC Life Insurance",
        # Europe
        "AZN.L": "AstraZeneca plc", "SHEL.L": "Shell plc",
        "HSBA.L": "HSBC Holdings plc", "BP.L": "BP plc",
        "GSK.L": "GSK plc", "ULVR.L": "Unilever plc",
        "RIO.L": "Rio Tinto plc", "DGE.L": "Diageo plc",
        "LLOY.L": "Lloyds Banking Group", "BARC.L": "Barclays plc",
        "VOD.L": "Vodafone Group plc",
        "SAP.DE": "SAP SE", "SIE.DE": "Siemens AG",
        "ALV.DE": "Allianz SE", "BAS.DE": "BASF SE",
        "BMW.DE": "BMW AG", "MBG.DE": "Mercedes-Benz Group",
        "ADS.DE": "adidas AG", "DTE.DE": "Deutsche Telekom AG",
        "MC.PA": "LVMH", "OR.PA": "L'Oreal SA",
        "SAN.PA": "Sanofi SA", "AI.PA": "Air Liquide SA",
        "BN.PA": "Danone SA",
        # Asia-Pacific
        "7203.T": "Toyota Motor Corp.", "6758.T": "Sony Group Corp.",
        "9984.T": "SoftBank Group Corp.", "6861.T": "Keyence Corp.",
        "8306.T": "Mitsubishi UFJ Financial", "9432.T": "NTT Corp.",
        "4502.T": "Takeda Pharmaceutical", "8035.T": "Tokyo Electron",
        "6902.T": "DENSO Corporation",
        "0700.HK": "Tencent Holdings", "9988.HK": "Alibaba Group",
        "0005.HK": "HSBC Holdings (HK)", "1299.HK": "AIA Group Ltd.",
        "2318.HK": "Ping An Insurance", "0388.HK": "HKEX Ltd.",
        "3690.HK": "Meituan",
        "BHP.AX": "BHP Group Ltd.", "CBA.AX": "Commonwealth Bank",
        "CSL.AX": "CSL Ltd.", "NAB.AX": "National Australia Bank",
        "WBC.AX": "Westpac Banking Corp.", "FMG.AX": "Fortescue Metals",
    }

    CURRENCY_SYMBOLS = {
        "USD": "$", "INR": "Rs.", "EUR": "EUR", "GBP": "GBP",
        "JPY": "JPY", "HKD": "HK$", "AUD": "A$", "Multi": "",
    }

    def scan_top_gainers(
        self,
        markets: list[str] | None = None,
        top_n: int = 15,
    ) -> pd.DataFrame:
        """
        Scan specified markets (or all) and return the top N gainers globally.

        Returns:
            DataFrame with: Ticker, Company, Market, Currency, Price, Change_Pct
        """
        target_markets = markets or list(self.MARKETS.keys())
        all_results = []
        market_stats = {}

        for market_name in target_markets:
            if market_name not in self.MARKETS:
                logger.warning("Unknown market: %s — skipping", market_name)
                continue

            market_info = self.MARKETS[market_name]
            tickers = market_info["tickers"]
            logger.info("GlobalScanner: Scanning %s (%d tickers)...", market_name, len(tickers))

            results = self._scan_market_batch(
                tickers, market_name, market_info["currency"],
            )
            market_stats[market_name] = len(results)
            all_results.extend(results)

        if not all_results:
            raise ValueError("No data returned from any market — markets may be closed")

        total = sum(market_stats.values())
        logger.info(
            "GlobalScanner: Scanned %d stocks across %d markets",
            total, len(market_stats),
        )

        df = pd.DataFrame(all_results)
        df = df.sort_values("Change_Pct", ascending=False).head(top_n).reset_index(drop=True)
        df.index = df.index + 1
        return df

    def scan_full_market(self, market_name: str) -> tuple[pd.DataFrame, dict]:
        """
        Scan ALL stocks in a single market and return complete results + health.

        Returns:
            (DataFrame of all stocks sorted by Change_Pct, market_health dict)
        """
        if market_name not in self.MARKETS:
            raise ValueError(f"Unknown market: {market_name}")

        market_info = self.MARKETS[market_name]
        tickers = market_info["tickers"]
        logger.info("GlobalScanner: Full scan of %s (%d tickers)...", market_name, len(tickers))

        results = self._scan_market_batch(tickers, market_name, market_info["currency"])

        if not results:
            raise ValueError(f"No data returned for {market_name} — market may be closed")

        health = self.get_market_health(results)

        df = pd.DataFrame(results)
        df = df.sort_values("Change_Pct", ascending=False).reset_index(drop=True)
        df.index = df.index + 1

        logger.info(
            "GlobalScanner: %s full scan — %d stocks | %s | Avg %+.2f%%",
            market_name, len(df), health["status"], health["avg_change"],
        )
        return df, health

    def get_market_health(self, scan_results: list[dict] | None = None) -> dict:
        """Compute overall market health from scan results."""
        if scan_results is None:
            return {"status": "Unknown", "avg_change": 0}

        if not scan_results:
            return {"status": "No Data", "avg_change": 0}

        changes = [r["Change_Pct"] for r in scan_results]
        avg = sum(changes) / len(changes)
        positive = sum(1 for c in changes if c > 0)
        negative = len(changes) - positive
        breadth = positive / len(changes)

        if avg > 1.0 and breadth > 0.7:
            status = "Strong Rally"
        elif avg > 0.3 and breadth > 0.55:
            status = "Moderately Bullish"
        elif avg < -1.0 and breadth < 0.3:
            status = "Sharp Decline"
        elif avg < -0.3 and breadth < 0.45:
            status = "Moderately Bearish"
        else:
            status = "Mixed / Neutral"

        return {
            "status": status,
            "avg_change": round(avg, 2),
            "advancing": positive,
            "declining": negative,
            "breadth": round(breadth * 100, 1),
        }

    def _scan_market_batch(
        self,
        tickers: list[str],
        market_name: str,
        currency: str,
    ) -> list[dict]:
        """Download and process a batch of tickers for one market."""
        try:
            tickers_str = " ".join(tickers)
            data = yf.download(
                tickers_str, period="5d", progress=False,
                threads=True, auto_adjust=True,
            )

            if data.empty:
                logger.warning("No data for %s market", market_name)
                return []

            is_single = len(tickers) == 1
            results = []

            for ticker in tickers:
                try:
                    if is_single:
                        closes = data["Close"].dropna()
                    else:
                        closes = data["Close"][ticker].dropna()

                    if len(closes) < 2:
                        continue

                    prev_close = float(closes.iloc[-2])
                    curr_close = float(closes.iloc[-1])
                    if prev_close <= 0:
                        continue

                    pct_change = ((curr_close - prev_close) / prev_close) * 100
                    company = self.COMPANY_NAMES.get(ticker, ticker.split(".")[0])

                    vol_label = ""
                    try:
                        vols = data["Volume"][ticker].dropna() if not is_single else data["Volume"].dropna()
                        if len(vols) >= 2:
                            curr_vol = float(vols.iloc[-1])
                            avg_vol = float(vols.iloc[:-1].mean())
                            vr = curr_vol / avg_vol if avg_vol > 0 else 1.0
                            vol_label = "High" if vr > 1.5 else ("Low" if vr < 0.7 else "Avg")
                    except Exception:
                        vol_label = ""

                    results.append({
                        "Ticker": ticker,
                        "Company": company,
                        "Market": market_name,
                        "Currency": currency,
                        "Price": round(curr_close, 2),
                        "Change_Pct": round(pct_change, 2),
                        "Volume": vol_label,
                    })
                except (KeyError, IndexError, TypeError):
                    continue

            logger.info("GlobalScanner: %s — %d/%d tickers processed", market_name, len(results), len(tickers))
            return results

        except Exception as e:
            logger.error("GlobalScanner: %s scan failed: %s", market_name, e)
            return []

    def validate_ticker(self, ticker: str) -> Optional[dict]:
        """Validate any ticker globally and return its info."""
        ticker = ticker.upper().strip()
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="5d")
            if hist.empty or len(hist) < 2:
                return None

            curr_close = float(hist["Close"].iloc[-1])
            prev_close = float(hist["Close"].iloc[-2])
            pct_change = ((curr_close - prev_close) / prev_close) * 100

            company = self.COMPANY_NAMES.get(ticker, None)
            currency = "USD"
            if company is None:
                info = stock.info
                company = info.get("longName", info.get("shortName", ticker))
                currency = info.get("currency", self._detect_currency(ticker))
            else:
                currency = self._detect_currency(ticker)

            return {
                "Ticker": ticker,
                "Company": company,
                "Market": self._detect_market(ticker),
                "Currency": currency,
                "Price": round(curr_close, 2),
                "Change_Pct": round(pct_change, 2),
            }
        except Exception as e:
            logger.debug("Ticker validation failed for %s: %s", ticker, e)
            return None

    @staticmethod
    def _detect_market(ticker: str) -> str:
        suffix_map = {
            ".NS": "India", ".BO": "India",
            ".L": "Europe", ".DE": "Europe", ".PA": "Europe",
            ".T": "Asia-Pacific", ".HK": "Asia-Pacific", ".AX": "Asia-Pacific",
            ".TO": "Canada",
        }
        for suffix, market in suffix_map.items():
            if ticker.endswith(suffix):
                return market
        return "US"

    @staticmethod
    def _detect_currency(ticker: str) -> str:
        suffix_map = {
            ".NS": "INR", ".BO": "INR",
            ".L": "GBP", ".DE": "EUR", ".PA": "EUR",
            ".T": "JPY", ".HK": "HKD", ".AX": "AUD",
            ".TO": "CAD",
        }
        for suffix, curr in suffix_map.items():
            if ticker.endswith(suffix):
                return curr
        return "USD"

    def format_price(self, price: float, currency: str) -> str:
        symbol = self.CURRENCY_SYMBOLS.get(currency, currency + " ")
        if symbol and not symbol.endswith(" "):
            symbol += " "
        return f"{symbol}{price:,.2f}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scanner = GlobalScanner()
    gainers = scanner.scan_top_gainers(top_n=10)
    print(gainers.to_string())
