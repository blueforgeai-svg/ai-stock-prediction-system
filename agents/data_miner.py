"""
DataMiner Agent
Role: Fetch historical OHLCV data, clean it, and validate integrity.
Returns a clean pandas DataFrame ready for feature engineering.
"""

import logging
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class DataMiner:
    """Fetches and cleans historical stock data."""

    MIN_YEARS = 3
    REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

    def fetch_historical_data(self, ticker: str, years: int = 3) -> pd.DataFrame:
        """
        Fetch daily OHLCV data for the given ticker.

        Args:
            ticker: Stock ticker symbol.
            years: Number of years of history to fetch (minimum 3).

        Returns:
            Cleaned pandas DataFrame with DatetimeIndex and OHLCV columns.
        """
        years = max(years, self.MIN_YEARS)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years * 365)

        logger.info(
            "DataMiner: Fetching %d years of data for %s (%s to %s)",
            years, ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"),
        )

        try:
            stock = yf.Ticker(ticker)
            df = stock.history(
                start=start_date.strftime("%Y-%m-%d"),
                end=end_date.strftime("%Y-%m-%d"),
                auto_adjust=True,
            )

            if df.empty:
                raise ValueError(f"No historical data returned for {ticker}")

            df = self._clean_data(df, ticker)
            self._validate_data(df, ticker)

            logger.info(
                "DataMiner: Successfully prepared %d rows of clean data for %s",
                len(df), ticker,
            )
            return df

        except Exception as e:
            logger.error("DataMiner failed for %s: %s", ticker, e)
            raise

    def _clean_data(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Remove nulls, duplicates, and non-trading rows."""
        initial_rows = len(df)

        df = df[self.REQUIRED_COLUMNS].copy()
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        df = df[~df.index.duplicated(keep="last")]
        df = df[df["Volume"] > 0]

        null_count = df.isnull().sum().sum()
        if null_count > 0:
            logger.warning(
                "DataMiner: Found %d null values in %s — forward-filling then dropping remaining",
                null_count, ticker,
            )
            df = df.ffill()
            df = df.dropna()

        removed = initial_rows - len(df)
        if removed > 0:
            logger.info("DataMiner: Removed %d invalid rows from %s", removed, ticker)

        return df

    def _validate_data(self, df: pd.DataFrame, ticker: str) -> None:
        """Validate the cleaned DataFrame for integrity."""
        if df.empty:
            raise ValueError(f"Dataset is empty after cleaning for {ticker}")

        if len(df) < 252:
            logger.warning(
                "DataMiner: Only %d trading days available for %s (expected ~756 for 3 years)",
                len(df), ticker,
            )

        for col in self.REQUIRED_COLUMNS:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
            raise ValueError(f"Negative or zero price values detected in {ticker}")

        if (df["High"] < df["Low"]).any():
            raise ValueError(f"High < Low detected in {ticker} data")

        date_range = (df.index[-1] - df.index[0]).days
        logger.info(
            "DataMiner: Validation passed for %s — %d rows spanning %d calendar days",
            ticker, len(df), date_range,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    miner = DataMiner()
    data = miner.fetch_historical_data("AAPL")
    print(data.tail())
    print(f"\nShape: {data.shape}")
    print(f"Date range: {data.index[0].date()} to {data.index[-1].date()}")
