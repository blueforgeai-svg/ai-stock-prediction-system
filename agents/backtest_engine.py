"""
BacktestEngine Agent (Phase 2 — NEW)
Walk-forward backtest that simulates trading on the test period.
Tracks: win rate, profit/loss, Sharpe ratio, max drawdown, profit factor.
This proves whether the model generates real alpha, not just low RMSE.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Simulates a simple long/flat strategy on historical test data."""

    SIGNAL_THRESHOLD = 0.0
    ANNUAL_TRADING_DAYS = 252

    def run(
        self,
        model,
        scaler,
        X_test,
        y_test,
        feature_names: list[str],
    ) -> dict:
        """
        Walk-forward backtest: for each day in the test set, predict
        tomorrow's % return. Go long if predicted > threshold, flat otherwise.
        """
        logger.info("BacktestEngine: Running walk-forward on %d test days...", len(X_test))

        X_scaled = scaler.transform(X_test)
        y_actual = y_test.values if hasattr(y_test, "values") else np.array(y_test)
        y_pred = model.predict(X_scaled)

        daily_pnl = []
        signals = []
        correct = 0
        total_trades = 0
        wins = []
        losses = []

        for i in range(len(y_actual)):
            pred_ret = y_pred[i]
            actual_ret = y_actual[i]

            if pred_ret > self.SIGNAL_THRESHOLD:
                signal = "LONG"
                pnl = actual_ret
            elif pred_ret < -self.SIGNAL_THRESHOLD:
                signal = "SHORT"
                pnl = -actual_ret
            else:
                signal = "FLAT"
                pnl = 0.0

            daily_pnl.append(pnl)
            signals.append(signal)

            if signal != "FLAT":
                total_trades += 1
                if pnl > 0:
                    correct += 1
                    wins.append(pnl)
                elif pnl < 0:
                    losses.append(pnl)

        pnl_arr = np.array(daily_pnl)
        cum_pnl = np.cumsum(pnl_arr)

        win_rate = correct / total_trades if total_trades > 0 else 0.0
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        gross_wins = float(np.sum(wins)) if wins else 0.0
        gross_losses = float(np.abs(np.sum(losses))) if losses else 0.0
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
        total_return = float(cum_pnl[-1]) if len(cum_pnl) > 0 else 0.0

        trading_pnl = pnl_arr[pnl_arr != 0]
        if len(trading_pnl) > 1 and np.std(trading_pnl) > 0:
            sharpe = float(np.mean(trading_pnl) / np.std(trading_pnl) * np.sqrt(self.ANNUAL_TRADING_DAYS))
        else:
            sharpe = 0.0

        max_dd = self._max_drawdown(cum_pnl)

        dir_acc_all = float(((y_actual > 0) == (y_pred > 0)).mean())

        result = {
            "test_days": len(y_actual),
            "total_trades": total_trades,
            "wins": len(wins),
            "losses": len(losses),
            "flat_days": len(y_actual) - total_trades,
            "win_rate": round(win_rate, 4),
            "avg_win_pct": round(avg_win * 100, 3),
            "avg_loss_pct": round(avg_loss * 100, 3),
            "profit_factor": round(profit_factor, 2),
            "total_return_pct": round(total_return * 100, 2),
            "sharpe_ratio": round(sharpe, 2),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "directional_accuracy": round(dir_acc_all, 4),
            "daily_pnl": [round(x * 100, 4) for x in daily_pnl],
            "cumulative_pnl": [round(x * 100, 4) for x in cum_pnl.tolist()],
            "edge_per_trade": round(float(np.mean(trading_pnl) * 100) if len(trading_pnl) > 0 else 0, 4),
        }

        logger.info(
            "BacktestEngine: %d trades | WinRate=%.1f%% | Sharpe=%.2f | "
            "PF=%.2f | Return=%.2f%% | MaxDD=%.2f%%",
            total_trades, win_rate * 100, sharpe, profit_factor,
            total_return * 100, max_dd * 100,
        )
        return result

    @staticmethod
    def _max_drawdown(cum_returns: np.ndarray) -> float:
        peak = np.maximum.accumulate(cum_returns)
        drawdown = peak - cum_returns
        return float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

    def equity_curve_ascii(self, backtest: dict, width: int = 50, height: int = 12) -> str:
        """Generate a simple ASCII equity curve for terminal display."""
        data = backtest["cumulative_pnl"]
        if not data:
            return "  (no data)"

        n = len(data)
        step = max(1, n // width)
        sampled = [data[i] for i in range(0, n, step)][:width]

        mn, mx = min(sampled), max(sampled)
        spread = mx - mn if mx != mn else 1.0

        lines = []
        for row in range(height - 1, -1, -1):
            threshold = mn + (row / (height - 1)) * spread
            chars = []
            for val in sampled:
                if val >= threshold:
                    chars.append("█")
                else:
                    chars.append(" ")
            label = f"{threshold:>7.2f}%"
            lines.append(f"  {label} │{''.join(chars)}│")

        lines.append(f"  {'':>7} └{'─' * len(sampled)}┘")
        lines.append(f"  {'':>7}  {'Day 1':<{len(sampled) // 2}}{'Day ' + str(n):>{len(sampled) - len(sampled) // 2}}")
        return "\n".join(lines)
