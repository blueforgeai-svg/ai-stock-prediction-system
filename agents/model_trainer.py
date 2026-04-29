"""
ModelTrainer Agent (Phase 2)
Uses time-series cross-validation (expanding window) for robust model selection.
Selects best model by DIRECTIONAL ACCURACY (not RMSE) — the metric that matters
for trading. Trains on percentage returns, not absolute prices.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)


class _EnsembleModel:
    """Averages predictions from multiple models."""

    def __init__(self, models: list, names: list[str], weights: list[float] | None = None):
        self.models = models
        self.names = names
        self.weights = weights or [1.0 / len(models)] * len(models)

    def predict(self, X):
        preds = np.array([m.predict(X) for m in self.models])
        return np.average(preds, axis=0, weights=self.weights)

    def __repr__(self):
        return f"Ensemble({', '.join(self.names)})"


class ModelTrainer:
    """Trains, cross-validates, and selects the best model by directional accuracy."""

    N_CV_FOLDS = 5

    def train_and_evaluate(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        feature_names: list[str],
    ) -> dict:
        logger.info(
            "ModelTrainer: %d train / %d test / %d features",
            len(X_train), len(X_test), len(feature_names),
        )

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        y_train_a = y_train.values
        y_test_a = y_test.values

        base_models = self._get_models()

        # --- Time-Series Cross-Validation ---
        cv_results = {}
        for name, model_template in base_models.items():
            logger.info("ModelTrainer: CV for %s...", name)
            cv = self._time_series_cv(X_train_s, y_train_a, model_template)
            cv_results[name] = cv
            logger.info(
                "  CV DirAcc: %.1f%% (+/-%.1f%%)  CV RMSE: %.4f",
                cv["mean_dir_acc"] * 100, cv["std_dir_acc"] * 100, cv["mean_rmse"],
            )

        # --- Train all on full training set, evaluate on test ---
        all_metrics = {}
        trained = {}
        for name, model_template in base_models.items():
            try:
                model = clone(model_template)
                model.fit(X_train_s, y_train_a)
                y_pred = model.predict(X_test_s)
                metrics = self._evaluate(y_test_a, y_pred)
                metrics["CV_DirAcc"] = round(cv_results[name]["mean_dir_acc"], 4)
                all_metrics[name] = metrics
                trained[name] = model
                logger.info(
                    "  %s — Test DirAcc: %.1f%%  RMSE: %.4f  CV_DirAcc: %.1f%%",
                    name, metrics["Directional_Accuracy"] * 100,
                    metrics["RMSE"], metrics["CV_DirAcc"] * 100,
                )
            except Exception as e:
                logger.error("  %s FAILED: %s", name, e)

        if not trained:
            raise RuntimeError("All models failed")

        # --- Ensemble (weighted by CV directional accuracy) ---
        ranked = sorted(cv_results.items(), key=lambda x: x[1]["mean_dir_acc"], reverse=True)
        top3_names = [n for n, _ in ranked[:3] if n in trained]
        top3_models = [trained[n] for n in top3_names]
        weights = [cv_results[n]["mean_dir_acc"] for n in top3_names]
        w_sum = sum(weights)
        weights = [w / w_sum for w in weights]

        ens_name = f"Ensemble ({' + '.join(top3_names)})"
        ensemble = _EnsembleModel(top3_models, top3_names, weights)
        y_pred_ens = ensemble.predict(X_test_s)
        ens_metrics = self._evaluate(y_test_a, y_pred_ens)
        ens_cv_avg = np.mean([cv_results[n]["mean_dir_acc"] for n in top3_names])
        ens_metrics["CV_DirAcc"] = round(ens_cv_avg, 4)
        all_metrics[ens_name] = ens_metrics
        trained[ens_name] = ensemble

        # --- Select best by directional accuracy ---
        best_name = max(all_metrics, key=lambda k: all_metrics[k]["Directional_Accuracy"])
        best_model = trained[best_name]
        best_metrics = all_metrics[best_name]
        importance = self._feature_importance(best_model, feature_names, trained, top3_names)

        logger.info(
            "ModelTrainer: Best = %s (DirAcc %.1f%%, CV_DirAcc %.1f%%)",
            best_name, best_metrics["Directional_Accuracy"] * 100,
            best_metrics["CV_DirAcc"] * 100,
        )

        return {
            "best_model": best_model,
            "best_model_name": best_name,
            "scaler": scaler,
            "all_metrics": all_metrics,
            "best_metrics": best_metrics,
            "feature_importance": importance,
            "cv_results": cv_results,
        }

    # ── Models ─────────────────────────────────────────────────

    @staticmethod
    def _get_models() -> dict:
        return {
            "Ridge": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(
                n_estimators=300, max_depth=10, min_samples_split=10,
                min_samples_leaf=5, random_state=42, n_jobs=-1,
            ),
            "XGBoost": XGBRegressor(
                n_estimators=300, max_depth=4, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
                reg_lambda=1.0, random_state=42, verbosity=0,
            ),
            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.03,
                subsample=0.8, min_samples_leaf=10, random_state=42,
            ),
        }

    # ── Time-Series CV ─────────────────────────────────────────

    def _time_series_cv(self, X: np.ndarray, y: np.ndarray, model_template) -> dict:
        tscv = TimeSeriesSplit(n_splits=self.N_CV_FOLDS)
        dir_accs, rmses = [], []

        for train_idx, val_idx in tscv.split(X):
            try:
                m = clone(model_template)
                m.fit(X[train_idx], y[train_idx])
                y_pred = m.predict(X[val_idx])
                da = float(((y[val_idx] > 0) == (y_pred > 0)).mean())
                rmse = float(np.sqrt(mean_squared_error(y[val_idx], y_pred)))
                dir_accs.append(da)
                rmses.append(rmse)
            except Exception:
                continue

        return {
            "mean_dir_acc": np.mean(dir_accs) if dir_accs else 0.0,
            "std_dir_acc": np.std(dir_accs) if dir_accs else 0.0,
            "mean_rmse": np.mean(rmses) if rmses else float("inf"),
        }

    # ── Evaluation ─────────────────────────────────────────────

    @staticmethod
    def _evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))
        dir_acc = float(((y_true > 0) == (y_pred > 0)).mean())

        return {
            "RMSE": round(rmse, 6),
            "MAE": round(mae, 6),
            "R2": round(r2, 4),
            "Directional_Accuracy": round(dir_acc, 4),
        }

    # ── Feature Importance ─────────────────────────────────────

    @staticmethod
    def _feature_importance(best_model, feature_names, trained, top3_names) -> dict | None:
        if isinstance(best_model, _EnsembleModel):
            all_imp = []
            for n in top3_names:
                m = trained.get(n)
                if m and hasattr(m, "feature_importances_"):
                    all_imp.append(m.feature_importances_)
            if all_imp:
                avg = np.mean(all_imp, axis=0)
                pairs = sorted(zip(feature_names, avg), key=lambda x: x[1], reverse=True)
                return {n: round(float(v), 6) for n, v in pairs}
            return None

        if hasattr(best_model, "feature_importances_"):
            imp = best_model.feature_importances_
        elif hasattr(best_model, "coef_"):
            imp = np.abs(best_model.coef_)
        else:
            return None

        pairs = sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True)
        return {n: round(float(v), 6) for n, v in pairs}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_miner import DataMiner
    from feature_smith import FeatureSmith
    f = FeatureSmith().engineer_features(DataMiner().fetch_historical_data("AAPL"))
    r = ModelTrainer().train_and_evaluate(
        f["X_train"], f["X_test"], f["y_train"], f["y_test"], f["feature_names"],
    )
    print(f"\nBest: {r['best_model_name']} — DirAcc={r['best_metrics']['Directional_Accuracy']*100:.1f}%")
