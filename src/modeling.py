from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import LEAKAGE_COLUMNS_BY_TASK, RANDOM_STATE

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:  # pragma: no cover - optional dependency issues are handled in runtime.
    XGBClassifier = None
    XGBRegressor = None

try:
    from prophet import Prophet
except Exception:  # pragma: no cover
    Prophet = None

try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception:  # pragma: no cover
    ARIMA = None


@dataclass
class TrainArtifacts:
    pipeline: Pipeline
    metrics: Dict[str, float]
    train_metrics: Dict[str, float]
    generalization_gap: Dict[str, float]
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray | None
    feature_importance: pd.DataFrame


def _model_catalog(task: str) -> Dict[str, object]:
    if task == "classification":
        models: Dict[str, object] = {
            "Logistic Regression": LogisticRegression(
                C=0.5,
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=350,
                max_depth=10,
                min_samples_split=20,
                min_samples_leaf=8,
                max_features="sqrt",
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "MLP Classifier": MLPClassifier(
                hidden_layer_sizes=(32, 16),
                alpha=1e-3,
                max_iter=800,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=15,
                random_state=RANDOM_STATE,
            ),
        }
        if XGBClassifier is not None:
            models["XGBoost"] = XGBClassifier(
                n_estimators=280,
                max_depth=3,
                learning_rate=0.06,
                min_child_weight=5,
                gamma=0.2,
                reg_lambda=2.0,
                reg_alpha=0.5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
            )
        return models

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=350,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=8,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "MLP Regressor": MLPRegressor(
            hidden_layer_sizes=(32, 16),
            alpha=1e-3,
            max_iter=900,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=RANDOM_STATE,
        ),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=280,
            max_depth=3,
            learning_rate=0.06,
            min_child_weight=5,
            gamma=0.2,
            reg_lambda=2.0,
            reg_alpha=0.5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
        )
    return models


def _prepare_xy(df: pd.DataFrame, task: str) -> Tuple[pd.DataFrame, pd.Series]:
    if task == "classification":
        y = df["is_returned"].astype(int)
        drop_cols = LEAKAGE_COLUMNS_BY_TASK["return_prediction"]
    elif task == "regression":
        y = df["profit"].astype(float)
        drop_cols = LEAKAGE_COLUMNS_BY_TASK["profit_prediction"]
    else:
        raise ValueError(f"Unsupported task: {task}")

    x = df.drop(columns=[c for c in drop_cols if c in df.columns])
    x = x.drop(columns=["order_id", "product_id", "customer_id"], errors="ignore")
    x["order_year"] = x["order_date"].dt.year
    x["order_month"] = x["order_date"].dt.month
    x["order_weekday"] = x["order_date"].dt.dayofweek
    x = x.drop(columns=["order_date"], errors="ignore")

    return x, y


def _build_pipeline(x: pd.DataFrame, model: object) -> Pipeline:
    num_cols = x.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [col for col in x.columns if col not in num_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ]
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def _extract_feature_importance(pipeline: Pipeline, x: pd.DataFrame) -> pd.DataFrame:
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    feature_names = pre.get_feature_names_out()
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        if coef.ndim > 1:
            coef = np.mean(np.abs(coef), axis=0)
        importances = np.abs(coef)

    if importances is None:
        return pd.DataFrame(columns=["feature", "importance"])

    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return imp_df.sort_values("importance", ascending=False).head(20)


def train_and_evaluate(df: pd.DataFrame, task: str, model_name: str, test_size: float) -> TrainArtifacts:
    x, y = _prepare_xy(df, task=task)
    models = _model_catalog(task)
    if model_name not in models:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(models.keys())}")

    stratify = y if task == "classification" else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    pipeline = _build_pipeline(x, models[model_name])
    pipeline.fit(x_train, y_train)

    y_train_pred = pipeline.predict(x_train)
    y_pred = pipeline.predict(x_test)

    if task == "classification":
        y_train_proba = pipeline.predict_proba(x_train)[:, 1] if hasattr(pipeline, "predict_proba") else None
        y_proba = pipeline.predict_proba(x_test)[:, 1] if hasattr(pipeline, "predict_proba") else None
        train_metrics = {
            "accuracy": float(accuracy_score(y_train, y_train_pred)),
            "precision": float(precision_score(y_train, y_train_pred, zero_division=0)),
            "recall": float(recall_score(y_train, y_train_pred, zero_division=0)),
            "f1": float(f1_score(y_train, y_train_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_train, y_train_proba)) if y_train_proba is not None else np.nan,
        }
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)) if y_proba is not None else np.nan,
        }
        generalization_gap = {
            "f1_gap": float(train_metrics["f1"] - metrics["f1"]),
            "roc_auc_gap": float(train_metrics["roc_auc"] - metrics["roc_auc"]),
        }
    else:
        y_proba = None
        train_metrics = {
            "mae": float(mean_absolute_error(y_train, y_train_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            "r2": float(r2_score(y_train, y_train_pred)),
        }
        metrics = {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2": float(r2_score(y_test, y_pred)),
        }
        generalization_gap = {
            "r2_gap": float(train_metrics["r2"] - metrics["r2"]),
            "rmse_ratio": float(metrics["rmse"] / train_metrics["rmse"]) if train_metrics["rmse"] else np.nan,
        }

    feature_importance = _extract_feature_importance(pipeline, x)

    return TrainArtifacts(
        pipeline=pipeline,
        metrics=metrics,
        train_metrics=train_metrics,
        generalization_gap=generalization_gap,
        y_test=np.asarray(y_test),
        y_pred=np.asarray(y_pred),
        y_proba=np.asarray(y_proba) if y_proba is not None else None,
        feature_importance=feature_importance,
    )


def confusion_matrix_frame(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape != (2, 2):
        labels = list(range(cm.shape[0]))
        return pd.DataFrame(cm, index=labels, columns=labels)
    return pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])


def _monthly_series(df: pd.DataFrame, target: str) -> pd.Series:
    series = df.set_index("order_date")[target].resample("MS").sum().astype(float)
    return series


def run_prophet_forecast(df: pd.DataFrame, target: str, horizon: int) -> Dict[str, pd.DataFrame | Dict[str, float] | str]:
    if Prophet is None:
        return {"error": "Prophet is not installed in this environment."}

    series = _monthly_series(df, target)
    if len(series) < 16:
        return {"error": "Not enough time points for stable Prophet forecasting. Need at least 16 months."}

    train = series.iloc[:-horizon]
    test = series.iloc[-horizon:]

    train_df = pd.DataFrame({"ds": train.index, "y": train.values})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.fit(train_df)

    future = model.make_future_dataframe(periods=horizon, freq="MS")
    forecast = model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    pred_test = forecast.tail(horizon)["yhat"].to_numpy()
    metrics = {
        "mae": float(mean_absolute_error(test.values, pred_test)),
        "rmse": float(np.sqrt(mean_squared_error(test.values, pred_test))),
    }

    actual_df = pd.DataFrame({"ds": series.index, "actual": series.values})
    return {"forecast": forecast, "actual": actual_df, "metrics": metrics}


def run_arima_forecast(df: pd.DataFrame, target: str, horizon: int) -> Dict[str, pd.DataFrame | Dict[str, float] | str]:
    if ARIMA is None:
        return {"error": "statsmodels ARIMA is unavailable in this environment."}

    series = _monthly_series(df, target)
    if len(series) < 18:
        return {"error": "Not enough time points for ARIMA forecasting. Need at least 18 months."}

    train = series.iloc[:-horizon]
    test = series.iloc[-horizon:]

    try:
        model = ARIMA(train, order=(1, 1, 1)).fit()
        pred_test = model.forecast(steps=horizon)

        final_model = ARIMA(series, order=(1, 1, 1)).fit()
        final_forecast = final_model.get_forecast(steps=horizon)
        ci = final_forecast.conf_int(alpha=0.05)

        future_idx = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
        forecast_df = pd.DataFrame(
            {
                "ds": future_idx,
                "yhat": final_forecast.predicted_mean.to_numpy(),
                "yhat_lower": ci.iloc[:, 0].to_numpy(),
                "yhat_upper": ci.iloc[:, 1].to_numpy(),
            }
        )

        metrics = {
            "mae": float(mean_absolute_error(test.values, pred_test.values)),
            "rmse": float(np.sqrt(mean_squared_error(test.values, pred_test.values))),
        }

        actual_df = pd.DataFrame({"ds": series.index, "actual": series.values})
        return {"forecast": forecast_df, "actual": actual_df, "metrics": metrics}
    except Exception as exc:  # pragma: no cover
        return {"error": f"ARIMA fitting failed: {exc}"}


def run_scenario_simulation(
    df: pd.DataFrame,
    discount_delta_pct: float,
    shipping_delta_pct: float,
    traffic_boost_source: str,
    traffic_boost_pct: float,
) -> Dict[str, float]:
    out = df.copy()

    out["sim_discount"] = (out["discount_percent"] + discount_delta_pct).clip(lower=0, upper=70)
    out["sim_discounted_price"] = out["product_price"] * (1 - out["sim_discount"] / 100.0)
    out["sim_revenue"] = out["sim_discounted_price"] * out["quantity"]

    out["sim_shipping_cost"] = out["shipping_cost"] * (1 + shipping_delta_pct / 100.0)
    out["sim_profit"] = out["sim_revenue"] - out["sim_shipping_cost"]

    if traffic_boost_source != "None":
        mask = out["traffic_source"].astype(str) == traffic_boost_source
        boost = 1 + (traffic_boost_pct / 100.0)
        out.loc[mask, "sim_revenue"] = out.loc[mask, "sim_revenue"] * boost
        out.loc[mask, "sim_profit"] = out.loc[mask, "sim_profit"] * boost

    base_revenue = float(out["revenue"].sum())
    base_profit = float(out["profit"].sum())
    sim_revenue = float(out["sim_revenue"].sum())
    sim_profit = float(out["sim_profit"].sum())

    return {
        "base_revenue": base_revenue,
        "base_profit": base_profit,
        "sim_revenue": sim_revenue,
        "sim_profit": sim_profit,
        "delta_revenue_pct": ((sim_revenue - base_revenue) / base_revenue * 100) if base_revenue else 0.0,
        "delta_profit_pct": ((sim_profit - base_profit) / base_profit * 100) if base_profit else 0.0,
    }


def benchmark_supervised_models(df: pd.DataFrame, test_size: float = 0.2) -> Dict[str, pd.DataFrame]:
    cls_rows = []
    reg_rows = []

    for model_name in _model_catalog("classification").keys():
        try:
            artifacts = train_and_evaluate(df, task="classification", model_name=model_name, test_size=test_size)
            cls_rows.append(
                {
                    "model": model_name,
                    "accuracy": artifacts.metrics.get("accuracy", np.nan),
                    "precision": artifacts.metrics.get("precision", np.nan),
                    "recall": artifacts.metrics.get("recall", np.nan),
                    "f1": artifacts.metrics.get("f1", np.nan),
                    "roc_auc": artifacts.metrics.get("roc_auc", np.nan),
                    "train_f1": artifacts.train_metrics.get("f1", np.nan),
                    "f1_gap": artifacts.generalization_gap.get("f1_gap", np.nan),
                }
            )
        except Exception as exc:  # pragma: no cover
            cls_rows.append(
                {
                    "model": model_name,
                    "accuracy": np.nan,
                    "precision": np.nan,
                    "recall": np.nan,
                    "f1": np.nan,
                    "roc_auc": np.nan,
                    "train_f1": np.nan,
                    "f1_gap": np.nan,
                    "error": str(exc),
                }
            )

    for model_name in _model_catalog("regression").keys():
        try:
            artifacts = train_and_evaluate(df, task="regression", model_name=model_name, test_size=test_size)
            reg_rows.append(
                {
                    "model": model_name,
                    "mae": artifacts.metrics.get("mae", np.nan),
                    "rmse": artifacts.metrics.get("rmse", np.nan),
                    "r2": artifacts.metrics.get("r2", np.nan),
                    "train_r2": artifacts.train_metrics.get("r2", np.nan),
                    "r2_gap": artifacts.generalization_gap.get("r2_gap", np.nan),
                }
            )
        except Exception as exc:  # pragma: no cover
            reg_rows.append(
                {
                    "model": model_name,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "r2": np.nan,
                    "train_r2": np.nan,
                    "r2_gap": np.nan,
                    "error": str(exc),
                }
            )

    cls_df = pd.DataFrame(cls_rows).sort_values(["f1", "roc_auc"], ascending=False, na_position="last")
    reg_df = pd.DataFrame(reg_rows).sort_values(["rmse", "mae"], ascending=True, na_position="last")
    return {"classification": cls_df, "regression": reg_df}


def benchmark_forecasting_models(df: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
    rows = []

    for target in ["revenue", "order_volume"]:
        temp_df = df.copy()
        if target == "order_volume":
            temp_df["order_volume"] = 1

        for model_name in ["Prophet", "ARIMA"]:
            if model_name == "Prophet":
                result = run_prophet_forecast(temp_df, target=target, horizon=horizon)
            else:
                result = run_arima_forecast(temp_df, target=target, horizon=horizon)

            if "error" in result:
                rows.append(
                    {
                        "target": target,
                        "model": model_name,
                        "mae": np.nan,
                        "rmse": np.nan,
                        "status": "error",
                        "message": result["error"],
                    }
                )
            else:
                rows.append(
                    {
                        "target": target,
                        "model": model_name,
                        "mae": float(result["metrics"].get("mae", np.nan)),
                        "rmse": float(result["metrics"].get("rmse", np.nan)),
                        "status": "ok",
                        "message": "",
                    }
                )

    return pd.DataFrame(rows).sort_values(["target", "rmse"], ascending=[True, True], na_position="last")
