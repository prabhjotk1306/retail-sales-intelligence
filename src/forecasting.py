"""
Sales Forecasting — Random Forest + Linear Regression baseline.

Pipeline:
  1. Aggregate monthly revenue from the DB
  2. Engineer lag, rolling-mean, and calendar features
  3. Train/test split (last 3 months held out)
  4. Fit Random Forest & Linear Regression; compare RMSE / MAE / R²
  5. Forecast the next 6 months
  6. Save evaluation metrics and plots
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

REPORT_DIR  = os.path.join(os.path.dirname(__file__), "..", "reports", "static")
PROC_DIR    = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(PROC_DIR,   exist_ok=True)

PRIMARY  = "#1a6eb5"
ACCENT   = "#f58220"
GREEN    = "#27ae60"
BG_COLOR = "#f7f9fc"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.4,
})


def _save(fig, name):
    path = os.path.join(REPORT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"]   = pd.to_datetime(df["year_month"]).dt.month
    df["quarter"] = pd.to_datetime(df["year_month"]).dt.quarter
    df["year"]    = pd.to_datetime(df["year_month"]).dt.year
    df["t"]       = np.arange(len(df))

    for lag in [1, 2, 3, 6]:
        df[f"lag_{lag}"] = df["revenue"].shift(lag)
    for win in [3, 6]:
        df[f"roll_mean_{win}"] = df["revenue"].shift(1).rolling(win).mean()
        df[f"roll_std_{win}"]  = df["revenue"].shift(1).rolling(win).std()

    df["is_q4"]           = (df["quarter"] == 4).astype(int)
    df["month_sin"]       = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]       = np.cos(2 * np.pi * df["month"] / 12)
    return df


FEATURE_COLS = [
    "t", "month", "quarter", "year", "is_q4",
    "month_sin", "month_cos",
    "lag_1", "lag_2", "lag_3", "lag_6",
    "roll_mean_3", "roll_mean_6",
    "roll_std_3",  "roll_std_6",
]


def _evaluate(name, y_true, y_pred) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    print(f"  [{name}]  MAE=${mae:,.0f}  RMSE=${rmse:,.0f}  R²={r2:.3f}  MAPE={mape:.1f}%")
    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


def run_forecasting(db, test_months: int = 3, horizon: int = 6) -> pd.DataFrame:
    print("\n--- Running Sales Forecasting ---")

    # ---- Load & engineer features ------------------------------------ #
    trends = db.revenue_trends()
    df     = _build_features(trends)
    df_clean = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    n_train = len(df_clean) - test_months
    train   = df_clean.iloc[:n_train]
    test    = df_clean.iloc[n_train:]

    X_train = train[FEATURE_COLS].values
    y_train = train["revenue"].values
    X_test  = test[FEATURE_COLS].values
    y_test  = test["revenue"].values

    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_train)
    X_te_s  = scaler.transform(X_test)

    # ---- Models ------------------------------------------------------ #
    models = {
        "Random Forest":        RandomForestRegressor(n_estimators=200, max_depth=8,
                                                       random_state=42, n_jobs=-1),
        "Gradient Boosting":    GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                           max_depth=4, random_state=42),
        "Ridge Regression":     Ridge(alpha=1.0),
        "Linear Regression":    LinearRegression(),
    }

    results  = []
    preds    = {}
    best_name, best_rmse, best_model = None, np.inf, None

    for name, model in models.items():
        if name in ("Ridge Regression", "Linear Regression"):
            model.fit(X_tr_s, y_train)
            p = model.predict(X_te_s)
        else:
            model.fit(X_train, y_train)
            p = model.predict(X_test)

        preds[name] = p
        metrics = _evaluate(name, y_test, p)
        results.append(metrics)
        if metrics["RMSE"] < best_rmse:
            best_rmse  = metrics["RMSE"]
            best_name  = name
            best_model = (model, scaler if name in ("Ridge Regression", "Linear Regression") else None)

    print(f"\n  Best model: {best_name}  (RMSE=${best_rmse:,.0f})")

    # ---- Future forecast --------------------------------------------- #
    last_row   = df_clean.iloc[-1].copy()
    last_date  = pd.to_datetime(last_row["year_month"])
    forecast_months = pd.date_range(
        last_date + pd.DateOffset(months=1), periods=horizon, freq="MS"
    )

    hist_rev   = df_clean["revenue"].tolist()
    future_rows = []
    for fd in forecast_months:
        lag_vals = hist_rev[-6:]  # last 6 actuals/forecasts
        roll3    = np.mean(lag_vals[-3:]) if len(lag_vals) >= 3 else np.mean(lag_vals)
        roll6    = np.mean(lag_vals[-6:]) if len(lag_vals) >= 6 else np.mean(lag_vals)
        row = {
            "t":          df_clean["t"].max() + len(future_rows) + 1,
            "month":      fd.month,
            "quarter":    fd.quarter,
            "year":       fd.year,
            "is_q4":      int(fd.quarter == 4),
            "month_sin":  np.sin(2 * np.pi * fd.month / 12),
            "month_cos":  np.cos(2 * np.pi * fd.month / 12),
            "lag_1":      lag_vals[-1] if len(lag_vals) >= 1 else 0,
            "lag_2":      lag_vals[-2] if len(lag_vals) >= 2 else 0,
            "lag_3":      lag_vals[-3] if len(lag_vals) >= 3 else 0,
            "lag_6":      lag_vals[-6] if len(lag_vals) >= 6 else 0,
            "roll_mean_3": roll3,
            "roll_mean_6": roll6,
            "roll_std_3":  np.std(lag_vals[-3:]) if len(lag_vals) >= 3 else 0,
            "roll_std_6":  np.std(lag_vals[-6:]) if len(lag_vals) >= 6 else 0,
        }
        X_f = np.array([[row[c] for c in FEATURE_COLS]])
        mdl, sc = best_model
        if sc is not None:
            pred = mdl.predict(sc.transform(X_f))[0]
        else:
            pred = mdl.predict(X_f)[0]

        hist_rev.append(pred)
        future_rows.append({"year_month": fd.strftime("%Y-%m"), "forecast": pred})

    forecast_df = pd.DataFrame(future_rows)

    # ---- Feature importance (RF only) -------------------------------- #
    rf_model = models["Random Forest"]
    imp = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    _plot_feature_importance(imp)

    # ---- Plots -------------------------------------------------------- #
    _plot_forecast(df_clean, test, preds, forecast_df, best_name)
    _plot_model_comparison(results)

    # ---- Save --------------------------------------------------------- #
    metrics_df = pd.DataFrame(results).round(2)
    metrics_df.to_csv(os.path.join(PROC_DIR, "model_metrics.csv"), index=False)
    forecast_df.to_csv(os.path.join(PROC_DIR, "sales_forecast.csv"), index=False)
    print(f"  Forecast saved to data/processed/sales_forecast.csv")

    return forecast_df, metrics_df


def _plot_forecast(df_clean, test, preds, forecast_df, best_name):
    fig, ax = plt.subplots(figsize=(15, 6))

    # Historical actuals
    ax.fill_between(df_clean["year_month"], df_clean["revenue"] / 1e3,
                    alpha=0.15, color=PRIMARY)
    ax.plot(df_clean["year_month"], df_clean["revenue"] / 1e3,
            color=PRIMARY, lw=2, label="Actual Revenue", marker="o", markersize=4)

    # Test predictions (best model)
    test_x   = test["year_month"].tolist()
    test_p   = preds[best_name] / 1e3
    ax.plot(test_x, test_p, color=ACCENT, lw=2.5, linestyle="--",
            marker="s", markersize=6, label=f"Test Forecast ({best_name})")

    # Future forecast
    future_x = forecast_df["year_month"].tolist()
    future_y = forecast_df["forecast"].values / 1e3
    ax.plot(future_x, future_y, color=GREEN, lw=2.5, linestyle="-.",
            marker="D", markersize=6, label="6-Month Forecast")

    # Shaded forecast zone
    ax.fill_between(future_x, future_y * 0.90, future_y * 1.10,
                    color=GREEN, alpha=0.15, label="±10% Confidence Band")

    # Separator line
    sep = df_clean["year_month"].iloc[-1]
    ax.axvline(sep, color="gray", lw=1.5, linestyle=":", alpha=0.8)
    ax.text(sep, ax.get_ylim()[1] * 0.95, " Forecast →",
            fontsize=9, color="gray", va="top")

    ax.set_title("Sales Forecast — Historical & Future Projection", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue ($ thousands)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}K"))
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    _save(fig, "13_sales_forecast.png")


def _plot_model_comparison(results: list):
    df   = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Model Performance Comparison", fontsize=13, fontweight="bold")

    colors = ["#1a6eb5", "#27ae60", "#f58220", "#e74c3c"]

    for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
        vals  = df.set_index("model")[metric]
        color = colors[:len(vals)]
        bars  = ax.bar(vals.index, vals.values, color=color, alpha=0.85)
        ax.set_title(metric)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=30)
        for bar, val in zip(bars, vals.values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.01,
                    f"{val:,.0f}" if metric != "R2" else f"{val:.3f}",
                    ha="center", fontsize=8.5)

    fig.tight_layout()
    _save(fig, "14_model_comparison.png")


def _plot_feature_importance(imp: pd.Series):
    fig, ax = plt.subplots(figsize=(10, 6))
    top15 = imp.head(12)
    colors = plt.cm.Blues_r(np.linspace(0.3, 0.9, len(top15)))
    ax.barh(top15.index[::-1], top15.values[::-1], color=colors)
    ax.set_xlabel("Importance Score")
    ax.set_title("Random Forest — Feature Importances (Top 12)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "15_feature_importance.png")
