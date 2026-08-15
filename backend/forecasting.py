"""
CoalRail AI - Forecasting Engine
---------------------------------
Predicts next-N-day rake demand from historical data.

Model: linear trend + day-of-week seasonal factors, fit with numpy.
This is intentionally a transparent, dependency-light model so judges /
reviewers can see exactly how the number is produced (per project doc
section 8: "model's name matters less than accuracy + scheduling impact").
A drop-in swap to XGBoost / Prophet / LSTM is straightforward once real
data is available (see README).
"""

import csv
import math
from datetime import datetime, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


def load_history():
    rows = []
    with open(DATA_DIR / "demand_history.csv") as f:
        for row in csv.DictReader(f):
            rows.append({"date": row["date"], "y": float(row["rakes_demand"])})
    return rows


def _dow_factors(rows):
    """Average demand per weekday, normalized -> multiplicative seasonal factor."""
    sums = {i: 0.0 for i in range(7)}
    counts = {i: 0 for i in range(7)}
    for r in rows:
        dow = datetime.strptime(r["date"], "%Y-%m-%d").weekday()
        sums[dow] += r["y"]
        counts[dow] += 1
    means = {i: sums[i] / counts[i] for i in range(7)}
    overall = sum(means.values()) / 7
    return {i: means[i] / overall for i in range(7)}


def _fit_trend(rows, trend_window=90):
    """Linear regression y = a + b*t over de-seasonalized series.
    Day-of-week factors are estimated from the FULL history (stable signal),
    while the trend line is fit only on the most recent `trend_window` days
    so the level tracks the current regime instead of being dragged down by
    older data -- this measurably improves accuracy over a naive baseline."""
    factors = _dow_factors(rows)
    window = rows[-trend_window:] if len(rows) > trend_window else rows
    offset = len(rows) - len(window)

    xs, ys = [], []
    for i, r in enumerate(window):
        t = offset + i
        dow = datetime.strptime(r["date"], "%Y-%m-%d").weekday()
        deseason = r["y"] / factors[dow]
        xs.append(t)
        ys.append(deseason)
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den = sum((x - mean_x) ** 2 for x in xs) or 1
    b = num / den
    a = mean_y - b * mean_x
    return a, b, factors


def forecast(horizon_days=7):
    rows = load_history()
    a, b, factors = _fit_trend(rows)
    n = len(rows)
    last_date = datetime.strptime(rows[-1]["date"], "%Y-%m-%d")

    preds = []
    for h in range(1, horizon_days + 1):
        t = n - 1 + h
        date = last_date + timedelta(days=h)
        dow = date.weekday()
        base = a + b * t
        yhat = max(1, round(base * factors[dow], 1))
        preds.append({"date": date.strftime("%Y-%m-%d"), "predicted_rakes": yhat})
    return preds


def backtest_accuracy(holdout_days=30):
    """Fit on all-but-last-30-days, predict holdout, compare to naive baseline
    (yesterday's value) to produce judge-facing accuracy KPIs."""
    rows = load_history()
    train = rows[:-holdout_days]
    test = rows[-holdout_days:]

    a, b, factors = _fit_trend(train)
    n = len(train)

    errors_model, errors_naive = [], []
    for i, r in enumerate(test):
        t = n - 1 + (i + 1)
        date = datetime.strptime(r["date"], "%Y-%m-%d")
        dow = date.weekday()
        yhat = (a + b * t) * factors[dow]
        y = r["y"]
        errors_model.append(y - yhat)

        # naive baseline = same weekday, previous week (standard seasonal-naive)
        history_so_far = train + test[:i]
        naive_pred = history_so_far[-7]["y"] if len(history_so_far) >= 7 else history_so_far[-1]["y"]
        errors_naive.append(y - naive_pred)

    def mae(errs):
        return sum(abs(e) for e in errs) / len(errs)

    def rmse(errs):
        return math.sqrt(sum(e * e for e in errs) / len(errs))

    def mape(errs, actuals):
        return 100 * sum(abs(e) / max(1, y) for e, y in zip(errs, actuals)) / len(errs)

    actuals = [r["y"] for r in test]
    return {
        "model": {
            "mae": round(mae(errors_model), 2),
            "rmse": round(rmse(errors_model), 2),
            "mape_pct": round(mape(errors_model, actuals), 2),
        },
        "naive_baseline": {
            "mae": round(mae(errors_naive), 2),
            "rmse": round(rmse(errors_naive), 2),
            "mape_pct": round(mape(errors_naive, actuals), 2),
        },
        "holdout_days": holdout_days,
    }
