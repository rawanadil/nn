"""Model 2: LSTM forecasting next week's spending per category."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from data import MODELS_DIR, OUT_DIR

FORECAST_CATS = ["Food", "Transportation", "Household", "Other"]
WINDOW = 14    # days of history fed to the LSTM
HORIZON = 7    # predict the total of the next 7 days


def daily_matrix(exp):
    e = exp.copy()
    e["cat"] = e["category_merged"].where(e["category_merged"].isin(FORECAST_CATS), "Other")
    e["day"] = e["date"].dt.normalize()
    m = e.pivot_table(index="day", columns="cat", values="amount", aggfunc="sum", fill_value=0)
    m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="D"), fill_value=0)
    return m.reindex(columns=FORECAST_CATS, fill_value=0)


def make_windows(arr):
    X, Y = [], []
    for i in range(len(arr) - WINDOW - HORIZON + 1):
        X.append(arr[i:i + WINDOW])
        Y.append(arr[i + WINDOW:i + WINDOW + HORIZON].sum(0))
    return np.array(X), np.array(Y)


def build_model(n_cats):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, n_cats)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(n_cats),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-3), loss="mae")
    return model


def train(exp):
    m = daily_matrix(exp)
    # log1p tames large one-off amounts (rent, bus tickets); scale by train max.
    logd = np.log1p(m.values)
    X, Y = make_windows(logd)
    Y_raw = make_windows(m.values)[1]
    Yl = np.log1p(Y_raw)

    n_test = 21  # last 3 weeks of windows, kept in time order
    Xtr, Xte, Ytr, Yte_raw = X[:-n_test], X[-n_test:], Yl[:-n_test], Y_raw[-n_test:]
    scale = max(Xtr.max(), Ytr.max())

    tf.random.set_seed(42)
    model = build_model(len(FORECAST_CATS))
    hist = model.fit(Xtr / scale, Ytr / scale, validation_split=0.15, epochs=300, batch_size=8, verbose=0,
                     callbacks=[tf.keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])

    pred = np.clip(np.expm1(model.predict(Xte / scale, verbose=0) * scale), 0, None)
    # Baseline: last 14 days' spending scaled to 7 days.
    base = np.expm1(Xte).sum(1) * HORIZON / WINDOW
    mae = np.abs(pred - Yte_raw).mean(0)
    mae_base = np.abs(base - Yte_raw).mean(0)
    metrics = {
        "lstm_mae_per_category_inr": dict(zip(FORECAST_CATS, mae.round(1).tolist())),
        "baseline_mae_per_category_inr": dict(zip(FORECAST_CATS, mae_base.round(1).tolist())),
        "lstm_mae_mean": float(mae.mean()), "baseline_mae_mean": float(mae_base.mean()),
        "n_train_windows": int(len(Xtr)), "n_test_windows": int(n_test),
    }
    (OUT_DIR / "forecaster_metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for i, (ax, c) in enumerate(zip(axes.ravel(), FORECAST_CATS)):
        ax.plot(Yte_raw[:, i], label="actual", color="#2a6fdb")
        ax.plot(pred[:, i], label="LSTM", color="#e0712c")
        ax.set_title(f"{c}: next-7-day total (INR)")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "forecast_test.png", dpi=120)
    plt.close(fig)

    # Retrain on every window, then forecast the week after the data ends.
    full = build_model(len(FORECAST_CATS))
    full.fit(X / scale, Yl / scale, epochs=len(hist.history["loss"]), batch_size=8, verbose=0)
    full.save(MODELS_DIR / "forecaster.keras")
    joblib.dump({"scale": float(scale)}, MODELS_DIR / "forecaster_prep.joblib")

    last = logd[-WINDOW:][None] / scale
    nxt = np.clip(np.expm1(full.predict(last, verbose=0)[0] * scale), 0, None)
    start = m.index[-1] + pd.Timedelta(days=1)
    forecast = pd.DataFrame({
        "period_start": start.strftime("%Y-%m-%d"),
        "period_end": (start + pd.Timedelta(days=HORIZON - 1)).strftime("%Y-%m-%d"),
        "category": FORECAST_CATS, "predicted_inr": nxt.round(0),
    })
    return metrics, forecast
