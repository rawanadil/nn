"""Model 2: LSTM forecasting next week's spending per category."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from data import CATEGORIES, MODELS_DIR, OUT_DIR

WINDOW = 8     # weeks of history fed to the LSTM
N_TEST = 12    # last 12 weekly windows are held out, in time order


def weekly_matrix(exp):
    w = exp.assign(week=exp["date"].dt.to_period("W-SUN").dt.start_time)
    m = w.pivot_table(index="week", columns="category", values="amount", aggfunc="sum", fill_value=0)
    m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="W-MON"), fill_value=0)
    return m.reindex(columns=CATEGORIES, fill_value=0)


def make_windows(arr):
    X = np.array([arr[i:i + WINDOW] for i in range(len(arr) - WINDOW)])
    Y = np.array([arr[i + WINDOW] for i in range(len(arr) - WINDOW)])
    return X, Y


def build_model(n):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, n)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(n),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-3), loss="mae")
    return model


def train(exp):
    m = weekly_matrix(exp)
    logm = np.log1p(m.values)                     # tame one-off large weeks
    X, Y = make_windows(logm)
    Y_raw = m.values[WINDOW:]
    Xtr, Xte, Ytr = X[:-N_TEST], X[-N_TEST:], Y[:-N_TEST]
    Yte_raw = Y_raw[-N_TEST:]
    scale = float(logm[:len(Xtr) + WINDOW].max())

    tf.keras.utils.set_random_seed(42)
    model = build_model(len(CATEGORIES))
    hist = model.fit(Xtr / scale, Ytr / scale, validation_split=0.15, epochs=400, batch_size=8, verbose=0,
                     callbacks=[tf.keras.callbacks.EarlyStopping(patience=40, restore_best_weights=True)])
    pred = np.clip(np.expm1(model.predict(Xte / scale, verbose=0) * scale), 0, None)

    base_mean4 = np.expm1(Xte[:, -4:]).mean(1)    # baseline: average of the last 4 weeks
    mae = np.abs(pred - Yte_raw).mean(0)
    mae_base = np.abs(base_mean4 - Yte_raw).mean(0)
    metrics = {
        "lstm_mae_inr": dict(zip(CATEGORIES, mae.round(1).tolist())),
        "baseline_last4wk_mae_inr": dict(zip(CATEGORIES, mae_base.round(1).tolist())),
        "lstm_mae_mean": round(float(mae.mean()), 1),
        "baseline_mae_mean": round(float(mae_base.mean()), 1),
        "n_weeks": int(len(m)), "n_train_windows": int(len(Xtr)), "n_test_windows": N_TEST,
    }

    weeks = m.index[WINDOW:][-N_TEST:]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for i, (ax, c) in enumerate(zip(axes, CATEGORIES)):
        ax.plot(weeks, Yte_raw[:, i], marker="o", label="actual", color="#2a6fdb")
        ax.plot(weeks, pred[:, i], marker="o", label="LSTM", color="#e0712c")
        ax.plot(weeks, base_mean4[:, i], ls="--", label="4-week avg", color="#9aa5b1")
        ax.set_title(f"{c}: weekly spend (INR)")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "forecast_test.png", dpi=120)
    plt.close(fig)

    # Retrain on all windows, then forecast the week after the data ends.
    tf.keras.utils.set_random_seed(42)
    full = build_model(len(CATEGORIES))
    full.fit(X / scale, Y / scale, epochs=max(len(hist.history["loss"]), 50), batch_size=8, verbose=0)
    full.save(MODELS_DIR / "forecaster.keras")
    joblib.dump({"scale": scale}, MODELS_DIR / "forecaster_prep.joblib")

    return metrics, next_week(full, scale, exp)


def next_week(model, scale, exp):
    """Forecast the week after the last transaction, from the latest WINDOW weeks."""
    m = weekly_matrix(exp)
    logm = np.log1p(m.values)
    nxt = np.clip(np.expm1(model.predict(logm[-WINDOW:][None] / scale, verbose=0)[0] * scale), 0, None)
    start = m.index[-1] + pd.Timedelta(days=7)
    return pd.DataFrame({
        "week_start": start.strftime("%Y-%m-%d"),
        "category": CATEGORIES,
        "predicted_inr": nxt.round(0),
        "last_4wk_avg_inr": m.values[-4:].mean(0).round(0),
    })


class Forecaster:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODELS_DIR / "forecaster.keras")
        self.scale = joblib.load(MODELS_DIR / "forecaster_prep.joblib")["scale"]

    def predict(self, exp):
        return next_week(self.model, self.scale, exp)
