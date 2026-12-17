"""Model 3: Autoencoder that flags unusual expenses by reconstruction error."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from data import MAIN_CATEGORIES, MODELS_DIR, OUT_DIR

PERCENTILE = 95


def features(exp, cat_stats):
    log_amt = np.log1p(exp["amount"].values)
    mean = exp["category_merged"].map(cat_stats["mean"]).fillna(cat_stats["mean"].mean()).values
    std = exp["category_merged"].map(cat_stats["std"]).fillna(1.0).values
    z = (log_amt - mean) / np.where(std > 0, std, 1.0)
    hour = exp["date"].dt.hour.values
    dow = exp["date"].dt.dayofweek.values
    onehot = np.stack([(exp["category_merged"] == c).values.astype(float) for c in MAIN_CATEGORIES], 1)
    num = np.stack([
        log_amt / 10.0, z / 3.0,
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
    ], 1)
    return np.hstack([num, onehot]).astype("float32")


def build_model(n):
    inp = tf.keras.layers.Input(shape=(n,))
    h = tf.keras.layers.Dense(8, activation="relu")(inp)
    h = tf.keras.layers.Dense(4, activation="relu")(h)       # bottleneck
    h = tf.keras.layers.Dense(8, activation="relu")(h)
    out = tf.keras.layers.Dense(n)(h)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-2), loss="mse")
    return model


def train(exp):
    log_amt = np.log1p(exp["amount"])
    cat_stats = log_amt.groupby(exp["category_merged"]).agg(["mean", "std"]).fillna(1.0)
    X = features(exp, cat_stats)

    tf.random.set_seed(42)
    model = build_model(X.shape[1])
    model.fit(X, X, epochs=300, batch_size=16, verbose=0, validation_split=0.1,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)])
    err = ((model.predict(X, verbose=0) - X) ** 2).mean(1)
    threshold = float(np.percentile(err, PERCENTILE))

    model.save(MODELS_DIR / "autoencoder.keras")
    joblib.dump({"cat_stats": cat_stats, "threshold": threshold}, MODELS_DIR / "autoencoder_prep.joblib")

    result = exp[["date", "category_merged", "note", "amount"]].copy()
    result["anomaly_score"] = err
    result["is_anomaly"] = err > threshold

    # Sanity check: inject inflated copies of normal rows and see how many are caught.
    rng = np.random.default_rng(0)
    sample = exp.sample(30, random_state=0).copy()
    sample["amount"] = sample["amount"] * rng.uniform(8, 20, len(sample))
    inj_err = ((model.predict(features(sample, cat_stats), verbose=0) - features(sample, cat_stats)) ** 2).mean(1)
    injected_recall = float((inj_err > threshold).mean())

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(result["date"], result["amount"], c=np.where(result["is_anomaly"], "#d62728", "#9aa5b1"), s=18)
    ax.set_yscale("log")
    ax.set_title("Expenses (red = flagged by autoencoder)")
    ax.set_ylabel("INR (log scale)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "anomalies.png", dpi=120)
    plt.close(fig)
    return result, threshold, injected_recall


class AnomalyDetector:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODELS_DIR / "autoencoder.keras")
        prep = joblib.load(MODELS_DIR / "autoencoder_prep.joblib")
        self.cat_stats, self.threshold = prep["cat_stats"], prep["threshold"]

    def score(self, df: pd.DataFrame):
        X = features(df, self.cat_stats)
        err = ((self.model.predict(X, verbose=0) - X) ** 2).mean(1)
        return err, err > self.threshold
