"""Model 3: Autoencoder that flags unusual expenses by reconstruction error."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from data import CATEGORIES, MODELS_DIR, OUT_DIR

PERCENTILE = 95
N_MODELS = 5      # ensemble of autoencoders with different seeds; their errors are averaged


def fit_stats(exp):
    log_amt = np.log1p(exp["amount"])
    cat = log_amt.groupby(exp["category"]).agg(["mean", "std"])
    st = {"cat": cat, "mean": float(log_amt.mean()), "std": float(log_amt.std())}
    raw = amount_features(exp, st)
    # Map the normal range (1st-99th percentile) to [0.25, 0.75]; values beyond it are left unclipped.
    st["lo"], st["hi"] = np.percentile(raw, 1, axis=0), np.percentile(raw, 99, axis=0)
    st["cat_median"] = exp.groupby("category")["amount"].median()
    return st


def amount_features(df, st):
    log_amt = np.log1p(df["amount"].values)
    cm = df["category"].map(st["cat"]["mean"]).fillna(st["mean"]).values
    cs = df["category"].map(st["cat"]["std"]).fillna(st["std"]).values
    return np.stack([log_amt, (log_amt - cm) / cs], 1)


def features(df, st):
    """Amount (overall and relative to its category) plus category and time of day.
    Amounts are scaled so the normal range sits inside (0, 1); the decoder ends in a sigmoid,
    so amounts outside that range cannot be reconstructed and get a high error."""
    amt = 0.25 + 0.5 * (amount_features(df, st) - st["lo"]) / (st["hi"] - st["lo"])
    hour = df["date"].dt.hour.values
    onehot = np.stack([(df["category"] == c).values.astype(float) for c in CATEGORIES], 1)
    tod = 0.5 + 0.5 * np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)], 1)
    return np.hstack([amt, 0.5 * onehot, 0.3 * tod]).astype("float32")


def build_model(n):
    inp = tf.keras.layers.Input(shape=(n,))
    h = tf.keras.layers.GaussianNoise(0.05)(inp)              # denoising: no memorising single rows
    h = tf.keras.layers.Dense(8, activation="relu")(h)
    h = tf.keras.layers.Dense(2, activation="relu")(h)       # bottleneck
    h = tf.keras.layers.Dense(8, activation="relu")(h)
    out = tf.keras.layers.Dense(n, activation="sigmoid")(h)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(5e-3), loss="mse")
    return model


def recon_error(models, X):
    """Error on the two amount features (category and time are context only), averaged over the ensemble."""
    return np.mean([((m.predict(X, verbose=0)[:, :2] - X[:, :2]) ** 2).mean(1) for m in models], 0)


def above_median(df, st):
    """Alerts are about overspending, so only amounts above their category's median can be flagged."""
    return df["amount"].values > df["category"].map(st["cat_median"]).fillna(0).values


def train(exp):
    st = fit_stats(exp)
    X = features(exp, st)
    model = []
    for seed in range(N_MODELS):
        tf.keras.utils.set_random_seed(seed)
        m = build_model(X.shape[1])
        m.fit(X, X, epochs=200, batch_size=32, verbose=0, shuffle=True)
        m.save(MODELS_DIR / f"autoencoder_{seed}.keras")
        model.append(m)
    err = recon_error(model, X)
    threshold = float(np.percentile(err, PERCENTILE))
    joblib.dump({"stats": st, "threshold": threshold}, MODELS_DIR / "autoencoder_prep.joblib")

    result = exp[["date", "category", "title", "amount"]].copy()
    result["anomaly_score"] = err.round(4)
    result["is_anomaly"] = (err > threshold) & above_median(exp, st)

    # Sanity check with synthetic anomalies: ordinary rows with amounts inflated 10-30x.
    sample = exp[~result["is_anomaly"]].sample(100, random_state=0).copy()
    sample["amount"] *= np.random.default_rng(0).uniform(10, 30, len(sample))
    injected_recall = float(((recon_error(model, features(sample, st)) > threshold) & above_median(sample, st)).mean())

    fig, ax = plt.subplots(figsize=(11, 4))
    colors = np.where(result["is_anomaly"], "#d62728", "#9aa5b1")
    ax.scatter(result["date"], result["amount"], c=colors, s=14)
    ax.set_yscale("log")
    ax.set_title(f"Expenses: red = flagged by autoencoder (top {100 - PERCENTILE}% error, above category median)")
    ax.set_ylabel("INR (log scale)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "anomalies.png", dpi=120)
    plt.close(fig)
    return result, threshold, injected_recall


class AnomalyDetector:
    def __init__(self):
        self.model = [tf.keras.models.load_model(MODELS_DIR / f"autoencoder_{i}.keras") for i in range(N_MODELS)]
        prep = joblib.load(MODELS_DIR / "autoencoder_prep.joblib")
        self.stats, self.threshold = prep["stats"], prep["threshold"]

    def score(self, df: pd.DataFrame):
        err = recon_error(self.model, features(df, self.stats))
        return err, (err > self.threshold) & above_median(df, self.stats)
