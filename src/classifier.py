"""Model 1: predict an expense's category from its description (neural network)."""
import json

import joblib
import numpy as np
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from data import MODELS_DIR, OUT_DIR


def build_model(n_features, n_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-3)),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train(exp):
    data = exp[exp["note"].str.len() > 0].copy()
    texts = data["note"].str.lower().values
    enc = LabelEncoder()
    y = enc.fit_transform(data["category_merged"])

    # Character n-grams handle short, inconsistent notes ("Rapido", "Rapido to pg").
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True)

    # Stratify only where every class has at least 2 rows.
    counts = np.bincount(y)
    strat = y if counts.min() >= 2 else None
    X_tr_t, X_te_t, y_tr, y_te = train_test_split(texts, y, test_size=0.25, random_state=42, stratify=strat)
    X_tr = vec.fit_transform(X_tr_t).toarray()
    X_te = vec.transform(X_te_t).toarray()

    cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    cw = {int(c): float(w) for c, w in zip(np.unique(y_tr), cw)}

    tf.random.set_seed(42)
    model = build_model(X_tr.shape[1], len(enc.classes_))
    model.fit(X_tr, y_tr, validation_split=0.15, epochs=150, batch_size=16, class_weight=cw, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])

    pred = model.predict(X_te, verbose=0).argmax(1)
    base = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_tr, y_tr).predict(X_te)

    labels = np.arange(len(enc.classes_))
    metrics = {
        "nn_accuracy": accuracy_score(y_te, pred),
        "nn_macro_f1": f1_score(y_te, pred, average="macro", labels=labels, zero_division=0),
        "baseline_logreg_accuracy": accuracy_score(y_te, base),
        "baseline_logreg_macro_f1": f1_score(y_te, base, average="macro", labels=labels, zero_division=0),
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
    }
    report = classification_report(y_te, pred, labels=labels, target_names=enc.classes_, zero_division=0)
    (OUT_DIR / "classifier_report.txt").write_text(report + "\n" + json.dumps(metrics, indent=2))

    # Refit on all labelled rows for use in the pipeline.
    X_all = vec.fit_transform(texts).toarray()
    final = build_model(X_all.shape[1], len(enc.classes_))
    final.fit(X_all, y, epochs=60, batch_size=16, class_weight=cw, verbose=0)
    final.save(MODELS_DIR / "classifier.keras")
    joblib.dump({"vectorizer": vec, "encoder": enc}, MODELS_DIR / "classifier_prep.joblib")
    return metrics, report


class CategoryPredictor:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODELS_DIR / "classifier.keras")
        prep = joblib.load(MODELS_DIR / "classifier_prep.joblib")
        self.vec, self.enc = prep["vectorizer"], prep["encoder"]

    def predict(self, notes):
        p = self.model.predict(self.vec.transform([n.lower() for n in notes]).toarray(), verbose=0)
        return self.enc.classes_[p.argmax(1)], p.max(1)
