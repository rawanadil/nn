"""Model 1: predict an expense's category from its title (neural network)."""
import joblib
import numpy as np
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from data import MODELS_DIR, OUT_DIR

EPOCHS = 60


def make_vectorizer():
    # Character n-grams cope with short, inconsistent titles ("AtR", "AtrR", "Bus: RtG").
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True)


def build_model(n_features, n_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(5e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def class_weights(y, n):
    w = len(y) / (n * np.bincount(y, minlength=n).clip(1))
    return {i: float(v) for i, v in enumerate(w)}


def fit(texts, y, n):
    vec = make_vectorizer()
    X = vec.fit_transform(texts).toarray()
    tf.keras.utils.set_random_seed(42)
    model = build_model(X.shape[1], n)
    model.fit(X, y, epochs=EPOCHS, batch_size=32, verbose=0, class_weight=class_weights(y, n))
    return vec, model


def train(exp):
    labelled = exp[exp["category"].notna()]
    texts = labelled["title"].str.lower().values
    enc = LabelEncoder()
    y = enc.fit_transform(labelled["category"])
    n = len(enc.classes_)

    # 5-fold stratified cross-validation: neural net vs. logistic-regression baseline.
    y_true, y_nn, y_lr = [], [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(texts, y):
        vec, model = fit(texts[tr], y[tr], n)
        Xte = vec.transform(texts[te]).toarray()
        y_nn.extend(model.predict(Xte, verbose=0).argmax(1))
        lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vec.transform(texts[tr]), y[tr])
        y_lr.extend(lr.predict(vec.transform(texts[te])))
        y_true.extend(y[te])

    metrics = {
        "nn_accuracy": accuracy_score(y_true, y_nn),
        "nn_macro_f1": f1_score(y_true, y_nn, average="macro"),
        "baseline_logreg_accuracy": accuracy_score(y_true, y_lr),
        "baseline_logreg_macro_f1": f1_score(y_true, y_lr, average="macro"),
        "n_labelled": int(len(y)),
    }
    report = classification_report(y_true, y_nn, target_names=enc.classes_, digits=3)
    (OUT_DIR / "classifier_report.txt").write_text(report)

    vec, model = fit(texts, y, n)
    model.save(MODELS_DIR / "classifier.keras")
    joblib.dump({"vectorizer": vec, "encoder": enc}, MODELS_DIR / "classifier_prep.joblib")
    return metrics, report


class CategoryPredictor:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODELS_DIR / "classifier.keras")
        prep = joblib.load(MODELS_DIR / "classifier_prep.joblib")
        self.vec, self.enc = prep["vectorizer"], prep["encoder"]

    def predict(self, titles):
        X = self.vec.transform([t.lower() for t in titles]).toarray()
        p = self.model.predict(X, verbose=0)
        return self.enc.classes_[p.argmax(1)], p.max(1)
