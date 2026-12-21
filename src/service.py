"""Application service: wraps the three trained models and the SQLite database for the web API."""
import json
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

from anomaly import AnomalyDetector
from classifier import CategoryPredictor
from data import CATEGORIES, DB_PATH, OUT_DIR
from forecaster import WINDOW, Forecaster, weekly_matrix


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


class ExpenseService:
    def __init__(self):
        try:
            self._load_models()
        except Exception:
            # Saved models missing or made with other library versions: retrain once.
            import run_pipeline
            run_pipeline.main()
            self._load_models()
        with sqlite3.connect(DB_PATH) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS user_transactions (
                date TEXT, title TEXT, amount REAL, category TEXT, category_source TEXT,
                confidence REAL, anomaly_score REAL, is_anomaly INTEGER, created_at TEXT)""")

    def _load_models(self):
        self.clf, self.det, self.fc = CategoryPredictor(), AnomalyDetector(), Forecaster()
        self.img = None

    # ------------------------------------------------------------------ data
    def _user_rows(self):
        with sqlite3.connect(DB_PATH) as con:
            return pd.read_sql("SELECT rowid AS id, * FROM user_transactions", con)

    def _all(self):
        """Historical expenses (Model-1 labels filled in) plus everything entered in the app."""
        with sqlite3.connect(DB_PATH) as con:
            hist = pd.read_sql("SELECT date, title, amount, category FROM transactions", con)
            filled = pd.read_sql("SELECT date, title, predicted_category FROM category_predictions", con)
        new = self._user_rows()
        hist = hist.merge(filled, on=["date", "title"], how="left")
        hist["category"] = hist["category"].fillna(hist["predicted_category"])
        hist["source"] = "history"
        new["source"] = "user"
        cols = ["date", "title", "amount", "category", "source"]
        allx = pd.concat([hist[cols], new[cols]], ignore_index=True)
        allx["date"] = pd.to_datetime(allx["date"])
        allx["amount"] = allx["amount"].astype(float)
        return allx.sort_values("date").reset_index(drop=True)

    # ------------------------------------------------------------------ endpoints
    def meta(self):
        d = self._all()
        return {"categories": CATEGORIES, "start": f"{d.date.min():%Y-%m-%d}", "end": f"{d.date.max():%Y-%m-%d}",
                "next_date": f"{d.date.max() + pd.Timedelta(days=1):%Y-%m-%d}", "count": int(len(d)),
                "threshold": self.det.threshold}

    def classify(self, title):
        cat, conf = self.clf.predict([title])
        return {"category": str(cat[0]), "confidence": _f(conf[0])}

    def classify_image(self, data: bytes):
        if self.img is None:   # loaded on first use: it downloads ImageNet weights once
            from image_classifier import ImagePredictor
            self.img = ImagePredictor()
        return self.img.predict(data)

    def add(self, title, amount, date, category=None, image_confidence=None):
        pred = self.classify(title)
        cat = category or pred["category"]
        from_image = bool(category) and image_confidence is not None
        row = pd.DataFrame({"date": [pd.Timestamp(date)], "title": [title], "amount": [amount], "category": [cat]})
        score, flag = self.det.score(row)
        score, flag = float(score[0]), bool(flag[0])
        median = float(self.det.stats["cat_median"].get(cat, 0))
        with sqlite3.connect(DB_PATH) as con:
            cur = con.execute("INSERT INTO user_transactions VALUES (?,?,?,?,?,?,?,?,?)", (
                pd.Timestamp(date).strftime("%Y-%m-%d %H:%M"), title, amount, cat,
                "image" if from_image else "user" if category else "model",
                image_confidence if from_image else pred["confidence"], score, int(flag),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            new_id = cur.lastrowid
        return {"id": new_id, "title": title, "amount": amount, "category": cat, "predicted": pred["category"],
                "confidence": image_confidence if from_image else pred["confidence"],
                "manual": bool(category) and not from_image, "from_image": from_image, "score": _f(score),
                "threshold": _f(self.det.threshold), "is_anomaly": flag, "median": median,
                "ratio": _f(amount / median) if median else None}

    def user_transactions(self):
        u = self._user_rows().sort_values("id", ascending=False)
        return [{"id": int(r.id), "date": r.date, "title": r.title, "amount": float(r.amount), "category": r.category,
                 "confidence": _f(r.confidence), "score": _f(r.anomaly_score), "is_anomaly": bool(r.is_anomaly)}
                for r in u.itertuples()]

    def delete(self, row_id):
        with sqlite3.connect(DB_PATH) as con:
            return con.execute("DELETE FROM user_transactions WHERE rowid = ?", (row_id,)).rowcount > 0

    def summary(self, months=None):
        d = self._all()
        if months:
            d = d[d["date"] > d["date"].max() - pd.DateOffset(months=months)]
        d = d.assign(month=d["date"].dt.strftime("%Y-%m"))
        monthly = d.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0)
        monthly = monthly.reindex(columns=CATEGORIES, fill_value=0)
        totals = d.groupby("category")["amount"].sum().reindex(CATEGORIES).fillna(0)
        n_months = max(d["month"].nunique(), 1)
        recent = d.sort_values("date", ascending=False).head(12)
        return {
            "kpi": {"total": float(d.amount.sum()), "count": int(len(d)), "monthly_avg": float(d.amount.sum() / n_months),
                    "months": n_months, "avg_tx": float(d.amount.mean()), "median_tx": float(d.amount.median()),
                    "top": totals.idxmax(), "top_share": float(totals.max() / totals.sum())},
            "monthly": {"labels": monthly.index.tolist(), "series": {c: monthly[c].round(0).tolist() for c in CATEGORIES}},
            "totals": {c: float(totals[c]) for c in CATEGORIES},
            "recent": [{"date": f"{r.date:%Y-%m-%d %H:%M}", "title": r.title, "amount": float(r.amount),
                        "category": r.category, "source": r.source} for r in recent.itertuples()],
        }

    def forecast(self):
        d = self._all()
        f = self.fc.predict(d).set_index("category")
        wk = weekly_matrix(d).tail(20)
        recent_n = int((d["date"] > d["date"].max() - pd.Timedelta(weeks=WINDOW)).sum())
        metrics = json.loads((OUT_DIR / "summary.json").read_text())["forecaster"] if (OUT_DIR / "summary.json").exists() else {}
        return {
            "week_start": str(f.week_start.iloc[0]),
            "categories": {c: {"predicted": float(f.loc[c, "predicted_inr"]), "avg4": float(f.loc[c, "last_4wk_avg_inr"])}
                           for c in CATEGORIES},
            "history": {"labels": [f"{x:%Y-%m-%d}" for x in wk.index],
                        "series": {c: wk[c].round(0).tolist() for c in CATEGORIES}},
            "recent_count": recent_n, "window": WINDOW,
            "metrics": {"lstm": metrics.get("lstm_mae_inr", {}), "baseline": metrics.get("baseline_last4wk_mae_inr", {}),
                        "lstm_mean": metrics.get("lstm_mae_mean"), "baseline_mean": metrics.get("baseline_mae_mean")},
        }

    def anomalies(self):
        with sqlite3.connect(DB_PATH) as con:
            an = pd.read_sql("SELECT date, title, amount, category, anomaly_score, is_anomaly FROM anomalies", con)
        an["source"] = "history"
        u = self._user_rows()[["date", "title", "amount", "category", "anomaly_score", "is_anomaly"]].assign(source="user")
        a = pd.concat([an, u], ignore_index=True)
        a["date"] = pd.to_datetime(a["date"])
        a["amount"] = a["amount"].astype(float)
        a["is_anomaly"] = a["is_anomaly"].astype(int).astype(bool)
        fl = a[a.is_anomaly].sort_values("anomaly_score", ascending=False)
        return {
            "kpi": {"count": int(len(fl)), "total": int(len(a)), "amount": float(fl.amount.sum()),
                    "share": float(fl.amount.sum() / a.amount.sum()),
                    "biggest": ({"amount": float(fl.amount.max()), "title": fl.loc[fl.amount.idxmax(), "title"],
                                 "category": fl.loc[fl.amount.idxmax(), "category"]} if len(fl) else None)},
            "points": [{"x": int(r.date.timestamp() * 1000), "y": float(r.amount), "t": r.title, "a": bool(r.is_anomaly)}
                       for r in a.itertuples()],
            "flagged": [{"date": f"{r.date:%Y-%m-%d}", "title": r.title, "amount": float(r.amount), "category": r.category,
                         "score": _f(r.anomaly_score), "source": r.source} for r in fl.itertuples()],
            "threshold": _f(self.det.threshold),
        }

    def models(self):
        p = OUT_DIR / "summary.json"
        from image_classifier import CLASS_TO_CAT
        out = json.loads(p.read_text()) if p.exists() else {}
        out["image"] = {"mapped_classes": len(CLASS_TO_CAT)}
        return out
