"""Train all three models, store results in SQLite, and run new transactions through the pipeline.

Usage:  python src/run_pipeline.py
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pandas as pd

import anomaly
import classifier
import forecaster
from data import MODELS_DIR, OUT_DIR, load_clean, save_transactions, write_table


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    exp = load_clean()
    save_transactions(exp)
    print(f"Clean expenses: {len(exp)}  ({exp.date.min():%Y-%m-%d} -> {exp.date.max():%Y-%m-%d}), "
          f"uncategorised: {exp.category.isna().sum()}")

    print("\n[1/3] Classifier: title -> category (5-fold CV)")
    cls_metrics, report = classifier.train(exp)
    print(report)
    print(json.dumps(cls_metrics, indent=2))

    # Use the classifier to fill in uncategorised expenses.
    missing = exp["category"].isna()
    cats, conf = classifier.CategoryPredictor().predict(exp.loc[missing, "title"].tolist())
    filled = exp.loc[missing, ["date", "title", "amount"]].assign(predicted_category=cats, confidence=conf.round(3))
    print("\nUncategorised expenses, labelled by Model 1:")
    print(filled.to_string(index=False))
    write_table(filled, "category_predictions")
    exp.loc[missing, "category"] = cats

    print("\n[2/3] LSTM: next week's spending per category")
    fc_metrics, forecast = forecaster.train(exp)
    print(json.dumps(fc_metrics, indent=2))
    print(forecast.to_string(index=False))
    write_table(forecast, "forecasts")

    print("\n[3/3] Autoencoder: unusual expenses")
    scored, threshold, inj_recall = anomaly.train(exp)
    flagged = scored[scored.is_anomaly].sort_values("anomaly_score", ascending=False)
    print(f"threshold={threshold:.4f}  flagged={len(flagged)}/{len(scored)}  "
          f"synthetic-anomaly recall={inj_recall:.0%}")
    print(flagged.head(15).to_string(index=False))
    write_table(scored, "anomalies")

    print("\n[Pipeline] New transactions -> classify -> anomaly check -> save")
    new = pd.DataFrame({
        "date": pd.to_datetime(["2024-08-12 09:10", "2024-08-12 13:40", "2024-08-12 18:05",
                                "2024-08-13 02:30", "2024-08-13 11:00"]),
        "title": ["Bus", "Snacks", "Netflix", "Biryani", "Auto"],
        "amount": [20.0, 30.0, 199.0, 2500.0, 1500.0],
    })
    cats, conf = classifier.CategoryPredictor().predict(new["title"].tolist())
    new["category"], new["confidence"] = cats, conf.round(3)
    score, is_anom = anomaly.AnomalyDetector().score(new)
    new["anomaly_score"], new["is_anomaly"] = score.round(4), is_anom
    print(new.to_string(index=False))
    write_table(new, "pipeline_demo")

    summary = {"classifier": cls_metrics, "forecaster": fc_metrics,
               "anomaly": {"threshold": threshold, "flagged": int(len(flagged)), "n": int(len(scored)),
                           "synthetic_recall": inj_recall}}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
