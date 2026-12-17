"""Train all three models, store results in SQLite, and demo the pipeline on new transactions.

Usage:  python src/run_pipeline.py
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pandas as pd

import anomaly
import classifier
import forecaster
from data import MODELS_DIR, OUT_DIR, expenses, load_clean, save_to_db, write_table


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    df = load_clean()
    save_to_db(df)
    exp = expenses(df)
    print(f"Loaded {len(df)} rows ({len(exp)} expenses), {df.date.min():%Y-%m-%d} -> {df.date.max():%Y-%m-%d}")

    print("\n[1/3] Classifier (description -> category)")
    cls_metrics, report = classifier.train(exp)
    print(report)
    print(json.dumps(cls_metrics, indent=2))

    print("\n[2/3] LSTM forecaster (next 7 days per category)")
    fc_metrics, forecast = forecaster.train(exp)
    print(json.dumps(fc_metrics, indent=2))
    print(forecast.to_string(index=False))
    write_table(forecast, "forecasts")

    print("\n[3/3] Autoencoder anomaly detector")
    scored, threshold, inj_recall = anomaly.train(exp)
    flagged = scored[scored.is_anomaly].sort_values("anomaly_score", ascending=False)
    print(f"threshold={threshold:.4f}  flagged={len(flagged)}  injected-anomaly recall={inj_recall:.0%}")
    print(flagged.head(15).to_string(index=False))
    out = scored.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d %H:%M")
    write_table(out, "anomalies")

    print("\n[Demo] New transactions through the full pipeline")
    new = pd.DataFrame({
        "date": pd.to_datetime(["2022-03-03 13:30", "2022-03-03 19:00", "2022-03-04 02:10", "2022-03-04 09:00"]),
        "note": ["Lunch with company", "Rapido to pg", "Kfc dinner", "New sofa"],
        "amount": [150.0, 45.0, 3500.0, 9000.0],
    })
    cats, conf = classifier.CategoryPredictor().predict(new["note"].tolist())
    new["category_merged"] = cats
    new["confidence"] = conf.round(2)
    score, is_anom = anomaly.AnomalyDetector().score(new)
    new["anomaly_score"] = score.round(4)
    new["is_anomaly"] = is_anom
    print(new.to_string(index=False))
    demo = new.copy()
    demo["date"] = demo["date"].dt.strftime("%Y-%m-%d %H:%M")
    write_table(demo, "pipeline_demo")

    summary = {"classifier": cls_metrics, "forecaster": fc_metrics,
               "anomaly": {"threshold": threshold, "flagged": int(len(flagged)), "injected_recall": inj_recall}}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
