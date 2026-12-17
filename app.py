"""Streamlit interface: add an expense, see its category and anomaly check, view forecasts and alerts.

Run:  streamlit run app.py
(Train the models first with: python src/run_pipeline.py)
"""
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import streamlit as st

from anomaly import AnomalyDetector
from classifier import CategoryPredictor
from data import CATEGORIES, DB_PATH, OUT_DIR
from forecaster import Forecaster

AUTO = "تلقائي (المودل يحدده)"
CAT_AR = {"Bills & Fees": "فواتير ورسوم", "Food & Drinks": "أكل ومشروبات", "Transport": "نقل"}

st.set_page_config(page_title="محلل المصاريف الذكي", page_icon="💰", layout="wide")
st.markdown("""<style>
[data-testid="stMainBlockContainer"], [data-testid="stSidebar"] {direction: rtl; text-align: right;}
[data-testid="stMetricValue"], [data-testid="stDataFrame"], [data-testid="stImage"],
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {direction: ltr;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def models():
    try:
        return CategoryPredictor(), AnomalyDetector(), Forecaster()
    except Exception:
        # Saved models missing or made with other library versions (e.g. on a cloud host): retrain once.
        import run_pipeline
        with st.spinner("أول تشغيل: دا ندرب المودلات الثلاثة (دقيقة أو دقيقتين)..."):
            run_pipeline.main()
        return CategoryPredictor(), AnomalyDetector(), Forecaster()


def ensure_table():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS user_transactions (
            date TEXT, title TEXT, amount REAL, category TEXT, category_source TEXT,
            confidence REAL, anomaly_score REAL, is_anomaly INTEGER, created_at TEXT)""")


def load_all():
    """Historical expenses (with Model-1 labels filled in) plus everything entered in the app."""
    with sqlite3.connect(DB_PATH) as con:
        hist = pd.read_sql("SELECT date, title, amount, category FROM transactions", con)
        filled = pd.read_sql("SELECT date, title, predicted_category FROM category_predictions", con)
        new = pd.read_sql("SELECT * FROM user_transactions", con)
    hist = hist.merge(filled, on=["date", "title"], how="left")
    hist["category"] = hist["category"].fillna(hist["predicted_category"])
    hist["source"] = "السجل"
    new["source"] = "مدخلة من الواجهة"
    allx = pd.concat([hist[["date", "title", "amount", "category", "source"]],
                      new[["date", "title", "amount", "category", "source"]]], ignore_index=True)
    allx["date"] = pd.to_datetime(allx["date"])
    allx["amount"] = allx["amount"].astype(float)
    return allx.sort_values("date").reset_index(drop=True), new


clf, det, fc = models()   # trains first if needed, which also builds the database
ensure_table()
data, user_rows = load_all()

st.title("💰 محلل المصاريف الذكي")
st.caption("ثلاث شبكات عصبية: تصنيف المعاملة • توقع صرف الأسبوع الجاي (LSTM) • كشف الصرف غير الطبيعي (Autoencoder)")

tab_add, tab_dash, tab_fc, tab_alerts = st.tabs(["➕ إضافة معاملة", "📊 لوحة المصاريف", "🔮 التوقع", "🚨 التنبيهات"])

# ---------------------------------------------------------------- add a transaction
with tab_add:
    with st.form("add", clear_on_submit=False):
        c1, c2 = st.columns(2)
        title = c1.text_input("وصف المعاملة", placeholder="مثلاً: Bus, Snacks, Netflix, Auto")
        amount = c2.number_input("المبلغ (روبية)", min_value=0.0, value=50.0, step=10.0)
        c3, c4, c5 = st.columns(3)
        # Default to the day after the latest transaction so new entries continue the history.
        day = c3.date_input("التاريخ", value=(data["date"].max() + pd.Timedelta(days=1)).date())
        tm = c4.time_input("الوقت", value=datetime.now().time().replace(second=0, microsecond=0))
        cat_choice = c5.selectbox("الصنف", [AUTO] + CATEGORIES,
                                  format_func=lambda c: c if c == AUTO else f"{CAT_AR[c]} ({c})")
        submitted = st.form_submit_button("حلّل واحفظ", type="primary")

    if submitted:
        if not title.strip() or amount <= 0:
            st.warning("اكتب وصف ومبلغ أكبر من صفر.")
        else:
            when = datetime.combine(day, tm)
            pred, conf = clf.predict([title.strip()])
            pred, conf = str(pred[0]), float(conf[0])
            category = pred if cat_choice == AUTO else cat_choice
            row = pd.DataFrame({"date": [pd.Timestamp(when)], "title": [title.strip()],
                                "amount": [amount], "category": [category]})
            score, flag = det.score(row)
            score, flag = float(score[0]), bool(flag[0])

            with sqlite3.connect(DB_PATH) as con:
                con.execute("INSERT INTO user_transactions VALUES (?,?,?,?,?,?,?,?,?)", (
                    when.strftime("%Y-%m-%d %H:%M"), title.strip(), amount, category,
                    "model" if cat_choice == AUTO else "user", conf, score, int(flag),
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

            m1, m2, m3 = st.columns(3)
            m1.metric("الصنف (المودل الأول)", CAT_AR[pred], f"ثقة {conf:.0%}", delta_color="off")
            m2.metric("درجة الشذوذ (المودل الثالث)", f"{score:.4f}", f"العتبة {det.threshold:.4f}", delta_color="off")
            median = det.stats["cat_median"].get(category, 0)
            m3.metric(f"الوسيط المعتاد لصنف {CAT_AR[category]}", f"{median:,.0f} ₹")
            if cat_choice != AUTO and cat_choice != pred:
                st.info(f"اخترت الصنف يدوياً: {CAT_AR[category]}. المودل كان يتوقع {CAT_AR[pred]}.")
            if flag:
                st.error(f"🚨 صرف غير طبيعي! {amount:,.0f} ₹ أعلى بهواية من المعتاد لصنف {CAT_AR[category]}.")
            else:
                st.success("✅ المعاملة طبيعية وانحفظت.")
            data, user_rows = load_all()

    st.subheader("المعاملات اللي دخلتها")
    if user_rows.empty:
        st.caption("بعد ما دخلت أي معاملة.")
    else:
        show = user_rows.sort_values("created_at", ascending=False).copy()
        show["is_anomaly"] = show["is_anomaly"].map({1: "🚨", 0: "✅"})
        st.dataframe(show[["date", "title", "amount", "category", "confidence", "anomaly_score", "is_anomaly"]],
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------- dashboard
with tab_dash:
    d = data.copy()
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    k1, k2, k3 = st.columns(3)
    k1.metric("مجموع الصرف", f"{d.amount.sum():,.0f} ₹")
    k2.metric("عدد المعاملات", f"{len(d):,}")
    k3.metric("آخر شهر", f"{d[d.month == d.month.max()].amount.sum():,.0f} ₹")

    c1, c2 = st.columns([2, 1])
    c1.subheader("الصرف الشهري حسب الصنف")
    monthly = d.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0)
    monthly.index = monthly.index.strftime("%Y-%m")
    c1.bar_chart(monthly)
    c2.subheader("حسب الصنف")
    by_cat = d.groupby("category")["amount"].agg(["sum", "count"]).rename(columns={"sum": "المجموع ₹", "count": "العدد"})
    c2.dataframe(by_cat.sort_values("المجموع ₹", ascending=False), width="stretch")

    st.subheader("آخر المعاملات")
    st.dataframe(d.sort_values("date", ascending=False).head(30)[["date", "title", "amount", "category", "source"]],
                 hide_index=True, width="stretch")

# ---------------------------------------------------------------- forecast
with tab_fc:
    st.subheader("توقع صرف الأسبوع الجاي (LSTM)")
    st.caption("يعتمد على آخر 8 أسابيع، وتدخل بيها المعاملات اللي تضيفها من الواجهة.")
    last = data["date"].max()
    recent = data[data["date"] > last - pd.Timedelta(weeks=8)]
    if len(recent) < 10:
        st.warning(f"آخر 8 أسابيع بيها {len(recent)} معاملات بس، فالتوقع ممكن يكون غير دقيق. "
                   "دخّل معاملات بتواريخ متتالية حتى يتحسن.")
    f = fc.predict(data)
    cols = st.columns(len(f))
    for col, (_, r) in zip(cols, f.iterrows()):
        col.metric(CAT_AR[r.category], f"{r.predicted_inr:,.0f} ₹",
                   f"{r.predicted_inr - r.last_4wk_avg_inr:+,.0f} عن معدل آخر 4 أسابيع", delta_color="inverse")
    st.caption(f"الأسبوع اللي يبدي {f.week_start.iloc[0]} • المجموع المتوقع: {f.predicted_inr.sum():,.0f} ₹")
    if (OUT_DIR / "forecast_test.png").exists():
        st.subheader("أداء المودل على آخر 12 أسبوع (اختبار)")
        st.image(str(OUT_DIR / "forecast_test.png"), width="stretch")

# ---------------------------------------------------------------- alerts
with tab_alerts:
    st.subheader("المصاريف غير الطبيعية (Autoencoder)")
    with sqlite3.connect(DB_PATH) as con:
        an = pd.read_sql("SELECT date, title, amount, category, anomaly_score FROM anomalies WHERE is_anomaly = 1", con)
    new_an = user_rows[user_rows.is_anomaly == 1][["date", "title", "amount", "category", "anomaly_score"]]
    alerts = pd.concat([new_an.assign(source="مدخلة من الواجهة"), an.assign(source="السجل")], ignore_index=True)
    st.metric("عدد التنبيهات", len(alerts))
    st.dataframe(alerts.sort_values("anomaly_score", ascending=False), hide_index=True, width="stretch")
    if (OUT_DIR / "anomalies.png").exists():
        st.image(str(OUT_DIR / "anomalies.png"), width="stretch")
