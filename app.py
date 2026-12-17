"""Streamlit interface: add an expense, see its category and anomaly check, view forecasts and alerts.

Run:  streamlit run app.py
(Models are trained automatically on first run if they are missing.)
"""
import os
import sqlite3
import sys
from datetime import datetime
from html import escape
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from anomaly import AnomalyDetector
from classifier import CategoryPredictor
from data import CATEGORIES, DB_PATH, OUT_DIR
from forecaster import WINDOW, Forecaster, weekly_matrix

AUTO = "auto"
CAT_AR = {"Bills & Fees": "فواتير ورسوم", "Food & Drinks": "أكل ومشروبات", "Transport": "نقل"}
CAT_ICON = {"Bills & Fees": "🧾", "Food & Drinks": "🍽️", "Transport": "🚌"}
# Fixed categorical slots (validated palette): colour follows the category, never its rank.
CAT_COLOR = {"Bills & Fees": "#257de0", "Food & Drinks": "#f47230", "Transport": "#00b894"}
CRITICAL, MUTED, GRID, TEXT2 = "#dc3c3d", "#b8bdc9", "#eef0f4", "#5f6577"
FONT = "IBM Plex Sans Arabic, system-ui, sans-serif"

st.set_page_config(page_title="محلل المصاريف الذكي", page_icon="💰", layout="wide")
st.markdown(f"<style>{(ROOT / 'ui' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ============================================================ data & models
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
    new["source"] = "مضافة"
    allx = pd.concat([hist[["date", "title", "amount", "category", "source"]],
                      new[["date", "title", "amount", "category", "source"]]], ignore_index=True)
    allx["date"] = pd.to_datetime(allx["date"])
    allx["amount"] = allx["amount"].astype(float)
    return allx.sort_values("date").reset_index(drop=True), new


# ============================================================ small UI helpers
def money(x):
    return f"₹ {x:,.0f}"


def money_html(x):
    """Amount kept on one line and left-to-right inside Arabic text."""
    return f'<span class="nowrap">{money(x)}</span>'


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def section(title, sub=None):
    html(f'<p class="section-title">{title}</p>' + (f'<p class="section-sub">{sub}</p>' if sub else ""))


def kpi(label, value, sub="", dot=None, icon=""):
    lead = f'<span class="dot" style="background:{dot}"></span>' if dot else icon
    return (f'<div class="kpi"><div class="label">{lead}{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def kpi_row(items):
    for col, item in zip(st.columns(len(items)), items):
        with col:
            html(item)


def base_layout(fig, height=340, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=TEXT2), hoverlabel=dict(font_family=FONT, bgcolor="white"),
        showlegend=legend, legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center", title=None),
        bargap=0.28,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT2))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ============================================================ app state
clf, det, fc = models()   # trains first if needed, which also builds the database
ensure_table()
data, user_rows = load_all()
period = f"{data.date.min():%Y/%m} – {data.date.max():%Y/%m}"

html(f"""
<div class="hero">
  <div>
    <h1>محلل المصاريف الذكي</h1>
    <p>تابع صرفك، اعرف شكد راح تصرف، وانتبه للصرف الزايد قبل لا يصير · البيانات {period}</p>
  </div>
  <div class="chips">
    <span class="chip">🏷️ تصنيف تلقائي</span>
    <span class="chip">📈 توقع بـ LSTM</span>
    <span class="chip">🛡️ كشف الشذوذ بـ Autoencoder</span>
  </div>
</div>""")

tab_add, tab_dash, tab_fc, tab_alerts = st.tabs(["إضافة معاملة", "لوحة المصاريف", "التوقع", "التنبيهات"])

# ============================================================ 1. add a transaction
with tab_add:
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        with st.container(border=True):
            section("معاملة جديدة", "اكتب وصف المصروف ومبلغه، والنظام يصنّفه ويفحصه تلقائياً.")
            with st.form("add", clear_on_submit=True, border=False):
                title = st.text_input("وصف المعاملة", placeholder="مثلاً: Bus، Snacks، Netflix، Petrol")
                c1, c2 = st.columns(2)
                amount = c1.number_input("المبلغ (₹)", min_value=0.0, value=None, step=10.0, placeholder="0")
                cat_choice = c2.selectbox(
                    "الصنف", [AUTO] + CATEGORIES,
                    format_func=lambda c: "✨ تلقائي (المودل يحدده)" if c == AUTO else f"{CAT_ICON[c]} {CAT_AR[c]}")
                c3, c4 = st.columns(2)
                # Default to the day after the latest transaction so new entries continue the history.
                day = c3.date_input("التاريخ", value=(data["date"].max() + pd.Timedelta(days=1)).date())
                tm = c4.time_input("الوقت", value=datetime.now().time().replace(second=0, microsecond=0))
                submitted = st.form_submit_button("حلّل واحفظ", type="primary", width="stretch")

        if submitted:
            if not title or not title.strip() or not amount or amount <= 0:
                st.warning("اكتب وصف للمعاملة ومبلغ أكبر من صفر.")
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
                st.session_state["last"] = dict(title=title.strip(), amount=amount, category=category, pred=pred,
                                                conf=conf, score=score, flag=flag, manual=cat_choice != AUTO)
                data, user_rows = load_all()

    with right:
        with st.container(border=True):
            section("نتيجة التحليل")
            r = st.session_state.get("last")
            if not r:
                html('<div class="verdict idle"><div class="icon">🧾</div><div><div class="title">بانتظار معاملة</div>'
                     '<div class="desc">دخّل معاملة واضغط «حلّل واحفظ» حتى تشوف الصنف وفحص الصرف هنا.</div></div></div>')
            else:
                median = float(det.stats["cat_median"].get(r["category"], 0))
                ratio = r["amount"] / median if median else 0
                cat = r["category"]
                if r["flag"]:
                    html(f'<div class="verdict bad"><div class="icon">⚠️</div><div><div class="title">صرف غير طبيعي</div>'
                         f'<div class="desc">المبلغ {money_html(r["amount"])} أعلى بحوالي {ratio:.0f} مرة من المعتاد '
                         f'لصنف {CAT_AR[cat]}، اللي هو {money_html(median)}.</div></div></div>')
                else:
                    html(f'<div class="verdict ok"><div class="icon">✅</div><div><div class="title">المعاملة طبيعية</div>'
                         f'<div class="desc">انحفظت «{escape(r["title"])}» بصنف {CAT_AR[cat]}.</div></div></div>')

                conf_pct = r["conf"] * 100
                fill = min(r["score"] / (2 * det.threshold), 1) * 100
                html(f"""
                <div class="row"><span class="k">الصنف</span>
                  <span class="badge"><span class="dot" style="width:9px;height:9px;border-radius:50%;background:{CAT_COLOR[cat]}"></span>
                  {CAT_ICON[cat]} {CAT_AR[cat]}</span></div>
                <div class="row" style="display:block"><div style="display:flex;justify-content:space-between">
                  <span class="k">ثقة المودل الأول</span><span class="v">{conf_pct:.0f}%</span></div>
                  <div class="meter"><span style="width:{conf_pct:.0f}%;background:#1f3a8a"></span></div></div>
                <div class="row" style="display:block"><div style="display:flex;justify-content:space-between">
                  <span class="k">درجة الشذوذ (المودل الثالث)</span><span class="v">{r["score"]:.3f}</span></div>
                  <div class="meter"><span style="width:{fill:.0f}%;background:{CRITICAL if r["flag"] else "#0a8a1f"}"></span>
                    <i class="tick" style="left:50%"></i></div>
                  <div class="meter-caption"><span>طبيعي</span><span>العتبة {det.threshold:.3f}</span><span>شاذ</span></div></div>
                <div class="row"><span class="k">المعتاد لهذا الصنف (الوسيط)</span><span class="v">{money(median)}</span></div>
                """)
                if r["manual"] and r["pred"] != cat:
                    html(f'<p class="footnote">اخترت الصنف يدوياً. المودل كان يتوقع: {CAT_AR[r["pred"]]}.</p>')

    st.write("")
    with st.container(border=True):
        section("المعاملات المضافة", "كل المعاملات اللي دخلتها من هنا، الأحدث أولاً.")
        if user_rows.empty:
            html('<div class="empty">بعد ما ضفت أي معاملة.</div>')
        else:
            t = user_rows.sort_values("created_at", ascending=False).copy()
            t["الحالة"] = t["is_anomaly"].map({1: "⚠️ غير طبيعي", 0: "✅ طبيعي"})
            t["الصنف"] = t["category"].map(lambda c: f"{CAT_ICON[c]} {CAT_AR[c]}")
            st.dataframe(
                t[["date", "title", "amount", "الصنف", "confidence", "الحالة"]], hide_index=True, width="stretch",
                column_config={
                    "date": st.column_config.TextColumn("التاريخ"),
                    "title": st.column_config.TextColumn("الوصف"),
                    "amount": st.column_config.NumberColumn("المبلغ", format="₹ %.0f"),
                    "confidence": st.column_config.ProgressColumn("الثقة", min_value=0, max_value=1, format="percent"),
                })

# ============================================================ 2. dashboard
with tab_dash:
    rng = st.segmented_control("الفترة", ["آخر 3 أشهر", "آخر 6 أشهر", "الكل"], default="الكل",
                               label_visibility="collapsed")
    months = {"آخر 3 أشهر": 3, "آخر 6 أشهر": 6}.get(rng)
    d = data if not months else data[data["date"] > data["date"].max() - pd.DateOffset(months=months)]
    d = d.assign(month=d["date"].dt.to_period("M").dt.to_timestamp())

    by_cat = d.groupby("category")["amount"].sum().reindex(CATEGORIES).fillna(0)
    n_months = max(d["month"].nunique(), 1)
    top = by_cat.idxmax()
    kpi_row([
        kpi("إجمالي الصرف", money(d.amount.sum()), f"{len(d):,} معاملة", icon="💳"),
        kpi("متوسط الصرف الشهري", money(d.amount.sum() / n_months), f"على {n_months} شهر", icon="📅"),
        kpi("متوسط المعاملة", money(d.amount.mean()), f"الوسيط {money(d.amount.median())}", icon="🧮"),
        kpi("أكثر صنف صرفاً", CAT_AR[top], f"{by_cat[top] / by_cat.sum():.0%} من الصرف", dot=CAT_COLOR[top]),
    ])
    st.write("")

    c1, c2 = st.columns([1.9, 1], gap="medium")
    with c1, st.container(border=True):
        section("الصرف الشهري حسب الصنف", "مرّر على الأعمدة حتى تشوف التفاصيل.")
        monthly = d.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0)
        fig = go.Figure()
        for c in CATEGORIES:
            if c in monthly:
                fig.add_bar(x=monthly.index, y=monthly[c], name=CAT_AR[c], marker_color=CAT_COLOR[c],
                            marker_line=dict(color="white", width=2),
                            hovertemplate=f"{CAT_AR[c]}<br>%{{x|%Y-%m}}<br>₹ %{{y:,.0f}}<extra></extra>")
        fig.update_layout(barmode="stack", barcornerradius=4)
        fig.update_xaxes(tickformat="%b %Y")
        show(base_layout(fig, 340))

    with c2, st.container(border=True):
        section("توزيع الصرف", "المجموع لكل صنف ونسبته.")
        share = by_cat.sort_values()
        fig = go.Figure(go.Bar(
            x=share.values, y=[CAT_AR[c] for c in share.index], orientation="h",
            marker_color=[CAT_COLOR[c] for c in share.index], marker_line=dict(color="white", width=2),
            text=[f"{money(v)} · {v / share.sum():.0%}" for v in share.values], textposition="outside",
            textfont=dict(color="#191c24"), cliponaxis=False,
            hovertemplate="%{y}<br>₹ %{x:,.0f}<extra></extra>"))
        fig.update_layout(barcornerradius=4)
        fig.update_xaxes(visible=False, range=[0, share.max() * 1.6])
        fig.update_yaxes(showgrid=False)
        show(base_layout(fig, 340, legend=False))

    with st.container(border=True):
        section("آخر المعاملات")
        recent = d.sort_values("date", ascending=False).head(25).copy()
        recent["الصنف"] = recent["category"].map(lambda c: f"{CAT_ICON.get(c, '')} {CAT_AR.get(c, c)}")
        st.dataframe(recent[["date", "title", "amount", "الصنف", "source"]], hide_index=True, width="stretch",
                     column_config={"date": st.column_config.DatetimeColumn("التاريخ", format="YYYY-MM-DD HH:mm"),
                                    "title": "الوصف", "source": "المصدر",
                                    "amount": st.column_config.NumberColumn("المبلغ", format="₹ %.0f")})

# ============================================================ 3. forecast
with tab_fc:
    last = data["date"].max()
    recent_n = int((data["date"] > last - pd.Timedelta(weeks=WINDOW)).sum())
    f = fc.predict(data).set_index("category")
    total, total_prev = f.predicted_inr.sum(), f.last_4wk_avg_inr.sum()

    def delta(new, old):
        diff = new - old
        cls, arrow = ("delta-up", "▲") if diff > 0 else ("delta-down", "▼")
        return f'<span class="{cls}">{arrow} {money(abs(diff))}</span> عن معدل آخر 4 أسابيع'

    kpi_row([kpi("المتوقع للأسبوع الجاي", money(total), delta(total, total_prev), icon="🔮")] + [
        kpi(CAT_AR[c], money(f.loc[c, "predicted_inr"]), delta(f.loc[c, "predicted_inr"], f.loc[c, "last_4wk_avg_inr"]),
            dot=CAT_COLOR[c]) for c in CATEGORIES])
    if recent_n < 10:
        st.warning(f"آخر {WINDOW} أسابيع بيها {recent_n} معاملات بس، فالتوقع ممكن يكون غير دقيق.")
    st.write("")

    with st.container(border=True):
        section("الصرف الأسبوعي والتوقع",
                f"آخر 20 أسبوع حقيقي، والنقطة المفرغة هي توقع LSTM للأسبوع اللي يبدي {f.week_start.iloc[0]}.")
        wk = weekly_matrix(data).tail(20)
        nxt = pd.Timestamp(f.week_start.iloc[0])
        fig = go.Figure()
        for c in CATEGORIES:
            fig.add_scatter(x=wk.index, y=wk[c], name=CAT_AR[c], mode="lines+markers",
                            line=dict(color=CAT_COLOR[c], width=2), marker=dict(size=7),
                            hovertemplate=f"{CAT_AR[c]}<br>أسبوع %{{x|%Y-%m-%d}}<br>₹ %{{y:,.0f}}<extra></extra>")
            fig.add_scatter(x=[wk.index[-1], nxt], y=[wk[c].iloc[-1], f.loc[c, "predicted_inr"]], showlegend=False,
                            mode="lines+markers", line=dict(color=CAT_COLOR[c], width=2, dash="dot"),
                            marker=dict(size=[0, 11], color="white", line=dict(color=CAT_COLOR[c], width=2.5)),
                            hovertemplate=f"توقع {CAT_AR[c]}<br>₹ %{{y:,.0f}}<extra></extra>")
        fig.add_vrect(x0=wk.index[-1], x1=nxt + pd.Timedelta(days=2), fillcolor="#eef2ff", opacity=0.6, line_width=0,
                      annotation_text="توقع", annotation_position="top left", annotation_font_color=TEXT2)
        fig.update_layout(hovermode="x unified")
        show(base_layout(fig, 380))

    with st.expander("دقة المودل على آخر 12 أسبوع (اختبار)"):
        if (OUT_DIR / "forecast_test.png").exists():
            st.image(str(OUT_DIR / "forecast_test.png"), width="stretch")
        html('<p class="footnote">خطأ LSTM المعدل ≈ 428 ₹ أسبوعياً، مقابل 609 ₹ لمعدل آخر 4 أسابيع (أحسن بحوالي 30%).</p>')

# ============================================================ 4. alerts
with tab_alerts:
    with sqlite3.connect(DB_PATH) as con:
        an = pd.read_sql("SELECT date, title, amount, category, anomaly_score, is_anomaly FROM anomalies", con)
    an["source"] = "السجل"
    ua = user_rows[["date", "title", "amount", "category", "anomaly_score", "is_anomaly"]].assign(source="مضافة")
    allan = pd.concat([an, ua], ignore_index=True)
    allan["date"] = pd.to_datetime(allan["date"])
    allan["amount"] = allan["amount"].astype(float)
    flagged = allan[allan.is_anomaly == 1].sort_values("anomaly_score", ascending=False)

    biggest = flagged.iloc[0] if len(flagged) else None
    kpi_row([
        kpi("عدد التنبيهات", f"{len(flagged)}", f"من أصل {len(allan):,} معاملة ({len(flagged) / len(allan):.1%})", icon="⚠️"),
        kpi("مجموع الصرف غير الطبيعي", money(flagged.amount.sum()),
            f"{flagged.amount.sum() / allan.amount.sum():.0%} من كل الصرف", icon="💸"),
        kpi("أكبر تنبيه", money(biggest.amount) if biggest is not None else "—",
            f"{escape(str(biggest.title))} · {CAT_AR.get(biggest.category, '')}" if biggest is not None else "", icon="🔎"),
    ])
    st.write("")

    with st.container(border=True):
        section("خريطة المصاريف", "كل نقطة معاملة. النقاط الحمراء نبّه عليها المودل الثالث. المحور العمودي لوغاريتمي.")
        normal = allan[allan.is_anomaly != 1]
        fig = go.Figure()
        fig.add_scatter(x=normal.date, y=normal.amount, mode="markers", name="طبيعي",
                        marker=dict(size=7, color=MUTED, opacity=0.7),
                        customdata=normal[["title"]], hovertemplate="%{customdata[0]}<br>₹ %{y:,.0f}<br>%{x|%Y-%m-%d}<extra></extra>")
        fig.add_scatter(x=flagged.date, y=flagged.amount, mode="markers", name="⚠️ غير طبيعي",
                        marker=dict(size=11, color=CRITICAL, line=dict(color="white", width=2)),
                        customdata=flagged[["title", "anomaly_score"]],
                        hovertemplate="%{customdata[0]}<br>₹ %{y:,.0f}<br>%{x|%Y-%m-%d}<br>درجة %{customdata[1]:.3f}<extra></extra>")
        fig.update_yaxes(type="log", dtick=1, tickprefix="₹ ", tickformat=",")
        show(base_layout(fig, 360))

    with st.container(border=True):
        section("قائمة التنبيهات", "مرتبة من الأغرب للأقل.")
        tbl = flagged.copy()
        tbl["الصنف"] = tbl["category"].map(lambda c: f"{CAT_ICON.get(c, '')} {CAT_AR.get(c, c)}")
        st.dataframe(
            tbl[["date", "title", "amount", "الصنف", "anomaly_score", "source"]], hide_index=True, width="stretch",
            column_config={
                "date": st.column_config.DatetimeColumn("التاريخ", format="YYYY-MM-DD"),
                "title": "الوصف", "source": "المصدر",
                "amount": st.column_config.NumberColumn("المبلغ", format="₹ %.0f"),
                "anomaly_score": st.column_config.ProgressColumn(
                    "شدة الشذوذ", min_value=0, max_value=float(max(flagged.anomaly_score.max(), det.threshold)) if len(flagged) else 1,
                    format="%.3f"),
            })
