from pathlib import Path
import re

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------
# Page config & palette
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Zippto Night Owl — Analytics Dashboard",
    page_icon="🦉",
    layout="wide",
)

ROYAL_BLUE = "#1D4ED8"
SLATE_LIGHT = "#94A3B8"
ELECTRIC_ORANGE = "#F97316"
TEAL = "#0F766E"
GREEN = "#16A34A"
RED = "#DC2626"

CITY_COLORS = {
    "Bengaluru": ROYAL_BLUE,
    "Mumbai": TEAL,
    "Gurugram": ELECTRIC_ORANGE,
    "Hyderabad": RED,
}

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"


@st.cache_data
def load_data() -> dict[str, pd.DataFrame]:
    return {
        "delivered": pd.read_parquet(CLEAN_DIR / "delivered.parquet"),
        "store_nights": pd.read_parquet(CLEAN_DIR / "store_nights.parquet"),
        "cancelled": pd.read_parquet(CLEAN_DIR / "cancelled.parquet"),
        "audit_waterfall": pd.read_csv(CLEAN_DIR / "audit_waterfall.csv"),
        "answer_table": pd.read_csv(CLEAN_DIR / "answer_table.csv"),
        "cm_bridge": pd.read_csv(CLEAN_DIR / "cm_bridge.csv"),
        "city_night_economics": pd.read_csv(CLEAN_DIR / "city_night_economics.csv"),
        "store_night_summary": pd.read_csv(CLEAN_DIR / "store_night_summary.csv"),
        "hourly_summary": pd.read_csv(CLEAN_DIR / "hourly_summary.csv"),
        "cancel_summary": pd.read_csv(CLEAN_DIR / "cancel_summary.csv"),
        "refund_sensitivity": pd.read_csv(CLEAN_DIR / "refund_sensitivity.csv"),
        "experiment_balance": pd.read_csv(CLEAN_DIR / "experiment_balance.csv"),
        "experiment_metrics": pd.read_csv(CLEAN_DIR / "experiment_metrics.csv"),
        "weekly_novelty": pd.read_csv(CLEAN_DIR / "weekly_novelty.csv"),
    }


def fmt_inr(val: float, decimals: int = 0) -> str:
    sign = "−" if val < 0 else ""
    abs_val = abs(val)
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.2f} L"
    return f"{sign}₹{abs_val:,.{decimals}f}"


def is_safe_select(sql: str) -> tuple[bool, str]:
    cleaned = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL).strip()
    if not cleaned:
        return False, "Please enter a SQL query."
    body = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in body:
        return False, "Only a single read-only SQL statement is allowed."
    first_word = body.split()[0].upper()
    if first_word not in ("SELECT", "WITH", "DESCRIBE", "SHOW"):
        return False, "Only SELECT / WITH / DESCRIBE / SHOW queries are allowed."
    banned = (
        r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|COPY|ATTACH|DETACH|"
        r"PRAGMA|EXPORT|IMPORT|INSTALL|LOAD|READ_TEXT|READ_BLOB)\b"
    )
    if re.search(banned, body, flags=re.IGNORECASE):
        return False, "Query contains a blocked keyword; read-only queries only."
    return True, body


def route_question_to_sql(question: str) -> tuple[str, str]:
    q = question.lower().strip()

    if any(k in q for k in ["worst", "store", "best store", "sben", "smum", "sgur", "shyd", "drill"]):
        return (
            "Night store-level profitability ranked from most negative to most positive CM per order.",
            """SELECT
    store_id,
    city,
    night_orders,
    ROUND(orders_per_sn, 2) AS orders_per_store_night,
    ROUND(aov, 2) AS aov_rs,
    ROUND(on_time_pct, 2) AS on_time_pct,
    ROUND(total_cm, 2) AS total_cm_rs,
    ROUND(cm_per_order, 2) AS cm_per_order_rs
FROM store_night_summary
ORDER BY cm_per_order ASC""",
        )

    if any(k in q for k in ["novelty", "week", "decay", "trend", "lift by week"]):
        return (
            "Free-delivery vs control night orders per user by post-launch week (Weeks 1–8).",
            """SELECT
    post_week,
    dataset_week,
    free_orders,
    ctrl_orders,
    free_opu,
    ctrl_opu,
    lift_pct,
    lift_ci_low,
    lift_ci_high,
    ROUND(p_value, 4) AS p_value
FROM weekly_novelty
ORDER BY post_week""",
        )

    if any(k in q for k in ["net gmv", "gmv by city", "rank", "revenue by city"]):
        return (
            "Net GMV (GMV minus refunds) by city since launch (28 Sep 2026 IST), ranked.",
            """SELECT
    city,
    COUNT(*) AS orders,
    ROUND(SUM(gmv), 2) AS gross_gmv_rs,
    ROUND(SUM(refund_amt), 2) AS refunds_rs,
    ROUND(SUM(net_gmv), 2) AS net_gmv_rs
FROM delivered
WHERE post_launch
GROUP BY 1
ORDER BY net_gmv_rs DESC""",
        )

    if any(k in q for k in ["margin", "cm", "loss", "profit", "break-even", "breakeven", "city"]):
        return (
            "Night contribution margin and density by city (including all 896 night store-nights).",
            """WITH o AS (
    SELECT city, COUNT(*) AS night_orders, SUM(cm_ex_store) AS cm_ex_store
    FROM delivered
    WHERE post_launch AND is_night
    GROUP BY 1
),
s AS (
    SELECT city, COUNT(*) AS store_nights, SUM(store_cost) AS store_cost
    FROM store_nights
    GROUP BY 1
)
SELECT
    s.city,
    COALESCE(o.night_orders, 0) AS night_orders,
    s.store_nights,
    ROUND(COALESCE(o.night_orders, 0)::DOUBLE / NULLIF(s.store_nights, 0), 2) AS orders_per_sn,
    ROUND(COALESCE(o.cm_ex_store, 0) - s.store_cost, 2) AS total_cm_rs,
    ROUND((COALESCE(o.cm_ex_store, 0) - s.store_cost) / NULLIF(o.night_orders, 0), 2) AS cm_per_order_rs
FROM s
LEFT JOIN o ON s.city = o.city
ORDER BY cm_per_order_rs ASC""",
        )

    if any(k in q for k in ["hour", "2 am", "3 am", "midnight", "cut hours"]):
        return (
            "Hourly orders, AOV, variable CM ex-store, on-time %, and refund % since launch.",
            """SELECT
    hour,
    period,
    orders,
    ROUND(aov, 2) AS aov_rs,
    ROUND(rider_cost, 2) AS rider_cost_rs,
    ROUND(cm_ex_store, 2) AS cm_ex_store_rs,
    ROUND(on_time_pct, 2) AS on_time_pct,
    ROUND(refund_rate_pct, 2) AS refund_rate_pct
FROM hourly_summary
ORDER BY hour""",
        )

    if any(k in q for k in ["repeat", "retention", "habit", "loyal"]):
        return (
            "Share of customers placing 2+ orders since launch (Night vs Day).",
            """SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) AS unique_customers,
    SUM(CASE WHEN cnt >= 2 THEN 1 ELSE 0 END) AS repeat_customers,
    ROUND(100.0 * AVG(CASE WHEN cnt >= 2 THEN 1 ELSE 0 END), 2) AS repeat_rate_pct
FROM (
    SELECT is_night, customer_id, COUNT(*) AS cnt
    FROM delivered
    WHERE post_launch
    GROUP BY 1, 2
)
GROUP BY 1
ORDER BY 1 DESC""",
        )

    if any(k in q for k in ["cancel", "cancelled", "cancellation"]):
        return (
            "Post-launch cancellation rate (cancelled orders / total non-test orders).",
            "SELECT * FROM cancel_summary",
        )

    if any(k in q for k in ["sensitivity", "refund margin", "refund impact"]):
        return (
            "Q6 contribution margin per order sensitivity under three refund treatments.",
            "SELECT * FROM refund_sensitivity",
        )

    if any(k in q for k in ["refund", "on-time", "ontime", "sla", "aov", "share", "night vs day"]):
        return (
            "Night vs Day summary since launch (orders, share, AOV, on-time %, refund %, CM/order).",
            """WITH o AS (
    SELECT
        is_night,
        COUNT(*) AS orders,
        AVG(gmv) AS aov,
        100.0 * AVG(CASE WHEN on_time THEN 1 ELSE 0 END) AS on_time_pct,
        100.0 * SUM(refund_amt) / NULLIF(SUM(gmv), 0) AS refund_gmv_pct,
        SUM(cm_ex_store) AS cm_ex_store
    FROM delivered
    WHERE post_launch
    GROUP BY 1
),
sc AS (SELECT SUM(store_cost) AS total_sc FROM store_nights)
SELECT
    CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS period,
    o.orders,
    ROUND(100.0 * o.orders / SUM(o.orders) OVER (), 2) AS order_share_pct,
    ROUND(o.aov, 2) AS aov_rs,
    ROUND(o.on_time_pct, 2) AS on_time_pct,
    ROUND(o.refund_gmv_pct, 2) AS refund_gmv_pct,
    ROUND((o.cm_ex_store - CASE WHEN o.is_night THEN sc.total_sc ELSE 0 END) / NULLIF(o.orders, 0), 2) AS cm_per_order_rs
FROM o
CROSS JOIN sc
ORDER BY 1 DESC""",
        )

    if any(k in q for k in ["experiment", "free delivery", "control", "spillover", "bonus", "balance", "srm"]):
        return (
            "A/B experiment metrics (ITT across 42,000 users plus conditional metrics).",
            """SELECT
    scope,
    metric,
    free_delivery,
    control,
    diff,
    ci_95_low,
    ci_95_high,
    lift_pct,
    p_value
FROM experiment_metrics""",
        )

    if any(k in q for k in ["duplicate", "utc", "clean", "waterfall", "data quality", "test order"]):
        return (
            "Data cleaning waterfall showing exact rows affected at each step.",
            "SELECT * FROM audit_waterfall",
        )

    return (
        "Matched general lookup — showing all 12 verified business questions (try keywords like 'city margin', 'worst store', 'novelty', 'hourly', or 'experiment').",
        "SELECT q_num, question, answer FROM answer_table",
    )


def run_duckdb_query(data: dict[str, pd.DataFrame], sql: str) -> pd.DataFrame:
    con = duckdb.connect()
    for name, df in data.items():
        con.register(name, df)
    try:
        return con.execute(sql).df()
    finally:
        con.close()


# ---------------------------------------------------------------------
# Load data & sidebar filters
# ---------------------------------------------------------------------
data = load_data()
delivered = data["delivered"]
store_nights = data["store_nights"]

st.title("🦉 Zippto Night Owl — Late-Night Delivery Dashboard")
st.caption(
    "AccioJob All India AI Open (Round 2) · Post-launch period: 28 Sep – 22 Nov 2026 IST (Weeks 9–16) · "
    "Night window: 00:00–03:59 IST"
)

st.sidebar.header("Filters")
all_cities = sorted(delivered["city"].unique().tolist())
selected_cities = st.sidebar.multiselect("City", options=all_cities, default=all_cities)

hour_band = st.sidebar.radio(
    "Hour Band (IST)",
    options=["All Hours", "Night (00–03 IST)", "Day (06–23 IST)"],
    index=1,
)

include_pre = st.sidebar.checkbox("Include Pre-Launch Weeks (1–8)", value=False)
min_wk = 1 if include_pre else 9
week_range = st.sidebar.slider(
    "Dataset Week Range",
    min_value=min_wk,
    max_value=16,
    value=(9, 16) if not include_pre else (1, 16),
)

exp_group = st.sidebar.selectbox(
    "Experiment Group",
    options=["All Users", "free_delivery", "control"],
    index=0,
)

st.sidebar.divider()
st.sidebar.info(
    "**Recommendation:** End free delivery immediately, exit Gurugram & Hyderabad nights, "
    "and keep Bengaluru & Mumbai open at the ₹25 fee."
)

# Apply filters
if not selected_cities:
    st.warning("Please select at least one city in the sidebar.")
    st.stop()

mask = (
    delivered["city"].isin(selected_cities)
    & delivered["week_num"].between(week_range[0], week_range[1])
)
if hour_band == "Night (00–03 IST)":
    mask &= delivered["is_night"]
elif hour_band == "Day (06–23 IST)":
    mask &= ~delivered["is_night"]
if exp_group != "All Users":
    mask &= delivered["experiment_group"] == exp_group

df_f = delivered.loc[mask].copy()
sn_f = store_nights[
    store_nights["city"].isin(selected_cities)
    & store_nights["week_num"].between(week_range[0], week_range[1])
].copy()

if df_f.empty:
    st.warning("No delivered orders match the selected filters (e.g., Night delivery launched in Week 9).")
    st.stop()

# Compute KPIs
n_orders = len(df_f)
gross_gmv = float(df_f["gmv"].sum())
net_gmv = float(df_f["net_gmv"].sum())
aov = float(df_f["gmv"].mean())
on_time_pct = float(100.0 * df_f["on_time"].mean())
refund_pct = float(100.0 * df_f["refund_amt"].sum() / gross_gmv) if gross_gmv > 0 else 0.0
cust_counts = df_f.groupby("customer_id").size()
repeat_pct = float(100.0 * (cust_counts >= 2).mean())

apply_fixed_store = (exp_group == "All Users") and (hour_band in ("All Hours", "Night (00–03 IST)"))
fixed_store_cost = float(sn_f["store_cost"].sum()) if apply_fixed_store else 0.0
total_cm = float(df_f["cm_ex_store"].sum()) - fixed_store_cost
cm_per_order = total_cm / n_orders

# KPI strip
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Delivered Orders", f"{n_orders:,}")
k2.metric("Net GMV", fmt_inr(net_gmv), help=f"Gross GMV: {fmt_inr(gross_gmv)} | Refund rate: {refund_pct:.2f}%")
k3.metric("AOV (GMV)", f"₹{aov:,.2f}")
cm_label = "CM / Order" if apply_fixed_store else "CM ex-Store / Order"
cm_delta = f"-{fmt_inr(abs(total_cm))} total" if total_cm < 0 else f"+{fmt_inr(total_cm)} total"
k4.metric(cm_label, f"₹{cm_per_order:,.2f}", delta=cm_delta)
k5.metric("Repeat Rate (≥2)", f"{repeat_pct:.2f}%")
k6.metric("On-Time %", f"{on_time_pct:.2f}%")

if exp_group != "All Users":
    st.caption(
        "Note: When filtered to a single experiment group, margin shows **variable CM ex-store** "
        "(₹2,300/store-night fixed cost is shared across both experiment arms)."
    )
elif hour_band == "Night (00–03 IST)" and not sn_f.empty:
    st.caption(
        f"Includes full fixed cost for **{len(sn_f):,} night-enabled store-nights** "
        f"({fmt_inr(fixed_store_cost)} total, including zero-order nights if any)."
    )

# ---------------------------------------------------------------------
# 4 Tabs
# ---------------------------------------------------------------------
tab_overview, tab_econ, tab_exp, tab_ask = st.tabs(
    [
        "📊 Overview",
        "💰 Unit Economics & Drill-Down",
        "🧪 Experiment & Novelty",
        "💬 Ask the Data (Bonus)",
    ]
)

# ================= TAB 1: OVERVIEW =================
with tab_overview:
    col_l, col_r = st.columns(2)

    wk_agg = (
        df_f.groupby("week_num", as_index=False)
        .agg(
            orders=("order_id", "count"),
            net_gmv=("net_gmv", "sum"),
            aov=("gmv", "mean"),
            on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
            cm_ex_store=("cm_ex_store", "sum"),
        )
        .sort_values("week_num")
    )
    if apply_fixed_store and not sn_f.empty:
        sn_wk = sn_f.groupby("week_num", as_index=False)["store_cost"].sum()
        wk_agg = wk_agg.merge(sn_wk, on="week_num", how="left").fillna({"store_cost": 0.0})
    else:
        wk_agg["store_cost"] = 0.0
    wk_agg["cm_per_order"] = (wk_agg["cm_ex_store"] - wk_agg["store_cost"]) / wk_agg["orders"]

    with col_l:
        fig_wk_ord = px.bar(
            wk_agg,
            x="week_num",
            y="orders",
            color_discrete_sequence=[ELECTRIC_ORANGE if hour_band == "Night (00–03 IST)" else ROYAL_BLUE],
            title="Delivered Orders by Dataset Week",
            labels={"week_num": "Dataset Week", "orders": "Delivered Orders"},
        )
        fig_wk_ord.update_layout(xaxis=dict(dtick=1))
        st.plotly_chart(fig_wk_ord)

    with col_r:
        fig_wk_cm = px.line(
            wk_agg,
            x="week_num",
            y="cm_per_order",
            markers=True,
            color_discrete_sequence=[TEAL],
            title=f"Weekly {cm_label} (₹)",
            labels={"week_num": "Dataset Week", "cm_per_order": f"{cm_label} (₹)"},
        )
        fig_wk_cm.add_hline(y=0, line_dash="dash", line_color=RED)
        fig_wk_cm.update_layout(xaxis=dict(dtick=1))
        st.plotly_chart(fig_wk_cm)

    col_c1, col_c2 = st.columns(2)
    city_agg = (
        df_f.groupby("city", as_index=False)
        .agg(
            orders=("order_id", "count"),
            net_gmv=("net_gmv", "sum"),
            aov=("gmv", "mean"),
            on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
            refund_amt=("refund_amt", "sum"),
            gmv=("gmv", "sum"),
            cm_ex_store=("cm_ex_store", "sum"),
        )
    )
    if apply_fixed_store and not sn_f.empty:
        sn_c = sn_f.groupby("city", as_index=False)["store_cost"].sum()
        city_agg = city_agg.merge(sn_c, on="city", how="left").fillna({"store_cost": 0.0})
    else:
        city_agg["store_cost"] = 0.0
    city_agg["cm_per_order"] = (city_agg["cm_ex_store"] - city_agg["store_cost"]) / city_agg["orders"]
    city_agg["refund_pct"] = 100.0 * city_agg["refund_amt"] / city_agg["gmv"]
    city_agg = city_agg.sort_values("net_gmv", ascending=False)

    with col_c1:
        fig_city_gmv = px.bar(
            city_agg,
            x="city",
            y="net_gmv",
            color="city",
            color_discrete_map=CITY_COLORS,
            title="Net GMV by City (Filtered)",
            labels={"city": "City", "net_gmv": "Net GMV (₹)"},
        )
        fig_city_gmv.update_layout(showlegend=False)
        st.plotly_chart(fig_city_gmv)

    with col_c2:
        fig_city_cm = px.bar(
            city_agg.sort_values("cm_per_order"),
            x="city",
            y="cm_per_order",
            color="city",
            color_discrete_map=CITY_COLORS,
            title=f"{cm_label} by City (Filtered)",
            labels={"city": "City", "cm_per_order": f"{cm_label} (₹)"},
        )
        fig_city_cm.add_hline(y=0, line_dash="dash", line_color=RED)
        fig_city_cm.update_layout(showlegend=False)
        st.plotly_chart(fig_city_cm)

    with st.expander("📋 Data Cleaning Waterfall & All 12 Verified Questions"):
        st.subheader("Data Cleaning Waterfall (M1)")
        st.dataframe(data["audit_waterfall"], hide_index=True)
        st.subheader("12 Business Questions — Exact Verified Answers (M3)")
        st.dataframe(data["answer_table"][["q_num", "question", "answer"]], hide_index=True)

# ================= TAB 2: UNIT ECONOMICS & DRILL-DOWN =================
with tab_econ:
    st.subheader("Contribution Margin Bridge (Post-Launch Night vs Day — All Cities)")
    bridge_df = data["cm_bridge"]
    b_col1, b_col2 = st.columns(2)
    for col_box, period_name in [(b_col1, "Night"), (b_col2, "Day")]:
        row = bridge_df.loc[bridge_df["period"] == period_name].iloc[0]
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["relative", "relative", "relative", "relative", "relative", "total"],
                x=["Goods GM (22%)", "Delivery Fee", "Rider Cost", "Packaging", "Store Cost", "Net CM / Ord"],
                y=[
                    row["gross_margin_goods"],
                    row["delivery_fee"],
                    row["rider_cost"],
                    row["packaging_cost"],
                    row["night_store_cost"],
                    0,
                ],
                text=[
                    f"+₹{row['gross_margin_goods']:.1f}",
                    f"+₹{row['delivery_fee']:.1f}",
                    f"−₹{abs(row['rider_cost']):.1f}",
                    f"−₹{abs(row['packaging_cost']):.1f}",
                    f"−₹{abs(row['night_store_cost']):.1f}" if row["night_store_cost"] < 0 else "₹0",
                    f"₹{row['cm_per_order']:.2f}",
                ],
                textposition="outside",
                increasing=dict(marker=dict(color=ROYAL_BLUE)),
                decreasing=dict(marker=dict(color=RED)),
                totals=dict(marker=dict(color=GREEN if row["cm_per_order"] >= 0 else "#B91C1C")),
            )
        )
        fig_wf.update_layout(
            title=f"{period_name} Orders (n = {int(row['orders']):,})",
            yaxis=dict(title="₹ / Order", range=[-45, 165]),
            showlegend=False,
        )
        col_box.plotly_chart(fig_wf)

    st.divider()
    st.subheader("City & Store-Level Break-Even Drill-Down (Post-Launch Night)")
    drill_city = st.selectbox(
        "Drill down into store-level night performance for:",
        options=["All Cities"] + sorted(data["store_night_summary"]["city"].unique().tolist()),
    )
    st_df = data["store_night_summary"].copy()
    if drill_city != "All Cities":
        st_df = st_df[st_df["city"] == drill_city]

    fig_be = px.scatter(
        st_df,
        x="orders_per_sn",
        y="cm_per_order",
        color="city",
        size="night_orders",
        hover_name="store_id",
        hover_data={"orders_per_sn": ":.2f", "cm_per_order": ":.2f", "aov": ":.2f", "on_time_pct": ":.1f"},
        color_discrete_map=CITY_COLORS,
        title="Store Night Orders / Store-Night vs. CM / Order",
        labels={"orders_per_sn": "Avg Night Orders / Store-Night", "cm_per_order": "Night CM / Order (₹)"},
    )
    fig_be.add_hline(y=0, line_dash="solid", line_color="#334155")
    fig_be.add_vline(x=37.1, line_dash="dash", line_color=GREEN, annotation_text="BE @ ₹25 fee (37.1)")
    fig_be.add_vline(x=47.2, line_dash="dot", line_color=RED, annotation_text="BE blended (47.2)")
    st.plotly_chart(fig_be)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown("**Store Night Summary (Selected Drill-Down)**")
        st.dataframe(
            st_df[
                ["store_id", "city", "night_orders", "orders_per_sn", "aov", "on_time_pct", "total_cm", "cm_per_order"]
            ].round(2),
            hide_index=True,
        )
    with col_d2:
        st.markdown("**Hourly Volume & Variable Margin ex-Store (Post-Launch)**")
        hr_df = data["hourly_summary"]
        fig_hr = go.Figure()
        fig_hr.add_trace(
            go.Bar(
                x=hr_df["hour"].astype(str).str.zfill(2),
                y=hr_df["orders"],
                name="Delivered Orders",
                marker_color=[ELECTRIC_ORANGE if h < 4 else ROYAL_BLUE for h in hr_df["hour"]],
            )
        )
        fig_hr.add_trace(
            go.Scatter(
                x=hr_df["hour"].astype(str).str.zfill(2),
                y=hr_df["cm_ex_store"],
                name="CM ex-Store (₹)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=TEAL, width=2.5),
            )
        )
        fig_hr.update_layout(
            xaxis=dict(title="Hour of Day (IST) — Orange = Night, Blue = Day"),
            yaxis=dict(title="Delivered Orders"),
            yaxis2=dict(title="CM ex-Store / Order (₹)", overlaying="y", side="right", range=[0, 125]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_hr)

    st.markdown("**City Break-Even & Steady-State Run-Rate (Week 7–8 Control Scaled to 100% Users @ ₹25 Fee)**")
    city_cols = [
        "city",
        "night_orders",
        "orders_per_sn",
        "store_cost_per_order",
        "cm_per_order",
        "be_orders_sn_blended",
        "be_orders_sn_fee25",
        "hyp_cm_fee25_same_vol",
        "w78_ctrl_proj_orders_sn",
        "w78_ctrl_proj_8wk_cm",
    ]
    st.dataframe(data["city_night_economics"][city_cols].round(2), hide_index=True)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("**Refund Treatment Sensitivity (Q6)**")
        st.dataframe(data["refund_sensitivity"], hide_index=True)
    with col_s2:
        st.markdown("**Post-Launch Cancellation Rate (Operational Risk)**")
        st.dataframe(data["cancel_summary"], hide_index=True)

# ================= TAB 3: EXPERIMENT & NOVELTY =================
with tab_exp:
    st.subheader("Free Delivery vs Control — Randomization & Novelty Readout")
    b1, b2, b3, b4 = st.columns(4)
    bal = data["experiment_balance"].set_index("check")
    b1.metric("SRM Split (p-value)", f"{bal.loc['SRM (user split)', 'p_value']:.3f}", delta="PASS (50.2% vs 49.8%)")
    b2.metric("City Balance (p-value)", f"{bal.loc['City distribution (chi2)', 'p_value']:.3f}", delta="PASS")
    b3.metric("Pre-Launch Orders (p)", f"{bal.loc['Pre-launch orders / user', 'p_value']:.3f}", delta="PASS")
    b4.metric("Signup Date (p-value)", f"{bal.loc['Signup days since 2025-06-30', 'p_value']:.4f}", delta="OLS checked ✓")

    st.caption(
        "Minor `signup_date` imbalance (~3 days, p = 0.0088). Robust HC1 OLS controlling for signup date confirms "
        "treatment lift is unchanged (+0.0969 vs unadjusted +0.0966 orders/user, p = 1.46e−10)."
    )

    nov = data["weekly_novelty"]
    fig_nov = go.Figure()
    fig_nov.add_trace(
        go.Scatter(
            x=nov["post_week"],
            y=nov["lift_pct"],
            mode="lines+markers+text",
            text=[f"{v:+.1f}%" for v in nov["lift_pct"]],
            textposition="top center",
            line=dict(color=ROYAL_BLUE, width=3),
            marker=dict(size=9),
            error_y=dict(
                type="data",
                symmetric=False,
                array=nov["lift_ci_high"] - nov["lift_pct"],
                arrayminus=nov["lift_pct"] - nov["lift_ci_low"],
                color=SLATE_LIGHT,
            ),
            name="Weekly Lift % (95% CI)",
        )
    )
    fig_nov.add_hline(y=0, line_dash="dash", line_color=RED, annotation_text="Zero lift")
    fig_nov.update_layout(
        title="Weekly Free-Delivery Order Lift Decays from +36.6% (Wk 1) to −0.03% (Wk 8, p = 0.994)",
        xaxis=dict(title="Post-Launch Week (1 = Dataset Wk 9 ... 8 = Dataset Wk 16)", dtick=1),
        yaxis=dict(title="Night Orders / User Lift (%)", range=[-15, 56]),
    )
    st.plotly_chart(fig_nov)

    col_e1, col_e2 = st.columns([1.45, 1.0])
    with col_e1:
        st.markdown("**Experiment Metrics (ITT across 42,000 Users + Conditional)**")
        em = data["experiment_metrics"].copy()
        em["p_value"] = em["p_value"].map(lambda v: f"{v:.2e}" if v < 0.001 else f"{v:.4f}")
        st.dataframe(em, hide_index=True)
    with col_e2:
        st.markdown("**Weekly Novelty Table**")
        wn = nov[["post_week", "free_opu", "ctrl_opu", "lift_pct", "p_value"]].copy()
        wn["p_value"] = wn["p_value"].map(lambda v: f"{v:.2e}" if v < 0.001 else f"{v:.4f}")
        st.dataframe(wn, hide_index=True)
        st.info(
            "**Bonus (a) — Day-Order Spillover:** Free-delivery users did **not** order significantly more "
            "during the day (+0.95%, p = 0.275), and total (Day + Night) CM ex-store/user fell **−₹7.47** (p = 0.020). "
            "Pre-vs-post DiD for night users vs day-only users was also non-significant (−0.053 orders/user, p = 0.089)."
        )

# ================= TAB 4: ASK THE DATA (BONUS c) =================
with tab_ask:
    st.subheader("Ask the Data (DuckDB Read-Only SQL Chat)")
    st.caption(
        "Type a business question to generate and run a validated read-only DuckDB SQL query over the cleaned "
        "datasets—no external API key required, zero hallucinated numbers."
    )

    sample_qs = [
        "Which city has the worst night margin?",
        "Show the worst and best stores at night",
        "How did free delivery novelty lift decay by week?",
        "Rank net GMV by city since launch",
        "Compare night vs day on-time, refund rate, and CM",
        "Show hourly orders and variable margin",
        "Show experiment metrics and day spillover",
        "Show data cleaning waterfall",
    ]
    btn_cols = st.columns(4)
    chosen_sample = None
    for idx, sq in enumerate(sample_qs):
        if btn_cols[idx % 4].button(sq, key=f"sq_{idx}"):
            chosen_sample = sq

    user_q = st.text_input(
        "Ask a question about Zippto Night Owl:",
        value=chosen_sample if chosen_sample else "",
        placeholder="e.g., Which store loses the most money per night order?",
    )
    use_custom_sql = st.checkbox("Advanced: Run custom read-only DuckDB SQL", value=False)

    if use_custom_sql:
        st.caption(
            "Available tables: `delivered`, `store_nights`, `cancelled`, `city_night_economics`, "
            "`store_night_summary`, `hourly_summary`, `weekly_novelty`, `experiment_metrics`, "
            "`experiment_balance`, `cancel_summary`, `refund_sensitivity`, `audit_waterfall`, `answer_table`"
        )
        custom_sql = st.text_area(
            "SQL Query:",
            value="SELECT city, COUNT(*) AS orders, ROUND(SUM(net_gmv), 2) AS net_gmv FROM delivered WHERE post_launch GROUP BY 1 ORDER BY 3 DESC",
            height=130,
        )
        if st.button("Run SQL"):
            ok, msg_or_sql = is_safe_select(custom_sql)
            if not ok:
                st.error(msg_or_sql)
            else:
                try:
                    res_df = run_duckdb_query(data, msg_or_sql)
                    st.code(msg_or_sql, language="sql")
                    st.dataframe(res_df, hide_index=True)
                except Exception as exc:
                    st.error(f"SQL error: {exc}")
    else:
        if user_q.strip():
            explanation, gen_sql = route_question_to_sql(user_q)
            st.markdown(f"**Interpretation:** {explanation}")
            with st.expander("View generated DuckDB SQL", expanded=True):
                st.code(gen_sql, language="sql")
            try:
                res_df = run_duckdb_query(data, gen_sql)
                st.dataframe(res_df, hide_index=True)
            except Exception as exc:
                st.error(f"Query execution error: {exc}")
