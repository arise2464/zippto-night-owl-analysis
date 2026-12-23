import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
CHARTS_DIR = ROOT / "report" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def metric_row(df_m: pd.DataFrame, col: str, label: str, scope: str) -> dict:
    a = df_m.loc[df_m["experiment_group"] == "free_delivery", col].astype(float)
    b = df_m.loc[df_m["experiment_group"] == "control", col].astype(float)
    diff = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    _, p_val = stats.ttest_ind(a, b, equal_var=False)
    lift_pct = float((a.mean() / b.mean() - 1.0) * 100.0) if b.mean() != 0 else np.nan
    return {
        "scope": scope,
        "metric": label,
        "free_delivery": round(float(a.mean()), 4),
        "control": round(float(b.mean()), 4),
        "diff": round(diff, 4),
        "ci_95_low": round(diff - 1.96 * se, 4),
        "ci_95_high": round(diff + 1.96 * se, 4),
        "lift_pct": round(lift_pct, 2),
        "p_value": float(p_val),
    }


def main() -> None:
    delivered = pd.read_parquet(CLEAN_DIR / "delivered.parquet")
    cancelled = pd.read_parquet(CLEAN_DIR / "cancelled.parquet")
    store_nights = pd.read_parquet(CLEAN_DIR / "store_nights.parquet")
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
    with open(RAW_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cs = json.load(f)

    gm_rate = float(cs["gross_margin_on_goods"])
    pkg_cost = float(cs["packaging_cost_per_order"])
    night_store_cost = float(cs["night_store_cost_per_store_per_night_inr"])

    pl = delivered[delivered["post_launch"]].copy()
    pre = delivered[~delivered["post_launch"]].copy()
    pl_n = pl[pl["is_night"]].copy()
    pl_d = pl[~pl["is_night"]].copy()

    # 1. Contribution Margin Bridge (Night vs Day)
    total_sc = float(store_nights["store_cost"].sum())
    bridge_rows = []
    for label, df_grp, sc_tot in [("Night", pl_n, total_sc), ("Day", pl_d, 0.0)]:
        n_ord = len(df_grp)
        gm = float(df_grp["gross_margin_goods"].mean())
        fee = float(df_grp["delivery_fee"].mean())
        net_rev = gm + fee
        rider = -float(df_grp["rider_cost_per_order"].mean())
        pkg = -pkg_cost
        sc = -sc_tot / n_ord
        cm = net_rev + rider + pkg + sc
        bridge_rows.append(
            {
                "period": label,
                "orders": n_ord,
                "gross_margin_goods": round(gm, 2),
                "delivery_fee": round(fee, 2),
                "net_revenue": round(net_rev, 2),
                "rider_cost": round(rider, 2),
                "packaging_cost": round(pkg, 2),
                "night_store_cost": round(sc, 2),
                "cm_per_order": round(cm, 2),
                "total_cm": round(cm * n_ord, 2),
            }
        )
    bridge_df = pd.DataFrame(bridge_rows)
    bridge_df.to_csv(CLEAN_DIR / "cm_bridge.csv", index=False)

    # 2. City Night Unit Economics & Break-Even Scenarios
    city_sc = store_nights.groupby("city", as_index=False).agg(
        store_nights=("store_id", "count"),
        zero_order_nights=("night_orders", lambda s: int((s == 0).sum())),
        total_store_cost=("store_cost", "sum"),
    )
    city_ord = pl_n.groupby("city", as_index=False).agg(
        night_orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        refund_amt=("refund_amt", "sum"),
        cm_ex_store=("cm_ex_store", "sum"),
        on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
    )
    city_ctrl = (
        pl_n[pl_n["experiment_group"] == "control"]
        .groupby("city", as_index=False)["cm_ex_store"]
        .mean()
        .rename(columns={"cm_ex_store": "ctrl_cm_ex_store"})
    )
    city_free = (
        pl_n[pl_n["experiment_group"] == "free_delivery"]
        .groupby("city", as_index=False)["cm_ex_store"]
        .mean()
        .rename(columns={"cm_ex_store": "free_cm_ex_store"})
    )
    city_summary = (
        city_sc.merge(city_ord, on="city", how="left")
        .merge(city_ctrl, on="city", how="left")
        .merge(city_free, on="city", how="left")
    )
    city_summary["orders_per_sn"] = city_summary["night_orders"] / city_summary["store_nights"]
    city_summary["aov"] = city_summary["gmv"] / city_summary["night_orders"]
    city_summary["refund_rate_pct"] = 100.0 * city_summary["refund_amt"] / city_summary["gmv"]
    city_summary["store_cost_per_order"] = city_summary["total_store_cost"] / city_summary["night_orders"]
    city_summary["cm_ex_store_per_order"] = city_summary["cm_ex_store"] / city_summary["night_orders"]
    city_summary["total_cm"] = city_summary["cm_ex_store"] - city_summary["total_store_cost"]
    city_summary["cm_per_order"] = city_summary["total_cm"] / city_summary["night_orders"]
    city_summary["be_orders_sn_blended"] = night_store_cost / city_summary["cm_ex_store_per_order"]
    city_summary["be_orders_sn_fee25"] = night_store_cost / city_summary["ctrl_cm_ex_store"]

    waived_cnt = pl_n.assign(waived=(pl_n["delivery_fee"] == 0).astype(int)).groupby("city")["waived"].sum()
    city_summary["hyp_cm_fee25_same_vol"] = (
        city_summary["total_cm"] + city_summary["city"].map(waived_cnt) * 25.0
    )
    city_summary["hyp_cm_po_fee25_same_vol"] = (
        city_summary["hyp_cm_fee25_same_vol"] / city_summary["night_orders"]
    )

    exp_c = exp.merge(customers, on="customer_id", how="left")
    w78_rows = []
    for _, r in city_summary.iterrows():
        c = r["city"]
        w78_ctrl_ord = int(
            pl_n[
                (pl_n["city"] == c)
                & (pl_n["post_week"].isin([7, 8]))
                & (pl_n["experiment_group"] == "control")
            ].shape[0]
        )
        n_city_ctrl = int(((exp_c["city"] == c) & (exp_c["experiment_group"] == "control")).sum())
        n_city_all = int((exp_c["city"] == c).sum())
        proj_8wk_ord = (w78_ctrl_ord / n_city_ctrl) * 4.0 * n_city_all
        proj_8wk_cm = proj_8wk_ord * r["ctrl_cm_ex_store"] - r["total_store_cost"]
        w78_rows.append(
            {
                "city": c,
                "w78_ctrl_proj_orders_sn": round(proj_8wk_ord / r["store_nights"], 2),
                "w78_ctrl_proj_8wk_cm": round(proj_8wk_cm, 2),
                "w78_ctrl_proj_cm_po": round(proj_8wk_cm / proj_8wk_ord, 2),
            }
        )
    city_summary = (
        city_summary.merge(pd.DataFrame(w78_rows), on="city", how="left")
        .sort_values("cm_per_order")
    )
    city_summary.to_csv(CLEAN_DIR / "city_night_economics.csv", index=False)

    # 3. Store-level Night Performance
    store_summary = (
        store_nights.groupby(["city", "store_id"], as_index=False)
        .agg(
            store_nights=("date", "count"),
            night_orders=("night_orders", "sum"),
            night_cm_ex_store=("night_cm_ex_store", "sum"),
            store_cost=("store_cost", "sum"),
            total_cm=("store_cm_total", "sum"),
        )
    )
    store_ot = pl_n.groupby("store_id", as_index=False).agg(
        aov=("gmv", "mean"),
        on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
    )
    store_summary = store_summary.merge(store_ot, on="store_id", how="left")
    store_summary["orders_per_sn"] = store_summary["night_orders"] / store_summary["store_nights"]
    store_summary["cm_per_order"] = store_summary["total_cm"] / store_summary["night_orders"]
    store_summary = store_summary.sort_values("cm_per_order", ascending=False)
    store_summary.to_csv(CLEAN_DIR / "store_night_summary.csv", index=False)

    # 4. Hourly Profile & Cancellation Summary
    hourly_summary = (
        pl.groupby("hour", as_index=False)
        .agg(
            orders=("order_id", "count"),
            aov=("gmv", "mean"),
            discount=("discount", "mean"),
            delivery_fee=("delivery_fee", "mean"),
            net_revenue=("net_revenue", "mean"),
            rider_cost=("rider_cost_per_order", "mean"),
            cm_ex_store=("cm_ex_store", "mean"),
            on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
            refund_amt=("refund_amt", "sum"),
            gmv=("gmv", "sum"),
        )
    )
    hourly_summary["refund_rate_pct"] = 100.0 * hourly_summary["refund_amt"] / hourly_summary["gmv"]
    hourly_summary["period"] = np.where(hourly_summary["hour"] < 4, "Night", "Day")
    hourly_summary.to_csv(CLEAN_DIR / "hourly_summary.csv", index=False)

    pl_c = cancelled[cancelled["post_launch"]]
    d_cnt = pl.groupby("is_night").size()
    c_cnt = pl_c.groupby("is_night").size()
    cancel_df = pd.DataFrame(
        [
            {
                "period": lbl,
                "delivered": int(d_cnt.get(flag, 0)),
                "cancelled": int(c_cnt.get(flag, 0)),
                "cancel_rate_pct": round(
                    100.0 * int(c_cnt.get(flag, 0)) / (int(d_cnt.get(flag, 0)) + int(c_cnt.get(flag, 0))),
                    2,
                ),
            }
            for flag, lbl in [(True, "Night"), (False, "Day")]
        ]
    )
    cancel_df.to_csv(CLEAN_DIR / "cancel_summary.csv", index=False)

    # 5. Refund Sensitivity on Q6
    sens_rows = []
    for name, fn in [
        ("Baseline (cost_sheet.json, excl. refunds)", lambda d: d["cm_ex_store"]),
        ("Deduct 22% margin on refunded GMV", lambda d: d["cm_ex_store"] - gm_rate * d["refund_amt"]),
        ("Deduct 100% of refunded GMV as loss", lambda d: d["cm_ex_store"] - d["refund_amt"]),
    ]:
        sens_rows.append(
            {
                "scenario": name,
                "night_cm_per_order": round(float((fn(pl_n).sum() - total_sc) / len(pl_n)), 2),
                "day_cm_per_order": round(float(fn(pl_d).mean()), 2),
            }
        )
    refund_sens = pd.DataFrame(sens_rows)
    refund_sens.to_csv(CLEAN_DIR / "refund_sensitivity.csv", index=False)

    # 6. Experiment Balance, ITT/Conditional Metrics, OLS Check & Bonus (a)
    n_free = int((exp["experiment_group"] == "free_delivery").sum())
    n_ctrl = int((exp["experiment_group"] == "control").sum())
    _, p_srm = stats.chisquare([n_free, n_ctrl])

    ct_city = pd.crosstab(exp_c["city"], exp_c["experiment_group"])
    chi2_city, p_city, _, _ = stats.chi2_contingency(ct_city)

    exp_c["signup_days"] = (pd.to_datetime(exp_c["signup_date"]) - pd.Timestamp("2025-06-30")).dt.days
    pre_cust = pre.groupby("customer_id", as_index=False).agg(
        pre_orders=("order_id", "count"),
        pre_gmv=("gmv", "sum"),
        pre_cm=("cm_ex_store", "sum"),
    )
    pl_n_cust = pl_n.groupby("customer_id", as_index=False).agg(
        n_orders=("order_id", "count"),
        n_gmv=("gmv", "sum"),
        n_net_gmv=("net_gmv", "sum"),
        n_cm_ex_store=("cm_ex_store", "sum"),
    )
    pl_d_cust = pl_d.groupby("customer_id", as_index=False).agg(
        d_orders=("order_id", "count"),
        d_net_gmv=("net_gmv", "sum"),
        d_cm=("cm_ex_store", "sum"),
    )
    u = (
        exp_c.merge(pre_cust, on="customer_id", how="left")
        .merge(pl_n_cust, on="customer_id", how="left")
        .merge(pl_d_cust, on="customer_id", how="left")
        .fillna(
            {
                "pre_orders": 0.0, "pre_gmv": 0.0, "pre_cm": 0.0,
                "n_orders": 0.0, "n_gmv": 0.0, "n_net_gmv": 0.0, "n_cm_ex_store": 0.0,
                "d_orders": 0.0, "d_net_gmv": 0.0, "d_cm": 0.0,
            }
        )
    )
    u["converted_night"] = (u["n_orders"] > 0).astype(float)
    u["repeat_night"] = (u["n_orders"] >= 2).astype(float)
    u["tot_orders"] = u["n_orders"] + u["d_orders"]
    u["tot_net_gmv"] = u["n_net_gmv"] + u["d_net_gmv"]
    u["tot_cm_ex_store"] = u["n_cm_ex_store"] + u["d_cm"]

    # Covariate-adjusted OLS check (HC1 robust SE) controlling for signup_date
    t_ind = (u["experiment_group"] == "free_delivery").astype(float).to_numpy()
    x_mat = np.column_stack([np.ones(len(u)), t_ind, u["signup_days"].to_numpy()])
    y_vec = u["n_orders"].to_numpy()
    beta = np.linalg.lstsq(x_mat, y_vec, rcond=None)[0]
    resid = y_vec - x_mat @ beta
    xtx_inv = np.linalg.inv(x_mat.T @ x_mat)
    meat = (x_mat * (resid[:, None] ** 2)).T @ x_mat
    n_obs, k_col = x_mat.shape
    cov_hc1 = (n_obs / (n_obs - k_col)) * xtx_inv @ meat @ xtx_inv
    se_treat_ols = float(np.sqrt(cov_hc1[1, 1]))
    p_treat_ols = float(2 * stats.t.sf(abs(beta[1] / se_treat_ols), df=n_obs - k_col))

    balance_rows = [
        {"check": "SRM (user split)", "free_delivery": n_free, "control": n_ctrl, "p_value": round(float(p_srm), 4)},
        {"check": "City distribution (chi2)", "free_delivery": round(float(chi2_city), 4), "control": np.nan, "p_value": round(float(p_city), 4)},
    ]
    for col, lbl in [
        ("signup_days", "Signup days since 2025-06-30"),
        ("pre_orders", "Pre-launch orders / user"),
        ("pre_gmv", "Pre-launch GMV / user (Rs)"),
        ("pre_cm", "Pre-launch CM / user (Rs)"),
    ]:
        a = u.loc[u["experiment_group"] == "free_delivery", col]
        b = u.loc[u["experiment_group"] == "control", col]
        _, pv = stats.ttest_ind(a, b, equal_var=False)
        balance_rows.append(
            {
                "check": lbl,
                "free_delivery": round(float(a.mean()), 4),
                "control": round(float(b.mean()), 4),
                "p_value": round(float(pv), 4),
            }
        )
    balance_df = pd.DataFrame(balance_rows)
    balance_df.to_csv(CLEAN_DIR / "experiment_balance.csv", index=False)

    buyers = u[u["converted_night"] == 1.0]
    exp_metrics = pd.DataFrame(
        [
            metric_row(u, "converted_night", "Night conversion rate", "ITT (42k users)"),
            metric_row(u, "repeat_night", "Night repeat user rate (all)", "ITT (42k users)"),
            metric_row(u, "n_orders", "Night orders / user", "ITT (42k users)"),
            metric_row(u, "n_gmv", "Night GMV / user (Rs)", "ITT (42k users)"),
            metric_row(u, "n_net_gmv", "Night Net GMV / user (Rs)", "ITT (42k users)"),
            metric_row(u, "n_cm_ex_store", "Night CM ex-store / user (Rs)", "ITT (42k users)"),
            metric_row(u, "d_orders", "Day orders / user (Bonus a)", "ITT (42k users)"),
            metric_row(u, "d_net_gmv", "Day Net GMV / user (Rs)", "ITT (42k users)"),
            metric_row(u, "d_cm", "Day CM / user (Rs)", "ITT (42k users)"),
            metric_row(u, "tot_orders", "Total (N+D) orders / user", "ITT (42k users)"),
            metric_row(u, "tot_net_gmv", "Total (N+D) Net GMV / user (Rs)", "ITT (42k users)"),
            metric_row(u, "tot_cm_ex_store", "Total (N+D) CM ex-store / user (Rs)", "ITT (42k users)"),
            metric_row(buyers, "n_orders", "Night orders / buyer", "Conditional"),
            metric_row(buyers, "repeat_night", "Night repeat rate / buyer", "Conditional"),
            metric_row(pl_n, "gmv", "Night AOV (Rs)", "Conditional"),
            metric_row(pl_n, "cm_ex_store", "Night CM ex-store / order (Rs)", "Conditional"),
            metric_row(pl_n, "on_time", "Night on-time rate", "Conditional"),
        ]
    )
    exp_metrics.to_csv(CLEAN_DIR / "experiment_metrics.csv", index=False)

    # Weekly Novelty Table
    wk_rows = []
    for w in range(1, 9):
        sub = pl_n[pl_n["post_week"] == w].groupby("customer_id").size().rename("cnt")
        uw = exp[["customer_id", "experiment_group"]].merge(sub, on="customer_id", how="left")
        uw["cnt"] = uw["cnt"].fillna(0.0)
        a = uw.loc[uw["experiment_group"] == "free_delivery", "cnt"]
        b = uw.loc[uw["experiment_group"] == "control", "cnt"]
        diff = float(a.mean() - b.mean())
        se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
        _, pv = stats.ttest_ind(a, b, equal_var=False)
        wk_rows.append(
            {
                "post_week": w,
                "dataset_week": w + 8,
                "free_orders": int(a.sum()),
                "ctrl_orders": int(b.sum()),
                "free_opu": round(float(a.mean()), 4),
                "ctrl_opu": round(float(b.mean()), 4),
                "diff_opu": round(diff, 4),
                "lift_pct": round(float((a.mean() / b.mean() - 1.0) * 100.0), 2),
                "lift_ci_low": round(float((diff - 1.96 * se) / b.mean() * 100.0), 2),
                "lift_ci_high": round(float((diff + 1.96 * se) / b.mean() * 100.0), 2),
                "p_value": float(pv),
            }
        )
    weekly_novelty = pd.DataFrame(wk_rows)
    weekly_novelty.to_csv(CLEAN_DIR / "weekly_novelty.csv", index=False)

    # Bonus (a): Pre vs Post DiD on day orders for night users vs day-only users
    night_users = set(pl_n["customer_id"].unique())
    u["is_night_user"] = u["customer_id"].isin(night_users)
    u["delta_day_orders"] = u["d_orders"] - u["pre_orders"]
    a_did = u.loc[u["is_night_user"], "delta_day_orders"]
    b_did = u.loc[~u["is_night_user"], "delta_day_orders"]
    _, p_did = stats.ttest_ind(a_did, b_did, equal_var=False)

    # ---------------- CHARTS (300 DPI) ----------------
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    # Chart 1: Contribution Margin Bridge (Night vs Day)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    for ax, (_, row) in zip(axes, bridge_df.iterrows()):
        labels = ["Goods\nGM (22%)", "Delivery\nFee", "Rider\nCost", "Packaging", "Night Store\nCost", "Net CM /\nOrder"]
        vals = [
            row["gross_margin_goods"],
            row["delivery_fee"],
            row["rider_cost"],
            row["packaging_cost"],
            row["night_store_cost"],
            row["cm_per_order"],
        ]
        colors = [
            "#1D4ED8",
            "#3B82F6",
            "#DC2626",
            "#F97316",
            "#991B1B",
            "#16A34A" if row["cm_per_order"] >= 0 else "#B91C1C",
        ]
        run = 0.0
        bots, heights = [], []
        for i, v in enumerate(vals):
            if i < 5:
                bots.append(run if v >= 0 else run + v)
                heights.append(abs(v))
                run += v
            else:
                bots.append(0.0 if v >= 0 else v)
                heights.append(abs(v))
        x = np.arange(len(labels))
        ax.bar(x, heights, bottom=bots, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
        ax.axhline(0, color="#334155", linewidth=1.0)
        for xi, v, b, h in zip(x, vals, bots, heights):
            if v == 0:
                txt = "₹0"
                y_pos, va = 4, "bottom"
            elif xi == 5:
                txt = f"₹{v:.2f}"
                y_pos = (b + h + 4) if v >= 0 else (b - 5)
                va = "bottom" if v >= 0 else "top"
            elif v > 0:
                txt = f"+₹{v:.1f}"
                y_pos, va = b + h + 4, "bottom"
            else:
                txt = f"−₹{abs(v):.1f}"
                y_pos, va = b - 5, "top"
            ax.text(xi, y_pos, txt, ha="center", va=va, fontsize=8.4, fontweight="bold", color="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(f"{row['period']} Orders (n = {int(row['orders']):,})", fontsize=11.5, fontweight="bold", pad=10)
    axes[0].set_ylabel("₹ per delivered order", fontsize=10)
    axes[0].set_ylim(-48, 162)
    fig.suptitle(
        "Zippto Night Owl: Contribution Margin Bridge per Order (Post-Launch Wks 9–16)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_margin_bridge.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: City & Store Break-Even Scatter
    be_blended = night_store_cost / float(pl_n["cm_ex_store"].mean())
    be_fee25 = night_store_cost / float(pl_n.loc[pl_n["experiment_group"] == "control", "cm_ex_store"].mean())

    fig, ax = plt.subplots(figsize=(9.6, 5.5))
    palette = {"Bengaluru": "#1D4ED8", "Mumbai": "#0F766E", "Gurugram": "#F97316", "Hyderabad": "#DC2626"}
    for city, grp in store_summary.groupby("city"):
        ax.scatter(
            grp["orders_per_sn"],
            grp["cm_per_order"],
            s=65,
            alpha=0.82,
            color=palette[city],
            edgecolor="white",
            label=f"{city} stores",
        )
    for _, r in city_summary.iterrows():
        ax.scatter(
            r["orders_per_sn"],
            r["cm_per_order"],
            s=240,
            marker="D",
            color=palette[r["city"]],
            edgecolor="#0F172A",
            linewidth=1.2,
            zorder=5,
        )
        offset = (7, -14) if r["city"] in ["Hyderabad", "Mumbai"] else (7, 8)
        ax.annotate(
            f"{r['city']}\n({r['orders_per_sn']:.1f}/night, ₹{r['cm_per_order']:.2f})",
            (r["orders_per_sn"], r["cm_per_order"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.axhline(0, color="#334155", linewidth=1.1)
    ax.axvline(be_fee25, color="#16A34A", linewidth=1.4, linestyle="--", label=f"Break-even @ ₹25 fee ({be_fee25:.1f} ord/SN)")
    ax.axvline(be_blended, color="#B91C1C", linewidth=1.4, linestyle=":", label=f"Break-even blended w/ subsidy ({be_blended:.1f} ord/SN)")
    ax.set_xlabel("Average Night Orders per Store-Night (00:00–04:00 IST)", fontsize=10)
    ax.set_ylabel("Contribution Margin per Night Order (₹)", fontsize=10)
    ax.set_title("Store- & City-Level Night Profitability vs. Break-Even Density", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylim(-65, 16)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_city_breakeven.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Hourly Volume & Variable Margin ex-Store
    fig, ax1 = plt.subplots(figsize=(10.5, 4.9))
    hr_colors = ["#F97316" if h < 4 else "#1D4ED8" for h in hourly_summary["hour"]]
    x_pos = np.arange(len(hourly_summary))
    ax1.bar(x_pos, hourly_summary["orders"], color=hr_colors, width=0.72, alpha=0.88, label="Delivered orders")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{int(h):02d}" for h in hourly_summary["hour"]], fontsize=9)
    ax1.set_xlabel("Hour of Day (IST) — Orange = Night (00–03h) | Blue = Day (06–23h; no 04–05h orders)", fontsize=9.5)
    ax1.set_ylabel("Delivered Orders (8 weeks)", fontsize=10, color="#1E293B")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(
        x_pos,
        hourly_summary["cm_ex_store"],
        color="#0F766E",
        marker="o",
        linewidth=2.2,
        markersize=5,
        label="Variable CM ex-store / order (₹)",
    )
    ax2.set_ylabel("Variable CM ex-store / Order (₹)", fontsize=10, color="#0F766E")
    ax2.set_ylim(0, 125)
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, loc="upper left", fontsize=8.8)
    ax1.set_title("Order Volume & Variable Margin ex-Store by Hour (Post-Launch Wks 9–16)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_hourly_profile.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Chart 4: Weekly Novelty Decay
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    wks = weekly_novelty["post_week"].to_numpy()
    lifts = weekly_novelty["lift_pct"].to_numpy()
    err_lo = lifts - weekly_novelty["lift_ci_low"].to_numpy()
    err_hi = weekly_novelty["lift_ci_high"].to_numpy() - lifts
    ax.errorbar(
        wks,
        lifts,
        yerr=[err_lo, err_hi],
        fmt="-o",
        color="#1D4ED8",
        ecolor="#94A3B8",
        elinewidth=2,
        capsize=5,
        linewidth=2.4,
        markersize=7,
        label="Weekly lift % (95% CI)",
    )
    ax.axhline(0, color="#DC2626", linewidth=1.3, linestyle="--", label="Zero lift (no effect)")
    for w, l, p in zip(wks, lifts, weekly_novelty["p_value"]):
        tag = f"{l:+.1f}%" if p < 0.05 else f"{l:+.1f}%\n(n.s.)"
        ax.annotate(
            tag,
            (w, l),
            xytext=(0, 11 if l >= 0 else -22),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A" if p < 0.05 else "#64748B",
        )
    ax.set_xticks(wks)
    ax.set_xticklabels([f"Wk {w}\n(DS W{w+8})" for w in wks], fontsize=8.8)
    ax.set_ylabel("Night Orders / User Lift (%)", fontsize=10)
    ax.set_title("Free-Delivery Experiment: Weekly Order Lift Decays to Zero by Week 8", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylim(-15, 56)
    ax.legend(loc="upper right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_novelty_decay.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("ANALYSIS & CHARTS COMPLETE!")
    print(f"  Overall break-even: blended={be_blended:.1f} ord/SN | @ Rs 25 fee={be_fee25:.1f} ord/SN")
    print(f"  OLS signup-adjusted lift coef: {beta[1]:+.4f} ord/user (SE={se_treat_ols:.4f}, p={p_treat_ols:.2e})")
    print(f"  Bonus (a) DiD delta_day: night_users={a_did.mean():+.4f} vs day_only={b_did.mean():+.4f} (diff={a_did.mean()-b_did.mean():+.4f}, p={p_did:.4f})")
    print(f"  Week 8 lift: {weekly_novelty.loc[weekly_novelty['post_week']==8, 'lift_pct'].iloc[0]:+.2f}% (p={weekly_novelty.loc[weekly_novelty['post_week']==8, 'p_value'].iloc[0]:.4f})")
    print("\nCancellation rates (post-launch):")
    print(cancel_df.to_string(index=False))
    print("\nSaved CSVs in data/clean/ and 4 PNG charts in report/charts/.")


if __name__ == "__main__":
    main()
