import json
import os
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SQL_PATH = ROOT / "sql" / "queries.sql"
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"

QUESTIONS = {
    "Q1": "How many delivered orders are there after cleaning (all 16 weeks)?",
    "Q2": "What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.",
    "Q3": "What share of orders since launch are night orders (%)?",
    "Q4": "What is the average order value (GMV) of night orders and day orders since launch?",
    "Q5": "What is the on-time % (delivered <= promised minutes) for night and day since launch?",
    "Q6": "What is the contribution margin per order for night and day since launch (incl. zero-order store-nights)?",
    "Q7": "Which city has the most negative contribution margin per night order?",
    "Q8": "What is the night repeat rate (% of night customers with >= 2 night orders since launch)?",
    "Q9": "What is the refund rate (refunded GMV as % of GMV) for night and day since launch?",
    "Q10": "How many duplicate order rows did you remove?",
    "Q11": "How many raw rows have timestamps stamped in UTC?",
    "Q12": "Experiment: night orders per assigned user (free_delivery vs control) and % lift?",
}


def split_sql_statements(sql_text: str) -> list[str]:
    stmts = []
    buf = []
    for line in sql_text.splitlines():
        buf.append(line)
        if not line.strip().startswith("--") and ";" in line:
            chunk = "\n".join(buf).strip()
            executable = "\n".join(
                ln for ln in chunk.splitlines() if not ln.strip().startswith("--")
            ).strip()
            if executable:
                stmts.append(chunk)
            buf = []
    return stmts


def strip_comments(sql_chunk: str) -> str:
    return "\n".join(
        ln for ln in sql_chunk.splitlines() if not ln.strip().startswith("--")
    ).strip()


def format_answer(q_id: str, df: pd.DataFrame) -> str:
    if q_id == "Q1":
        return f"{int(df['delivered_orders'].iloc[0]):,}"
    if q_id == "Q2":
        parts = [
            f"{i}. {row['city']}: Rs {row['net_gmv']:,.2f} ({int(row['orders']):,} orders)"
            for i, (_, row) in enumerate(df.iterrows(), start=1)
        ]
        return " | ".join(parts)
    if q_id == "Q3":
        r = df.iloc[0]
        return f"{r['night_order_share_pct']:.2f}% ({int(r['night_orders']):,} / {int(r['total_orders']):,})"
    if q_id == "Q4":
        n = df.loc[df["period"] == "Night"].iloc[0]
        d = df.loc[df["period"] == "Day"].iloc[0]
        return f"Night: Rs {n['aov_gmv']:.2f} (median Rs {n['median_gmv']:.2f}) | Day: Rs {d['aov_gmv']:.2f} (median Rs {d['median_gmv']:.2f})"
    if q_id == "Q5":
        n = df.loc[df["period"] == "Night"].iloc[0]
        d = df.loc[df["period"] == "Day"].iloc[0]
        return f"Night: {n['on_time_pct']:.2f}% ({int(n['on_time_orders']):,} / {int(n['total_orders']):,}) | Day: {d['on_time_pct']:.2f}% ({int(d['on_time_orders']):,} / {int(d['total_orders']):,})"
    if q_id == "Q6":
        n = df.loc[df["period"] == "Night"].iloc[0]
        d = df.loc[df["period"] == "Day"].iloc[0]
        return f"Night: Rs {n['cm_per_order']:.2f} (total Rs {n['total_cm']:,.2f}) | Day: Rs {d['cm_per_order']:.2f} (total Rs {d['total_cm']:,.2f})"
    if q_id == "Q7":
        r = df.iloc[0]
        return f"{r['city']}: Rs {r['night_cm_per_order']:.2f}/order (total Rs {r['total_night_cm']:,.2f})"
    if q_id == "Q8":
        r = df.iloc[0]
        return f"{r['repeat_rate_pct']:.2f}% ({int(r['repeat_customers']):,} / {int(r['night_customers']):,})"
    if q_id == "Q9":
        n = df.loc[df["period"] == "Night"].iloc[0]
        d = df.loc[df["period"] == "Day"].iloc[0]
        return f"Night: {n['refund_rate_gmv_pct']:.2f}% | Day: {d['refund_rate_gmv_pct']:.2f}%"
    if q_id == "Q10":
        return f"{int(df['duplicates_removed'].iloc[0]):,}"
    if q_id == "Q11":
        return f"{int(df['raw_utc_rows'].iloc[0]):,}"
    if q_id == "Q12":
        f_row = df.loc[df["experiment_group"] == "free_delivery"].iloc[0]
        c_row = df.loc[df["experiment_group"] == "control"].iloc[0]
        return (
            f"Free delivery: {f_row['night_orders_per_user']:.4f} "
            f"({int(f_row['total_night_orders']):,} / {int(f_row['assigned_users']):,}) | "
            f"Control: {c_row['night_orders_per_user']:.4f} "
            f"({int(c_row['total_night_orders']):,} / {int(c_row['assigned_users']):,}) | "
            f"Lift: +{f_row['lift_pct']:.2f}%"
        )
    return str(df.to_dict(orient="records"))


def main() -> None:
    # Ensure relative paths inside sql/queries.sql resolve from project root
    os.chdir(ROOT)

    sql_text = SQL_PATH.read_text(encoding="utf-8")
    stmts = split_sql_statements(sql_text)

    con = duckdb.connect()
    results = {}
    clean_queries = {}

    for stmt in stmts:
        match = re.search(r"--\s*(Q\d+):", stmt)
        exec_sql = strip_comments(stmt)
        if not match:
            con.execute(exec_sql)
        else:
            q_id = match.group(1)
            results[q_id] = con.execute(exec_sql).df()
            clean_queries[q_id] = exec_sql

    assert list(results.keys()) == [f"Q{i}" for i in range(1, 13)], (
        f"Expected Q1..Q12, got {list(results.keys())}"
    )

    # Cross-verify against pandas outputs from data/clean/
    delivered = pd.read_parquet(CLEAN_DIR / "delivered.parquet")
    store_nights = pd.read_parquet(CLEAN_DIR / "store_nights.parquet")
    exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
    raw_orders = pd.read_csv(RAW_DIR / "orders.csv", usecols=["source_system"])
    waterfall = pd.read_csv(CLEAN_DIR / "audit_waterfall.csv")

    pl = delivered[delivered["post_launch"]]
    pl_n = pl[pl["is_night"]]
    pl_d = pl[~pl["is_night"]]

    # Q1
    assert int(results["Q1"]["delivered_orders"].iloc[0]) == len(delivered)

    # Q2
    pd_q2 = pl.groupby("city")["net_gmv"].sum().sort_values(ascending=False)
    for _, row in results["Q2"].iterrows():
        assert np.isclose(row["net_gmv"], pd_q2[row["city"]], atol=0.02), f"Q2 mismatch: {row['city']}"

    # Q3
    assert np.isclose(results["Q3"]["night_order_share_pct"].iloc[0], 100.0 * pl["is_night"].mean(), atol=0.01)

    # Q4
    assert np.isclose(results["Q4"].loc[results["Q4"]["period"] == "Night", "aov_gmv"].iloc[0], pl_n["gmv"].mean(), atol=0.01)
    assert np.isclose(results["Q4"].loc[results["Q4"]["period"] == "Day", "aov_gmv"].iloc[0], pl_d["gmv"].mean(), atol=0.01)

    # Q5
    assert np.isclose(results["Q5"].loc[results["Q5"]["period"] == "Night", "on_time_pct"].iloc[0], 100.0 * pl_n["on_time"].mean(), atol=0.01)
    assert np.isclose(results["Q5"].loc[results["Q5"]["period"] == "Day", "on_time_pct"].iloc[0], 100.0 * pl_d["on_time"].mean(), atol=0.01)

    # Q6
    pd_n_cm = (pl_n["cm_ex_store"].sum() - store_nights["store_cost"].sum()) / len(pl_n)
    pd_d_cm = pl_d["cm_ex_store"].mean()
    assert np.isclose(results["Q6"].loc[results["Q6"]["period"] == "Night", "cm_per_order"].iloc[0], pd_n_cm, atol=0.01)
    assert np.isclose(results["Q6"].loc[results["Q6"]["period"] == "Day", "cm_per_order"].iloc[0], pd_d_cm, atol=0.01)

    # Q7
    sc_city = store_nights.groupby("city")["store_cost"].sum()
    pd_q7 = ((pl_n.groupby("city")["cm_ex_store"].sum() - sc_city) / pl_n.groupby("city")["order_id"].count()).sort_values()
    assert results["Q7"]["city"].iloc[0] == pd_q7.index[0]
    assert np.isclose(results["Q7"]["night_cm_per_order"].iloc[0], pd_q7.iloc[0], atol=0.01)

    # Q8
    cn = pl_n.groupby("customer_id").size()
    assert np.isclose(results["Q8"]["repeat_rate_pct"].iloc[0], 100.0 * (cn >= 2).mean(), atol=0.01)

    # Q9
    assert np.isclose(results["Q9"].loc[results["Q9"]["period"] == "Night", "refund_rate_gmv_pct"].iloc[0], 100.0 * pl_n["refund_amt"].sum() / pl_n["gmv"].sum(), atol=0.01)
    assert np.isclose(results["Q9"].loc[results["Q9"]["period"] == "Day", "refund_rate_gmv_pct"].iloc[0], 100.0 * pl_d["refund_amt"].sum() / pl_d["gmv"].sum(), atol=0.01)

    # Q10 & Q11
    pd_dupes = abs(int(waterfall.loc[waterfall["step"].str.startswith("2."), "rows_removed"].iloc[0]))
    assert int(results["Q10"]["duplicates_removed"].iloc[0]) == pd_dupes
    assert int(results["Q11"]["raw_utc_rows"].iloc[0]) == int((raw_orders["source_system"] == "legacy_pos").sum())

    # Q12
    u = exp.merge(cn.rename("n"), on="customer_id", how="left")
    u["n"] = u["n"].fillna(0)
    f_opu = u.loc[u["experiment_group"] == "free_delivery", "n"].mean()
    c_opu = u.loc[u["experiment_group"] == "control", "n"].mean()
    pd_lift = 100.0 * (f_opu / c_opu - 1.0)
    q12 = results["Q12"]
    assert np.isclose(q12.loc[q12["experiment_group"] == "free_delivery", "night_orders_per_user"].iloc[0], f_opu, atol=0.0001)
    assert np.isclose(q12.loc[q12["experiment_group"] == "control", "night_orders_per_user"].iloc[0], c_opu, atol=0.0001)
    assert np.isclose(q12["lift_pct"].iloc[0], pd_lift, atol=0.01)

    # Export answer_table.csv
    rows = []
    print("ALL 12 QUESTIONS MATCH (DUCKDB == PANDAS)!\n")
    for i in range(1, 13):
        q_id = f"Q{i}"
        ans = format_answer(q_id, results[q_id])
        print(f"{q_id}: {ans}")
        rows.append(
            {
                "q_num": q_id,
                "question": QUESTIONS[q_id],
                "answer": ans,
                "sql_query": clean_queries[q_id],
            }
        )

    out_path = CLEAN_DIR / "answer_table.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved answer table to: {out_path}")


if __name__ == "__main__":
    main()
