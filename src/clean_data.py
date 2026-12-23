import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

LAUNCH_TS = pd.Timestamp("2026-09-28 00:00:00")
START_DATE = pd.Timestamp("2026-08-03")
END_DATE = pd.Timestamp("2026-11-22")

CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def main() -> None:
    orders = pd.read_csv(RAW_DIR / "orders.csv")
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    riders = pd.read_csv(RAW_DIR / "riders.csv")
    exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
    rider_cost = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")
    with open(RAW_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    gm_rate = float(cost_sheet["gross_margin_on_goods"])
    pkg_cost = float(cost_sheet["packaging_cost_per_order"])
    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    # Snapshot raw metrics before mutating orders
    raw_rows = len(orders)
    raw_exact_dupes = int(orders.duplicated(keep="first").sum())
    raw_utc_rows = int((orders["source_system"] == "legacy_pos").sum())
    raw_city_variants = int(orders["city"].nunique())
    raw_test_rows = int(orders["is_test"].sum())
    assert (
        orders["created_at"].str.endswith("Z") == (orders["source_system"] == "legacy_pos")
    ).all(), "source_system and trailing Z mismatch"

    # 1. Convert UTC (legacy_pos) -> IST; keep app timestamps in IST
    is_utc = orders["source_system"] == "legacy_pos"
    ist_app = pd.to_datetime(orders["created_at"].where(~is_utc), format="%Y-%m-%d %H:%M:%S")
    ist_utc = (
        pd.to_datetime(
            orders["created_at"].where(is_utc),
            format="%Y-%m-%dT%H:%M:%SZ",
            utc=True,
        )
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )
    orders["ist_ts"] = ist_app.fillna(ist_utc)
    assert orders["ist_ts"].isna().sum() == 0, "Null timestamps after IST conversion"

    # 2. Standardize city names (13 raw variants -> 4 canonical cities)
    orders["city_raw"] = orders["city"]
    orders["city"] = orders["city"].str.strip().str.lower().map(CITY_MAP)
    assert orders["city"].isna().sum() == 0, "Unmapped city spelling found"

    # 3. Deduplicate on canonicalized (order_id, status)
    dedup = (
        orders.sort_values(["order_id", "status", "source_system", "created_at"])
        .drop_duplicates(subset=["order_id", "status"], keep="first")
        .copy()
    )
    dupes_removed = raw_rows - len(dedup)
    non_meta_cols = [
        "order_id",
        "customer_id",
        "store_id",
        "rider_id",
        "city",
        "ist_ts",
        "status",
        "gmv",
        "discount",
        "delivery_fee",
        "promo_code",
        "promised_minutes",
        "delivered_minutes",
        "is_test",
    ]
    assert int(orders.duplicated(subset=non_meta_cols, keep="first").sum()) == dupes_removed
    assert dupes_removed == 3702

    # 4. Drop QA test orders
    test_rows_post_dedup = int(dedup["is_test"].sum())
    non_test = dedup[~dedup["is_test"]].copy()
    assert test_rows_post_dedup == 900

    # Dimension integrity checks
    assert non_test["store_id"].isin(stores["store_id"]).all()
    assert non_test["rider_id"].isin(riders["rider_id"]).all()
    assert non_test["customer_id"].isin(customers["customer_id"]).all()
    store_city_chk = non_test.merge(stores[["store_id", "city"]], on="store_id", suffixes=("", "_s"))
    assert (store_city_chk["city"] == store_city_chk["city_s"]).all()

    # 5. Split statuses
    cancelled = non_test[non_test["status"] == "CANCELLED"].copy()
    refunds_raw = non_test[non_test["status"] == "REFUNDED"].copy()
    delivered = non_test[non_test["status"] == "DELIVERED"].copy()

    cancelled["hour"] = cancelled["ist_ts"].dt.hour
    cancelled["date"] = cancelled["ist_ts"].dt.normalize()
    cancelled["is_night"] = cancelled["hour"] < 4
    cancelled["post_launch"] = cancelled["ist_ts"] >= LAUNCH_TS
    cancelled["week_num"] = ((cancelled["date"] - START_DATE).dt.days // 7) + 1

    # 6. Aggregate negative REFUNDED (-R) rows onto parent DELIVERED orders
    refunds_raw["parent_order_id"] = refunds_raw["order_id"].str.replace(r"-R$", "", regex=True)
    assert refunds_raw["parent_order_id"].isin(delivered["order_id"]).all()
    assert refunds_raw["parent_order_id"].duplicated().sum() == 0

    ref_agg = (
        refunds_raw.groupby("parent_order_id", as_index=False)["gmv"]
        .sum()
        .rename(columns={"parent_order_id": "order_id", "gmv": "refund_signed"})
    )
    ref_agg["refund_amt"] = -ref_agg["refund_signed"]
    delivered = delivered.merge(ref_agg[["order_id", "refund_amt"]], on="order_id", how="left")
    delivered["refund_amt"] = delivered["refund_amt"].fillna(0.0)
    delivered["net_gmv"] = delivered["gmv"] - delivered["refund_amt"]

    # 7. Derived time, SLA, dimension joins, and unit economics
    delivered["hour"] = delivered["ist_ts"].dt.hour
    delivered["date"] = delivered["ist_ts"].dt.normalize()
    delivered["is_night"] = delivered["hour"] < 4
    delivered["post_launch"] = delivered["ist_ts"] >= LAUNCH_TS
    delivered["week_num"] = ((delivered["date"] - START_DATE).dt.days // 7) + 1
    delivered["post_week"] = np.where(delivered["post_launch"], delivered["week_num"] - 8, 0)
    delivered["on_time"] = delivered["delivered_minutes"] <= delivered["promised_minutes"]

    delivered = (
        delivered.merge(rider_cost, on="hour", how="left")
        .merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
        .merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")
        .merge(customers[["customer_id", "signup_date"]], on="customer_id", how="left")
    )

    delivered["packaging_cost"] = pkg_cost
    delivered["gross_margin_goods"] = gm_rate * (delivered["gmv"] - delivered["discount"])
    delivered["net_revenue"] = delivered["gross_margin_goods"] + delivered["delivery_fee"]
    delivered["cm_ex_store"] = (
        delivered["net_revenue"] - delivered["rider_cost_per_order"] - delivered["packaging_cost"]
    )

    # 8. Build full (night-enabled store x post-launch night) calendar
    night_stores = stores[stores["night_enabled"]][["store_id", "city"]].copy()
    post_dates = pd.date_range(LAUNCH_TS.normalize(), END_DATE, freq="D")
    store_nights = (
        night_stores.assign(_k=1)
        .merge(pd.DataFrame({"date": post_dates, "_k": 1}), on="_k")
        .drop(columns="_k")
    )
    sn_orders = (
        delivered[delivered["post_launch"] & delivered["is_night"]]
        .groupby(["store_id", "date"], as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            night_gmv=("gmv", "sum"),
            night_net_gmv=("net_gmv", "sum"),
            night_cm_ex_store=("cm_ex_store", "sum"),
        )
    )
    store_nights = store_nights.merge(sn_orders, on=["store_id", "date"], how="left").fillna(
        {"night_orders": 0, "night_gmv": 0.0, "night_net_gmv": 0.0, "night_cm_ex_store": 0.0}
    )
    store_nights["night_orders"] = store_nights["night_orders"].astype(int)
    store_nights["week_num"] = ((store_nights["date"] - START_DATE).dt.days // 7) + 1
    store_nights["post_week"] = store_nights["week_num"] - 8
    store_nights["store_cost"] = night_store_cost
    store_nights["store_cm_total"] = store_nights["night_cm_ex_store"] - store_nights["store_cost"]

    # 9. Final assertions
    assert len(delivered) == 316981
    assert len(cancelled) == 8661
    assert len(refunds_raw) == 10005
    assert len(store_nights) == 896
    assert (delivered["discount"] >= 0).all()
    assert (delivered["discount"] <= delivered["gmv"]).all()
    assert delivered.loc[~delivered["post_launch"], "is_night"].sum() == 0
    assert delivered.loc[delivered["is_night"], "night_enabled"].all()
    assert delivered["delivered_minutes"].isna().sum() == 0
    assert delivered["experiment_group"].isna().sum() == 0
    assert delivered["rider_cost_per_order"].isna().sum() == 0

    # Save clean outputs
    delivered.to_parquet(CLEAN_DIR / "delivered.parquet", index=False)
    cancelled.to_parquet(CLEAN_DIR / "cancelled.parquet", index=False)
    store_nights.to_parquet(CLEAN_DIR / "store_nights.parquet", index=False)

    waterfall = pd.DataFrame(
        [
            {
                "step": "1. Raw orders.csv",
                "rows_removed": 0,
                "rows_remaining": raw_rows,
                "note": f"{raw_utc_rows:,} legacy_pos UTC rows; {raw_city_variants} raw city spellings",
            },
            {
                "step": "2. Deduplicate after city + IST fix",
                "rows_removed": -dupes_removed,
                "rows_remaining": len(dedup),
                "note": f"{raw_exact_dupes:,} exact + {dupes_removed - raw_exact_dupes:,} cross-system/spelling",
            },
            {
                "step": "3. Remove QA test orders (is_test=True)",
                "rows_removed": -test_rows_post_dedup,
                "rows_remaining": len(non_test),
                "note": f"{raw_test_rows:,} raw test rows ({raw_test_rows - test_rows_post_dedup} were duplicates)",
            },
            {
                "step": "4. Split off CANCELLED orders",
                "rows_removed": -len(cancelled),
                "rows_remaining": len(delivered) + len(refunds_raw),
                "note": "Saved to cancelled.parquet",
            },
            {
                "step": "5. Join REFUNDED (-R) onto parent order",
                "rows_removed": -len(refunds_raw),
                "rows_remaining": len(delivered),
                "note": "10,005/10,005 matched; +6h timestamp offset avoided",
            },
        ]
    )
    waterfall.to_csv(CLEAN_DIR / "audit_waterfall.csv", index=False)

    pl = delivered[delivered["post_launch"]]
    pl_n = pl[pl["is_night"]]
    pl_d = pl[~pl["is_night"]]
    night_cm_po = (pl_n["cm_ex_store"].sum() - store_nights["store_cost"].sum()) / len(pl_n)
    day_cm_po = pl_d["cm_ex_store"].mean()

    print("CLEANING PASSED ALL ASSERTIONS")
    print(f"  Delivered (all 16w): {len(delivered):,}")
    print(f"  Post-launch total:   {len(pl):,} (Night: {len(pl_n):,}, Day: {len(pl_d):,})")
    print(f"  Night CM/order:      Rs {night_cm_po:.2f}")
    print(f"  Day CM/order:        Rs {day_cm_po:.2f}")
    print("\nWaterfall:")
    print(waterfall.to_string(index=False))


if __name__ == "__main__":
    main()
