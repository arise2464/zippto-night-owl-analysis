-- =====================================================================
-- Zippto Night Owl — DuckDB SQL for All 12 Business Questions (Q1–Q12)
-- Run from project root: zippto-night-owl-analysis/
-- Definitions (from questions.md & cost_sheet.json):
--   Night        = 00:00–03:59 IST (hour < 4)
--   Since launch = >= 2026-09-28 00:00:00 IST (post-launch Weeks 9–16)
--   Net revenue  = 0.22 * (gmv - discount) + delivery_fee
-- =====================================================================

-- Base views (cleaning pipeline matching src/clean_data.py)
CREATE OR REPLACE TEMP VIEW raw_orders AS
SELECT *
FROM read_csv_auto('data/raw/orders.csv', types={'created_at': 'VARCHAR'});

CREATE OR REPLACE TEMP VIEW standardized AS
SELECT
    order_id,
    customer_id,
    store_id,
    rider_id,
    CASE LOWER(TRIM(city))
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr'       THEN 'Bengaluru'
        WHEN 'mumbai'    THEN 'Mumbai'
        WHEN 'bombay'    THEN 'Mumbai'
        WHEN 'gurugram'  THEN 'Gurugram'
        WHEN 'gurgaon'   THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd'       THEN 'Hyderabad'
    END AS city,
    CASE
        WHEN source_system = 'legacy_pos'
            THEN (TRY_CAST(created_at AS TIMESTAMPTZ) AT TIME ZONE 'Asia/Kolkata')::TIMESTAMP
        ELSE TRY_CAST(created_at AS TIMESTAMP)
    END AS ist_ts,
    source_system,
    status,
    gmv,
    discount,
    delivery_fee,
    promo_code,
    promised_minutes,
    delivered_minutes,
    is_test
FROM raw_orders;

CREATE OR REPLACE TEMP VIEW dedup AS
SELECT * EXCLUDE (rn)
FROM (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY order_id, status
            ORDER BY source_system, ist_ts
        ) AS rn
    FROM standardized
)
WHERE rn = 1;

CREATE OR REPLACE TEMP VIEW refunds AS
SELECT
    REPLACE(order_id, '-R', '') AS parent_order_id,
    -SUM(gmv) AS refund_amt
FROM dedup
WHERE status = 'REFUNDED' AND NOT is_test
GROUP BY 1;

CREATE OR REPLACE TEMP VIEW delivered AS
SELECT
    d.*,
    COALESCE(r.refund_amt, 0.0) AS refund_amt,
    d.gmv - COALESCE(r.refund_amt, 0.0) AS net_gmv,
    EXTRACT(HOUR FROM d.ist_ts)::INT AS hour,
    (EXTRACT(HOUR FROM d.ist_ts) < 4) AS is_night,
    (d.ist_ts >= TIMESTAMP '2026-09-28 00:00:00') AS post_launch,
    (d.delivered_minutes <= d.promised_minutes) AS on_time
FROM dedup d
LEFT JOIN refunds r
    ON d.order_id = r.parent_order_id
WHERE d.status = 'DELIVERED' AND NOT d.is_test;

CREATE OR REPLACE TEMP VIEW store_nights AS
SELECT
    s.store_id,
    s.city,
    gs.dt::DATE AS night_date,
    2300.0 AS store_cost
FROM read_csv_auto('data/raw/stores.csv') s
CROSS JOIN generate_series(DATE '2026-09-28', DATE '2026-11-22', INTERVAL 1 DAY) AS gs(dt)
WHERE s.night_enabled;

-- ---------------------------------------------------------------------
-- Q1: Delivered orders after cleaning (all 16 weeks)
-- ---------------------------------------------------------------------
SELECT COUNT(*) AS delivered_orders
FROM delivered;

-- ---------------------------------------------------------------------
-- Q2: Net GMV (GMV minus refunds) by city since launch, ranked
-- ---------------------------------------------------------------------
SELECT
    city,
    COUNT(*) AS orders,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amt), 2) AS refunds,
    ROUND(SUM(net_gmv), 2) AS net_gmv
FROM delivered
WHERE post_launch
GROUP BY 1
ORDER BY net_gmv DESC;

-- ---------------------------------------------------------------------
-- Q3: Share of orders since launch that are night orders (%)
-- ---------------------------------------------------------------------
SELECT
    SUM(CASE WHEN is_night THEN 1 ELSE 0 END) AS night_orders,
    COUNT(*) AS total_orders,
    ROUND(100.0 * AVG(CASE WHEN is_night THEN 1 ELSE 0 END), 2) AS night_order_share_pct
FROM delivered
WHERE post_launch;

-- ---------------------------------------------------------------------
-- Q4: Average order value (GMV) of night and day orders since launch
-- ---------------------------------------------------------------------
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_gmv,
    ROUND(MEDIAN(gmv), 2) AS median_gmv
FROM delivered
WHERE post_launch
GROUP BY 1
ORDER BY 1 DESC;

-- ---------------------------------------------------------------------
-- Q5: On-time % (delivered <= promised) for night and day since launch
-- ---------------------------------------------------------------------
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    SUM(CASE WHEN on_time THEN 1 ELSE 0 END) AS on_time_orders,
    COUNT(*) AS total_orders,
    ROUND(100.0 * AVG(CASE WHEN on_time THEN 1 ELSE 0 END), 2) AS on_time_pct
FROM delivered
WHERE post_launch
GROUP BY 1
ORDER BY 1 DESC;

-- ---------------------------------------------------------------------
-- Q6: Contribution margin per order (night vs day) since launch,
--     including all night-enabled store-nights (even zero-order nights)
-- ---------------------------------------------------------------------
WITH ord_cm AS (
    SELECT
        d.is_night,
        COUNT(*) AS orders,
        SUM(0.22 * (d.gmv - d.discount) + d.delivery_fee - rc.rider_cost_per_order - 7.0) AS cm_ex_store
    FROM delivered d
    JOIN read_csv_auto('data/raw/cost_rider_by_hour.csv') rc
        ON d.hour = rc.hour
    WHERE d.post_launch
    GROUP BY 1
),
total_sc AS (
    SELECT SUM(store_cost) AS night_store_cost
    FROM store_nights
)
SELECT
    CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS period,
    o.orders,
    ROUND(o.cm_ex_store, 2) AS cm_ex_store,
    ROUND(CASE WHEN o.is_night THEN t.night_store_cost ELSE 0.0 END, 2) AS store_cost,
    ROUND(o.cm_ex_store - CASE WHEN o.is_night THEN t.night_store_cost ELSE 0.0 END, 2) AS total_cm,
    ROUND(
        (o.cm_ex_store - CASE WHEN o.is_night THEN t.night_store_cost ELSE 0.0 END) / o.orders,
        2
    ) AS cm_per_order
FROM ord_cm o
CROSS JOIN total_sc t
ORDER BY 1 DESC;

-- ---------------------------------------------------------------------
-- Q7: City with most negative contribution margin per night order
-- ---------------------------------------------------------------------
WITH city_ord AS (
    SELECT
        d.city,
        COUNT(*) AS night_orders,
        SUM(0.22 * (d.gmv - d.discount) + d.delivery_fee - rc.rider_cost_per_order - 7.0) AS cm_ex_store
    FROM delivered d
    JOIN read_csv_auto('data/raw/cost_rider_by_hour.csv') rc
        ON d.hour = rc.hour
    WHERE d.post_launch AND d.is_night
    GROUP BY 1
),
city_sc AS (
    SELECT city, COUNT(*) AS store_nights, SUM(store_cost) AS total_store_cost
    FROM store_nights
    GROUP BY 1
)
SELECT
    s.city,
    COALESCE(o.night_orders, 0) AS night_orders,
    s.store_nights,
    ROUND(COALESCE(o.cm_ex_store, 0.0) - s.total_store_cost, 2) AS total_night_cm,
    ROUND((COALESCE(o.cm_ex_store, 0.0) - s.total_store_cost) / NULLIF(o.night_orders, 0), 2) AS night_cm_per_order
FROM city_sc s
LEFT JOIN city_ord o
    ON s.city = o.city
ORDER BY night_cm_per_order ASC;

-- ---------------------------------------------------------------------
-- Q8: Night repeat rate (% of night customers with >= 2 night orders)
-- ---------------------------------------------------------------------
WITH cust_night AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM delivered
    WHERE post_launch AND is_night
    GROUP BY 1
)
SELECT
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS repeat_customers,
    COUNT(*) AS night_customers,
    ROUND(100.0 * AVG(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END), 2) AS repeat_rate_pct
FROM cust_night;

-- ---------------------------------------------------------------------
-- Q9: Refund rate (refunded GMV as % of GMV) for night vs day since launch
-- ---------------------------------------------------------------------
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    ROUND(SUM(refund_amt), 2) AS refunded_gmv,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(100.0 * SUM(refund_amt) / SUM(gmv), 2) AS refund_rate_gmv_pct
FROM delivered
WHERE post_launch
GROUP BY 1
ORDER BY 1 DESC;

-- ---------------------------------------------------------------------
-- Q10: Duplicate order rows removed (after city + IST standardization)
-- ---------------------------------------------------------------------
SELECT
    (SELECT COUNT(*) FROM raw_orders) AS raw_rows,
    (SELECT COUNT(*) FROM dedup) AS dedup_rows,
    (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM dedup) AS duplicates_removed;

-- ---------------------------------------------------------------------
-- Q11: Raw rows with timestamps stamped in UTC
-- ---------------------------------------------------------------------
SELECT COUNT(*) AS raw_utc_rows
FROM raw_orders
WHERE source_system = 'legacy_pos';

-- ---------------------------------------------------------------------
-- Q12: Experiment — night orders per assigned user & % lift
-- ---------------------------------------------------------------------
WITH grp AS (
    SELECT
        e.experiment_group,
        COUNT(*) AS assigned_users,
        COALESCE(SUM(d.night_orders), 0) AS total_night_orders,
        COALESCE(SUM(d.night_orders), 0)::DOUBLE / COUNT(*) AS night_orders_per_user
    FROM read_csv_auto('data/raw/experiment_assignment.csv') e
    LEFT JOIN (
        SELECT customer_id, COUNT(*) AS night_orders
        FROM delivered
        WHERE post_launch AND is_night
        GROUP BY 1
    ) d ON e.customer_id = d.customer_id
    GROUP BY 1
)
SELECT
    experiment_group,
    assigned_users,
    total_night_orders,
    ROUND(night_orders_per_user, 4) AS night_orders_per_user,
    ROUND(
        100.0 * (
            (SELECT night_orders_per_user FROM grp WHERE experiment_group = 'free_delivery')
            / (SELECT night_orders_per_user FROM grp WHERE experiment_group = 'control')
            - 1
        ),
        2
    ) AS lift_pct
FROM grp
ORDER BY experiment_group;
