# Zippto Night Owl — Late-Night Delivery Analysis

**AccioJob All India AI Open (Round 2 — Data Analyst / Gen AI)**  
**Author:** Sanskar Kale  
**Core Question:** Are late-night orders (00:00–04:00 IST) making or losing money, and should Zippto keep free night delivery?

## Live Links
- **Streamlit Dashboard link (+ Ask the Data Bonus):** [https://zippto-night-owl-analysis-3gckgqizrgnevtz5cjquqg.streamlit.app/](https://zippto-night-owl-analysis-3gckgqizrgnevtz5cjquqg.streamlit.app/)

- **Final Report & 1-Page CFO Memo (PDF):** *Add link to `report/Zippto_Night_Owl_Report.pdf` after upload*

## Key Recommendation
**End free delivery immediately, exit Gurugram and Hyderabad night operations, and keep Bengaluru and Mumbai open at the ₹25 delivery fee.**

- **Overall night unit economics:** −₹21.52 CM/order (−₹6.32 lakh over 8 post-launch weeks across all 896 store-nights) vs. Day +₹97.17 CM/order.
- **Loss concentration:** Gurugram (−₹2.65 lakh, 23.4 orders/store-night) and Hyderabad (−₹2.64 lakh, 22.6 orders/store-night) drive **83.8%** of total night losses; Bengaluru (45.0) and Mumbai (40.1) clear the **37.1 orders/store-night** break-even at the ₹25 fee.
- **Experiment & novelty effect:** Free delivery lifted 8-week night orders/user by **+14.85%**, but weekly lift decayed from **+36.57%** (Week 1) to **−0.03%** (Week 8, p = 0.994), while Night CM ex-store/user dropped **−₹12.48** (−30.96%). Day-order spillover was not statistically significant (+0.95%, p = 0.275).

## Answers to the 12 Business Questions
Definitions: **Night** = 00:00–03:59 IST · **Since launch** = ≥ 28 Sep 2026, 00:00 IST (Weeks 9–16).

| # | Question | Verified Answer |
| :--- | :--- | :--- |
| Q1 | Delivered orders after cleaning (all 16 weeks) | **316,981** |
| Q2 | Net GMV (GMV − refunds) by city since launch | 1. Bengaluru: **₹32,123,771.74** (58,749) · 2. Mumbai: **₹29,164,027.49** (53,326) · 3. Gurugram: **₹17,017,372.66** (31,009) · 4. Hyderabad: **₹16,815,852.52** (30,642) |
| Q3 | Share of orders since launch that are night | **16.89%** (29,343 / 173,726) |
| Q4 | AOV (GMV) of night and day orders since launch | Night: **₹475.08** (median ₹429.37) · Day: **₹575.30** (median ₹519.79) |
| Q5 | On-time % (`delivered <= promised`) since launch | Night: **80.31%** (23,566 / 29,343) · Day: **66.58%** (96,136 / 144,383) |
| Q6 | Contribution margin per order since launch | Night: **−₹21.52** (total −₹631,513.43) · Day: **₹97.17** (total ₹14,030,313.76) |
| Q7 | City with most negative CM per night order | **Hyderabad:** −₹52.14 / order (total −₹263,896.17) |
| Q8 | Night repeat rate (≥ 2 night orders) | **85.72%** (7,687 / 8,968) |
| Q9 | Refund rate (refunded GMV % of GMV) | Night: **2.72%** · Day: **1.81%** |
| Q10 | Duplicate order rows removed | **3,702** (1,133 exact + 2,569 cross-system/spelling) |
| Q11 | Raw rows with timestamps stamped in UTC | **102,224** (30.04% of 340,249 raw rows; `legacy_pos`) |
| Q12 | Night orders / user (`free_delivery` vs. `control`) | Free: **0.7467** (15,754 / 21,098) · Control: **0.6501** (13,589 / 20,902) · Lift: **+14.85%** |

## Repository Structure
```text
zippto-night-owl-analysis/
├── app/
│   └── app.py                # Streamlit dashboard + Ask the Data (DuckDB) tab
├── data/
│   ├── raw/                  # Small config/dimension files (orders.csv kept local)
│   └── clean/                # Clean Parquet outputs & verified summary CSVs
├── report/
│   ├── charts/               # 4 report charts (300 DPI PNG)
│   └── Zippto_Night_Owl_Report.pdf
├── sql/
│   └── queries.sql           # DuckDB SQL for Q1–Q12
├── src/
│   ├── clean_data.py         # Cleaning & assertion pipeline
│   ├── verify_questions.py   # DuckDB vs. pandas verification for Q1–Q12
│   └── analyze_and_plot.py   # Unit economics, experiment readout & charts
├── .gitignore
├── requirements.txt
└── README.md
```

## How to Reproduce Locally
1. Place `orders.csv` from `zippto_night_owl_v1_1.zip` into `data/raw/`.
2. Install packages: `python -m pip install -r requirements.txt`
3. Run pipeline & dashboard:
   - `python src/clean_data.py`
   - `python src/verify_questions.py`
   - `python src/analyze_and_plot.py`
   - `python -m streamlit run app/app.py`
