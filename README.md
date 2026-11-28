# E-Commerce Customer LTV & Churn Prediction (Online Retail II)

This project analyzes 1.07M real UK online retail transactions (`Online Retail II`) to predict 180-day customer churn and Customer Lifetime Value (LTV).  
It combines **customer analytics** (ERP data audit, cohort retention, Pareto revenue concentration, RFM segmentation) with **machine learning** (leakage-free 180-day time split, churn classification, LTV regression, permutation importance) and **business recommendations** (churn risk quintiles and a retention action matrix).

---

## Project Structure

```text
ecommerce-ltv-churn/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                            # Put online_retail_II.csv here (ignored by Git)
│   └── processed/                      # Clean customer dataset & test predictions
├── figures/                            # Saved charts for reporting
├── src/
│   ├── __init__.py
│   └── data_prep.py                    # Data audit, cleaning, and 180-day Time Split
├── 01_data_audit_and_analytics.ipynb   # Data audit, Cohort Retention, Pareto, RFM
├── 02_ltv_and_churn_modeling.ipynb     # Churn & LTV models, R² diagnostics, Permutation Importance
└── 03_business_impact.ipynb            # Churn risk quintiles, LTV x Churn retention matrix
```

---

## How the Project Works

1. **Data Audit & Cleaning (`src/data_prep.py`, Notebook 01)**
   - Checked 1,067,371 raw rows and removed system errors: 34,335 duplicate rows (from overlapping December 2010 sheets), 243,007 rows without `Customer ID`, 6 bad-debt adjustments (`Invoice` starting with `A`), 3,662 non-product `StockCode` rows (`POST`, `M`, `BANK CHARGES`, `TEST001`, etc.), and 6,207 rows with `Price <= 0`.
   - Kept **794,163** clean rows (`74.4%`) for customer features and analytics.
2. **180-Day Time Split (No Data Leakage)**
   - Split transactions at `cutoff_date = 2011-06-12` (`max(InvoiceDate) - 180 days`).
   - Built **12 customer features** using only `past` data (`orders_count`, `past_rev`, `net_items`, `cancel_count`, `avg_check`, `avg_items_per_order`, `lifetime`, `recency_days`, `rev_last_180d`, `orders_last_180d`, `n_unique_products`, `Country`).
   - Built two targets using only `future` data:
     - `LTV`: net revenue in the next 180 days, clipped at 0 (£)
     - `Churn`: `1` if the customer made no valid purchases in the next 180 days, `0` otherwise
   - Final customer table: **4,936 customers**, **0 missing values**, balanced classes (`52.0%` active / `48.0%` churned).
3. **Analytics & Modeling (Notebooks 01–02)**
   - **Analytics:** Monthly cohort retention heatmap, Pareto revenue share, and RFM segmentation.
   - **Churn Classification:** Compared `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, and `MLPClassifier` using `StratifiedKFold`, `Pipeline`, and `ColumnTransformer`.
   - **LTV Regression:** Tested `R²` stability across 8 random splits to show the effect of wholesale outliers, and compared models using **CV MAE / Test MAE / Test MedAE / Test RMSE / Test R²**.
   - **Feature Importance:** Used `permutation_importance` on test data to identify key drivers.
4. **Business Impact (Notebook 03)**
   - **Churn Risk Quintiles & Capture Rate:** Split test customers into 5 equal risk groups (20% each) by predicted churn probability to measure actual churn rate and share of churners captured per group.
   - **Retention Matrix (`Predicted LTV × Churn Risk`):** Grouped test customers by predicted LTV and churn risk to prioritize retention effort.

---

## Key Results

### 1. Customer Analytics (Notebook 01)
- **Cohort Retention:** Average **Month+1 retention is 21.3%**, **Month+3 is 22.0%**, and **Month+6 is 18.5%**, showing that the sharpest drop happens immediately after the first purchase.
- **Revenue Concentration (Pareto):** **Top 1%** of customers generate **29.3%** of historical revenue, **Top 5%** generate **49.6%**, and **Top 20%** generate **75.3%**. In the future 180-day window, 48.1% of customers churn (`LTV = 0`), median LTV is £90.90, while 43 wholesale buyers (> £10,000) pull the mean up to £854.58 (max £167,527.67).
- **RFM Segments:**
  - **Champions** (1,534 customers): **77.2%** of historical revenue, avg future LTV **£2,220.9**, actual churn **15.3%**.
  - **At Risk** (983 customers): **14.9%** of historical revenue, avg future LTV **£385.4**, actual churn **54.6%**.
  - **Hibernating** (1,484 customers): only **3.8%** of historical revenue, avg future LTV **£91.2**, actual churn **~80%**.

![Cohort Retention Heatmap](figures/cohort_retention.png)
![Pareto Revenue Concentration](figures/pareto_summary.png)
![RFM Segments](figures/rfm_segment.png)

### 2. Churn Classification (Notebook 02)

| Model | CV Accuracy | Test Accuracy | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|
| **MLPClassifier** | **0.735** | 0.729 | **0.729** | **0.814** | **0.778** |
| **GradientBoostingClassifier** | 0.733 | 0.729 | 0.728 | 0.813 | 0.771 |
| **RandomForestClassifier** | **0.735** | **0.730** | **0.729** | 0.812 | 0.772 |
| LogisticRegression | 0.724 | 0.724 | 0.721 | 0.799 | 0.767 |
| DummyClassifier (baseline) | 0.521 | 0.520 | 0.000 | 0.500 | 0.480 |

- All ML models beat the majority baseline by **+20–21 percentage points** in Accuracy and **+0.30–0.31** in ROC-AUC.
- **Top Churn Drivers (`permutation_importance`, ROC-AUC drop):** `recency_days` (`0.1088`, by far the strongest signal), followed by `rev_last_180d` (`0.0126`) and `net_items` (`0.0100`).

![Churn ROC and PR Curves](figures/churn_roc_pr.png)
![Churn Feature Importance](figures/feature_importance_churn.png)

### 3. LTV Regression & `R²` Sensitivity (Notebook 02)

| Model | CV R² | CV MAE (£) | Test MAE (£) | Test MedAE (£) | Test RMSE (£) | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| **Lasso** | 0.520 | 604.0 | **524.0** | **165.5** | 2,008.1 | 0.850 |
| **Ridge** | 0.557 | 606.1 | 532.0 | 205.3 | **1,550.7** | **0.911** |
| **GradientBoostingRegressor (Huber)** | 0.545 | **561.8** | 540.4 | 193.4 | 2,042.9 | 0.845 |
| RandomForestRegressor | 0.512 | 606.7 | 561.3 | 205.6 | 1,988.7 | 0.853 |
| MLPRegressor | **0.586** | 642.7 | 561.9 | 219.5 | 1,985.1 | 0.854 |
| DummyRegressor (median) | -0.037 | 851.0 | 858.5 | 90.7 | 5,247.9 | -0.022 |

- **Why `R²` fluctuates:** Across 8 different `random_state` splits, `Test R²` for `GradientBoosting (Huber)` jumped from **0.723 to 0.942** depending on which wholesale outliers (> £100k) landed in the test set, while `Test MedAE` stayed stable in a narrow band (**£164.1 – £199.0**). Because of this heavy tail, **MAE and MedAE** are much more reliable metrics than `R²` for LTV.
- **Top LTV Drivers (`permutation_importance`, MAE increase in £):** `rev_last_180d` (**+£239.2**) and `past_rev` (**+£210.7**) dominate the predictions, followed by `orders_count` (+£30.1) and `net_items` (+£29.6).

![LTV Feature Importance](figures/feature_importance_ltv.png)

---

## Business Impact & Recommendations (Notebook 03)

### 1. Churn Risk Quintiles
- **Top 20% Highest Risk group** (244 test customers): **85.2%** actual churn rate, capturing **35.1%** of all actual churners (208 of 592).
- **Bottom 20% Lowest Risk group** (247 test customers): only **6.5%** actual churn rate, with the highest average predicted LTV (**£2,806.9**).

![Churn Risk Quintiles](figures/churn_risk_quintiles.png)

### 2. Retention Action Matrix (`Predicted LTV × Churn Risk`)

| Group | Test Customers | Predicted LTV (£) | Avg Churn Risk | Recommended Action |
|---|---:|---:|---:|---|
| **Loyal VIP** | 301 | £754,855 (79.9%) | 12.2% | VIP loyalty perks / early access (avoid unnecessary discounts) |
| **Loyal Regular** | 294 | £103,836 (11.0%) | 35.4% | Cross-sell / upsell recommendations to grow into VIPs |
| **Regular At Risk** | 324 | £59,085 (6.3%) | 63.5% | Automated win-back email / time-limited discount |
| **Low-Value** | 307 | £21,061 (2.2%) | 78.9% | Low-cost automated touchpoints only (protect margin) |
| **VIP At Risk** | 8 | £5,686 (0.6%) | 69.0% | Personal account-manager outreach / tailored retention offer |

![Retention Action Matrix](figures/ltv_churn_matrix.png)

---

## How to Run Locally

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install packages
pip install -r requirements.txt

# 3. Download Online Retail II from UCI and put it in data/raw/online_retail_II.csv

# 4. Run the notebooks in order (01 -> 02 -> 03)
jupyter notebook
```
