# Customer Retention & Value Explorer

Streamlit app with two tabs:

- **Segment Explorer** — loads `customer_scores.csv`, splits customers into 6 segments by CLTR (value) x churn score (risk), and shows a summary table, a value-vs-risk scatter chart, and a filterable customer drill-down with a CSV export.
- **What-If Scorer** — pick a product, enter a customer's attributes, and get a churn probability from that product's trained model (extends the single-model demo `app.py` you started with).

## Files

| File | Purpose |
|---|---|
| `app.py` | The app |
| `requirements.txt` | Python deps for Streamlit Cloud |
| `customer_scores.csv` | Real customer data (~350,917 customers), exported from Snowflake's `AGGREGATE_RENEWAL_SCORES` table (see below for refresh instructions) |
| `churn_model_project_*.pkl`, `churn_encoder_*.pkl` | Trained models/encoders for the 5 products |

Note: `churn_model.pkl` and `churn_encoders.pkl` (the original single-product demo files) aren't used by this app and can be left out of the repo if you want to keep things tidy.

## Refreshing `customer_scores.csv`

The app has no live database connection — it just reads this file — so refreshing the data means re-exporting from Snowflake and pushing the updated file to GitHub. Cadence is up to you (e.g., monthly).

1. Make sure `AGGREGATE_RENEWAL_SCORES` is up to date (re-run cells 31–33 of `FinalProject-ChurnModel.ipynb` if needed).
2. Sanity-check the table has exactly one row per customer before exporting:
   ```sql
   SELECT COUNT(*) AS total_rows, COUNT(DISTINCT CUSTOMER_ID) AS unique_customers
   FROM AGGREGATE_RENEWAL_SCORES;
   ```
   These two numbers must match. If they don't, there's a join fanout upstream (this happened once already — see the `CustomerCLTR` CTE in cell 32, which must `GROUP BY customer_id` and `SUM(...)` before computing the CLTR ratio, not select raw per-row values).
3. Export with rounded precision to keep the file a reasonable size (full float64 precision roughly doubles the file for no benefit):
   ```sql
   SELECT
       CUSTOMER_ID,
       ROUND(HM_ARR, 2) AS HM_ARR, ROUND(HM_RENEWAL_PROB, 4) AS HM_RENEWAL_PROB,
       ROUND(DF_ARR, 2) AS DF_ARR, ROUND(DF_RENEWAL_PROB, 4) AS DF_RENEWAL_PROB,
       ROUND(WT_ARR, 2) AS WT_ARR, ROUND(WT_RENEWAL_PROB, 4) AS WT_RENEWAL_PROB,
       ROUND(ML_ARR, 2) AS ML_ARR, ROUND(ML_RENEWAL_PROB, 4) AS ML_RENEWAL_PROB,
       ROUND(PH_ARR, 2) AS PH_ARR, ROUND(PH_RENEWAL_PROB, 4) AS PH_RENEWAL_PROB,
       CUSTOMER_CLTR,
       ROUND(AGG_RENEWAL_SCORE, 4) AS AGG_RENEWAL_SCORE,
       ROUND(AGG_CHURN_SCORE, 4) AS AGG_CHURN_SCORE,
       CHURN_QUARTILE
   FROM AGGREGATE_RENEWAL_SCORES
   ORDER BY CUSTOMER_ID;
   ```
4. Download the results as CSV from Snowsight, save as `customer_scores.csv`, and overwrite the file in the repo root.
5. Push to GitHub. If the file is over ~25MB, GitHub's browser upload button will reject it — push via `git push` (git CLI or GitHub Desktop) instead, which allows files up to 100MB.

Streamlit Community Cloud auto-redeploys on new commits, usually within a minute or two. If it doesn't pick up the change, use the "⋮" menu on the app's Streamlit Cloud page and choose **Reboot app**.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

**macOS note:** `xgboost` needs the OpenMP runtime (`libomp`) to load. If you see an
`XGBoostError: ... libomp.dylib ... Library not loaded`, run `brew install libomp`
(install [Homebrew](https://brew.sh) first if you don't have it) and re-run the app.

## Deploying

1. Push this folder to a GitHub repo.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing at `app.py` in that repo.
3. No secrets are needed since there's no live DB connection — just make sure `customer_scores.csv`, `packages.txt`, and all the `.pkl` files are committed alongside `app.py`.

`packages.txt` installs `libgomp1`, the Linux equivalent of `libomp`, so Streamlit
Cloud's container has the runtime `xgboost` needs (same root cause as the macOS
note above).

## Known naming quirk

`churn_encoder_healthy_meals.pkl` is missing the `project_` prefix that the other four encoder files have. `app.py` references the exact filenames as uploaded, so it works as-is — rename it (and update the `PRODUCTS` dict in `app.py`) only if you want consistent naming.
