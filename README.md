# Customer Retention & Value Explorer

Streamlit app with two tabs:

- **Segment Explorer** — loads `customer_scores.csv`, splits customers into 6 segments by CLTR (value) x churn score (risk), and shows a summary table, a value-vs-risk scatter chart, and a filterable customer drill-down with a CSV export.
- **What-If Scorer** — pick a product, enter a customer's attributes, and get a churn probability from that product's trained model (extends the single-model demo `app.py` you started with).

## Files

| File | Purpose |
|---|---|
| `app.py` | The app |
| `requirements.txt` | Python deps for Streamlit Cloud |
| `customer_scores.csv` | **Sample/synthetic data** — replace with your real export before deploying (see below) |
| `churn_model_project_*.pkl`, `churn_encoder_*.pkl` | Trained models/encoders for the 5 products |

Note: `churn_model.pkl` and `churn_encoders.pkl` (the original single-product demo files) aren't used by this app and can be left out of the repo if you want to keep things tidy.

## Getting real data into `customer_scores.csv`

Run cells 31–33 of `FinalProject-ChurnModel.ipynb` (through `AGGREGATE_RENEWAL_SCORES`) and export that table, keeping these columns:

```
CUSTOMER_ID, HM_ARR, HM_RENEWAL_PROB, DF_ARR, DF_RENEWAL_PROB, WT_ARR, WT_RENEWAL_PROB,
ML_ARR, ML_RENEWAL_PROB, PH_ARR, PH_RENEWAL_PROB, CUSTOMER_CLTR, AGG_RENEWAL_SCORE,
AGG_CHURN_SCORE, CHURN_QUARTILE
```

Save as `customer_scores.csv` in the repo root, overwriting the sample file. Re-export on whatever cadence makes sense (e.g., monthly) and push the update — the app has no live database connection, it just reads this file.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploying

1. Push this folder to a GitHub repo.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing at `app.py` in that repo.
3. No secrets are needed since there's no live DB connection — just make sure `customer_scores.csv` and all the `.pkl` files are committed alongside `app.py`.

## Known naming quirk

`churn_encoder_healthy_meals.pkl` is missing the `project_` prefix that the other four encoder files have. `app.py` references the exact filenames as uploaded, so it works as-is — rename it (and update the `PRODUCTS` dict in `app.py`) only if you want consistent naming.
