import streamlit as st
import numpy as np
import pandas as pd
import pickle

st.set_page_config(page_title="Customer Retention & Value Explorer", layout="wide")

DATA_PATH = "customer_scores.csv"

# ── Product registry ──────────────────────────────────────────────────────────
# Maps each product to its columns in customer_scores.csv and its trained
# model/encoder pkl files. Filenames below match exactly what was exported
# from the notebook — note churn_encoder_healthy_meals.pkl is missing the
# "project_" prefix that the other four encoder files have; rename it for
# consistency if you want, but the app works either way as long as the
# filenames here match what's actually in the repo.
PRODUCTS = {
    "Healthy Meals": {
        "arr_col": "HM_ARR",
        "prob_col": "HM_RENEWAL_PROB",
        "model_file": "churn_model_project_healthy_meals.pkl",
        "encoder_file": "churn_encoder_healthy_meals.pkl",
    },
    "Daily Fitness": {
        "arr_col": "DF_ARR",
        "prob_col": "DF_RENEWAL_PROB",
        "model_file": "churn_model_project_daily_fitness.pkl",
        "encoder_file": "churn_encoder_project_daily_fitness.pkl",
    },
    "Wellness Tracker": {
        "arr_col": "WT_ARR",
        "prob_col": "WT_RENEWAL_PROB",
        "model_file": "churn_model_project_wellness_tracker.pkl",
        "encoder_file": "churn_encoder_project_wellness_tracker.pkl",
    },
    "Mindful Living": {
        "arr_col": "ML_ARR",
        "prob_col": "ML_RENEWAL_PROB",
        "model_file": "churn_model_project_mindful_living.pkl",
        "encoder_file": "churn_encoder_project_mindful_living.pkl",
    },
    "Premium Health": {
        "arr_col": "PH_ARR",
        "prob_col": "PH_RENEWAL_PROB",
        "model_file": "churn_model_project_premium_health.pkl",
        "encoder_file": "churn_encoder_project_premium_health.pkl",
    },
}

# Exact feature order used at training/scoring time in the notebook
# (run_pipeline / score_cohort). Order doesn't have to be perfect for
# named DataFrames, but matching it exactly removes any ambiguity.
NUMERIC_COLS = [
    "NUM_SESSION",
    "GROSS_SESSIONS_LENGTH",
    "NUM_ACTIVE_DAYS",
    "NUMACTIVEQUARTERS2022",
    "AVGSESSIONSPERQUARTER",
    "ACTIVEQ4",
    "AGE",
    "TECH_COMFORT_SCORE",
    "MINDFULLIVINGSUBSCRIPTION",
    "MINDFULLIVINGRENEW",
    "PREMIUMHEALTHSUBSCRIPTION",
    "PREMIUMHEALTHRENEW",
    "WELLNESSTRACKERSUBSCRIPTION",
    "WELLNESSTRACKERRENEW",
    "DAILYFITNESSSUBSCRIPTION",
    "DAILYFITNESSRENEW",
    "HEALTHYMEALSSUBSCRIPTION",
    "HEALTHYMEALSRENEW",
    "PRIORRENEWALS",
    "AVG_SESSION_LENGTH",
    "ENGAGEMENT_TREND",
    "SESSION_FREQUENCY",
]
CATEGORICAL_COLS = ["INCOME_LEVEL", "EDUCATION", "DEVICE_TYPE"]

SEGMENT_ACTIONS = {
    "High Value / High Risk": "Urgent retention",
    "High Value / Medium Risk": "Retention outreach",
    "High Value / Low Risk": "Expansion candidate",
    "Low Value / High Risk": "Automated / low-touch",
    "Low Value / Medium Risk": "Automated / low-touch",
    "Low Value / Low Risk": "Monitor only",
}


# ── Cached loaders ─────────────────────────────────────────────────────────────
@st.cache_data
def load_customer_scores(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_product_artifacts(model_file: str, encoder_file: str):
    with open(model_file, "rb") as f:
        model = pickle.load(f)
    with open(encoder_file, "rb") as f:
        encoder = pickle.load(f)
    return model, encoder


# ── Segmentation ───────────────────────────────────────────────────────────────
def add_segments(df: pd.DataFrame):
    df = df.copy()
    high_value_thresh = df["CUSTOMER_CLTR"].quantile(0.75)
    high_risk_thresh = df["AGG_CHURN_SCORE"].quantile(0.75)
    low_risk_thresh = df["AGG_CHURN_SCORE"].quantile(0.25)

    def value_tier(v):
        return "High" if v >= high_value_thresh else "Low"

    def risk_tier(c):
        if c >= high_risk_thresh:
            return "High"
        if c <= low_risk_thresh:
            return "Low"
        return "Medium"

    df["VALUE_TIER"] = df["CUSTOMER_CLTR"].apply(value_tier)
    df["RISK_TIER"] = df["AGG_CHURN_SCORE"].apply(risk_tier)
    df["SEGMENT"] = df["VALUE_TIER"] + " Value / " + df["RISK_TIER"] + " Risk"
    df["ACTION"] = df["SEGMENT"].map(SEGMENT_ACTIONS)
    return df, high_value_thresh, high_risk_thresh, low_risk_thresh


# ── What-if scoring (mirrors score_cohort in the notebook) ────────────────────
def score_customer(product_name: str, raw: dict):
    info = PRODUCTS[product_name]
    model, encoder = load_product_artifacts(info["model_file"], info["encoder_file"])

    num_session = raw["NUM_SESSION"]
    gross_len = raw["GROSS_SESSIONS_LENGTH"]
    active_days = raw["NUM_ACTIVE_DAYS"]
    sessions_q3 = raw["SESSIONS_Q3"]
    sessions_q4 = raw["SESSIONS_Q4"]

    avg_session_length = (gross_len / num_session) if num_session > 0 else 0
    if sessions_q3 > 0:
        engagement_trend = (sessions_q4 - sessions_q3) / sessions_q3
    else:
        engagement_trend = 1.0 if sessions_q4 > 0 else 0.0
    session_frequency = (num_session / active_days) if active_days > 0 else 0

    row = {
        "NUM_SESSION": num_session,
        "GROSS_SESSIONS_LENGTH": gross_len,
        "NUM_ACTIVE_DAYS": active_days,
        "NUMACTIVEQUARTERS2022": raw["NUMACTIVEQUARTERS2022"],
        "AVGSESSIONSPERQUARTER": raw["AVGSESSIONSPERQUARTER"],
        "ACTIVEQ4": raw["ACTIVEQ4"],
        "AGE": raw["AGE"],
        "TECH_COMFORT_SCORE": raw["TECH_COMFORT_SCORE"],
        "MINDFULLIVINGSUBSCRIPTION": raw["MINDFULLIVINGSUBSCRIPTION"],
        "MINDFULLIVINGRENEW": raw["MINDFULLIVINGRENEW"],
        "PREMIUMHEALTHSUBSCRIPTION": raw["PREMIUMHEALTHSUBSCRIPTION"],
        "PREMIUMHEALTHRENEW": raw["PREMIUMHEALTHRENEW"],
        "WELLNESSTRACKERSUBSCRIPTION": raw["WELLNESSTRACKERSUBSCRIPTION"],
        "WELLNESSTRACKERRENEW": raw["WELLNESSTRACKERRENEW"],
        "DAILYFITNESSSUBSCRIPTION": raw["DAILYFITNESSSUBSCRIPTION"],
        "DAILYFITNESSRENEW": raw["DAILYFITNESSRENEW"],
        "HEALTHYMEALSSUBSCRIPTION": raw["HEALTHYMEALSSUBSCRIPTION"],
        "HEALTHYMEALSRENEW": raw["HEALTHYMEALSRENEW"],
        "PRIORRENEWALS": raw["PRIORRENEWALS"],
        "AVG_SESSION_LENGTH": avg_session_length,
        "ENGAGEMENT_TREND": engagement_trend,
        "SESSION_FREQUENCY": session_frequency,
    }
    numeric_df = pd.DataFrame([row])[NUMERIC_COLS]

    cat_df = pd.DataFrame([{
        "INCOME_LEVEL": raw["INCOME_LEVEL"],
        "EDUCATION": raw["EDUCATION"],
        "DEVICE_TYPE": raw["DEVICE_TYPE"],
    }])
    encoded = encoder.transform(cat_df[CATEGORICAL_COLS])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out())

    X = pd.concat([numeric_df.reset_index(drop=True), encoded_df.reset_index(drop=True)], axis=1)

    renewal_probability = model.predict_proba(X)[0][1]
    churn_probability = 1 - renewal_probability
    return churn_probability, renewal_probability


def risk_label(churn_probability: float) -> str:
    if churn_probability >= 0.6:
        return "High"
    if churn_probability >= 0.4:
        return "Medium"
    return "Low"


# ── UI ──────────────────────────────────────────────────────────────────────────
st.title("Customer Retention & Value Explorer")

tab1, tab2 = st.tabs(["Segment Explorer", "What-If Scorer"])

# ── Tab 1: Segment Explorer ────────────────────────────────────────────────────
with tab1:
    st.write(
        "Browse customers by value (CLTR) and churn risk, and see the recommended "
        "action for each segment."
    )

    try:
        df_raw = load_customer_scores(DATA_PATH)
    except FileNotFoundError:
        st.error(
            f"Couldn't find {DATA_PATH}. Export AGGREGATE_RENEWAL_SCORES from Snowflake "
            f"and save it as {DATA_PATH} in the repo root."
        )
        st.stop()

    df_seg, hv, hr, lr = add_segments(df_raw)

    st.caption(
        f"Loaded {len(df_raw):,} customers from `{DATA_PATH}`. "
        f"Value split at CLTR ≥ {hv:.2f} (75th percentile). "
        f"Risk split at churn score ≥ {hr:.2f} (High, 75th pct) / ≤ {lr:.2f} (Low, 25th pct)."
    )

    fcol1, fcol2, fcol3 = st.columns([2, 1, 2])
    with fcol1:
        segment_filter = st.multiselect(
            "Segment",
            sorted(df_seg["SEGMENT"].unique()),
            default=sorted(df_seg["SEGMENT"].unique()),
            help="Value tier (from CUSTOMER_CLTR) x risk tier (from AGG_CHURN_SCORE).",
        )
    with fcol2:
        product_filter = st.selectbox(
            "Filter by product",
            ["All products"] + list(PRODUCTS.keys()),
            help="Show only customers who have ARR in the selected product.",
        )
    with fcol3:
        cltr_min, cltr_max = float(df_seg["CUSTOMER_CLTR"].min()), float(df_seg["CUSTOMER_CLTR"].max())
        cltr_range = st.slider(
            "CLTR range",
            cltr_min, cltr_max, (cltr_min, cltr_max),
            help="Customer lifetime-to-retention value — higher means a more valuable customer.",
        )

    filtered = df_seg[
        df_seg["SEGMENT"].isin(segment_filter)
        & df_seg["CUSTOMER_CLTR"].between(cltr_range[0], cltr_range[1])
    ]
    if product_filter != "All products":
        arr_col = PRODUCTS[product_filter]["arr_col"]
        filtered = filtered[filtered[arr_col] > 0]

    st.subheader("Segment summary")
    if filtered.empty:
        st.info("No customers match the current filters.")
    else:
        summary = (
            filtered.groupby("SEGMENT")
            .agg(
                Customers=("CUSTOMER_ID", "nunique"),
                Avg_CLTR=("CUSTOMER_CLTR", "mean"),
                Avg_Churn_Score=("AGG_CHURN_SCORE", "mean"),
            )
            .join(filtered.groupby("SEGMENT")["ACTION"].first())
            .sort_values("Avg_Churn_Score", ascending=False)
        )
        st.dataframe(
            summary.style.format({"Avg_CLTR": "{:.2f}", "Avg_Churn_Score": "{:.2f}"}),
            use_container_width=True,
        )

        st.subheader("Value vs. churn risk")
        st.scatter_chart(filtered, x="AGG_CHURN_SCORE", y="CUSTOMER_CLTR", color="SEGMENT")

        st.subheader("Customer drill-down")
        display_cols = ["CUSTOMER_ID", "SEGMENT", "ACTION", "CUSTOMER_CLTR", "AGG_CHURN_SCORE", "CHURN_QUARTILE"]
        if product_filter != "All products":
            info = PRODUCTS[product_filter]
            display_cols += [info["arr_col"], info["prob_col"]]
        else:
            for info in PRODUCTS.values():
                display_cols += [info["arr_col"], info["prob_col"]]

        drill_df = filtered[display_cols].sort_values("AGG_CHURN_SCORE", ascending=False)
        st.dataframe(drill_df, use_container_width=True)
        st.download_button(
            "Download filtered list (CSV)",
            drill_df.to_csv(index=False),
            "segment_export.csv",
            "text/csv",
        )

# ── Tab 2: What-If Scorer ──────────────────────────────────────────────────────
with tab2:
    st.write(
        "Enter a hypothetical (or existing) customer's attributes to score churn "
        "risk for a specific product."
    )

    product_name = st.selectbox("Product", list(PRODUCTS.keys()), key="wi_product")

    try:
        _model, _encoder = load_product_artifacts(
            PRODUCTS[product_name]["model_file"], PRODUCTS[product_name]["encoder_file"]
        )
    except FileNotFoundError as e:
        st.error(f"Missing model/encoder file for {product_name}: {e}")
        st.stop()

    income_options = list(_encoder.categories_[0])
    education_options = list(_encoder.categories_[1])
    device_options = list(_encoder.categories_[2])

    with st.form("what_if_form"):
        st.markdown("**Engagement (prior year)**")
        e1, e2, e3 = st.columns(3)
        with e1:
            num_session = st.number_input("Total Sessions", min_value=0, value=50)
            sessions_q3 = st.number_input("Sessions in Q3", min_value=0, value=12)
        with e2:
            gross_session_length = st.number_input("Gross Session Length", min_value=0, value=500)
            sessions_q4 = st.number_input("Sessions in Q4", min_value=0, value=12)
        with e3:
            active_days = st.number_input("Active Days", min_value=0, value=30)
            active_quarters = st.number_input("Active Quarters (prior year)", min_value=0, max_value=4, value=3)

        q1, q2, q3 = st.columns(3)
        with q1:
            avg_sessions_per_quarter = st.number_input("Avg Sessions Per Quarter", min_value=0.0, value=12.5)
        with q2:
            active_q4 = st.checkbox("Active in Q4", value=True)
        with q3:
            prior_renewals = st.number_input("Prior Renewals (count)", min_value=0, value=1)

        st.markdown("**Demographics**")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
        with d2:
            tech_comfort_score = st.number_input("Tech Comfort Score", min_value=1, max_value=10, value=5)
        with d3:
            income_level = st.selectbox("Income Level", income_options)
        with d4:
            education = st.selectbox("Education", education_options)
        device_type = st.radio("Device Type", device_options, horizontal=True)

        st.markdown(
            "**Product relationships** (current status across all 5 products, including "
            f"{product_name} — the model uses this signal for every product, not just cross-sell ones)"
        )
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            st.caption("Healthy Meals")
            hm_sub = st.checkbox("Subscribed", key="hm_sub")
            hm_renew = st.checkbox("Renewed last term", key="hm_renew")
        with p2:
            st.caption("Daily Fitness")
            df_sub = st.checkbox("Subscribed", key="df_sub")
            df_renew = st.checkbox("Renewed last term", key="df_renew")
        with p3:
            st.caption("Wellness Tracker")
            wt_sub = st.checkbox("Subscribed", key="wt_sub")
            wt_renew = st.checkbox("Renewed last term", key="wt_renew")
        with p4:
            st.caption("Mindful Living")
            ml_sub = st.checkbox("Subscribed", key="ml_sub")
            ml_renew = st.checkbox("Renewed last term", key="ml_renew")
        with p5:
            st.caption("Premium Health")
            ph_sub = st.checkbox("Subscribed", key="ph_sub")
            ph_renew = st.checkbox("Renewed last term", key="ph_renew")

        submitted = st.form_submit_button("Predict")

    if submitted:
        raw = {
            "NUM_SESSION": num_session,
            "GROSS_SESSIONS_LENGTH": gross_session_length,
            "NUM_ACTIVE_DAYS": active_days,
            "SESSIONS_Q3": sessions_q3,
            "SESSIONS_Q4": sessions_q4,
            "NUMACTIVEQUARTERS2022": active_quarters,
            "AVGSESSIONSPERQUARTER": avg_sessions_per_quarter,
            "ACTIVEQ4": int(active_q4),
            "AGE": age,
            "TECH_COMFORT_SCORE": tech_comfort_score,
            "MINDFULLIVINGSUBSCRIPTION": int(ml_sub),
            "MINDFULLIVINGRENEW": int(ml_renew),
            "PREMIUMHEALTHSUBSCRIPTION": int(ph_sub),
            "PREMIUMHEALTHRENEW": int(ph_renew),
            "WELLNESSTRACKERSUBSCRIPTION": int(wt_sub),
            "WELLNESSTRACKERRENEW": int(wt_renew),
            "DAILYFITNESSSUBSCRIPTION": int(df_sub),
            "DAILYFITNESSRENEW": int(df_renew),
            "HEALTHYMEALSSUBSCRIPTION": int(hm_sub),
            "HEALTHYMEALSRENEW": int(hm_renew),
            "PRIORRENEWALS": prior_renewals,
            "INCOME_LEVEL": income_level,
            "EDUCATION": education,
            "DEVICE_TYPE": device_type,
        }

        churn_probability, renewal_probability = score_customer(product_name, raw)
        risk = risk_label(churn_probability)

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Churn Probability", f"{churn_probability:.2f}")
        with m2:
            st.metric("Renewal Probability", f"{renewal_probability:.2f}")

        if risk == "High":
            st.error(f"Churn Risk: {risk}")
        elif risk == "Medium":
            st.warning(f"Churn Risk: {risk}")
        else:
            st.success(f"Churn Risk: {risk}")
