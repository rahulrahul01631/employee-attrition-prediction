"""
app.py
------
Interactive Streamlit dashboard and machine learning web application for
Employee Attrition Prediction & Retention Analytics.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Page Config & Palette
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#1F3864"
TEAL = "#2E6F7E"
CORAL = "#C85A53"
SLATE = "#64748B"
SAGE = "#3D8B6E"
AMBER = "#C9963B"

NUMERIC_FEATURES = [
    "Age", "Distance_From_Home", "Education", "Environment_Satisfaction",
    "Job_Involvement", "Job_Level", "Job_Satisfaction", "Monthly_Income",
    "Num_Companies_Worked", "Percent_Salary_Hike", "Performance_Rating",
    "Relationship_Satisfaction", "Stock_Option_Level", "Total_Working_Years",
    "Training_Times_Last_Year", "Work_Life_Balance", "Years_At_Company",
    "Years_In_Current_Role", "Years_Since_Last_Promotion", "Years_With_Curr_Manager",
    "Promotion_Gap_Ratio", "Tenure_to_Total_Exp_Ratio", "Avg_Satisfaction_Score",
]
CATEGORICAL_FEATURES = [
    "Business_Travel", "Department", "Education_Field",
    "Gender", "Job_Role", "Marital_Status", "Over_Time",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# Data Loading & Model Training (Cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_default_data(path: str = "processed_employee_attrition.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        st.error(
            f"Could not find `{path}`. Run `python3 preprocess_data.py` first "
            "or upload a processed CSV in the sidebar."
        )
        st.stop()
    return pd.read_csv(path)


@st.cache_resource
def train_models(df: pd.DataFrame) -> dict:
    """Train Logistic Regression and Random Forest classifiers on an 80/20 stratified split."""
    available_num = [c for c in NUMERIC_FEATURES if c in df.columns]
    available_cat = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    feature_cols = available_num + available_cat

    X = df[feature_cols].copy()
    y = df["Attrition_Flag"].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), available_num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), available_cat),
        ]
    )

    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
        ),
    }

    trained = {}
    for name, clf in estimators.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        feat_names = pipe.named_steps["prep"].get_feature_names_out()
        clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in feat_names]
        if hasattr(clf, "feature_importances_"):
            imp_vals = clf.feature_importances_
            imp_label = "Importance"
        else:
            imp_vals = np.abs(clf.coef_[0])
            imp_label = "Abs Coefficient"

        imp_df = (
            pd.DataFrame({"Feature": clean_names, imp_label: imp_vals})
            .sort_values(imp_label, ascending=False)
            .reset_index(drop=True)
        )

        trained[name] = {
            "pipeline": pipe,
            "metrics": {
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1 Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
            },
            "cm": confusion_matrix(y_test, y_pred),
            "fpr": fpr,
            "tpr": tpr,
            "importances": imp_df,
            "imp_label": imp_label,
        }

    return {
        "models": trained,
        "feature_cols": feature_cols,
        "test_size": len(y_test),
        "test_positives": int(y_test.sum()),
    }


def make_rate_table(df: pd.DataFrame, group_col: str, order: list[str] | None = None) -> pd.DataFrame:
    agg = (
        df.groupby(group_col, observed=False)
        .agg(
            Employees=("Employee_ID", "count"),
            Left=("Attrition_Flag", "sum"),
            Attrition_Rate=("Attrition_Flag", lambda s: s.mean() * 100),
            Avg_Income=("Monthly_Income", "mean"),
        )
        .reset_index()
    )
    if order:
        agg[group_col] = pd.Categorical(agg[group_col], categories=order, ordered=True)
        agg = agg.sort_values(group_col)
    return agg


# ---------------------------------------------------------------------------
# Sidebar & Data Source
# ---------------------------------------------------------------------------
st.sidebar.title("Attrition Analytics")
st.sidebar.caption("Synthetic demo dataset (n = 1,470) generated by `preprocess_data.py`. Upload your own processed CSV below to switch datasets.")

uploaded = st.sidebar.file_uploader("Upload Custom Processed CSV", type=["csv"])
if uploaded is not None:
    df_full = pd.read_csv(uploaded)
    if "Attrition_Flag" not in df_full.columns and "Attrition" in df_full.columns:
        df_full["Attrition_Flag"] = (df_full["Attrition"].astype(str).str.lower() == "yes").astype(int)
    st.sidebar.success(f"Loaded uploaded file: {len(df_full):,} rows")
else:
    df_full = load_default_data()

st.sidebar.divider()
st.sidebar.subheader("Dashboard Filters")

dept_opts = sorted(df_full["Department"].dropna().unique())
sel_depts = st.sidebar.multiselect("Department", dept_opts, default=dept_opts)

role_opts = sorted(df_full[df_full["Department"].isin(sel_depts)]["Job_Role"].dropna().unique()) if sel_depts else []
sel_roles = st.sidebar.multiselect("Job Role", role_opts, default=role_opts)

ot_opts = sorted(df_full["Over_Time"].dropna().unique())
sel_ot = st.sidebar.multiselect("Overtime", ot_opts, default=ot_opts)

gender_opts = sorted(df_full["Gender"].dropna().unique())
sel_gender = st.sidebar.multiselect("Gender", gender_opts, default=gender_opts)

age_order = ["18-25", "26-35", "36-45", "46-55", "56+"]
age_opts = [a for a in age_order if a in df_full["Age_Group"].unique()]
sel_ages = st.sidebar.multiselect("Age Group", age_opts, default=age_opts)

filtered = df_full[
    df_full["Department"].isin(sel_depts)
    & df_full["Job_Role"].isin(sel_roles)
    & df_full["Over_Time"].isin(sel_ot)
    & df_full["Gender"].isin(sel_gender)
    & df_full["Age_Group"].isin(sel_ages)
].copy()

if filtered.empty:
    st.warning("No employees match the selected filters. Adjust sidebar selections to display charts.")
    st.stop()

# ---------------------------------------------------------------------------
# Header & KPI Row
# ---------------------------------------------------------------------------
st.title("Employee Attrition Prediction & Retention Analytics")
st.markdown(
    "Explore workforce turnover drivers, evaluate machine learning classifiers, "
    "and score individual attrition risk scenarios."
)

total_emp = len(filtered)
left_emp = int(filtered["Attrition_Flag"].sum())
attr_rate = left_emp / total_emp * 100
avg_income = filtered["Monthly_Income"].mean()
retained_inc = filtered.loc[filtered["Attrition_Flag"] == 0, "Monthly_Income"].mean()
left_inc = filtered.loc[filtered["Attrition_Flag"] == 1, "Monthly_Income"].mean()
inc_delta = (left_inc - retained_inc) if pd.notna(left_inc) and pd.notna(retained_inc) else 0.0
avg_tenure = filtered["Years_At_Company"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Employees", f"{total_emp:,}")
k2.metric("Employees Left", f"{left_emp:,}")
k3.metric("Attrition Rate", f"{attr_rate:.2f}%")
k4.metric("Avg Monthly Income", f"${avg_income:,.0f}", delta=f"${inc_delta:,.0f} (Left vs Retained)", delta_color="normal")
k5.metric("Avg Company Tenure", f"{avg_tenure:.1f} yrs")

st.divider()

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview & Demographics",
    "Key Attrition Drivers",
    "Model Performance",
    "Predict Risk & Data Explorer",
])

# === TAB 1: Overview & Demographics ===
with tab1:
    c1, c2 = st.columns([1, 1.35])
    with c1:
        status_counts = filtered["Attrition"].value_counts().reset_index()
        status_counts.columns = ["Attrition", "Count"]
        fig_donut = px.pie(
            status_counts,
            names="Attrition",
            values="Count",
            hole=0.55,
            title="Overall Attrition Split",
            color="Attrition",
            color_discrete_map={"No": NAVY, "Yes": CORAL},
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(height=360, margin=dict(t=48, b=20, l=20, r=20), showlegend=False)
        st.plotly_chart(fig_donut, use_container_width=True)

    with c2:
        dept_tbl = make_rate_table(filtered, "Department")
        fig_dept = px.bar(
            dept_tbl,
            x="Department",
            y="Attrition_Rate",
            text=dept_tbl["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
            color="Attrition_Rate",
            color_continuous_scale=[[0, TEAL], [1, CORAL]],
            title="Attrition Rate by Department (%)",
            hover_data=["Employees", "Left", "Avg_Income"],
        )
        fig_dept.update_traces(textposition="outside")
        fig_dept.update_layout(height=360, coloraxis_showscale=False, yaxis_title="Attrition Rate (%)", margin=dict(t=48, b=20))
        st.plotly_chart(fig_dept, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        role_tbl = make_rate_table(filtered, "Job_Role").sort_values("Attrition_Rate", ascending=True)
        fig_role = px.bar(
            role_tbl,
            x="Attrition_Rate",
            y="Job_Role",
            orientation="h",
            text=role_tbl["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
            title="Attrition Rate by Job Role (%)",
            color="Attrition_Rate",
            color_continuous_scale=[[0, NAVY], [0.5, TEAL], [1, CORAL]],
            hover_data=["Employees", "Left"],
        )
        fig_role.update_traces(textposition="outside")
        fig_role.update_layout(height=400, coloraxis_showscale=False, xaxis_title="Attrition Rate (%)", yaxis_title="", margin=dict(t=48, b=20))
        st.plotly_chart(fig_role, use_container_width=True)

    with c4:
        age_tbl = make_rate_table(filtered, "Age_Group", order=age_order)
        fig_age = px.bar(
            age_tbl,
            x="Age_Group",
            y="Attrition_Rate",
            text=age_tbl["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
            title="Attrition Rate by Age Group (%)",
            color_discrete_sequence=[TEAL],
            hover_data=["Employees", "Left"],
        )
        fig_age.update_traces(textposition="outside")
        fig_age.update_layout(height=400, yaxis_title="Attrition Rate (%)", xaxis_title="Age Group", margin=dict(t=48, b=20))
        st.plotly_chart(fig_age, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        tenure_order = ["0-2 Yrs", "3-5 Yrs", "6-10 Yrs", "11+ Yrs"]
        ten_tbl = make_rate_table(filtered, "Tenure_Band", order=tenure_order)
        fig_ten = px.bar(
            ten_tbl, x="Tenure_Band", y="Attrition_Rate",
            text=ten_tbl["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
            title="Attrition Rate by Company Tenure Band (%)",
            color_discrete_sequence=[NAVY],
            hover_data=["Employees", "Left"],
        )
        fig_ten.update_traces(textposition="outside")
        fig_ten.update_layout(height=340, yaxis_title="Attrition Rate (%)", margin=dict(t=48, b=20))
        st.plotly_chart(fig_ten, use_container_width=True)

    with c6:
        inc_order = ["Low (<$4k)", "Mid ($4k-$8k)", "High ($8k-$12k)", "Executive ($12k+)"]
        inc_tbl = make_rate_table(filtered, "Income_Band", order=inc_order)
        fig_inc = px.bar(
            inc_tbl, x="Income_Band", y="Attrition_Rate",
            text=inc_tbl["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
            title="Attrition Rate by Monthly Income Band (%)",
            color_discrete_sequence=[CORAL],
            hover_data=["Employees", "Left"],
        )
        fig_inc.update_traces(textposition="outside")
        fig_inc.update_layout(height=340, yaxis_title="Attrition Rate (%)", margin=dict(t=48, b=20))
        st.plotly_chart(fig_inc, use_container_width=True)

# === TAB 2: Key Attrition Drivers ===
with tab2:
    d1, d2 = st.columns(2)
    with d1:
        ot_tbl = make_rate_table(filtered, "Over_Time")
        fig_ot = px.bar(
            ot_tbl, x="Over_Time", y="Attrition_Rate",
            text=ot_tbl["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
            color="Over_Time",
            color_discrete_map={"No": SAGE, "Yes": CORAL},
            title="Impact of Overtime on Attrition Rate (%)",
            hover_data=["Employees", "Left"],
        )
        fig_ot.update_traces(textposition="outside")
        fig_ot.update_layout(height=360, showlegend=False, yaxis_title="Attrition Rate (%)", margin=dict(t=48, b=20))
        st.plotly_chart(fig_ot, use_container_width=True)

    with d2:
        fig_box = px.box(
            filtered,
            x="Attrition",
            y="Monthly_Income",
            color="Attrition",
            color_discrete_map={"No": NAVY, "Yes": CORAL},
            title="Monthly Income Distribution: Retained vs. Left",
            points="outliers",
        )
        fig_box.update_layout(height=360, showlegend=False, yaxis_title="Monthly Income ($)", margin=dict(t=48, b=20))
        st.plotly_chart(fig_box, use_container_width=True)

    d3, d4 = st.columns(2)
    with d3:
        sat_metric = st.selectbox(
            "Select Satisfaction / Balance Factor",
            ["Job_Satisfaction", "Environment_Satisfaction", "Work_Life_Balance", "Relationship_Satisfaction"],
        )
        sat_tbl = make_rate_table(filtered, sat_metric)
        sat_tbl[sat_metric] = sat_tbl[sat_metric].astype(str) + " / 4"
        fig_sat = px.bar(
            sat_tbl, x=sat_metric, y="Attrition_Rate",
            text=sat_tbl["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
            color_discrete_sequence=[TEAL],
            title=f"Attrition Rate by {sat_metric.replace('_', ' ')} (%)",
            hover_data=["Employees", "Left"],
        )
        fig_sat.update_traces(textposition="outside")
        fig_sat.update_layout(height=350, yaxis_title="Attrition Rate (%)", margin=dict(t=48, b=20))
        st.plotly_chart(fig_sat, use_container_width=True)

    with d4:
        piv = (
            filtered.pivot_table(
                values="Attrition_Flag",
                index="Department",
                columns="Over_Time",
                aggfunc="mean",
            ) * 100
        ).round(1)
        fig_hm = px.imshow(
            piv,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale=[[0, "#E6F4EA"], [0.5, "#FEF7E0"], [1, "#C85A53"]],
            title="Attrition Rate (%) — Department × Overtime",
            labels={"color": "Attrition %"},
        )
        fig_hm.update_layout(height=350, margin=dict(t=48, b=20))
        st.plotly_chart(fig_hm, use_container_width=True)

    corr_cols = [
        "Attrition_Flag", "OverTime_Flag", "Monthly_Income", "Age", "Job_Level",
        "Years_At_Company", "Total_Working_Years", "Avg_Satisfaction_Score",
        "Distance_From_Home", "Years_Since_Last_Promotion", "Stock_Option_Level",
    ]
    corr_cols = [c for c in corr_cols if c in filtered.columns]
    corr_mat = filtered[corr_cols].corr().round(2)
    fig_corr = px.imshow(
        corr_mat,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Correlation Matrix of Key Workforce Metrics",
    )
    fig_corr.update_layout(height=480, margin=dict(t=48, b=20))
    st.plotly_chart(fig_corr, use_container_width=True)

# === TAB 3: Model Performance ===
with tab3:
    st.caption(
        "Models are trained on the full active dataset using an 80/20 stratified split, "
        "`StandardScaler` for numeric features, `OneHotEncoder` for categoricals, and `class_weight='balanced'`."
    )
    artifact = train_models(df_full)
    models_dict = artifact["models"]

    comp_rows = []
    for mname, mdata in models_dict.items():
        row = {"Model": mname}
        row.update({k: round(v * 100, 2) if k != "ROC-AUC" else round(v, 4) for k, v in mdata["metrics"].items()})
        comp_rows.append(row)
    comp_df = pd.DataFrame(comp_rows)

    st.subheader("Model Evaluation Summary (Holdout Test Set)")
    st.caption(f"Test set size: **{artifact['test_size']}** employees ({artifact['test_positives']} actual attrition cases)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    sel_model_name = st.selectbox("Inspect Model Details", list(models_dict.keys()), index=0)
    sel_m = models_dict[sel_model_name]

    mc1, mc2 = st.columns(2)
    with mc1:
        fig_roc = go.Figure()
        palette = {"Logistic Regression": NAVY, "Random Forest": SAGE}
        for mname, mdata in models_dict.items():
            auc_val = mdata["metrics"]["ROC-AUC"]
            fig_roc.add_trace(
                go.Scatter(
                    x=mdata["fpr"],
                    y=mdata["tpr"],
                    mode="lines",
                    name=f"{mname} (AUC = {auc_val:.4f})",
                    line=dict(width=2.6, color=palette.get(mname, TEAL)),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline",
                line=dict(dash="dash", color=SLATE, width=1.5),
            )
        )
        fig_roc.update_layout(
            title="ROC Curve Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=380,
            legend=dict(y=0.05, x=0.45),
            margin=dict(t=48, b=20),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with mc2:
        cm = sel_m["cm"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred: Stay (No)", "Pred: Leave (Yes)"],
            y=["Actual: Stay (No)", "Actual: Leave (Yes)"],
            color_continuous_scale=[[0, "#F0F4F8"], [1, NAVY]],
            title=f"Confusion Matrix — {sel_model_name}",
        )
        fig_cm.update_layout(height=380, coloraxis_showscale=False, margin=dict(t=48, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)

    top_imp = sel_m["importances"].head(15).sort_values(sel_m["imp_label"], ascending=True)
    fig_imp = px.bar(
        top_imp,
        x=sel_m["imp_label"],
        y="Feature",
        orientation="h",
        title=f"Top 15 Predictors — {sel_model_name}",
        color_discrete_sequence=[TEAL],
    )
    fig_imp.update_layout(height=470, yaxis_title="", margin=dict(t=48, b=20))
    st.plotly_chart(fig_imp, use_container_width=True)

# === TAB 4: Predict Risk & Data Explorer ===
with tab4:
    st.subheader("Interactive Employee Attrition Risk Predictor")
    artifact = train_models(df_full)
    pred_model_name = st.radio(
        "Model to use for scoring",
        list(artifact["models"].keys()),
        horizontal=True,
    )
    pred_pipe = artifact["models"][pred_model_name]["pipeline"]

    with st.form("risk_form"):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            in_age = st.slider("Age", 18, 60, 29)
            in_dept = st.selectbox("Department", sorted(df_full["Department"].unique()))
            in_role = st.selectbox("Job Role", sorted(df_full["Job_Role"].unique()))
            in_ot = st.selectbox("Overtime", ["Yes", "No"])
        with f2:
            in_income = st.number_input("Monthly Income ($)", min_value=1000, max_value=25000, value=3400, step=100)
            in_dist = st.slider("Distance From Home (mi/km)", 1, 30, 14)
            in_travel = st.selectbox("Business Travel", sorted(df_full["Business_Travel"].unique()))
            in_marital = st.selectbox("Marital Status", sorted(df_full["Marital_Status"].unique()))
        with f3:
            in_job_sat = st.slider("Job Satisfaction (1–4)", 1, 4, 2)
            in_env_sat = st.slider("Environment Satisfaction (1–4)", 1, 4, 2)
            in_wlb = st.slider("Work-Life Balance (1–4)", 1, 4, 2)
            in_rel_sat = st.slider("Relationship Satisfaction (1–4)", 1, 4, 3)
        with f4:
            in_tenure = st.slider("Years at Company", 0, 35, 2)
            in_total_exp = st.slider("Total Working Years", 0, 40, 5)
            in_promo = st.slider("Years Since Last Promotion", 0, 15, 2)
            in_stock = st.selectbox("Stock Option Level", [0, 1, 2, 3], index=0)

        submitted = st.form_submit_button("Predict Attrition Risk", type="primary")

    if submitted:
        med = df_full.median(numeric_only=True)
        in_level = 1 if in_income < 3500 else (2 if in_income < 6500 else (3 if in_income < 10000 else (4 if in_income < 14500 else 5)))
        sample = {
            "Age": in_age,
            "Distance_From_Home": in_dist,
            "Education": int(med.get("Education", 3)),
            "Environment_Satisfaction": in_env_sat,
            "Job_Involvement": int(med.get("Job_Involvement", 3)),
            "Job_Level": in_level,
            "Job_Satisfaction": in_job_sat,
            "Monthly_Income": in_income,
            "Num_Companies_Worked": int(med.get("Num_Companies_Worked", 2)),
            "Percent_Salary_Hike": int(med.get("Percent_Salary_Hike", 14)),
            "Performance_Rating": int(med.get("Performance_Rating", 3)),
            "Relationship_Satisfaction": in_rel_sat,
            "Stock_Option_Level": in_stock,
            "Total_Working_Years": max(in_total_exp, in_tenure),
            "Training_Times_Last_Year": int(med.get("Training_Times_Last_Year", 3)),
            "Work_Life_Balance": in_wlb,
            "Years_At_Company": in_tenure,
            "Years_In_Current_Role": min(in_tenure, int(med.get("Years_In_Current_Role", 2))),
            "Years_Since_Last_Promotion": min(in_tenure, in_promo),
            "Years_With_Curr_Manager": min(in_tenure, int(med.get("Years_With_Curr_Manager", 2))),
            "Promotion_Gap_Ratio": round(min(in_tenure, in_promo) / (in_tenure + 1), 4),
            "Tenure_to_Total_Exp_Ratio": round(in_tenure / (max(in_total_exp, in_tenure) + 1), 4),
            "Avg_Satisfaction_Score": round(np.mean([in_env_sat, in_job_sat, in_rel_sat, in_wlb]), 2),
            "Business_Travel": in_travel,
            "Department": in_dept,
            "Education_Field": str(df_full["Education_Field"].mode().iloc[0]),
            "Gender": str(df_full["Gender"].mode().iloc[0]),
            "Job_Role": in_role,
            "Marital_Status": in_marital,
            "Over_Time": in_ot,
        }
        input_df = pd.DataFrame([sample])[artifact["feature_cols"]]
        prob = float(pred_pipe.predict_proba(input_df)[0, 1])

        if prob >= 0.60:
            tier, badge_color = "High Risk", CORAL
        elif prob >= 0.35:
            tier, badge_color = "Medium Risk", AMBER
        else:
            tier, badge_color = "Low Risk", SAGE

        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Predicted Attrition Probability", f"{prob * 100:.1f}%")
            st.markdown(
                f"<div style='padding:10px 14px;border-radius:6px;background:{badge_color};color:white;font-weight:600;text-align:center;'>"
                f"Risk Tier: {tier}</div>",
                unsafe_allow_html=True,
            )
        with r2:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%"},
                    title={"text": f"{pred_model_name} Attrition Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": badge_color},
                        "steps": [
                            {"range": [0, 35], "color": "#E6F4EA"},
                            {"range": [35, 60], "color": "#FEF7E0"},
                            {"range": [60, 100], "color": "#FCE8E6"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=240, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

    st.divider()
    st.subheader(f"Filtered Processed Data ({len(filtered):,} rows × {filtered.shape[1]} cols)")
    st.dataframe(filtered, use_container_width=True, height=340)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="filtered_employee_attrition.csv",
        mime="text/csv",
    )
