import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Employee Attrition Prediction & Risk Scoring")
st.caption("Machine Learning Based HR Analytics Dashboard")

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

DATA_FILE = Path(__file__).parent / "processed_employee_attrition.csv"

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "processed_employee_attrition.csv not found. "
            "Upload it to the same GitHub repository as app.py."
        )

    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()
    return df

try:
    df = load_data()
except Exception as e:
    st.error(str(e))
    st.stop()

# --------------------------------------------------
# IDENTIFY ATTRITION TARGET
# --------------------------------------------------

def prepare_target(data):
    result = data.copy()

    if "Attrition_Flag" in result.columns:
        raw_target = result["Attrition_Flag"]
    elif "Attrition" in result.columns:
        raw_target = result["Attrition"]
    else:
        raise ValueError("Attrition target column not found.")

    if pd.api.types.is_numeric_dtype(raw_target):
        target = pd.to_numeric(raw_target, errors="coerce")
    else:
        values = raw_target.astype(str).str.strip().str.lower()
        target = values.map({
            "yes": 1,
            "no": 0,
            "1": 1,
            "0": 0,
            "true": 1,
            "false": 0,
            "left": 1,
            "stayed": 0
        })

    valid = target.isin([0, 1])

    result = result.loc[valid].copy()
    target = target.loc[valid].astype(int)

    if target.nunique() != 2:
        raise ValueError(
            "The attrition column must contain both classes: 0 and 1."
        )

    return result, target

try:
    model_data, y = prepare_target(df)
except Exception as e:
    st.error(str(e))
    st.stop()

# --------------------------------------------------
# FEATURE SELECTION
# --------------------------------------------------

excluded_columns = [
    "Employee_ID",
    "Attrition",
    "Attrition_Flag",
    "Data_Quality_Flag"
]

X = model_data.drop(
    columns=[c for c in excluded_columns if c in model_data.columns],
    errors="ignore"
)

# Remove columns that are entirely empty
X = X.dropna(axis=1, how="all")

# Convert boolean columns to strings
for col in X.select_dtypes(include=["bool"]).columns:
    X[col] = X[col].astype(str)

# Identify categorical and numerical features
categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

# --------------------------------------------------
# BUILD MACHINE LEARNING PIPELINE
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }

    return model, X_test, y_test, predictions, probabilities, metrics

try:
    model, X_test, y_test, predictions, probabilities, metrics = train_model(X, y)
except Exception as e:
    st.error(f"Model training failed: {e}")
    st.stop()

# --------------------------------------------------
# PREDICTIONS AND RISK SCORES
# --------------------------------------------------

df["Predicted_Attrition_Probability"] = model.predict_proba(X)[:, 1]
df["Predicted_Risk"] = np.where(
    df["Predicted_Attrition_Probability"] < 0.30,
    "Low Risk",
    np.where(
        df["Predicted_Attrition_Probability"] < 0.60,
        "Medium Risk",
        "High Risk"
    )
)

df["Predicted_Risk_Percentage"] = (
    df["Predicted_Attrition_Probability"] * 100
).round(2)

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

departments = ["All"] + sorted(
    df["Department"].dropna().astype(str).unique().tolist()
) if "Department" in df.columns else ["All"]

selected_department = st.sidebar.selectbox(
    "Select Department",
    departments
)

roles = ["All"] + sorted(
    df["Job_Role"].dropna().astype(str).unique().tolist()
) if "Job_Role" in df.columns else ["All"]

selected_role = st.sidebar.selectbox(
    "Select Job Role",
    roles
)

risk_filter = st.sidebar.multiselect(
    "Select Risk Category",
    ["Low Risk", "Medium Risk", "High Risk"],
    default=["Low Risk", "Medium Risk", "High Risk"]
)

threshold = st.sidebar.slider(
    "High Risk Threshold (%)",
    min_value=30,
    max_value=90,
    value=60
)

filtered_df = df.copy()

if selected_department != "All" and "Department" in df.columns:
    filtered_df = filtered_df[
        filtered_df["Department"].astype(str) == selected_department
    ]

if selected_role != "All" and "Job_Role" in df.columns:
    filtered_df = filtered_df[
        filtered_df["Job_Role"].astype(str) == selected_role
    ]

filtered_df = filtered_df[
    filtered_df["Predicted_Risk"].isin(risk_filter)
]

filtered_df = filtered_df.copy()

filtered_df["Risk_Status"] = np.where(
    filtered_df["Predicted_Risk_Percentage"] >= threshold,
    "Above Threshold",
    "Below Threshold"
)

# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

st.header("1. Overall Attrition Risk Dashboard")

total = len(filtered_df)
high = (filtered_df["Predicted_Risk"] == "High Risk").sum()
medium = (filtered_df["Predicted_Risk"] == "Medium Risk").sum()
low = (filtered_df["Predicted_Risk"] == "Low Risk").sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Employees", f"{total:,}")
col2.metric("High Risk Employees", f"{high:,}")
col3.metric("Medium Risk Employees", f"{medium:,}")
col4.metric("Low Risk Employees", f"{low:,}")

if total == 0:
    st.warning("No employees match the selected filters.")
    st.stop()

# --------------------------------------------------
# RISK DISTRIBUTION
# --------------------------------------------------

st.subheader("Employee Risk Distribution")

risk_counts = (
    filtered_df["Predicted_Risk"]
    .value_counts()
    .reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0)
    .reset_index()
)

risk_counts.columns = ["Risk Category", "Employees"]

fig = px.pie(
    risk_counts,
    names="Risk Category",
    values="Employees",
    hole=0.45,
    title="Predicted Employee Risk Distribution"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# DEPARTMENT ANALYSIS
# --------------------------------------------------

st.header("2. Department-Level Risk Analysis")

if "Department" in filtered_df.columns:
    dept_data = (
        filtered_df.groupby("Department", dropna=False)
        ["Predicted_Attrition_Probability"]
        .mean()
        .mul(100)
        .reset_index()
    )

    dept_data.columns = ["Department", "Average Risk (%)"]

    fig = px.bar(
        dept_data,
        x="Department",
        y="Average Risk (%)",
        color="Average Risk (%)",
        title="Average Predicted Attrition Risk by Department",
        text_auto=".1f"
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# JOB ROLE ANALYSIS
# --------------------------------------------------

if "Job_Role" in filtered_df.columns:
    st.subheader("Risk by Job Role")

    role_data = (
        filtered_df.groupby("Job_Role", dropna=False)
        ["Predicted_Attrition_Probability"]
        .mean()
        .mul(100)
        .reset_index()
    )

    role_data.columns = ["Job Role", "Average Risk (%)"]

    fig = px.bar(
        role_data,
        x="Job Role",
        y="Average Risk (%)",
        title="Average Attrition Risk by Job Role"
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# EMPLOYEE RISK PROFILE
# --------------------------------------------------

st.header("3. Individual Employee Risk Profile")

if "Employee_ID" in df.columns:
    employee_ids = df["Employee_ID"].astype(str).tolist()
    selected_employee = st.selectbox(
        "Select Employee ID",
        employee_ids
    )

    employee = df[
        df["Employee_ID"].astype(str) == selected_employee
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Employee ID", selected_employee)
    c2.metric(
        "Predicted Attrition Risk",
        f"{employee['Predicted_Risk_Percentage']:.2f}%"
    )
    c3.metric("Risk Category", employee["Predicted_Risk"])

    profile_columns = [
        "Age",
        "Department",
        "Job_Role",
        "Monthly_Income",
        "Over_Time",
        "Job_Satisfaction",
        "Years_At_Company",
        "Work_Life_Balance"
    ]

    available = [c for c in profile_columns if c in df.columns]

    st.write("Employee Details")
    st.dataframe(
        employee[available].to_frame("Employee Information"),
        use_container_width=True
    )

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

st.header("4. Model Explainability")

try:
    fitted_preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = fitted_preprocessor.get_feature_names_out()
    importance = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values("Importance", ascending=False).head(15)

    fig = px.bar(
        importance_df.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 15 Important Features"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Feature importance indicates which variables influence "
        "the model overall. It does not establish causation."
    )

except Exception as e:
    st.warning(f"Feature importance unavailable: {e}")

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

st.header("5. Machine Learning Model Evaluation")

metric_cols = st.columns(5)

for col, (name, value) in zip(metric_cols, metrics.items()):
    col.metric(name, f"{value:.2%}")

cm = confusion_matrix(y_test, predictions, labels=[0, 1])

fig = px.imshow(
    cm,
    text_auto=True,
    x=["Stayed", "Left"],
    y=["Stayed", "Left"],
    labels=dict(x="Predicted", y="Actual"),
    title="Confusion Matrix"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# EMPLOYEE RISK TABLE
# --------------------------------------------------

st.header("6. Employee Risk Details")

display_columns = [
    c for c in [
        "Employee_ID",
        "Department",
        "Job_Role",
        "Predicted_Risk_Percentage",
        "Predicted_Risk",
        "Risk_Status"
    ] if c in filtered_df.columns
]

st.dataframe(
    filtered_df[display_columns].sort_values(
        "Predicted_Risk_Percentage",
        ascending=False
    ),
    use_container_width=True
)

# --------------------------------------------------
# DOWNLOAD RESULTS
# --------------------------------------------------

st.subheader("Download Employee Risk Report")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Risk Analysis CSV",
    data=csv_data,
    file_name="employee_attrition_risk_report.csv",
    mime="text/csv"
)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Employee Attrition Prediction & Risk Scoring System | "
    "Machine Learning | Streamlit | HR Analytics"
)

st.caption(
    "Note: Predictions are estimates for analytical purposes, "
    "not definitive decisions about individual employees."
)
