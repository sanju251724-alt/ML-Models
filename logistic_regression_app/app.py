"""
Salary Increment / Promotion Prediction App (Logistic Regression) — Streamlit Web App
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

st.set_page_config(
    page_title="Promotion Predictor (Logistic Regression)",
    page_icon="📈",
    layout="wide",
)


@st.cache_data
def load_and_clean_data():
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "Salary_Increment_Dataset.csv",
        base_dir / "Salary_Increment_Dataset (1).csv",
        Path("Salary_Increment_Dataset.csv"),
        Path("Salary_Increment_Dataset (1).csv"),
    ]
    dataset_path = next((p for p in candidates if p.exists()), None)
    if dataset_path is None:
        return None, None, 0

    df_raw = pd.read_csv(dataset_path)
    dup_count = int(df_raw.duplicated().sum())
    df = df_raw.drop_duplicates().reset_index(drop=True)

    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    return df, str(dataset_path), dup_count


df, dataset_path, dup_count = load_and_clean_data()
if df is None:
    st.error("Dataset not found. Place 'Salary_Increment_Dataset.csv' next to app.py.")
    st.stop()

st.sidebar.header("Model Settings")
test_size = st.sidebar.slider("Test Split Size (%)", 10, 40, 20, step=5) / 100.0
c_reg = st.sidebar.select_slider("Regularization (C)", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)

st.sidebar.divider()
st.sidebar.header("Predict Employee Promotion")
exp_years = st.sidebar.number_input("Experience (Years)", min_value=0.0, max_value=40.0, value=7.0, step=0.5)
perf_score = st.sidebar.number_input("Performance Score", min_value=0.0, max_value=10.0, value=7.5, step=0.1)

feature_cols = ["Experience_Years", "Performance_Score"]
X = df[feature_cols]
y = df["Promoted"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(C=c_reg, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]
acc = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else np.nan

sample = pd.DataFrame([[exp_years, perf_score]], columns=feature_cols)
sample_scaled = scaler.transform(sample)
pred_label = int(model.predict(sample_scaled)[0])
pred_prob = float(model.predict_proba(sample_scaled)[0][1])

st.title("📈 Employee Promotion Predictor (Logistic Regression)")
st.caption(f"Dataset: `{Path(dataset_path).name}` · {len(df)} records · Duplicates removed: {dup_count}")

tab_predict, tab_eval, tab_explore = st.tabs(["Predict", "Model Evaluation", "Explore Data"])

with tab_predict:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Prediction", "Promoted (1)" if pred_label == 1 else "Not Promoted (0)")
    c2.metric("Promotion Probability", f"{pred_prob * 100:.1f}%")
    c3.metric("Test Accuracy", f"{acc * 100:.1f}%")
    c4.metric("ROC AUC", f"{roc_auc:.3f}" if not np.isnan(roc_auc) else "N/A")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    palette = {0: "#577590", 1: "#2a9d8f"}
    sns.scatterplot(
        data=df,
        x="Experience_Years",
        y="Performance_Score",
        hue="Promoted",
        palette=palette,
        alpha=0.8,
        ax=ax,
    )
    ax.scatter(
        [exp_years],
        [perf_score],
        color="#e63946",
        edgecolors="black",
        s=200,
        marker="*",
        label="Candidate",
        zorder=5,
    )
    ax.set_title("Experience vs. Performance Score by Promotion Status")
    ax.set_xlabel("Experience (Years)")
    ax.set_ylabel("Performance Score")
    ax.legend(title="Promoted")
    st.pyplot(fig)

with tab_eval:
    cm = confusion_matrix(y_test, y_pred)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix")
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No (0)", "Yes (1)"],
            yticklabels=["No (0)", "Yes (1)"],
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        st.pyplot(fig_cm)
    with c2:
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    st.subheader("Standardized Feature Coefficients")
    coef_df = pd.DataFrame({
        "Feature": feature_cols,
        "Coefficient": model.coef_[0].round(4),
        "Odds Ratio": np.exp(model.coef_[0]).round(4),
    })
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

with tab_explore:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(15), use_container_width=True, hide_index=True)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe().round(2), use_container_width=True)

    st.subheader("Promotion Counts")
    st.bar_chart(df["Promoted"].value_counts())
