"""
Fruit Classification Using K-Nearest Neighbors (KNN) — Streamlit Web App
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Fruit Classifier (KNN)",
    page_icon="🍎",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Load & Clean Data
# ---------------------------------------------------------------------------
@st.cache_data
def load_and_clean_data():
    candidates = [
        Path("fruit_classification_100_records.csv"),
        Path("fruit_classification_100_records (4).csv"),
    ]
    dataset_path = next((p for p in candidates if p.exists()), None)
    if dataset_path is None:
        return None, None, 0

    df_raw = pd.read_csv(dataset_path)
    dup_count = int(df_raw.duplicated().sum())
    df = df_raw.drop_duplicates().reset_index(drop=True)

    numeric_cols = df.select_dtypes(include=np.number).columns
    categorical_cols = df.select_dtypes(include="object").columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in categorical_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    df["Fruit"] = df["Fruit"].astype(str)
    return df, str(dataset_path), dup_count


df, dataset_path, dup_count = load_and_clean_data()
if df is None:
    st.error("Dataset not found. Place 'fruit_classification_100_records.csv' in the same folder as app.py.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.header("Model Settings")
n_neighbors = st.sidebar.slider("Number of Neighbors (K)", min_value=1, max_value=15, value=3, step=2)
test_size = st.sidebar.slider("Test Split Size (%)", min_value=10, max_value=40, value=20, step=5) / 100.0

st.sidebar.divider()
st.sidebar.header("Predict a New Fruit")
input_weight = st.sidebar.number_input("Weight (g)", min_value=1.0, max_value=500.0, value=145.0, step=1.0)
input_size = st.sidebar.number_input("Size (cm)", min_value=1.0, max_value=20.0, value=6.7, step=0.1)

# ---------------------------------------------------------------------------
# Train KNN Model
# ---------------------------------------------------------------------------
X = df[["Weight_g", "Size_cm"]]
y = df["Fruit"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_model = KNeighborsClassifier(n_neighbors=n_neighbors)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

# Predict new fruit
new_fruit = pd.DataFrame([[input_weight, input_size]], columns=["Weight_g", "Size_cm"])
new_fruit_scaled = scaler.transform(new_fruit)
pred_class = knn_model.predict(new_fruit_scaled)[0]
pred_proba = knn_model.predict_proba(new_fruit_scaled)[0]
classes = list(knn_model.classes_)

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("🍎🍊 Fruit Classification App (K-Nearest Neighbors)")
st.caption(f"Loaded dataset: `{dataset_path}` · {len(df)} records · Duplicates removed: {dup_count}")

tab_predict, tab_eval, tab_explore = st.tabs(["Predict", "Model Evaluation", "Explore & Clean"])

with tab_predict:
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Fruit", pred_class)
    col2.metric("Model Accuracy", f"{acc * 100:.1f}%")
    col3.metric("K Neighbors", n_neighbors)

    st.subheader("Prediction Probabilities")
    prob_df = pd.DataFrame({"Fruit": classes, "Probability": [f"{p * 100:.1f}%" for p in pred_proba]})
    st.dataframe(prob_df, use_container_width=True, hide_index=True)

    st.subheader("Fruit Distribution & Your Input")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    palette = {"Apple": "#e74c3c", "Orange": "#f39c12"}
    sns.scatterplot(data=df, x="Weight_g", y="Size_cm", hue="Fruit", palette=palette, s=60, ax=ax)
    ax.scatter(
        [input_weight],
        [input_size],
        color="#2ecc71",
        edgecolors="black",
        s=180,
        marker="*",
        label=f"New Fruit ({pred_class})",
        zorder=5,
    )
    ax.set_title("Fruit Distribution by Weight and Size")
    ax.set_xlabel("Weight (g)")
    ax.set_ylabel("Size (cm)")
    ax.legend(title="Fruit Type")
    st.pyplot(fig)

with tab_eval:
    c1, c2 = st.columns(2)
    c1.metric("Training Records", len(X_train))
    c2.metric("Testing Records", len(X_test))

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax_cm)
    ax_cm.set_title("Confusion Matrix - Fruit Classification")
    ax_cm.set_xlabel("Predicted Label")
    ax_cm.set_ylabel("True Label")
    st.pyplot(fig_cm)

    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    st.subheader("Test Set Predictions")
    results_df = pd.DataFrame({
        "Weight_g": X_test["Weight_g"].values,
        "Size_cm": X_test["Size_cm"].values,
        "Actual Fruit": y_test.values,
        "Predicted Fruit": y_pred,
    })
    st.dataframe(results_df, use_container_width=True, hide_index=True)

with tab_explore:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe().round(2), use_container_width=True)

    st.subheader("Class Counts")
    st.bar_chart(df["Fruit"].value_counts())

    st.subheader("Outlier Check (Boxplots)")
    b1, b2 = st.columns(2)
    with b1:
        fig_w, ax_w = plt.subplots(figsize=(4.5, 3))
        sns.boxplot(x=df["Weight_g"], ax=ax_w)
        ax_w.set_title("Weight (g)")
        st.pyplot(fig_w)
    with b2:
        fig_s, ax_s = plt.subplots(figsize=(4.5, 3))
        sns.boxplot(x=df["Size_cm"], ax=ax_s)
        ax_s.set_title("Size (cm)")
        st.pyplot(fig_s)
