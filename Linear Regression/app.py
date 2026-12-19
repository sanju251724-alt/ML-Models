import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Linear Regression - Advertising", layout="wide")
st.title("Linear Regression - Advertising Dataset")

FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"


# ---------------------------------------------------------------- Load data
@st.cache_data
def load_csv(source):
    return pd.read_csv(source)


uploaded = st.sidebar.file_uploader("Upload advertising.csv", type="csv")
if uploaded is not None:
    df = load_csv(uploaded)
elif os.path.exists("advertising.csv"):
    df = load_csv("advertising.csv")
else:
    st.info("Upload `advertising.csv` in the sidebar (or place it next to app.py).")
    st.stop()

missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing_cols:
    st.error(f"The dataset is missing required columns: {missing_cols}")
    st.stop()

tab_explore, tab_clean, tab_plots, tab_model = st.tabs(
    ["Explore", "Data Quality & Cleaning", "Visualisations", "Linear Regression"]
)

# ------------------------------------------------------------------ Explore
with tab_explore:
    st.subheader("Dataset preview")
    st.write("Dataset shape:", df.shape)
    st.dataframe(df.head())

    st.subheader("Advertising spend by channel (NumPy)")
    ad_spend = df[FEATURES].to_numpy()
    st.write("NumPy array shape:", ad_spend.shape)
    summary = pd.DataFrame(
        {
            "Mean spend": np.mean(ad_spend, axis=0),
            "Total spend": np.sum(ad_spend, axis=0),
        },
        index=FEATURES,
    )
    st.dataframe(summary)

    st.subheader("Dataset information")
    buf = io.StringIO()
    df.info(buf=buf)
    st.text(buf.getvalue())

    st.subheader("Descriptive statistics")
    st.dataframe(df.describe())

    st.subheader("Selected columns")
    st.dataframe(df[["TV", "Sales"]].head())

    explore_df = df.copy()
    explore_df["Total_Ad_Spend"] = explore_df[FEATURES].sum(axis=1)
    st.subheader("Five records with the highest sales")
    st.dataframe(explore_df.sort_values(TARGET, ascending=False).head())

# ----------------------------------------------------------- Data quality
with tab_clean:
    st.subheader("Data quality check")
    st.write("Rows and columns:", df.shape)
    st.write("Column names:", df.columns.tolist())
    c1, c2 = st.columns(2)
    with c1:
        st.write("Data types")
        st.dataframe(df.dtypes.astype(str).to_frame("dtype"))
    with c2:
        st.write("Missing values")
        st.dataframe(df.isnull().sum().to_frame("Missing count"))
    st.write("Duplicate rows:", int(df.duplicated().sum()))

    st.subheader("Cleaning")
    clean_df = df.copy()
    duplicates_before = int(clean_df.duplicated().sum())
    clean_df = clean_df.drop_duplicates()

    numeric_cols = clean_df.select_dtypes(include=np.number).columns
    missing_before = clean_df[numeric_cols].isna().sum()
    clean_df[numeric_cols] = clean_df[numeric_cols].fillna(
        clean_df[numeric_cols].median()
    )

    st.write("Duplicate rows removed:", duplicates_before)
    st.write("Missing values before cleaning:")
    st.dataframe(missing_before.to_frame("Missing before"))
    st.write("Shape after preprocessing:", clean_df.shape)

# ------------------------------------------------------------- Visualise
with tab_plots:
    plot_cols = FEATURES + [TARGET]

    st.subheader("Distribution of advertising spend and sales")
    bins = st.slider("Number of bins", 5, 50, 15)
    fig1 = plt.figure(figsize=(10, 7))
    for i, col in enumerate(plot_cols, 1):
        ax = fig1.add_subplot(2, 2, i)
        ax.hist(clean_df[col], bins=bins, edgecolor="black")
        ax.set_title(col)
    fig1.suptitle("Distribution of Advertising Spend and Sales")
    fig1.tight_layout()
    st.pyplot(fig1)

    st.subheader("Correlation heatmap")
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        clean_df[plot_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax2
    )
    ax2.set_title("Correlation Heatmap")
    st.pyplot(fig2)

# -------------------------------------------------------- Linear regression
with tab_model:
    st.subheader("Train a linear regression model")
    selected = st.multiselect("Features", FEATURES, default=FEATURES)
    test_size = st.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
    seed = st.number_input("Random seed", value=42, step=1)

    if not selected:
        st.warning("Select at least one feature.")
    else:
        X = clean_df[selected]
        y = clean_df[TARGET]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(seed)
        )
        model = LinearRegression().fit(X_train, y_train)
        pred = model.predict(X_test)

        m1, m2, m3 = st.columns(3)
        m1.metric("R² (test)", f"{r2_score(y_test, pred):.3f}")
        m2.metric("RMSE (test)", f"{np.sqrt(mean_squared_error(y_test, pred)):.3f}")
        m3.metric("Intercept", f"{model.intercept_:.3f}")

        st.write("Coefficients")
        st.dataframe(pd.DataFrame({"Feature": selected, "Coefficient": model.coef_}))

        fig3, ax3 = plt.subplots(figsize=(6, 5))
        ax3.scatter(y_test, pred, alpha=0.7)
        lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
        ax3.plot(lims, lims, "r--")
        ax3.set_xlabel("Actual Sales")
        ax3.set_ylabel("Predicted Sales")
        ax3.set_title("Actual vs Predicted Sales")
        st.pyplot(fig3)

        st.subheader("Predict sales")
        cols = st.columns(len(selected))
        inputs = {}
        for col_ui, feat in zip(cols, selected):
            inputs[feat] = col_ui.number_input(
                f"{feat} spend", min_value=0.0, value=float(clean_df[feat].median())
            )
        new_pred = model.predict(pd.DataFrame([inputs]))[0]
        st.success(f"Predicted Sales: {new_pred:.2f}")
