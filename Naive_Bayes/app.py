import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB

st.set_page_config(page_title="Naive Bayes - Review Sentiment", layout="wide")
st.title("Naive Bayes - Restaurant Review Sentiment")

DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "Restaurant_Reviews_Sentiment_Dataset.csv")


# ---------------------------------------------------------------- Load data
@st.cache_data
def load_csv(source):
    return pd.read_csv(source)


uploaded = st.sidebar.file_uploader("Upload reviews CSV", type="csv")
if uploaded is not None:
    data = load_csv(uploaded)
elif os.path.exists(DEFAULT_CSV):
    data = load_csv(DEFAULT_CSV)
else:
    st.info("Upload the reviews CSV in the sidebar (or place it next to app.py).")
    st.stop()

missing_cols = [c for c in ["Review", "Liked"] if c not in data.columns]
if missing_cols:
    st.error(f"The dataset is missing required columns: {missing_cols}")
    st.stop()

data = data.dropna(subset=["Review", "Liked"]).reset_index(drop=True)

# ------------------------------------------------------------ Sidebar params
st.sidebar.header("Model settings")
ngram_max = st.sidebar.selectbox("Max n-gram size", [1, 2, 3], index=1)
min_df = st.sidebar.slider("min_df", 1, 5, 2)
max_df = st.sidebar.slider("max_df", 0.5, 1.0, 0.9, 0.05)
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)


# -------------------------------------------------------------------- Train
@st.cache_resource
def train(reviews, labels, ngram_max, min_df, max_df, test_size):
    X_tr, X_te, y_tr, y_te = train_test_split(
        reviews, labels, test_size=test_size, random_state=42, stratify=labels
    )
    vec = TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df, max_df=max_df)
    model = ComplementNB().fit(vec.fit_transform(X_tr), y_tr)
    y_pred = model.predict(vec.transform(X_te))

    # Final model on all data, used for predictions (as in the original script)
    full_vec = TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df, max_df=max_df)
    full_model = ComplementNB().fit(full_vec.fit_transform(reviews), labels)
    return full_vec, full_model, y_te, y_pred


try:
    vectorizer, model, y_test, y_pred = train(
        tuple(data["Review"]), tuple(data["Liked"]), ngram_max, min_df, max_df, test_size
    )
except ValueError as e:
    st.error(f"Could not train with these settings: {e}")
    st.stop()

tab_explore, tab_eval, tab_predict = st.tabs(["Explore", "Evaluation", "Predict"])

# ------------------------------------------------------------------ Explore
with tab_explore:
    st.subheader("Dataset preview")
    st.write("Dataset shape:", data.shape)
    st.dataframe(data.head(10))

    positive = int((data["Liked"] == 1).sum())
    negative = int((data["Liked"] == 0).sum())

    col1, col2 = st.columns(2)
    with col1:
        st.write("Missing values")
        st.dataframe(data.isnull().sum().to_frame("Missing count"))
    with col2:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie([positive, negative], labels=["Positive", "Negative"], autopct="%1.0f%%")
        ax.set_title("Positive vs Negative Reviews")
        st.pyplot(fig)

# --------------------------------------------------------------- Evaluation
with tab_eval:
    st.subheader("Hold-out test performance")
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    st.pyplot(fig)

    report = classification_report(
        y_test, y_pred, target_names=["Negative", "Positive"], output_dict=True
    )
    st.dataframe(pd.DataFrame(report).T.round(3))

# ------------------------------------------------------------------ Predict
with tab_predict:
    st.subheader("Try a review")
    my_review = st.text_area("Review text", "The food was very delicious")
    if st.button("Predict sentiment"):
        pred = model.predict(vectorizer.transform([my_review]))[0]
        if pred == 1:
            st.success("Positive Review")
        else:
            st.error("Negative Review")

    st.subheader("Batch prediction")
    messages = st.text_area(
        "One review per line",
        "The pizza was amazing\nTerrible service and cold food\nWill definitely come back",
    )
    if st.button("Predict all"):
        lines = [m.strip() for m in messages.splitlines() if m.strip()]
        if lines:
            preds = model.predict(vectorizer.transform(lines))
            st.dataframe(pd.DataFrame({
                "Review": lines,
                "Sentiment": ["Positive" if p == 1 else "Negative" for p in preds],
            }))
