# Naive Bayes - Restaurant Review Sentiment

Streamlit app that explores the Restaurant Reviews dataset, trains a TF-IDF +
Complement Naive Bayes classifier, evaluates it, and predicts whether a review
is positive or negative.

## Folder structure
```
Naive Bayes/
├── app.py
├── Restaurant_Reviews_Sentiment_Dataset.csv
├── requirements.txt
├── README.md
└── .streamlit/config.toml
```

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

If the CSV is not in this folder, upload it from the sidebar.
Required columns: Review, Liked (1 = positive, 0 = negative).
