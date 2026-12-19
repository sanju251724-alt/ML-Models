# Linear Regression

Streamlit app that explores the Advertising dataset (TV, Radio, Newspaper -> Sales),
cleans it, visualises it, and trains a linear regression model.

## Folder structure
```
Linear Regression/
├── app.py
├── requirements.txt
├── README.md
├── advertising.csv        <- put your dataset here (optional)
└── .streamlit/config.toml
```

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

If `advertising.csv` is not in this folder, upload it from the sidebar.
Required columns: TV, Radio, Newspaper, Sales.
