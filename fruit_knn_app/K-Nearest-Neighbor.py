"""
Student Exercise: Fruit Classification Using K-Nearest Neighbors (KNN)

Mini Project | 100 Records

Dataset columns:
- Weight_g: Fruit weight in grams
- Size_cm: Fruit size in centimetres
- Fruit: Apple or Orange
"""

# # Student Exercise: Fruit Classification Using KNN
#
# **Mini Project | 100 Records | Google Colab**
#
# ## Problem Statement
# A fruit shop wants to automatically classify fruits as **Apple** or **Orange** based on their weight and size.
#
# Your task is to build a Machine Learning classification model using the **K-Nearest Neighbors (KNN)** algorithm.
#
# Use the provided dataset: `fruit_classification_100_records.csv`.
#
# ## Project Requirements
# - Explore and understand the dataset.
# - Perform basic data cleaning and data handling.
# - Prepare the input features and target.
# - Split the dataset into training and testing sets.
# - Scale the features.
# - Train a KNN model.
# - Evaluate the model.
# - Predict the category of a new fruit.
#
# **Instructions:** Read each task carefully and write your own Python code in the empty code cell below it. Do not copy a completed solution. Run each cell and check the output before moving to the next task.

# ## Dataset Information
#
# | Column | Description |
# |---|---|
# | `Weight_g` | Fruit weight in grams |
# | `Size_cm` | Fruit size in centimetres |
# | `Fruit` | Target class: Apple or Orange |
#
# - Total records: 100
# - Input features: 2
# - Target column: 1
# - Classes: Apple and Orange
#
# ---

# ## Task 1 – Import Required Libraries
#
# Import the required libraries:
# - Pandas
# - NumPy
# - Matplotlib
# - Seaborn
# - `train_test_split`
# - `StandardScaler`
# - `KNeighborsClassifier`
# - Evaluation metrics: `accuracy_score`, `confusion_matrix`, and `classification_report`
#
# ---

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

# ## Task 2 – Upload and Load the Dataset
#
# Upload `fruit_classification_100_records.csv` into Google Colab and read it into a DataFrame named `df`.
#
# Display a message confirming that the dataset has been loaded.
#
# ---

from pathlib import Path

dataset_candidates = [
    Path("fruit_classification_100_records.csv"),
    Path("fruit_classification_100_records (4).csv"),
]
dataset_path = next((path for path in dataset_candidates if path.exists()), None)

if dataset_path is None:
    raise FileNotFoundError(
        "Dataset not found. Place 'fruit_classification_100_records.csv' "
        "in the same folder as this Python file."
    )

df = pd.read_csv(dataset_path)
print(f"Dataset loaded successfully: {dataset_path}")

# ## Task 3 – Display the Dataset
#
# Display:
# - First 5 records
# - Last 5 records
# - A random sample of 5 records
#
# ---

print(df.head())
print(df.tail())
print(df.sample(5))

# ## Task 4 – Understand the Dataset
#
# Find and display:
# - Number of rows and columns using `shape`
# - Column names
# - Dataset information using `info()`
#
# ---

print(df.shape)
print(df.columns)
print(df.info())

# ## Task 5 – Statistical Summary
#
# Use `describe()` to display the statistical summary of the numerical columns.
#
# ---

print(df.describe())

# ## Task 6 – Check Missing Values
#
# Check missing values:
# - Display missing values in each column.
# - Display the total number of missing values.
#
# ---

print(df.isnull().sum())
print(df.isnull().sum().sum())

# ## Task 7 – Check and Remove Duplicate Records
#
# 1. Count the duplicate records using `duplicated()`.
# 2. Remove duplicate records using `drop_duplicates()`.
# 3. Reset the index.
# 4. Display the dataset shape after cleaning.
#
# ---

print("Duplicate records:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Dataset shape after removing duplicates:", df.shape)

# ## Task 8 – Handle Missing Values
#
# Handle missing values:
# - For numerical columns, fill missing values using the median.
# - For categorical columns, fill missing values using the mode.
# - Check again to confirm that missing values have been handled.
#
# ---

numeric_columns = df.select_dtypes(include=np.number).columns
categorical_columns = df.select_dtypes(include="object").columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

print(df.isnull().sum())

# ## Task 9 – Check Data Types
#
# 1. Display the data types of all columns.
# 2. If necessary, convert the `Fruit` column to a suitable text data type.
# 3. Display the data types again.
#
# ---

print(df.dtypes)
df['Fruit']=df['Fruit'].astype(str)
print(df.dtypes)

# ## Task 10 – Explore Fruit Categories
#
# 1. Display the unique fruit categories.
# 2. Count the number of Apple and Orange records using `value_counts()`.
#
# ---

print(df.Fruit.unique())
print(df.Fruit.value_counts())

# ## Task 11 – Check Values and Outliers
#
# 1. Find the minimum and maximum weight.
# 2. Find the minimum and maximum size.
# 3. Check for non-positive measurements.
# 4. Use boxplots to visually inspect possible outliers.
#
# Do not remove an outlier unless you can justify that it is an invalid record.
#
# ---

print(df["Weight_g"].min())
print(df["Size_cm"].min())
print(df["Weight_g"].max())
print(df["Size_cm"].max())

print("\nRows with non-positive measurements:")
print(df[(df["Weight_g"] <= 0) | (df["Size_cm"] <= 0)])

sns.boxplot(x=df['Weight_g'])
plt.show()
sns.boxplot(x=df['Size_cm'])
plt.show()

# ## Task 12 – Visualize the Dataset
#
# Create a scatter plot:
# - X-axis: `Weight_g`
# - Y-axis: `Size_cm`
# - Use different colors for Apple and Orange.
# - Add a title, axis labels, and legend.
#
# ---

import seaborn as sns
import matplotlib.pyplot as plt

sns.scatterplot(data=df, x='Weight_g', y='Size_cm', hue='Fruit', palette={'Apple': 'red', 'Orange': 'blue'})
plt.title('Fruit Distribution by Weight and Size')
plt.xlabel('Weight (g)')
plt.ylabel('Size (cm)')
plt.legend(title='Fruit Type')
plt.show()

# ## Task 13 – Separate Features and Target
#
# Create:
# - `X` containing `Weight_g` and `Size_cm`.
# - `y` containing the `Fruit` column.
#
# Display the first five rows of both.
#
# ---

x=df[['Weight_g','Size_cm']]
y=df['Fruit']
print(x.head())
print(y.head())

# ## Task 14 – Split the Dataset
#
# Use `train_test_split()` to divide the data:
# - 80% training data
# - 20% testing data
# - `random_state=42`
# - Use `stratify=y`
#
# Display the number of training and testing records.
#
# ---

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
print("Training records:", len(x_train))
print("Testing records:", len(x_test))

# ## Task 15 – Feature Scaling
#
# 1. Create a `StandardScaler` object.
# 2. Fit and transform the training features.
# 3. Transform the testing features using the same scaler.
# 4. Store the results in `X_train_scaled` and `X_test_scaled`.
#
# ---

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(x_train)
X_test_scaled = scaler.transform(x_test)
print("Features scaled successfully!")

# ## Task 16 – Create and Train the KNN Model
#
# 1. Create a `KNeighborsClassifier` model.
# 2. Set `n_neighbors=3`.
# 3. Train the model using the scaled training data.
# 4. Display a model-training success message.
#
# ---

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train_scaled, y_train)
print("Model trained successfully!")

# ## Task 17 – Predict Test Data
#
# Use the trained model to predict the fruit categories for `X_test_scaled`.
#
# Create a DataFrame containing:
# - Actual Fruit
# - Predicted Fruit
#
# Display the first 10 results.
#
# ---

y_pred = knn_model.predict(X_test_scaled)

results = pd.DataFrame({
    "Actual Fruit": y_test.reset_index(drop=True),
    "Predicted Fruit": y_pred
})
print(results.head(10))

# ## Task 18 – Evaluate Model Performance
#
# Calculate and display:
# - Model accuracy
# - Classification report (precision, recall, and F1-score)
#
# ---

y_pred = knn_model.predict(X_test_scaled)
print("Accuracy Score:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ## Task 19 – Confusion Matrix
#
# Create and display a confusion matrix to compare actual and predicted fruit categories.
#
# Include suitable class labels and a title.
#
# ---

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Apple', 'Orange'],
            yticklabels=['Apple', 'Orange'])
plt.title('Confusion Matrix - Fruit Classification')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# ## Task 20 – Predict a New Fruit
#
# A fruit shop receives a new fruit with:
# - Weight: 145 grams
# - Size: 6.7 cm
#
# Create a DataFrame for this fruit, scale it using the existing scaler, and predict whether it is an Apple or Orange.
#
# Display the input and predicted category.
#
# ---

new_fruit = pd.DataFrame([[145, 6.7]], columns=['Weight_g', 'Size_cm'])
new_fruit_scaled = scaler.transform(new_fruit)
prediction = knn_model.predict(new_fruit_scaled)
print("--- New Fruit Prediction ---")
print(f"Input Features: Weight = 145 g, Size = 6.7 cm")
print(f"Predicted Class: {prediction[0]}")

# # Final Project Checklist
#
# Before submitting your notebook, confirm that you have completed all tasks.
#
# - [ ] Imported the required libraries.
# - [ ] Uploaded and loaded the CSV dataset.
# - [ ] Displayed and explored the dataset.
# - [ ] Checked missing values and duplicates.
# - [ ] Handled missing values and checked data types.
# - [ ] Explored fruit categories.
# - [ ] Checked measurements and possible outliers.
# - [ ] Visualized the data.
# - [ ] Separated features and target.
# - [ ] Split the data into training and testing sets.
# - [ ] Scaled the features.
# - [ ] Created and trained the KNN model.
# - [ ] Predicted and evaluated test records.
# - [ ] Created a confusion matrix.
# - [ ] Predicted a new fruit.
#
# ## Submission Instructions
#
# Submit your completed Google Colab notebook with:
# - All code cells completed.
# - All code cells executed.
# - Outputs visible.
# - Final predictions and evaluation results displayed.
#
# **Learning Outcome:** By completing this project, you will practice data exploration, data cleaning, data handling, preprocessing, KNN classification, model evaluation, and prediction.
