import pandas as pd

# 1. Load the dataset
df = pd.read_csv("data/ai4i2020.csv")

# 2. Display the first five records
print("\n--- First Five Rows ---")
print(df.head())

# 3. Display the number of rows and columns
print("\n--- Dataset Shape ---")
print(df.shape)

# 4. Display column names
print("\n--- Column Names ---")
print(df.columns.tolist())

# 5. Check for missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 6. Count normal and failure records
print("\n--- Machine Failure Distribution ---")
print(df["Machine failure"].value_counts())
