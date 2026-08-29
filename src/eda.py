import pandas as pd

# Load dataset
file_path = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

print("=" * 60)
print("CUSTOMER CHURN DATASET INFORMATION")
print("=" * 60)

# Dataset Shape
print("\n1. Dataset Shape")
print(df.shape)

# Column Names
print("\n2. Column Names")
print(df.columns.tolist())

# Data Types
print("\n3. Data Types")
print(df.dtypes)

# Missing Values
print("\n4. Missing Values")
print(df.isnull().sum())

# Duplicate Records
print("\n5. Duplicate Records")
print(df.duplicated().sum())

# Summary Statistics
print("\n6. Summary Statistics")
print(df.describe(include="all"))
