import os
import pandas as pd

# Dataset path
file_path = os.path.join(
    "data",
    "raw",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("Looking for file at:", os.path.abspath(file_path))
print("File exists:", os.path.exists(file_path))

# Load dataset
df = pd.read_csv(file_path)

print("\nDataset Loaded Successfully!")
print(df.head())
print("\nShape:", df.shape)
