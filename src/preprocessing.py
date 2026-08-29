import pandas as pd

# ----------------------------------
# Load Dataset
# ----------------------------------
df = pd.read_csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

# ----------------------------------
# Convert TotalCharges to numeric
# ----------------------------------
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# ----------------------------------
# Check missing values
# ----------------------------------
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# ----------------------------------
# Remove rows with missing values
# ----------------------------------
df = df.dropna()

# ----------------------------------
# Check missing values again
# ----------------------------------
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ----------------------------------
# Check duplicate rows
# ----------------------------------
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ----------------------------------
# Remove duplicate rows
# ----------------------------------
df = df.drop_duplicates()

# ----------------------------------
# Save cleaned dataset
# ----------------------------------
df.to_csv("data/processed/cleaned_customer_churn.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("\nFinal Dataset Shape:")
print(df.shape)