import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder

# ==========================================================
# Load cleaned dataset
# ==========================================================

df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

print("=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

# Remove customerID
df.drop("customerID", axis=1, inplace=True)

# Dictionary to store encoders
encoders = {}

# Encode categorical columns
for column in df.columns:

    if df[column].dtype == "object":

        encoder = LabelEncoder()

        df[column] = encoder.fit_transform(df[column])

        encoders[column] = encoder

# Save encoded dataset
df.to_csv(
    "data/processed/encoded_customer_churn.csv",
    index=False
)

# Save all encoders
joblib.dump(
    encoders,
    "models/encoders.pkl"
)

print("\nEncoded dataset saved successfully!")
print("Encoders saved successfully!")
print("\nDataset Shape:", df.shape)