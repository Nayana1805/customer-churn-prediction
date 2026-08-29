import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ============================================================
# Load Encoded Dataset
# ============================================================

df = pd.read_csv("data/processed/encoded_customer_churn.csv")

# ============================================================
# Features (X) and Target (y)
# ============================================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ============================================================
# Split Dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================================
# Create Random Forest Model
# ============================================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# ============================================================
# Train Model
# ============================================================

model.fit(X_train, y_train)

# ============================================================
# Prediction
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# Accuracy
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("=" * 60)
print("RANDOM FOREST MODEL")
print("=" * 60)

print(f"\nAccuracy : {accuracy:.4f}")

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ============================================================
# Save Model
# ============================================================

joblib.dump(model, "models/random_forest.pkl")

print("\nRandom Forest model saved successfully!")