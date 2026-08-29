import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/random_forest.pkl")

# Example customer data
customer = {
    "gender": 0,
    "SeniorCitizen": 0,
    "Partner": 1,
    "Dependents": 0,
    "tenure": 12,
    "PhoneService": 1,
    "MultipleLines": 0,
    "InternetService": 1,
    "OnlineSecurity": 1,
    "OnlineBackup": 0,
    "DeviceProtection": 1,
    "TechSupport": 1,
    "StreamingTV": 0,
    "StreamingMovies": 0,
    "Contract": 0,
    "PaperlessBilling": 1,
    "PaymentMethod": 2,
    "MonthlyCharges": 70.35,
    "TotalCharges": 845.50
}

# Convert dictionary to DataFrame
customer_df = pd.DataFrame([customer])

# Prediction
prediction = model.predict(customer_df)

# Probability
probability = model.predict_proba(customer_df)

print("=" * 60)

if prediction[0] == 1:
    print("Prediction : Customer Will Churn")
else:
    print("Prediction : Customer Will Stay")

print("\nProbability")

print(probability)