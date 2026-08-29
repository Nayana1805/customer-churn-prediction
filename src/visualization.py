import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create reports folder if it doesn't exist
os.makedirs("reports", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

sns.set(style="whitegrid")

# 1. Churn Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df)
plt.title("Customer Churn Distribution")
plt.savefig("reports/churn_distribution.png")
plt.close()

# 2. Gender Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="gender", data=df)
plt.title("Gender Distribution")
plt.savefig("reports/gender_distribution.png")
plt.close()

# 3. Contract Distribution
plt.figure(figsize=(7,5))
sns.countplot(x="Contract", data=df)
plt.title("Contract Distribution")
plt.xticks(rotation=20)
plt.savefig("reports/contract_distribution.png")
plt.close()

# 4. Monthly Charges Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["MonthlyCharges"], bins=30, kde=True)
plt.title("Monthly Charges Distribution")
plt.savefig("reports/monthly_charges_distribution.png")
plt.close()

print("✅ All graphs have been saved in the reports folder.")