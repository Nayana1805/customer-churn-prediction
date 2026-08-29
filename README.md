📊 ChurnGuard AI – Customer Churn Prediction

📌 Project Overview
ChurnGuard AI is a machine learning-based customer churn prediction system that predicts whether a telecom customer is likely to leave the service.
The project performs data preprocessing, exploratory data analysis, feature engineering, model training, and evaluation.
A Streamlit web application is also developed to provide an interactive interface for making churn predictions.

🎯 Key Features
- Customer churn prediction
- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Feature engineering
- Logistic Regression and Random Forest models
- Model comparison and evaluation
- Prediction probability
- Interactive Streamlit application
- Prediction history

🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Plotly
- Joblib
- Streamlit

📊 Dataset
The project uses the "Telco Customer Churn dataset" containing 7,043 customer records and 21 attributes.
After data cleaning, 7,032 records were used for modeling.
The dataset contains information such as:
- Customer demographics
- Tenure
- Contract type
- Internet services
- Payment method
- Monthly charges
- Total charges
- Churn status

🤖 Model & Performance
Two machine learning models were implemented:
- Logistic Regression – baseline model
- Random Forest – final prediction model

Random Forest Performance
**Accuracy: 78.82%**
| Class     | Precision | Recall | F1-Score |
| No Churn  | 0.83      | 0.90   | 0.86     |
| Churn     | 0.63      | 0.48   | 0.55     |

📂 Project Structure

```text
customer-churn-prediction/
│
├── data/
├── models/
├── reports/
├── src/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore

🔮 Future Scope
-Improve churn detection using advanced models
-Hyperparameter tuning
-Handle class imbalance
-Add Explainable AI (SHAP)
-Provide customer retention recommendations
-Deploy the application on the cloud
