import os
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import plotly.express as px

# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "models/random_forest.pkl"
ENCODERS_PATH = "models/encoders.pkl"
DATASET_PATH = "data/processed/cleaned_customer_churn.csv"
HISTORY_PATH = "data/prediction_history.csv"

# Column order the model was trained on (matches encoded_customer_churn.csv
# after dropping customerID and Churn)
FEATURE_ORDER = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="ChurnGuard AI",
    page_icon="📊",
    layout="wide",
)

# ============================================================
# CACHED LOADERS
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_encoders():
    return joblib.load(ENCODERS_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)


model = load_model()
encoders = load_encoders()

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📊 ChurnGuard AI")

menu = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🤖 Prediction", "📈 Analytics", "ℹ️ About"],
)

# ============================================================
# HOME PAGE
# ============================================================

if menu == "🏠 Home":

    st.title("📊 ChurnGuard AI")
    st.subheader("AI Powered Customer Churn Prediction System")

    st.write(
        """
Welcome to **ChurnGuard AI**.

This project predicts whether a telecom customer is likely to leave the
company using Machine Learning.

The model used in this project is a **Random Forest Classifier** trained
on the Telco Customer Churn Dataset.

The dashboard allows you to:

- Predict customer churn
- View analytics on the customer base
- Download prediction history
- Explore the customer dataset
"""
    )

    st.divider()

    try:
        df = load_dataset()
        total_customers = len(df)
        churn_rate = (df["Churn"] == "Yes").mean() * 100
    except Exception:
        total_customers = "N/A"
        churn_rate = None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Customers", f"{total_customers}")
    c2.metric("📉 Churn Rate", f"{churn_rate:.2f}%" if churn_rate is not None else "N/A")
    c3.metric("🤖 Model", "Random Forest")
    c4.metric("🎯 Accuracy", "78.82%")

    st.divider()

    st.subheader("🚀 Project Features")

    col1, col2 = st.columns(2)

    with col1:
        st.success("✔ Customer Churn Prediction")
        st.success("✔ Machine Learning Powered")
        st.success("✔ Random Forest Model")
        st.success("✔ Prediction Probability")

    with col2:
        st.success("✔ Analytics Dashboard")
        st.success("✔ Download Reports")
        st.success("✔ Prediction History")
        st.success("✔ Interactive Charts")

# ============================================================
# PREDICTION PAGE
# ============================================================

elif menu == "🤖 Prediction":

    st.title("🤖 Customer Churn Prediction")
    st.write(
        "Fill in the customer details below and click **Predict Customer** "
        "to check whether the customer is likely to Stay or Churn."
    )

    st.divider()

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (Months)", 0, 72, 12)
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )
            internet_service = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["Yes", "No", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["Yes", "No", "No internet service"]
            )

        with col2:
            device_protection = st.selectbox(
                "Device Protection", ["Yes", "No", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["Yes", "No", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["Yes", "No", "No internet service"]
            )
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input(
                "Monthly Charges", min_value=0.0, value=70.0
            )
            total_charges = st.number_input(
                "Total Charges", min_value=0.0, value=800.0
            )

        submitted = st.form_submit_button("🔍 Predict Customer")

    if submitted:

        raw_input = {
            "gender": gender,
            "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        # Encode categorical fields using the saved LabelEncoders
        encoded_row = []
        for col in FEATURE_ORDER:
            value = raw_input[col]
            if col in encoders:
                value = encoders[col].transform([value])[0]
            encoded_row.append(value)

        input_array = np.array([encoded_row])

        prediction = model.predict(input_array)[0]
        probability = model.predict_proba(input_array)[0]

        stay_probability = probability[0] * 100
        churn_probability = probability[1] * 100
        confidence = max(probability) * 100
        prediction_text = "Churn" if prediction == 1 else "Stay"

        # Save to prediction history (all raw inputs + result)
        history_row = raw_input.copy()
        history_row["Prediction"] = prediction_text
        history_row["StayProbability"] = round(stay_probability, 2)
        history_row["ChurnProbability"] = round(churn_probability, 2)

        history_df = pd.DataFrame([history_row])

        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

        # Only append if the existing file's header matches the current
        # schema. Otherwise (e.g. leftover file from an older app version)
        # start a fresh history file instead of corrupting it further.
        header_matches = False
        if os.path.exists(HISTORY_PATH):
            try:
                existing_header = pd.read_csv(HISTORY_PATH, nrows=0).columns.tolist()
                header_matches = existing_header == history_df.columns.tolist()
            except Exception:
                header_matches = False

        if header_matches:
            history_df.to_csv(HISTORY_PATH, mode="a", header=False, index=False)
        else:
            history_df.to_csv(HISTORY_PATH, mode="w", header=True, index=False)

        st.divider()

        if prediction == 1:
            st.error("🔴 This customer is likely to **Churn**")
        else:
            st.success("🟢 This customer is likely to **Stay**")

        st.subheader("Prediction Details")

        c1, c2 = st.columns(2)
        c1.metric("Stay Probability", f"{stay_probability:.2f}%")
        c2.metric("Churn Probability", f"{churn_probability:.2f}%")

        st.write("### Churn Risk")
        st.progress(int(churn_probability))

        st.write(f"### Model Confidence: {confidence:.2f}%")

# ============================================================
# ANALYTICS PAGE
# ============================================================

elif menu == "📈 Analytics":

    st.title("📈 Customer Churn Analytics")
    st.write("Explore the telecom customer dataset through interactive charts.")

    df = load_dataset()

    st.subheader("🔍 Filter Data")
    contract_options = ["All"] + sorted(df["Contract"].unique().tolist())
    contract_filter = st.selectbox("Select Contract Type", contract_options)

    filtered_df = df if contract_filter == "All" else df[df["Contract"] == contract_filter]

    st.divider()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Customers", len(filtered_df))
    c2.metric("Average Monthly Charges", f"${filtered_df['MonthlyCharges'].mean():.2f}")
    c3.metric("Average Tenure", f"{filtered_df['tenure'].mean():.1f} Months")

    st.divider()

    st.subheader("📄 Dataset Preview")
    st.dataframe(filtered_df.head(20))

    csv_data = filtered_df.to_csv(index=False)
    st.download_button(
        "📥 Download Filtered Dataset",
        data=csv_data,
        file_name="customer_dataset.csv",
        mime="text/csv",
        key="download_dataset",
    )

    st.divider()

    st.subheader("📊 Charts")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        churn_counts = filtered_df["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Churn", "Count"]
        fig_pie = px.pie(
            churn_counts, names="Churn", values="Count", title="Churn Distribution"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        contract_counts = filtered_df["Contract"].value_counts().reset_index()
        contract_counts.columns = ["Contract", "Count"]
        fig_bar = px.bar(
            contract_counts, x="Contract", y="Count", title="Customers by Contract"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        internet_counts = filtered_df["InternetService"].value_counts().reset_index()
        internet_counts.columns = ["InternetService", "Count"]
        fig_internet = px.bar(
            internet_counts,
            x="InternetService",
            y="Count",
            title="Customers by Internet Service",
        )
        st.plotly_chart(fig_internet, use_container_width=True)

    with chart_col4:
        fig_monthly = px.histogram(
            filtered_df, x="MonthlyCharges", nbins=30, title="Monthly Charges Distribution"
        )
        st.plotly_chart(fig_monthly, use_container_width=True)

    fig_tenure = px.histogram(
        filtered_df, x="tenure", nbins=30, title="Tenure Distribution"
    )
    st.plotly_chart(fig_tenure, use_container_width=True)

    st.divider()

    st.subheader("🕘 Prediction History")

    if os.path.exists(HISTORY_PATH):
        try:
            history_df = pd.read_csv(HISTORY_PATH)
        except Exception:
            st.warning(
                "The prediction history file is corrupted (likely left over "
                "from an older version of this app) and could not be read. "
                "Delete `data/prediction_history.csv` and make a new "
                "prediction to start a fresh, valid history file."
            )
            history_df = None

        if history_df is not None:
            st.dataframe(history_df.tail(20))

            history_csv = history_df.to_csv(index=False)
            st.download_button(
                "📥 Download Prediction History",
                data=history_csv,
                file_name="prediction_history.csv",
                mime="text/csv",
                key="download_history",
            )
    else:
        st.info("No predictions have been made yet. Visit the Prediction page to get started.")

# ============================================================
# ABOUT PAGE
# ============================================================

elif menu == "ℹ️ About":

    st.title("ℹ️ About ChurnGuard AI")

    st.write(
        """
**ChurnGuard AI** is a customer churn prediction system built for the
Telco Customer Churn dataset.

### 🛠 Technologies Used
- Python
- Streamlit
- Pandas / NumPy
- Scikit-Learn
- Plotly
- Joblib

### 📂 Dataset
The dataset contains customer account information, demographics, and the
services each customer has signed up for, along with whether they churned.

### 🤖 Model
- **Algorithm:** Random Forest Classifier
- **Accuracy:** 78.82%

### 🔮 Future Improvements
- Hyperparameter tuning for improved accuracy
- Additional models for comparison (Logistic Regression, XGBoost)
- SHAP-based explainability for individual predictions
- Deployment to a cloud platform for public access
"""
    )