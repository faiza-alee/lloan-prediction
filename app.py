# app.py

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 🎯 Load trained model
model = joblib.load('C:/Users/hp/Desktop/loan_prediction_project/loan_model.pkl')

# 📊 Load dataset for visualization
data_path = 'C:/Users/hp/Desktop/loan_prediction_project/loan.csv'
df = pd.read_csv(data_path)

# 🧹 Basic preprocessing for visualization
df['Loan_Status'] = df['Loan_Status'].map({'Y': 'Approved', 'N': 'Default'})
df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)
df['Married'].fillna(df['Married'].mode()[0], inplace=True)
df['Credit_History'].fillna(df['Credit_History'].mode()[0], inplace=True)

# 🏦 App Title
st.set_page_config(page_title="Loan Default Prediction", page_icon="💰")
st.title("🏦 Loan Default Prediction System")
st.write("Predict whether a person will repay their loan or default based on financial data.")

# 📋 Collect user inputs
st.header("🔹 Enter Applicant Details")

Gender = st.selectbox("Gender", ("Male", "Female"))
Married = st.selectbox("Married", ("Yes", "No"))
Dependents = st.selectbox("Dependents", ("0", "1", "2", "3+"))
Education = st.selectbox("Education", ("Graduate", "Not Graduate"))
Self_Employed = st.selectbox("Self Employed", ("Yes", "No"))
ApplicantIncome = st.number_input("Applicant Income", min_value=0)
CoapplicantIncome = st.number_input("Coapplicant Income", min_value=0)
LoanAmount = st.number_input("Loan Amount", min_value=0)
Loan_Amount_Term = st.number_input("Loan Term (in days)", min_value=0)
Credit_History = st.selectbox("Credit History", (1.0, 0.0))
Property_Area = st.selectbox("Property Area", ("Urban", "Semiurban", "Rural"))

# 🔢 Convert input to DataFrame
data = {
    "Gender": 1 if Gender == "Male" else 0,
    "Married": 1 if Married == "Yes" else 0,
    "Dependents": int(Dependents[0]) if Dependents != "3+" else 3,
    "Education": 1 if Education == "Graduate" else 0,
    "Self_Employed": 1 if Self_Employed == "Yes" else 0,
    "ApplicantIncome": ApplicantIncome,
    "CoapplicantIncome": CoapplicantIncome,
    "LoanAmount": LoanAmount,
    "Loan_Amount_Term": Loan_Amount_Term,
    "Credit_History": Credit_History,
    "Property_Area": 0 if Property_Area == "Urban" else (1 if Property_Area == "Semiurban" else 2)
}

input_df = pd.DataFrame([data])

# 🧮 Predict button
if st.button("Predict Loan Status"):
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    result = "Approved" if prediction == 1 else "Default"
    st.subheader(f"📊 Prediction: {result}")
    st.write(f"✅ Repay Probability: {proba[1]*100:.2f}%")
    st.write(f"❌ Default Probability: {proba[0]*100:.2f}%")

    # 🔹 Save prediction to CSV
    save_data = input_df.copy()
    save_data["Prediction"] = result

    save_path = "C:/Users/hp/Desktop/loan_prediction_project/predicted_customers.csv"
    if os.path.exists(save_path):
        old_data = pd.read_csv(save_path)
        updated_data = pd.concat([old_data, save_data], ignore_index=True)
        updated_data.to_csv(save_path, index=False)
    else:
        save_data.to_csv(save_path, index=False)

    st.success("✅ Prediction saved successfully!")

    # 📈 Visualization of the prediction probability
    st.subheader("📊 Prediction Probability Visualization")
    fig, ax = plt.subplots()
    ax.bar(["Repay", "Default"], [proba[1], proba[0]], color=["green", "red"])
    ax.set_ylabel("Probability")
    ax.set_title("Loan Repayment vs Default Probability")
    st.pyplot(fig)

# 📊 Footer
st.markdown("---")
st.markdown("Developed by **Faiza Alee 💻** | Smart Loan Prediction System 🚀")



