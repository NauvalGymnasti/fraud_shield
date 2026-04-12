import streamlit as st
import pandas as pd
import joblib
import sys
import os

st.set_page_config(
    page_title="Multipage App",
    page_icon="👋",
)

st.title("Main Page")
st.sidebar.success("Select a page above.")

# sys.path.append(os.path.abspath(".."))
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Naik satu tingkat ke folder induk (fraud_shield)
parent_dir = os.path.dirname(current_dir)

# 3. Daftarkan folder induk ke dalam sistem Python
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from pipeline.preprocess import preprocess_input

# Load model
model_path = os.path.join(parent_dir, "model", "model_xgb.pkl")
features_path = os.path.join(parent_dir, "model", "features.pkl")

model = joblib.load(model_path)
features = joblib.load(features_path)

st.set_page_config(page_title="FraudShield", layout="wide")

# Sidebar
menu = st.sidebar.selectbox("Menu", [
    "Dashboard",
    "Single Prediction",
    "Batch Prediction",
    "Model Info",
    "Retraining Scheduler"
])

if menu == "Dashboard":
    st.title("📊 Fraud Detection Dashboard")

    st.metric("Model Version", "v1")
    st.metric("ROC-AUC", "0.95")
    st.metric("Recommended Threshold", "0.3")

    st.info("Model optimized for high recall to minimize fraud leakage.")
    
elif menu == "Single Prediction":
    st.title("🔍 Single Transaction Prediction")

    type_tx = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT"])
    amount = st.number_input("Amount")
    oldbalanceOrg = st.number_input("Old Balance Origin")
    newbalanceOrig = st.number_input("New Balance Origin")
    oldbalanceDest = st.number_input("Old Balance Destination")
    newbalanceDest = st.number_input("New Balance Destination")

    if st.button("Predict"):
        input_df = pd.DataFrame([{
            "type": type_tx,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest
        }])

        processed = preprocess_input(input_df, features)
        proba = model.predict_proba(processed)[0][1]

        threshold = 0.3
        label = int(proba > threshold)

        st.subheader("Result")
        st.write(f"Fraud Probability: {proba:.4f}")
        st.write("🚨 Fraud" if label == 1 else "✅ Not Fraud")
        
elif menu == "Batch Prediction":
    st.title("📂 Batch Prediction (CSV)")

    uploaded_file = st.file_uploader("Upload CSV")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        processed = preprocess_input(df, features)

        df["fraud_probability"] = model.predict_proba(processed)[:, 1]
        df["prediction"] = (df["fraud_probability"] > 0.3).astype(int)

        st.dataframe(df.head())

        csv = df.to_csv(index=False)
        st.download_button("Download Results", csv)
        
elif menu == "Model Info":
    st.title("🧠 Model Information")

    import pandas as pd

    importance = model.feature_importances_

    feat_imp = pd.DataFrame({
        "feature": features,
        "importance": importance
    }).sort_values(by="importance", ascending=False)

    st.dataframe(feat_imp.head(10))
    
elif menu == "Retraining Scheduler":
    st.title("🔁 Retraining Scheduler")

    schedule = st.selectbox("Frequency", [
        "Daily",
        "Weekly",
        "Monthly"
    ])

    if st.button("Save Schedule"):
        with open("../schedule.txt", "w") as f:
            f.write(schedule)

        st.success(f"Schedule set to {schedule}")
