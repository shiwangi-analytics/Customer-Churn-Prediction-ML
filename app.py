
import streamlit as st
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_files():
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("model.pkl")
    return scaler, model

scaler, model = load_files()

# ---------------- SESSION HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
}

.title {
    font-size: 38px;
    font-weight: bold;
    color: #4DA8FF;
    text-align: center;
}

.subtitle {
    color: #AAAAAA;
    text-align: center;
    font-size: 16px;
}

div.stButton > button {
    background-color: #1677FF;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
    border: none;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown(
    '<div class="title">📊 Customer Churn Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Customer Retention Dashboard'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- CUSTOMER INPUT ----------------

st.subheader("👤 Enter Customer Details")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Enter Age",
        min_value=10,
        max_value=100,
        value=30
    )

    gender = st.selectbox(
        "Select Gender",
        ["Male", "Female"]
    )

with col2:

    tenure = st.number_input(
        "Enter Tenure (Months)",
        min_value=0,
        max_value=130,
        value=10
    )

    monthlycharge = st.number_input(
        "Enter Monthly Charge",
        min_value=30.0,
        max_value=150.0,
        value=50.0
    )

st.divider()

# ---------------- PREDICTION ----------------

if st.button("🔍 Predict Customer Churn", use_container_width=True):

    gender_selected = 1 if gender == "Female" else 0

    X = np.array([[
        age,
        gender_selected,
        tenure,
        monthlycharge
    ]])

    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)[0]

    result = "Yes" if prediction == 1 else "No"

    # Save customer record

    record = {
        "Date & Time": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "Monthly Charge": monthlycharge,
        "Churn Prediction": result
    }

    st.session_state.history.append(record)

    if result == "Yes":
        st.error("⚠️ Customer is likely to Churn!")

    else:
        st.success("✅ Customer is likely to Stay!")

# ---------------- DASHBOARD METRICS ----------------

st.divider()

st.subheader("📈 Prediction Dashboard")

total = len(st.session_state.history)

churn_yes = sum(
    row["Churn Prediction"] == "Yes"
    for row in st.session_state.history
)

churn_no = total - churn_yes

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Predictions",
    total
)

col2.metric(
    "Churn - Yes",
    churn_yes
)

col3.metric(
    "Churn - No",
    churn_no
)

# ---------------- CHURN ANALYSIS CHART ----------------

st.divider()

st.subheader("📊 Churn Analysis")

if total > 0:

    chart_data = pd.DataFrame({
        "Customers": [churn_yes, churn_no]
    }, index=["Churn Yes", "Churn No"])

    st.bar_chart(
        chart_data,
        use_container_width=True
    )

else:
    st.info("Make predictions to view the churn analysis chart.")

# ---------------- CUSTOMER HISTORY TABLE ----------------

st.divider()

st.subheader("📋 Customer Prediction History")

if st.session_state.history:

    df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # Download CSV

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History",
        data=csv,
        file_name="customer_churn_history.csv",
        mime="text/csv"
    )

    # Clear History

    if st.button("🗑️ Clear History"):

        st.session_state.history = []

        st.rerun()

else:

    st.info(
        "No prediction history available. "
        "Enter customer details and click Predict."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Developed using Python | Pandas | NumPy | "
    "Scikit-learn | Streamlit | Machine Learning"
)
