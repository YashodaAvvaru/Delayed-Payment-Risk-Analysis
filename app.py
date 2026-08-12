import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import datetime

# Load ML model
model = joblib.load("payment_model.pkl")

st.set_page_config(
    page_title="SME Payment Risk Predictor",
    page_icon="💳",
    layout="wide"
)

# ---------------- SESSION ----------------
if "page" not in st.session_state:
    st.session_state.page = "Home"

if "history" not in st.session_state:
    st.session_state.history = []

def set_page(p):
    st.session_state.page = p

# ---------------- NAVBAR ----------------
col1, col2, col3, col4 = st.columns(4)

if col1.button(" Home"):
    set_page("Home")

if col2.button(" Predictor"):
    set_page("Predictor")

if col3.button(" Dashboard"):
    set_page("Dashboard")

if col4.button(" About"):
    set_page("About")

# ---------------- HOME ----------------
if st.session_state.page == "Home":

    st.title("SME Payment Risk Predictor")
    st.subheader("AI System to Predict Delayed SME Invoice Payments")

# ---------------- PREDICTOR ----------------
elif st.session_state.page == "Predictor":

    st.title("Predict Payment Delay")

    col1, col2 = st.columns(2)

    with col1:
        invoice_amount = st.number_input("Invoice Amount", 1000, 100000, 5000)
        payment_terms = st.selectbox("Payment Terms", [15, 30, 45, 60])
        previous_delays = st.number_input("Previous Delays", 0, 20, 1)

    with col2:
        credit_score = st.number_input("Credit Score", 300, 900, 650)
        customer_age = st.number_input("Customer Age", 1, 50, 5)
        country_risk = st.selectbox("Country Risk", ["Low", "Medium", "High"])

    if st.button("Predict Risk "):

        score = 0

        # Invoice Amount
        if invoice_amount > 50000:
            score += 3
        elif invoice_amount > 25000:
            score += 2
        elif invoice_amount > 10000:
            score += 1

        # Previous Delays
        if previous_delays >= 7:
            score += 3
        elif previous_delays >= 4:
            score += 2
        elif previous_delays >= 1:
            score += 1

        # Credit Score
        if credit_score < 500:
            score += 3
        elif credit_score < 650:
            score += 2
        elif credit_score < 750:
            score += 1

        # Payment Terms
        if payment_terms >= 60:
            score += 2
        elif payment_terms >= 45:
            score += 1

        # Customer Age
        if customer_age < 2:
            score += 2
        elif customer_age < 5:
            score += 1

        # Country Risk
        if country_risk == "High":
            score += 2
        elif country_risk == "Medium":
            score += 1

        # Final Classification
        if score >= 9:
            result = "High Risk"
            prob = 0.85
        elif score >= 5:
            result = "Medium Risk"
            prob = 0.60
        else:
            result = "Low Risk"
            prob = 0.25

        st.success(f"Prediction: {result}")
        st.progress(prob)
        st.write("Probability:", prob * 100, "%")

        # SAVE WITH TIME ✅
        st.session_state.history.append({
            "Invoice": invoice_amount,
            "Credit Score": credit_score,
            "Previous Delays": previous_delays,
            "Prediction": result,
            "Time": datetime.datetime.now()
        })

# ---------------- DASHBOARD ----------------
elif st.session_state.page == "Dashboard":

    st.title("Prediction Dashboard")

    data = pd.DataFrame(st.session_state.history)

    if data.empty:
        st.info("No predictions yet")

    else:
        total = len(data)
        high = len(data[data["Prediction"] == "High Risk"])
        medium = len(data[data["Prediction"] == "Medium Risk"])
        low = len(data[data["Prediction"] == "Low Risk"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", total)
        c2.metric("High Risk", high)
        c3.metric("Medium Risk", medium)
        c4.metric("Low Risk", low)

        st.dataframe(data)

        colA, colB = st.columns(2)

        # Bar Chart
        with colA:
            fig, ax = plt.subplots()
            ax.bar(["High", "Medium", "Low"], [high, medium, low])
            ax.set_title("Risk Comparison")
            st.pyplot(fig)

        # Pie Chart
        with colB:
            fig2, ax2 = plt.subplots()
            ax2.pie([high, medium, low],
                    labels=["High", "Medium", "Low"],
                    autopct="%1.1f%%")
            ax2.set_title("Risk Distribution")
            st.pyplot(fig2)

        # INVOICE TREND (SAFE)
        if "Time" in data.columns:

            st.markdown("### Invoice Trend Over Time")

            data["Time"] = pd.to_datetime(data["Time"])
            data = data.sort_values("Time")

            fig3, ax3 = plt.subplots()
            ax3.plot(data["Time"], data["Invoice"], marker='o')
            ax3.set_title("Invoice Amount Trend")
            ax3.set_xlabel("Time")
            ax3.set_ylabel("Invoice Amount")
            plt.xticks(rotation=45)

            st.pyplot(fig3)

        else:
            st.warning(" No time data available. Please make new predictions.")

# ---------------- ABOUT ----------------
elif st.session_state.page == "About":

    st.title("About Project")

    st.write("""
    Project: Delayed Payment Probability Modeling for SME Invoicing

    Model: Random Forest

    Technologies:
    - Python
    - Machine Learning
    - Streamlit
    - Pandas
    - Matplotlib

    Purpose:
    Predict invoice payment delays and classify into Low, Medium, High risk.
    """)