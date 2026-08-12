# Step 1: Import libraries
import joblib
import pandas as pd

# Step 2: Load saved model
model = joblib.load("payment_model.pkl")

# Step 3: New invoice data
new_data = pd.DataFrame({
    'Invoice_Amount': [8000],
    'Payment_Terms': [30],
    'Customer_Age': [4],
    'Previous_Delays': [3],
    'Credit_Score': [620],
    'Country_Risk': [1]
})

# Step 4: Predict
prediction = model.predict(new_data)

probability = model.predict_proba(new_data)

# Step 5: Show result
if prediction[0] == 1:
    print("Payment will be DELAYED")
else:
    print("Payment will be ON TIME")

print("Delay Probability:", probability[0][1])