import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data/invoices.csv")

# Features
X = data[['Invoice_Amount',
          'Payment_Terms',
          'Customer_Age',
          'Previous_Delays',
          'Credit_Score',
          'Country_Risk']]

# Target
y = data['Delayed']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

# Save model
joblib.dump(model, "payment_model.pkl")

print("Model saved successfully")