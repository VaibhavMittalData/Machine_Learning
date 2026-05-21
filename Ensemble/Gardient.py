# Gradient Boosting with self-created dataset

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------
# Create dataset (own data)
# ----------------------------
data = {
    "age": [22, 25, 47, 52, 46, 56, 55, 60, 18, 30],
    "income": [15000, 20000, 50000, 60000, 52000, 58000, 62000, 65000, 12000, 30000],
    "credit_score": [650, 700, 720, 690, 710, 730, 740, 760, 630, 680],
    "loan_approved": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
}

df = pd.DataFrame(data)

# ----------------------------
# Features & Target
# ----------------------------
X = df.drop("loan_approved", axis=1)
y = df["loan_approved"]

# ----------------------------
# Train-test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ----------------------------
# Gradient Boosting Model
# ----------------------------
model = GradientBoostingClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ----------------------------
# Prediction & Evaluation
# ----------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ----------------------------
# View Dataset
# ----------------------------
print("\nDataset:\n", df)
    