# XGBoost complete code with manually written dataset (single script)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# -----------------------------
# 1. Manually written dataset
# -----------------------------
data = {
    "f1": [0.12, 0.85, 0.44, 0.91, 0.30, 0.72, 0.18, 0.66, 0.95, 0.41],
    "f2": [0.78, 0.22, 0.60, 0.15, 0.55, 0.35, 0.88, 0.42, 0.10, 0.69],
    "f3": [0.34, 0.91, 0.28, 0.73, 0.49, 0.62, 0.14, 0.85, 0.27, 0.58],
    "f4": [0.56, 0.19, 0.77, 0.31, 0.68, 0.44, 0.90, 0.25, 0.61, 0.36],
    "target": [0, 1, 1, 1, 0, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

# -----------------------------
# 2. Split data
# -----------------------------
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 3. XGBoost model
# -----------------------------
model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# 4. Prediction & accuracy
# -----------------------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Predictions:", y_pred)