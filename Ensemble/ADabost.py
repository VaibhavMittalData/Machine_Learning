# AdaBoost from scratch example with self-created dataset

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# Create Dataset (Own)
# -----------------------------
np.random.seed(42)

data_size = 300

age = np.random.randint(18, 70, data_size)
income = np.random.randint(15000, 120000, data_size)
education = np.random.randint(0, 4, data_size)   # 0: school, 1: UG, 2: PG, 3: PhD
experience = np.random.randint(0, 40, data_size)

# Target variable (custom logic)
label = ((income > 50000) & (education >= 1) & (experience > 5)).astype(int)

df = pd.DataFrame({
    "age": age,
    "income": income,
    "education": education,
    "experience": experience,
    "label": label
})

# -----------------------------
# Train-Test Split
# -----------------------------
X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# -----------------------------
# AdaBoost Model
# -----------------------------
base_model = DecisionTreeClassifier(max_depth=1)

model = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Prediction & Evaluation
# -----------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
