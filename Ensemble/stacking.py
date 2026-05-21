# Stacking (Classification) – dataset written manually (no make_classification)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score

# =========================
# Manually Created Dataset
# =========================
data = {
    "Feature_1": [2, 3, 1, 5, 6, 7, 8, 1, 2, 3],
    "Feature_2": [1, 4, 2, 6, 5, 8, 7, 2, 3, 4],
    "Feature_3": [3, 2, 4, 7, 8, 9, 6, 3, 4, 5],
    "Feature_4": [5, 6, 7, 8, 9, 4, 3, 2, 1, 0],
    "Feature_5": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    "Target":    [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]
}

df = pd.DataFrame(data)
print(df)

X = df.drop("Target", axis=1)
y = df["Target"]

# =========================
# Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# =========================
# Base Models
# =========================
base_models = [
    ("knn", KNeighborsClassifier(n_neighbors=3)),
    ("dt", DecisionTreeClassifier(random_state=42)),
    ("lr", LogisticRegression())
]

# =========================
# Meta Model
# =========================
meta_model = LogisticRegression()

# =========================
# Stacking Model
# =========================
stack_model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=3
)

# =========================
# Train & Evaluate
# =========================
stack_model.fit(X_train, y_train)
y_pred = stack_model.predict(X_test)

print("Stacking Accuracy:", accuracy_score(y_test, y_pred))
