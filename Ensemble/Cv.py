# Create own dataset + Simple CV, LOO CV, K-Fold CV, Stratified K-Fold CV

import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    LeaveOneOut,
    KFold,
    StratifiedKFold,
    cross_val_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create dataset
data = {
    "age": [22, 25, 47, 52, 46, 56, 55, 60, 28, 30],
    "salary": [20000, 25000, 50000, 52000, 48000, 60000, 58000, 65000, 30000, 32000],
    "buy": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
}

df = pd.DataFrame(data)

X = df[["age", "salary"]]
y = df["buy"]

model = LogisticRegression()

# 1) Simple Cross-Validation (Train-Test Split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
model.fit(X_train, y_train)
print("Simple CV Accuracy:", accuracy_score(y_test, model.predict(X_test)))

# 2) Leave-One-Out Cross-Validation
loo = LeaveOneOut()
print("LOO CV Accuracy:", cross_val_score(model, X, y, cv=loo).mean())

# 3) K-Fold Cross-Validation
kfold = KFold(n_splits=5)
print("K-Fold CV Accuracy:", cross_val_score(model, X, y, cv=kfold).mean())

# 4) Stratified K-Fold Cross-Validation
skfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("Stratified K-Fold CV Accuracy:", cross_val_score(model, X, y, cv=skfold).mean())
