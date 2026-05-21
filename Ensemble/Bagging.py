import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Create dataset manually
data = {
    "feature_1": [2, 3, 1, 5, 4, 6, 7, 8, 5, 4],
    "feature_2": [1, 2, 1, 3, 2, 4, 3, 5, 4, 3],
    "feature_3": [5, 6, 4, 7, 6, 8, 9, 10, 7, 6],
    "feature_4": [3, 4, 2, 5, 4, 6, 7, 8, 6, 5],
    "target":    [0, 0, 0, 1, 0, 1, 1, 1, 1, 0]
}

df = pd.DataFrame(data)

# 2. Split features and target
X = df.drop("target", axis=1)
y = df["target"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Bagging model with KNN
model = BaggingClassifier(
    estimator=KNeighborsClassifier(n_neighbors=3),
    n_estimators=30,
    bootstrap=True,
    random_state=42
)

# 5. Train
model.fit(X_train, y_train)

# 6. Predict & evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
