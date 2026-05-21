# Compare accuracy of individual models vs Voting Classifier 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# Create dataset
# -----------------------------
data = {
    "age": [22, 25, 47, 52, 46, 56, 55, 60, 28, 30],
    "income": [20000, 25000, 50000, 60000, 52000, 65000, 62000, 70000, 30000, 32000],
    "education_years": [12, 14, 16, 18, 16, 18, 17, 19, 15, 14],
    "vote": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
}

df = pd.DataFrame(data)

X = df.drop("vote", axis=1)
y = df["vote"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# Individual models
# -----------------------------
lr = LogisticRegression()
dt = DecisionTreeClassifier(random_state=42)
svm = SVC(probability=True)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
svm.fit(X_train, y_train)

# Predictions
lr_pred = lr.predict(X_test)
dt_pred = dt.predict(X_test)
svm_pred = svm.predict(X_test)

# Accuracies
lr_acc = accuracy_score(y_test, lr_pred)
dt_acc = accuracy_score(y_test, dt_pred)
svm_acc = accuracy_score(y_test, svm_pred)

# -----------------------------
# Voting Classifier
# -----------------------------
voting = VotingClassifier(
    estimators=[('lr', lr), ('dt', dt), ('svm', svm)],
    voting='soft'
)

voting.fit(X_train, y_train)
vote_pred = voting.predict(X_test)
vote_acc = accuracy_score(y_test, vote_pred)

# -----------------------------
# Results
# -----------------------------
print("Logistic Regression Accuracy :", lr_acc)
print("Decision Tree Accuracy       :", dt_acc)
print("SVM Accuracy                 :", svm_acc)
print("Voting Classifier Accuracy   :", vote_acc)
