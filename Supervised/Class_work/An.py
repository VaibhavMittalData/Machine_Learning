import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

data = pd.read_csv(r"Supervised/Class_work/Social_Network_Ads.csv")

X = data[['Age', 'EstimatedSalary']]
y = data['Purchased']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

ann = MLPClassifier(
    hidden_layer_sizes=(4,),   # one hidden layer with 4 neurons
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42)
ann.fit(X_train, y_train)
y_pred = ann.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
print("\nAccuracy:", acc)
