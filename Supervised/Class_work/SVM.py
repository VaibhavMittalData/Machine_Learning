from sklearn.datasets import load_breast_cancer
import matplotlib.pyplot as plt
from sklearn.svm import SVC
import pandas as pd
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix

cancer = load_breast_cancer()

df = pd.DataFrame(cancer.data,columns= cancer.feature_names)
df['target'] = cancer.target

print(df.describe())
print(df.head())
print(df.info())

X = cancer.data[:,:2]
y = cancer.target

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.7,random_state=42)

svm = SVC(kernel="linear")
svm.fit(X_train,y_train)

answer = svm.predict(X_test)

print(classification_report(answer,y_test))

print(accuracy_score(answer,y_test))

from sklearn.inspection import DecisionBoundaryDisplay

DecisionBoundaryDisplay.from_estimator(
    svm,
    X,
    response_method="predict",
    alpha=0.8,
    cmap='Pastel1',
    xlabel=cancer.feature_names[0],
    ylabel=cancer.feature_names[1],
)

plt.scatter(X[:,0], X[:,1], c=y, s=20, edgecolors="k")
plt.show()

print(confusion_matrix(y_test,answer))