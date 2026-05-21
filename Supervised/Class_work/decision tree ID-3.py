from sklearn.metrics import classification_report
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

# Load Dataset
iris_data = load_iris()
iris = pd.DataFrame(
    np.c_[iris_data['data'], iris_data['target']],
    columns = iris_data['feature_names']+['species']
)

# Split Dataset
np.random.seed(678)
s = np.random.choice(iris.index, 100, replace=False)
iris_train = iris.loc[s]
iris_test = iris.drop(s)

X_train = iris_train.drop(columns=['species'])
y_train = iris_train['species']

X_test = iris_train.drop(columns=['species'])
y_test = iris_train['species']

# Train model
model = DecisionTreeClassifier()
model.fit(X_train,y_train)

# Plot Tree
plot_tree(model, filled=True)
plt.show()

# Predict and Evaluate
y_pred = model.predict(X_test)
conf_mat = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred) * 100
print("Confusion Matrix : \n",conf_mat)
print("Accuracy Score : {:.2f}".format(accuracy))

print(classification_report(y_test,y_pred))