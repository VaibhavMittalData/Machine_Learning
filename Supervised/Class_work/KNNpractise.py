import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix,accuracy_score
from sklearn.preprocessing import MinMaxScaler,LabelEncoder
import seaborn as sns
df = sns.load_dataset("diamonds")
print(df.head())
print(df.info())
X = df[['depth','table','price','x','y','z','carat']]
y=df['cut']
Scaler = MinMaxScaler()
X = Scaler.fit_transform(X)
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.7,random_state= 32)

Classifier = KNeighborsClassifier()
Classifier.fit(X_train,y_train)
answer = Classifier.predict(X_test)

print(confusion_matrix(y_test,answer))
print(accuracy_score(y_test,answer))
