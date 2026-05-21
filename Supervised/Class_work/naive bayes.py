import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score

bc=pd.read_csv(r"Supervised/BREAST CANCER.csv")
print(bc.info())
print(bc.head())

#Split into train and test
train= bc.iloc[:450, :]
test= bc.iloc[451:, :]

#Normalization using MinMaxScaler(same as R normalization function)
scaler= MinMaxScaler()

#copy to preserve original data
train_scaled= train.copy()
test_scaled= test.copy()

#Identify numeric columns(excluding 'diagnosis')
num_cols= train.select_dtypes(include=[np.number]).columns
train_scaled[num_cols]= scaler.fit_transform(train[num_cols])
test_scaled[num_cols]= scaler.transform(test[num_cols])

#TRain Naive Bayes model
x_train= train_scaled.drop('diagnosis', axis=1)
y_train= train_scaled['diagnosis']
x_test= test_scaled.drop('diagnosis', axis=1)
y_test= test_scaled['diagnosis']

model= GaussianNB()
model.fit(x_train, y_train)

#Predictions
pred= model.predict(x_test)

#Confusion_matrix
tab= confusion_matrix(pred,y_test)
print("\nConfusion Matrix:\n", tab)

#Accuracy
acc= accuracy_score(y_test, pred)*100
print("\nAccuracy: {:.2f}%".format(acc))
