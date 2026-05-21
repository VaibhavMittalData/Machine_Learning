import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
df = pd.read_csv(r"student_exam_scores.csv")
print(df.head())
print(df.describe())
minmax_scaler = MinMaxScaler()
minmax_scalerd = minmax_scaler.fit_transform(df[['hours_studied','exam_score']])
salced_df = pd.DataFrame(minmax_scalerd,columns=['hours_studied','exam_scores'])
print(salced_df)
from sklearn.model_selection import train_test_split
X = df[['hours_studied']]
y = df[['exam_score']]
X_train, X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)
print(X_train)
print(X_test)
from sklearn.linear_model import LinearRegression
model = LinearRegression()
X = df[X_train,y_train]
y = df[['exam_score']]
model.fit(X,y)
studies_hours = int(input("Enter the number of hours you studies :"))
previous_exam_scores = int(input("Enter the marks you got in previous exam :"))
Answer = model.predict(pd.DataFrame([[studies_hours,previous_exam_scores]], columns=['hours_studied','previous_scores']))
print(Answer)