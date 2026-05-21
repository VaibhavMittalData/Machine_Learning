import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression   
from sklearn.metrics import r2_score, mean_absolute_error,mean_squared_error,root_mean_squared_error,accuracy_score
from sklearn.metrics import confusion_matrix

df = pd.read_csv(r"Supervised/student_exam_scores.csv")
# print(df.head())

# print(df.isnull().sum())
# data is clean
df_copy = df.copy()

scaler = MinMaxScaler()

df_copy['hours_studied_en'] = scaler.fit_transform(df_copy[['hours_studied']])
df_copy['sleep_hours_en'] = scaler.fit_transform(df_copy[['sleep_hours']])
df_copy['attendance_percent_en'] = scaler.fit_transform(df_copy[['attendance_percent']])
df_copy['previous_scores_en'] = scaler.fit_transform(df_copy[['previous_scores']])
df_copy['exam_score_en'] = scaler.fit_transform(df_copy[['exam_score']])
# all data is in 0 -1 range

X = df_copy[['previous_scores_en','attendance_percent_en','sleep_hours_en','hours_studied_en']]
y = df_copy[['exam_score_en']]

X_train , X_test , y_train , y_test = train_test_split(X,y,test_size=0.4,random_state=42)
#Let make your model

model = LinearRegression()

model.fit(X_train,y_train)

answer = model.predict(X_test)
# Check efficiency of model

print("r2_score : ",r2_score(y_test,answer)) ## 0.8 
print("MAE : ",mean_absolute_error(y_test,answer)) #0.067
print("MSE :",mean_squared_error(y_test,answer))  #0.063
print("RMSE",root_mean_squared_error(y_test,answer))#0.079

# Figutre
plt.figure(figsize= (10,6))
plt.scatter(y_test,answer,color='blue',label='Actual_Score')
plt.plot([0,1],[0,1], color='red', linewidth=2, label='Perfect Prediction') 
plt.show()
# predict 