import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv(r"student_exam_scores.csv")
# print(df.head())
# print(df.isnull().sum())
df_copy = df.copy()
scaler = MinMaxScaler()

df_copy['hours_studied_en'] = scaler.fit_transform(df_copy[['hours_studied']])
df_copy['sleep_hours_en'] = scaler.fit_transform(df_copy[['sleep_hours']])
df_copy['attendance_percent_en'] = scaler.fit_transform(df_copy[['attendance_percent']])
df_copy['previous_scores_en'] = scaler.fit_transform(df_copy[['previous_scores']])
df_copy['exam_score_en'] = scaler.fit_transform(df_copy[['exam_score']])


X = df_copy[['previous_scores_en','attendance_percent_en','sleep_hours_en','hours_studied_en']]
y = df_copy[['exam_score_en']]

X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=42)

model = LinearRegression()

model.fit(X_train,y_train)

answer = model.predict(X_test)

print(r2_score(y_test,answer))



D = df_copy[['hours_studied_en','previous_scores_en','attendance_percent_en']]
f = df_copy[['exam_score_en']]
D_train,D_test,f_train,f_test = train_test_split(D,f)
model.fit(D_train,f_train)
answer_f = model.predict(D_test)
print(r2_score(f_test,answer_f))
