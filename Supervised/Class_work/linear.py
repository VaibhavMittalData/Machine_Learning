import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
df = pd.read_csv(r"Supervised/Class_work/50_Startups.csv")
print(df.info())
print(df.describe())
print(df.head())
X = df[['R&D Spend','Administration','Marketing Spend']]
y = df['Profit']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

MAE = mean_absolute_error(y_test,y_pred)
MSE = mean_squared_error(y_test,y_pred)
RMSE = np.sqrt(MSE)
R2 = r2_score(y_test,y_pred)
print("Intercept:",model.intercept_)
print("COefficients:",model.coef_)
print("\n--- Model Evaluation Metrics ---")
print("Mean Absolute Error (MAE) :",MAE)
print("Mean Squared Error (MSE) :",MSE)
print("Root Mean Squared Error (RMSE) :",RMSE)
print("R-Squared Score (R2):",R2)



val1 = float(input("Enter r&D Spend: "))
val2 = float(input("Enter Administration: "))
val3 = float(input("Enter Marketing Spend: "))

new_value = pd.DataFrame([[val1,val2,val3]],
    columns=["R&D Spend","Administration","Marketing Spend"])
prediction = model.predict(new_value)
print(prediction)

