import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression ,Lasso
from sklearn.preprocessing import StandardScaler, OneHotEncoder,MinMaxScaler,LabelEncoder
from sklearn.metrics import r2_score

df = pd.read_csv(r"seattle-weather.csv")
new_df= df.drop(columns = ['date'],errors='ignore')
print(new_df.head())
# print(new_df.describe())
# print(new_df.info())
# print(new_df.isnull().sum())

df_copy = new_df.copy()
scaler = MinMaxScaler()
df_copy[['new_temp_max','new_wind','new_temp_min','new_precipitation']] =scaler.fit_transform(df_copy[['temp_max','wind','temp_min','precipitation']])
print(df_copy.head())

encoder = LabelEncoder()
df_copy['new_weather'] = encoder.fit_transform(df_copy['weather'])
print(df_copy.tail())
print(df_copy.head())

# print(df_copy['new_weather'].corr(df_copy['new_temp_min']))
# print(df_copy['new_weather'].corr(df_copy['new_temp_max']))
# print(df_copy['new_weather'].corr(df_copy['new_wind']))

X = df_copy[['new_temp_min','new_temp_max','new_wind','new_precipitation']]
y = df_copy[['new_weather']]

X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=25,test_size=0.5)
print(X_train)

linear = LinearRegression()
linear.fit(X_train,y_train)
answer = linear.predict(X_test)
print("r2_score")
print(r2_score(y_test,answer))
# print(answer)
# orginals_label = encoder.inverse_transform(answer.astype(int))
# print(orginals_label)

# # model = Lasso()
# # model.fit(X_train,y_train)
# # answer = model.predict(X_test)
# # print("r2_score")
# # print(r2_score(y_test,answer))

