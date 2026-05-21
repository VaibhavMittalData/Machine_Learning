import pandas as pd
import matplotlib.pyplot as mat
import seaborn as sea
import numpy as np 

df = pd.read_csv(r"Car_sales.csv")

print(df.head())
# print(df.info())
# print(df.isnull().sum())
df = df.dropna()
# print(df.isnull().sum())
# print(df.info())
# print(df['Manufacturer'].unique())
# print(df['Model'].unique())
# print(df['Manufacturer'].value_counts())
# car_count = df['Manufacturer'].value_counts()
# mat.figure(figsize=(10,10))
# mat.bar(car_count.index , car_count.values)
# mat.xticks(rotation=90)
# mat.show()
# model_count = df['Model'].value_counts()
# mat.figure(figsize=(10,10))
# mat.bar(model_count.index,model_count.values,color = 'skyblue')
# mat.title("Count of Model")
# mat.xlabel("Count of car")
# mat.ylabel("name of model")
# mat.grid(True)
# mat.xticks(rotation=90)
# mat.show()
max_value = df['Sales_in_thousands'].max()
num_bins = 5
bins = np.linspace(0,max_value,num_bins+1)
df['Sales_in_thousands_bins']= pd.cut(df['Sales_in_thousands'],bins= bins,include_lowest= True)
bin_count = df['Sales_in_thousands_bins'].value_counts().sort_index()

# mat.figure(figsize=(10,10))
# mat.bar(bin_count.index.astype(str),bin_count.values)
# mat.legend(df['Vehicle_type'])
# mat.show()
# print(df['Vehicle_type'].unique())

# max_fuel = df['Fuel_capacity'].max()
# bins = np.linspace(0,max_fuel,num_bins+1)
# df['Fuel_capacity_bins'] = pd.cut(df['Fuel_capacity'],bins= bins,include_lowest=True)
# bin_count = df['Fuel_capacity_bins'].value_counts().sort_index()

# mat.plot(df['Fuel_capacity'],df['Sales_in_thousands'])
# mat.show()

mat.figure(figsize=(10,10))
sea.heatmap(df[['Sales_in_thousands','Fuel_capacity']].corr(),annot= True)
mat.show()


Q1 = df['Sales_in_thousands'].quantile(0.25)
Q3 = df['Sales_in_thousands'].quantile(0.75)
IQR = Q3-Q1
lower = Q1-1.5*IQR
upper = Q3+1.5*IQR

df = df[(df['Sales_in_thousands']>=lower)& (df['Sales_in_thousands']<=upper)]

mat.boxplot(df['Sales_in_thousands'])
mat.show()

Q1 = df['Fuel_capacity'].quantile(0.25)
Q3 = df['Fuel_capacity'].quantile(0.75)

IQR = Q3-Q1

lower = Q1 - 1.5*IQR
upper = Q3+1.5*IQR
df = df[(df['Fuel_capacity']>=lower) & (df['Fuel_capacity']<=upper)] 


