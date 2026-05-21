import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

file_path = (r"C:\Users\BSES\Downloads\ecommerce_customers_unit1 (1).csv")
df = pd.read_csv(file_path)
print(df.info())
print(df.describe())
print(df.head())
print("shape", df.shape)
print("\nMissing value", df.isnull().sum())

#missing values
num_cols = ['age', 'total_spent']
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
cat_cols= ['gender', 'country', 'device_type', 'preferred_category']
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode() [0]) #categorical colmns
