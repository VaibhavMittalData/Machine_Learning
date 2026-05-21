import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder

df = pd.read_csv(r"Class_work/ecommerce_customers_unit1 (1).csv")
print(df.info())
print(df.head())

df_copy = df.copy()

num_cols = ['age','total_spent']
for col in num_cols:
    df_copy[col] = df_copy[col].fillna(df_copy[col].median())

cat_cols = ['gender','country','device_type','preferred_category']
for col in cat_cols:
    df_copy[col] = df_copy[col].fillna(df_copy[col].mode()[0])

df = df_copy.copy()

#date and time
df['signup_date']=pd.to_datetime(df['signup_date'], errors='coerce')
df['last_purchase_date']=pd.to_datetime(df['last_purchase_date'], errors='coerce')

#derived feature
df['customer_lifetime_days'] = (df['last_purchase_date'] - df['signup_date']).dt.days

#drop irrelevant columns
df.drop(columns=['customer_id'], inplace=True)

#encode categorical variables
label_enc = LabelEncoder()
for col in cat_cols:
    df[col] = label_enc.fit_transform(df[col])

#scale numerical columns
scaler = StandardScaler()
num_features = ['age','num_orders','total_spent','avg_order_value','recency_days','customer_lifetime_days']
df[num_features] = scaler.fit_transform(df[num_features])

#correlation heatmap
corr = df.corr()
sns.heatmap(corr, annot=True, fmt='.2f')
plt.show()

#save dataset
output_path = "ecommerce_cleaned.csv"
df.to_csv(output_path, index=False)
