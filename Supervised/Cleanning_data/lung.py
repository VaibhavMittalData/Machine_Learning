import numpy as np 
import pandas  as pd 
import matplotlib.pyplot as plt 
import seaborn as sea
from sklearn.preprocessing import StandardScaler,MinMaxScaler,LabelEncoder

df = pd.read_csv(r"lung_cancer_dataset.csv")

# print(df.head())

df_copy = df.copy()


df_copy.drop('patient_id',axis= 1,inplace= True)
df_copy.drop('pack_years',axis= 1,inplace= True)
df_copy.drop('alcohol_consumption',axis= 1,inplace= True)
print(df_copy.head(5))
Scaler = StandardScaler()
df_copy['age'] = Scaler.fit_transform(df_copy[['age']])
print(df_copy['age'].head())
Encoder = LabelEncoder()
df_copy['randon_exposure'] = Encoder.fit_transform(df_copy[['randon_exposure']])
df_copy['asbestos_exposure'] = Encoder.fit_transform(df_copy[['asbestos_exposure']])

