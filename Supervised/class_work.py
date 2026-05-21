import numpy as np 
import pandas as pd
import seaborn as sea
import matplotlib.pyplot as ptl

data = {
    'Student_Id': range(1,11),
    'Math_Score': [85,90,78,92,88,76,95,89,84,91],
    'Science_Score':[80,85,88,92,86,75,97,91,83,89],
    'English_Score': [78,82,85,88,80,70,93,86,81,87]
}

df = pd.DataFrame(data)

print("First 5 rows of dataset:/n",df.head())
print("\nDataset Info:\n")
print(df.info())
print("\nMissing Values:\n",df.isnull().sum())
print("\nSummary Statistics:\n",df.describe())

print(df['Math_Score'].corr(df['Science_Score']))
print(df['Math_Score'].corr(df['English_Score']))
print(df['English_Score'].corr(df['Science_Score']))

# for i in df:
#     ptl.figure(figsize=(5,5))
#     ptl.boxplot(df[i])
#     ptl.show()

for i in df:
    Q1 = df[i].quantile(0.25)
    Q3 = df[i].quantile(0.75)
    IQR = Q3-Q1
    Lower = Q1 - IQR * 1.5
    upper = Q3 + IQR * 1.5
    outliers = df[(df[i] < Lower) | (df[i] > upper)][i]
    print(f"Outliers in {i}:")
    print(outliers)


