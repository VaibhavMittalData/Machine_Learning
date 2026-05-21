import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

data = load_diabetes()
df = pd.DataFrame(data.data, columns=data.feature_names)
# create a binary 'Outcome' column from target(median split)
df['Outcome'] = (data.target > np.median(data.target)).astype(int)
#EDA
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())
#boxplot
fig, axs = plt.subplots(len(df.columns), 1, figsize=(7, 18), dpi= 95)
for i, col in enumerate(df.columns):
    axs[i].boxplot(df[col], vert =False)
    axs[i].set_ylabel(col)
    plt.tight_layout()
    plt.show()
#outliers
    q1, q3 = np.percentile(df['bmi'], [25, 75])
    iqr = q3-q1
    lower= q1 - 1.5*iqr
    upper = q3+ 1.5*iqr
    clear_df = df[(df['bmi'] >= lower) & (df['bmi'] <= upper)]
# corr and heatmap
corr = df.corr()
plt.figure(dpi =130)
sns.heatmap(corr, annot=True, fmt = '.2f',cmap='coolwarm')
plt.show()
print(corr['Outcome'].sort_values(ascending= False))
#split feature and target
X= df.drop(columns=['Outcome'])
y = df['Outcome']
#min max

#standard
scaler = StandardScaler()
X_stand = scaler.fit_transform(X)
print("First 5 rows")
print(X_stand[:5])#head()
