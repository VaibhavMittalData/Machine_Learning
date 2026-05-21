import numpy as np 
import pandas as pd

# ---- K-MEANS CLUSTERING ----
data = {
    'Customer': ['Riya', 'Aman', 'Faizan', 'Neha', 'Imran', 'Sara'],
    'Age': [20, 30, 40, 22, 38, 25],
    'Spending': [100, 200, 300, 110, 290, 130]
}

df = pd.DataFrame(data)
X = df[['Age', 'Spending']]

from sklearn.cluster import KMeans
model = KMeans(n_clusters=2, random_state=42, n_init=10)
df['Group'] = model.fit_predict(X)


# ---- PCA ----
data = {
    'Age': [25, 30, 35, 40, 45, 50],
    'Income': [30000, 40000, 50000, 60000, 70000, 80000],
    'Spending': [70, 60, 50, 30, 20, 10],
    'Savings': [1000, 5000, 8000, 10000, 15000, 20000]
}

df2 = pd.DataFrame(data)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df2)

pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)

pca_df = pd.DataFrame(pca_result, columns=['PCA1', 'PCA2'])
explained_variance = pca.explained_variance_ratio_

print("Variance captured by each PCA Component:", explained_variance)


# ---- CONFUSION MATRIX (REFERENCE) ----
# from sklearn.metrics import confusion_matrix, classification_report
# cm = confusion_matrix(actual, predicted)
