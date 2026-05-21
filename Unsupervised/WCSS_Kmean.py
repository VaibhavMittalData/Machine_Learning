import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

data = {
    'X': [1, 2, 3, 8, 9, 10],
    'Y': [1, 2, 2, 8, 9, 10]
}

df = pd.DataFrame(data)
X = df[['X', 'Y']]

wcss = []  # Within Cluster Sum of Squares

for k in range(1, 7):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=0)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

print(wcss)

plt.plot(range(1, 7), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()
