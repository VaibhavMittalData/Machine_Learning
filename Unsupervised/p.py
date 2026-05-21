import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering ,KMeans
from scipy.cluster.hierarchy import dendrogram, linkage

data = {
    'X': [1,2,3,8,9,10,1.5,2.5,8.5,9.2],
    'Y': [1,2,1,8,9,8,1.2,1.8,8.2,9.1]
    }
 
df = pd.DataFrame(data)


X = df[['X','Y']]
plt.figure()
dendrogram(linkage(X,method='single'))
plt.show()

wcss=[]
for i in range(1,11):
    kmea =    KMeans(n_clusters=i,init= 'k-means++',random_state=42)
    kmea.fit(df)
    wcss.append(kmea.inertia_)
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters(K)")
plt.ylabel("WCSS(Within cluster Sum of Squares)")
plt.grid(True)
plt.show()

clus = AgglomerativeClustering(n_clusters=2)
clus.fit(df)
df['cluster'] = clus.labels_

print(df.head())
