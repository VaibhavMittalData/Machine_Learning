import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
data = {
    'X': [1,2,3,8,9,10],
    'Y': [1,2,2,8,9,10]
    }
df = pd.DataFrame(data)
k=2 #kitna cluster k grp banana chahte h humlog
kmeans = KMeans(n_clusters =k, random_state = 0)
kmeans.fit(df) #ye cluster apply krega mere sdata pe, previous formula execute krta hai fit
df['Cluster'] = kmeans.labels_
print(df)
#Plot
plt.scatter(df['X'], df['Y'], c = df['Cluster'])
plt.scatter(kmeans.cluster_centers_[:,0],
            kmeans.cluster_centers_[:,1],
            s=200, marker ='X')
plt.title("K-Means Clustering")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()
