from sklearn.datasets import load_wine
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = load_wine()


df = pd.DataFrame(data.data, columns=data.feature_names)


wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i,init='k-means++', random_state=0)
    kmeans.fit(df)
    wcss.append(kmeans.inertia_)


print(wcss)
plt.plot(range(1, 11), wcss, marker='o')
plt.title('WCSS (Elbow Method)')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.show()

k=3# kitna cluster k grp banana chahte h humlog
kmeans = KMeans(n_clusters =k, random_state = 0)
kmeans.fit(df)#ye cluster apply krega mere sdata pe, previous formula execute krta hai fit
df['Cluster'] = kmeans.labels_

X = df.drop('Cluster',axis=1)
y = df['Cluster']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

Model = KNeighborsClassifier(n_neighbors= 5)
Model.fit(X_train,y_train)
pred = Model.predict(X_test)

print(accuracy_score(y_test,pred))