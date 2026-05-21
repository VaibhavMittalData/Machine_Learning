import numpy as np 
import pandas as pd
# from sklearn.preprocessing import LabelEncoder,OneHotEncoder
# data ={
#     'Name':['Pavan','kapil','Om','lalit','Ishan'],
#     'Age':[25,None,44,23,None],
#     'Salary':[50000,60000,70000,None,None],
#     'Gender':['Male','Female','Male','Not to say','Male'],
#     'City':['Punjab','Mumbai','delhi','punjab','punjab'],
# }
# df = pd.DataFrame(data)
# print("Orginial dataframe")
# # print(df)

# # print(df.isnull().sum())

# df_drop = df.dropna()
# # print(df_drop)
# # df['Age'].fillna(df['Age'].mean(),inplace=True)
# # df['Salary'].fillna(df['Salary'].mean(),inplace=True)

# # #Starting to Machine Learning this is curical this is done to label the thing like Male to 1 , female to 2, Not to day to 0 
# # # like this , for using this make sure data is clean
# # df_label = df.copy()
# # le = LabelEncoder()
# # df_label['Gender_encoded'] = le.fit_transform(df_label['Gender'])
# # # print(df_label.info())
# # print(df_label.head())
# # #pd.get_dummies return the dataframe along  and working is same like fit_transform but in this the four column will made
# # #with each vlaue of 0 or 1 based on the city 
# # df_encoded = pd.get_dummies(df_label,columns=['City'],dtype=int)
# # print(df_encoded)


# # # Feature Scaling This is used to make the comparison like Marks_Scored is having high value the Study_Hour so the model can 
# # # think that marks have high importance to remove this we use this 
# from sklearn.preprocessing import StandardScaler,MinMaxScaler
# from sklearn.model_selection import train_test_split

# Result = {
#     'Study_Hour':[5,6,7,8,9],
#     'Marks_Socred':[60,70,80,90,100],
# }
# dp = pd.DataFrame(Result)
# #standard_scaler forumla is x-mean divide by standard devation
# Standard_Scaler = StandardScaler()
# Standard_Scalerd = Standard_Scaler.fit_transform(dp)
# print(pd.DataFrame(Standard_Scalerd,columns= ['Study_Hour','Marks_Socred']))

# # # range 0 to 1 and forumla (x-min)/(max-min)
# # Minmax_scale = MinMaxScaler()
# # Minmax_scaled = Minmax_scale.fit_transform(dp)
# # print(pd.DataFrame(Minmax_scaled,columns=['Study_Hour','Marks_Socres']))


# # X = dp[['Study_Hour']]
# # y = dp[['Marks_Socred']]

# # X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# # print(X_test)
# # print(X_train)
# # print(y_test)
# # print(y_train)
 
# # #Supervised Learning 
# # #Linear Regersation used to predict numbers 
# # from sklearn.linear_model import LinearRegression
# # start = {
# #     'Study_Hour':[5,6,7,8,9],
# #     'Marks_Socred':[60,70,80,90,100],
# # }
# # dp = pd.DataFrame(start)
# # model = LinearRegression()

# # X = dp[['Study_Hour']]
# # y = dp[['Marks_Socred']]

# # model.fit(X,y)

# # Studied_Hour = int(input())
# # #[[]] 2d

# # Answer = model.predict([[Studied_Hour]])
# # print(Answer)

# # #logistic learning use to get answer in yes no form

# # from sklearn.linear_model import LogisticRegression


# # X = [[0],[1],[2],[3],[4],[5]]
# # y = [0,0,0,1,1,1]
# # model = LogisticRegression()

# # model.fit(X,y)
# # hour = float(input())

# # Result=model.predict([[hour]])[0]
# # if Result ==0:
# #     print("Fail")
# # else:
# #     print("Pass")


# # #KN neighbors give  output based on neighbors- n_neigbors we have to calculate by manually formula 
# # where sqrt of n where n stands for number of train data, suppose whe have 1000 rows we are taring 900 rows  so n is 900

# # from sklearn.neighbors import KNeighborsClassifier

# # X = [
# #     [100,5],
# #     [500,9],
# #     [900,7],
# #     [150,6],
# #     [200,4]
# # ]
# # y =[0,1,1,0,0]
# # model = KNeighborsClassifier(n_neighbors= 4) 
# # model.fit(X,y)
# # weight = float(input())
# # height = float(input())
# # Answer = model.predict([[weight,height]])[0]
# # print(Answer)

# # #we are using [0] because we dont want answer in list if we domt use it the answer will be like [[223]]

# # # decission tree make decission on the pervious same like logtic 

# # from sklearn.tree import DecisionTreeClassifier

# # X = [
# #     [100,5],
# #     [500,9],
# #     [900,7],
# #     [150,6],
# #     [200,4]
# # ]
# # y =[0,1,1,0,0]
# # model = DecisionTreeClassifier()
# # model.fit(X,y)
# # weight = float(input())
# # color = float(input())
# # Answer = model.predict([[weight,color]])[0]
# # print(Answer)


# # Model Evaluation 

# from sklearn.metrics import accuracy_score,recall_score,f1_score,precision_score

# X = [0,1,1,0,1]
# y =[1,1,1,1,1]

# print(accuracy_score(X,y)) ## model accuracy 
# print(recall_score(X,y))  # how many real postive find
# print(f1_score(X,y)) ## combination os recall and precision
# print(precision_score(X,y)) # how many postive prediction correct 


# # confussion metrix
# from sklearn.metrics import confusion_matrix
# X = [0,1,1,0,1]
# y =[1,1,1,1,1]


# cm = confusion_matrix(X,y)
# print (cm)

# # the answer will come in the form of metrix [[0,2],[0,3]] this represent [Tp,Fp],[TN,FN]  tp stand for true postive prediction 
# # F = false N for Negative

# ## MAE - MEAN ABSOTULE EROOR
# ## MSE - MEAN SQUARE EROOR
# ## RMSE - ROOT MEAN SQUARE EROOR

# from sklearn.metrics import mean_absolute_error,root_mean_squared_error,mean_squared_error

# X = [90,80,70,45]
# y = [80,90,70,42]

# print(mean_squared_error(X,y))
# print(mean_absolute_error(X,y)) # specilay for outliers
# print(root_mean_squared_error(X,y))

# #this is used to find the differnece in result like in this X is marks predict and y is marks gain 

# ##unsupervised learning 
# # Clustring is the basic of the unsupervised in this the model make a group according to the similarites
# data = {
#     'Customer': ['Riya', 'Aman', 'Faizan', 'Neha', 'Imran', 'Sara'],
#     'Age': [20, 30, 40, 22, 38, 25],
#     'Spending': [100, 200, 300, 110, 290, 130]
# }

# # Create a DataFrame
# df = pd.DataFrame(data)

# # Features for clustering
# X = df[['Age', 'Spending']]

# from sklearn.cluster import KMeans
# # K-Means model with 2 clusters
# model = KMeans(n_clusters=2, random_state=42, n_init=10)

# # Assign cluster groups to each customer
# df['Group'] = model.fit_predict(X)


#PCA
data = {
    'Age': [25, 30, 35, 40, 45, 50],
    'Income': [30000, 40000, 50000, 60000, 70000, 80000],
    'Spending': [70, 60, 50,  30, 20, 10],
    'Savings': [1000, 5000, 8000, 10000, 15000, 20000]
}

# Create DataFrame
df = pd.DataFrame(data)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# Apply PCA with 2 components
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)

# Store PCA results in a new DataFrame
pca_df = pd.DataFrame(pca_result, columns=['PCA1', 'PCA2'])
print(pca_df)

# Explained variance ratio
explained_variance = pca.explained_variance_ratio_
print("Variance captured by each PCA Component:", explained_variance)



#from sklearn.metrics import confusion_matrix, classification_report
#cm = confusion_matrix(actuall,predicted)
        

