import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import GaussianNB # work for numerical data
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv(r"BREAST CANCER.csv")
print(df.head())
df_copy = df.copy()

df_copy.drop('id',axis=1,inplace= True)
print(df_copy.head())
print(df_copy.info())
X = df_copy.iloc[:, 1:31]
y = df_copy['diagnosis']
Scaler = MinMaxScaler()
X = Scaler.fit_transform(X)
X_train,X_test,y_train,y_test = train_test_split(X,y,random_state= 6,test_size=0.9)
Model = GaussianNB()
Model.fit(X_train,y_train)
answer = Model.predict(X_test)
print(accuracy_score(y_test,answer))

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB

# Step 1: Create dataset
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain'],
    'Temperature': ['Hot', 'Mild', 'Hot', 'Mild', 'Cool'],
    'Play': ['No', 'No', 'Yes', 'Yes', 'Yes']
}

df = pd.DataFrame(data)
print(df)

# Step 2: Encode categorical values to numbers
le = LabelEncoder()
for col in df.columns:
    df[col] = le.fit_transform(df[col])

print("\nEncoded Data:")
print(df)

# Step 3: Split features and target
X = df[['Outlook', 'Temperature']]
y = df['Play']

# Step 4: Train Naive Bayes
model = CategoricalNB()
model.fit(X, y)

# Step 5: Predict new sample (Sunny, Cool)
# Encode manually according to previous encoding
# Suppose Sunny=2, Cool=0 based on encoding
new_sample = [[2, 0]]
pred = model.predict(new_sample)
print("\nPrediction (0=No, 1=Yes):", pred)

