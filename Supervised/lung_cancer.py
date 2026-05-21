import pandas as pd
import numpy as np 

df = pd.read_csv(r"lung_cancer_dataset.csv")

print(df.head())

# print(df.info())
df.dropna(inplace= True)
from sklearn.preprocessing import LabelEncoder
label_encoderd = df.copy()
le = LabelEncoder()

label_encoderd['family_history_en'] = le.fit_transform(label_encoderd['family_history'])
label_encoderd['secondhand_smoke_exposure_en'] = le.fit_transform(label_encoderd['secondhand_smoke_exposure'])
label_encoderd['radon_exposure_en'] = le.fit_transform(label_encoderd['radon_exposure'])
label_encoderd['lung_cancer_en'] = le.fit_transform(label_encoderd['lung_cancer'])

from sklearn.model_selection import train_test_split

X= label_encoderd[['family_history_en','secondhand_smoke_exposure_en','radon_exposure_en']]
y = label_encoderd[['lung_cancer_en']]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)


# from sklearn.linear_model import LogisticRegression

# model = LogisticRegression(class_weight='balanced',random_state=42)
# model.fit(X_test,y_test)


# print(label_encoderd['lung_cancer'].value_counts())

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix

model = KNeighborsClassifier()
model.fit(X_train, y_train)
answer = model.predict(X_test)
print(confusion_matrix(y_test,answer))

# X = label_encoderd[['family_history_en','secondhand_smoke_exposure_en']]
# y = label_encoderd['lung_cancer_en']
# model.fit(X,y)

# family_histor = int(input("Do you have family history:"))
# smoke = int(input("Do you smoke:"))

# answer = model.predict([[family_histor,smoke]])[0]

# print(answer)

