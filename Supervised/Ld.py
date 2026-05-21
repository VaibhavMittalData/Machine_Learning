import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression

# Data
data = {
    'X': [1,2,3,8,9,10,1.5,2.5,8.5,9.2],
    'Y': [1,2,1,8,9,8,1.2,1.8,8.2,9.1],
    'Label': [0,0,0,1,1,1,0,0,1,1]
}

df = pd.DataFrame(data)

X = df[['X','Y']]
y = df['Label']

# LDA
lda = LinearDiscriminantAnalysis()
X_lda = lda.fit_transform(X, y)

# Linear Regression on LDA output
lr = LinearRegression()
lr.fit(X_lda, y)

# Regression line
x_line = np.linspace(X_lda.min(), X_lda.max(), 100).reshape(-1,1)
y_line = lr.predict(x_line)

# Plot
plt.scatter(X_lda, y)
plt.plot(x_line, y_line)
plt.xlabel('LDA Component 1')
plt.ylabel('Target')
plt.title('LDA + Linear Regression')
plt.show()
