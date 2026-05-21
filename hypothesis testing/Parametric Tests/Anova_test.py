import numpy as np
from scipy import stats

# Three groups
group1 = np.array([45, 47, 49, 46, 48])
group2 = np.array([50, 52, 51, 53, 54])
group3 = np.array([40, 42, 41, 39, 38])

# One-way ANOVA
f_stat, p_value = stats.f_oneway(group1, group2, group3)

print("F-statistic:", f_stat)
print("P-value:", p_value)


# two way test 
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

# Sample dataset
data = pd.DataFrame({
    'Score': [85, 88, 90, 78, 82, 84, 92, 94, 96, 70, 72, 74],
    'Method': ['A','A','A','B','B','B','A','A','A','B','B','B'],
    'Gender': ['M','M','M','M','M','M','F','F','F','F','F','F']
})

# Model
model = ols('Score ~ C(Method) + C(Gender) + C(Method):C(Gender)', data=data).fit()

anova_table = sm.stats.anova_lm(model, typ=2)

print(anova_table)
