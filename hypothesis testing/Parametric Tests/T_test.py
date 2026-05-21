import numpy as np
from scipy import stats

# Sample data
sample = np.array([52, 55, 50, 53, 54, 56, 51, 52, 53, 54])

# Population mean (hypothesized mean)
population_mean = 50

# One-sample t-test
t_stat, p_value = stats.ttest_1samp(sample, population_mean)

print("T-statistic:", t_stat)
print("P-value:", p_value)

# Two independent  test 

import numpy as np
from scipy import stats

# Two independent samples
sample1 = np.array([52, 55, 50, 53, 54])
sample2 = np.array([48, 47, 49, 46, 50])

# Independent t-test
t_stat, p_value = stats.ttest_ind(sample1, sample2)

print("T-statistic:", t_stat)
print("P-value:", p_value)


# paired T test 



import numpy as np
from scipy import stats

# Before and After values
before = np.array([200, 210, 190, 205, 215])
after  = np.array([195, 205, 185, 200, 210])

# Paired t-test
t_stat, p_value = stats.ttest_rel(before, after)

print("T-statistic:", t_stat)
print("P-value:", p_value)

