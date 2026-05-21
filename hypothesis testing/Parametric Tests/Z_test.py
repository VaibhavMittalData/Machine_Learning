import numpy as np
from scipy import stats

# Sample data
sample = np.array([52, 55, 50, 53, 54, 56, 51, 52, 53, 54])

# Known population parameters
population_mean = 50
population_std = 5   # Known σ
n = len(sample)

# Calculate sample mean
sample_mean = np.mean(sample)

# Z statistic
z_stat = (sample_mean - population_mean) / (population_std / np.sqrt(n))

# P-value (two-tailed)
p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print("Z-statistic:", z_stat)
print("P-value:", p_value)


# 2 z test 
import numpy as np
from scipy import stats

# Two samples
sample1 = np.array([52, 55, 50, 53, 54])
sample2 = np.array([48, 47, 49, 46, 50])

# Known population std
std1 = 5
std2 = 4

mean1 = np.mean(sample1)
mean2 = np.mean(sample2)

n1 = len(sample1)
n2 = len(sample2)

# Z statistic
z_stat = (mean1 - mean2) / np.sqrt((std1**2 / n1) + (std2**2 / n2))

# P-value (two-tailed)
p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print("Z-statistic:", z_stat)
print("P-value:", p_value)
