import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules


data = []
# for line in open(r"Supervised/Class_work/groceries.csv"):
#     data.append(line.strip().split(","))
# print(data)

# te = TransactionEncoder() # one hot encoding
# df = pd.DataFrame(te.fit_transform(data), columns=te.columns_)


# frequent = apriori(df, min_support=0.02, use_colnames=True)

# # Generate rules
# rules = association_rules(frequent, metric="confidence", min_threshold=0.5)

# print("\nFrequent Itemsets:\n", frequent)
# print("\nAssociation Rules:\n", rules)

data = []
for line in open(r"Supervised/Class_work/groceries.csv"):
    data.append(line.strip().split(","))

te = TransactionEncoder()
df = pd.DataFrame(te.fit_transform(data),columns = te.columns_)

frequet = apriori(df,min_support=0.02,use_colnames=True)

rules = association_rules(frequet,metric="confidence",min_threshold=0.5)
