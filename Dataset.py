import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

d = [
['butter','bread','milk'],
['butter','flour','milk','sugar'],
['butter','eggs','milk','salt'],
['eggs'],
['butter','flour','milk','salt']
]

te = TransactionEncoder()
te_d = te.fit(d).transform(d)

df = pd.DataFrame(te_d, columns=te.columns_)

f = apriori(df, min_support=0.4, use_colnames=True)
print(f)

r = association_rules(f, metric="confidence", min_threshold=0.7)
print(r)