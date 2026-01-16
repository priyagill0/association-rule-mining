import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.frequent_patterns import fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from IPython.display import HTML
import time
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

transactions = []

with open("retail.txt", "r") as f:
    for i, line in enumerate(f):
        # Load only first 5000 transactions
        if i >= 5000:   # stop after first 5000
            break
        items = line.strip().split()  # split by spaces
        transactions.append(items) # store the transaction as its own list

print(len(transactions))

# number of unique items in the 5000 transactions:
unique_items = set(item for t in transactions for item in t)
print("Number of unique items:", len(unique_items))


# transaction length stats -> for dataset summary
transaction_lengths = [len(t) for t in transactions]

print("Average items per transaction:", sum(transaction_lengths) / len(transaction_lengths))
print("Min items per transaction:", min(transaction_lengths))
print("Max items per transaction:", max(transaction_lengths))

te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)
df_encoded = pd.DataFrame(te_array, columns=te.columns_)


# Apriori Algorithm:


# start time before executing the Apriori algorithm
start_time_apriori = time.time()

# Apply the Apriori algorithm (min_support = 0.05) 
frequent_itemsets = apriori(df_encoded, min_support=0.05, use_colnames=True)

# end time after executing the Apriori algorithm
end_time_apriori = time.time()

# Generate all frequent itemsets that meet the support threshold (show the frequent pattern and its support in a table).
print("\nFrequent Itemsets Table (Apriori Algorithm):\n")
print(frequent_itemsets[['itemsets', 'support']].to_string(index=False)) 

# Show Apriori execution time
elapsed_time_apriori = end_time_apriori - start_time_apriori
print(f"\nApriori algorithm execution time: {elapsed_time_apriori:.4f} seconds")

# Extract association rules, with min_threshold = 0.05 for support
rules = association_rules(frequent_itemsets, metric="support", min_threshold=0.05)
# Filter rules to ensure both antecedents and consequents have at least one item
rules = rules[rules['antecedents'].apply(lambda x: len(x) >= 1) & rules['consequents'].apply(lambda x: len(x) >= 1)]

print("\nAssociation Rules (Apriori Algorithm):\n")

rules_formatted = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].rename(
    columns={
        'antecedents': 'Antecedent',
        'consequents': 'Consequent',
        'support': 'Support',
        'confidence': 'Confidence',
        'lift': 'Lift'
    }
)

# Sort rules by Lift and show Top 5
rules = rules_formatted.sort_values(by='Lift', ascending=False)
top_5_rules = rules.head(5)
print(top_5_rules.to_string(index=False)) # top_5_rules



# FP-Growth Algorithm:


# Start time before executing the FP-Growth algorithm
start_time_FP = time.time()

# Apply the FP-Growth algorithm using the same minimum support (0.05).
frequent_itemsets_fp = fpgrowth(df_encoded, min_support=0.05, use_colnames=True)

# End time after executing the FP-Growth algorithm
end_time_FP = time.time()

# Generate all frequent itemsets that meet the support threshold (show the frequent pattern and its support in a table).
print("\nFrequent Itemsets Table (FP-Growth):\n")
print(frequent_itemsets_fp[['itemsets', 'support']].to_string(index=False))

# Show FP-Growth execution time
elapsed_time_FP = end_time_FP - start_time_FP
print(f"\nFP-Growth algorithm execution time: {elapsed_time_FP:.4f} seconds")

# Extract association rules, with min_threshold = 0.05 for support
rules = association_rules(frequent_itemsets_fp, metric="support", min_threshold=0.05)
# Filter rules to ensure both antecedents and consequents have at least one item
rules = rules[rules['antecedents'].apply(lambda x: len(x) >= 1) & rules['consequents'].apply(lambda x: len(x) >= 1)]

print("\nAssociation Rules (FP-Growth):\n")

rules_formatted = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].rename(
    columns={
        'antecedents': 'Antecedent',
        'consequents': 'Consequent',
        'support': 'Support',
        'confidence': 'Confidence',
        'lift': 'Lift'
    }
) 

# Sort rules by Lift and show Top 10
rules = rules_formatted.sort_values(by='Lift', ascending=False)
top_10_rules = rules.head(10)
print(top_10_rules.to_string(index=False)) # top_10_rules
print("\n") # top_10_rules