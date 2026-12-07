"""
Market Basket Analysis
CODTECH Internship - Data Science & Analytics

Finds products that are frequently bought together using the Apriori
algorithm and association rules (support, confidence, lift).
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts without opening a window
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# 1. Load transactions (one row per item in a bill)
df = pd.read_csv("transactions.csv")
n_trans = df["transaction_id"].nunique()
print(f"Transactions: {n_trans}, Unique items: {df['item'].nunique()}")

# 2. Convert to basket matrix: rows = transactions, columns = items (True/False)
basket = (df.assign(bought=True)
            .pivot_table(index="transaction_id", columns="item",
                         values="bought", fill_value=False, aggfunc="max")
            .astype(bool))

# 3. Top selling items
top_items = df["item"].value_counts().head(10)
top_items.to_csv(f"{OUT}/top_items.csv", header=["transactions"])

# 4. Frequent itemsets using Apriori (min support = 3% of transactions)
itemsets = apriori(basket, min_support=0.03, use_colnames=True)
itemsets["itemset"] = itemsets["itemsets"].apply(lambda s: ", ".join(sorted(s)))
itemsets.sort_values("support", ascending=False)[["itemset", "support"]] \
        .to_csv(f"{OUT}/frequent_itemsets.csv", index=False)

# 5. Association rules: keep strong rules (confidence >= 30%, lift > 1)
rules = association_rules(itemsets, metric="confidence", min_threshold=0.30)
rules = rules[rules["lift"] > 1].sort_values("lift", ascending=False)
rules["if_buys"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
rules["then_buys"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
cols = ["if_buys", "then_buys", "support", "confidence", "lift"]
rules[cols].round(3).to_csv(f"{OUT}/association_rules.csv", index=False)

# 6. Charts
plt.figure(figsize=(8, 5))
plt.barh(top_items.index[::-1], top_items.values[::-1], color="#4C78A8")
plt.title("Top 10 Most Purchased Items")
plt.xlabel("Number of transactions")
plt.tight_layout(); plt.savefig(f"{OUT}/top_items.png", dpi=150); plt.close()

top_rules = rules.head(10).iloc[::-1]
labels = top_rules["if_buys"] + " → " + top_rules["then_buys"]
plt.figure(figsize=(9, 5))
plt.barh(labels, top_rules["lift"], color="#F58518")
plt.title("Top 10 Association Rules by Lift")
plt.xlabel("Lift")
plt.tight_layout(); plt.savefig(f"{OUT}/top_rules_by_lift.png", dpi=150); plt.close()

plt.figure(figsize=(7, 5))
sc = plt.scatter(rules["support"], rules["confidence"], c=rules["lift"],
                 cmap="viridis", s=60)
plt.colorbar(sc, label="Lift")
plt.title("Support vs Confidence")
plt.xlabel("Support"); plt.ylabel("Confidence")
plt.tight_layout(); plt.savefig(f"{OUT}/support_vs_confidence.png", dpi=150); plt.close()

# 7. Summary
print(f"Frequent itemsets: {len(itemsets)}, Strong rules: {len(rules)}")
print("Top 5 rules by lift:")
print(rules[cols].head(5).round(2).to_string(index=False))
print("Charts and CSVs saved in the 'outputs' folder.")
