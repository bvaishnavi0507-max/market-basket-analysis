# Market Basket Analysis

**CODTECH Internship — Data Science & Analytics**

## Project details

- Intern ID: `ADD YOUR INTERN ID`
- Full name: Vaishnavi B
- Internship duration: `ADD NUMBER OF WEEKS`
- Project name: Market Basket Analysis

## Project scope

Analyze retail transaction data to discover which products are frequently bought together, using the Apriori algorithm and association rules. The results can support product bundling, store layout and cross-selling decisions.

## Dataset

`transactions.csv` contains 3,000 sample grocery transactions (7,902 item rows, 20 products) with these columns: `transaction_id`, `date`, `item`.

## Methodology

1. Load transactions and convert them into a basket matrix (transactions × items).
2. Find frequent itemsets with Apriori (minimum support 3%).
3. Generate association rules (minimum confidence 30%, lift > 1).
4. Rank rules by lift and visualize the results.

**Metrics:** *Support* = how often an itemset appears; *Confidence* = how often the second item is bought when the first is bought; *Lift* = how much more likely items are bought together than by chance (lift > 1 means a positive association).

## Key findings

- 46 frequent itemsets and 19 strong association rules were found.
- Strongest association: **Chips ↔ Cold Drink** (lift 4.94); 56% of Chips buyers also buy a Cold Drink.
- **Rice ↔ Dal** (lift 3.70) and **Tea → Sugar** (lift 3.20) are strong staple pairings.
- Personal-care pairs such as **Toothpaste → Soap** and **Shampoo → Soap** (lift above 3.2) are good bundling candidates.
- Recommendation: place associated items close together and offer combo discounts on high-lift pairs.

## Project structure

```
├── market_basket_analysis.py
├── transactions.csv
├── requirements.txt
├── README.md
└── outputs/
    ├── top_items.png
    ├── top_rules_by_lift.png
    ├── support_vs_confidence.png
    ├── top_items.csv
    ├── frequent_itemsets.csv
    └── association_rules.csv
```

## How to run

```
pip install -r requirements.txt
python market_basket_analysis.py
```

Charts and tables are saved in the `outputs/` folder.

## Tools used

Python, pandas, matplotlib, mlxtend
