# Market Basket Mining from Scratch

Frequent-itemset mining and association-rule discovery implemented **from
scratch** — no `mlxtend`, no `apyori` — in three Jupyter notebooks:
binary Apriori with a business-value ranking, a sales-weighted Apriori
analysis, and ECLAT with a depth-first vs. level-wise comparison.

The project asks a practical retail question: *which products are bought
together, how strong is each association, and which associations actually
matter in sales value rather than just transaction count?*

## Notebooks

| Notebook | What it does |
|---|---|
| [`notebooks/01_binary_apriori.ipynb`](notebooks/01_binary_apriori.ipynb) | Apriori implemented level by level (candidate generation + downward-closure pruning) on a binary transaction matrix; association rules ranked by lift and by an expected business value |
| [`notebooks/02_weighted_apriori.ipynb`](notebooks/02_weighted_apriori.ipynb) | NumPy-accelerated Apriori on quantity/sales data, plus **weighted support**: the share of total sales value in transactions containing an itemset |
| [`notebooks/03_eclat.ipynb`](notebooks/03_eclat.ipynb) | ECLAT over vertical TID-sets, implemented twice — recursive DFS and level-wise (BFS) — and benchmarked against each other |

## Datasets

| File | Shape | Contents |
|---|---|---|
| `data/06_MarketBasket_5000_binary.csv` | 5,000 × 51 | One row per transaction, 50 grocery items as 0/1 columns |
| `data/07_MarketBasket_5000_weighted.csv` | 51,458 × 5 | Long format: `transaction_id`, `item`, `quantity`, `unit_price`, `sales_value` (5,000 transactions, 50 items, total sales ≈ 5,271,126) |
| `data/08_ECLAT_8000x80_long.csv` | 91,009 × 2 | Long format `(transaction_id, item)` pairs: 8,000 transactions, 80 items |

> **Dataset source/licence:** these files were provided with the project and
> their original source and licence still need to be confirmed before the
> data is redistributed publicly. If the licence does not allow
> redistribution, replace `data/` with a download link and keep the same
> filenames.
>
> **The dataset is not included in this repository** (source/licence
> unconfirmed, so it is not redistributed). To run the notebook(s), obtain
> the dataset from its original source and place it under `data/` with the
> filename(s) shown above.

## Methods

- **Apriori (notebook 01):** frequent 1-itemsets, then repeated candidate
  generation by joining frequent (k−1)-itemsets and pruning any candidate
  with an infrequent subset (downward closure), up to `max_k = 4`.
  Rules are generated from every antecedent/consequent split and scored with
  support, confidence and lift. A second ranking multiplies confidence by a
  hand-set item value to estimate the **expected business value** of each
  rule's consequent.
- **Weighted Apriori (notebook 02):** the same level-wise search, with
  support counting vectorised over a NumPy binary matrix and no size cap
  (frequent itemsets up to size 14 at 1% support). Rules are then re-scored
  with **weighted support** — sales value of transactions containing the
  itemset ÷ total sales value — to separate statistically strong rules from
  commercially important ones.
- **ECLAT (notebook 03):** transactions are stored vertically as TID-sets;
  support of an itemset is the size of the intersection of its items'
  TID-sets. A recursive depth-first search and a level-wise variant are
  compared on runtime, number of intersections and itemsets found.

## Key results

All numbers below are from the executed notebooks in this repository.

**Binary Apriori** (4,998 transactions after removing 2 exact duplicate
rows; `max_k = 4`):

| min_support | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| 0.01 | 50 | 1,225 | 4,906 | 11,421 |
| 0.02 | 50 | 1,221 | 3,172 | 11,198 |
| 0.03 | 50 | 570 | 2,220 | 3,459 |
| 0.05 | 50 | 356 | 320 | 715 |

At `min_support = 0.01` and `confidence ≥ 0.55` there are **57,592 rules**.
The strongest by lift is
`{PaperTowel, Shampoo} → {Detergent, Toothpaste}`
(support 0.1445, confidence 0.8805, **lift 5.27**).
Ranked by expected business value instead, the top rule is
`{PaperTowel, Shampoo} → {Detergent, Chicken}` (expected value 15.11),
while 13,895 rules have lift > 1.2 but expected value < 2.0 — statistically
strong, commercially minor.

**Weighted Apriori** (5,000 transactions, no duplicate removal, no size cap):
frequent itemsets reach size 14 at 1% support (65,208 itemsets of size 7
alone). Rules with confidence ≥ 0.55 and itemset size ≤ 4:
57,650 at 1% support, 57,100 at 2%, 25,648 at 3%, 8,961 at 5%.
For the 5% rules, the 90th percentile of lift is 4.262 and the 25th
percentile of weighted support is 0.05388; **180 rules** sit in the
"high lift, low weighted support" quadrant — e.g.
`{PaperTowel, Shampoo} → {Detergent, Rice}` (lift 4.94, weighted
support 0.0538).

**ECLAT** (8,000 transactions, 80 items): both variants find identical
itemsets at every threshold — 5,171 at 1% support, 1,435 at 2%, 724 at 3%,
155 at 5%. The DFS variant needs consistently fewer TID-set intersections
(e.g. 89,270 vs. 122,555 at 1% support) and runs faster, with the gap
largest at low support. Absolute runtimes are machine-dependent; the
intersection counts are not.

Small count differences between notebooks 01 and 02 (e.g. 4,906 vs. 4,908
frequent 3-itemsets at 1% support) come from notebook 01 removing the 2
duplicate transactions while notebook 02 keeps all 5,000.

## Repository structure

```
market-basket-mining/
├── notebooks/
│   ├── 01_binary_apriori.ipynb
│   ├── 02_weighted_apriori.ipynb
│   └── 03_eclat.ipynb
├── data/
│   ├── 06_MarketBasket_5000_binary.csv
│   ├── 07_MarketBasket_5000_weighted.csv
│   └── 08_ECLAT_8000x80_long.csv
├── tests/
│   └── test_apriori_bruteforce.py
├── requirements.txt
├── CHANGES.md
└── README.md
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/
```

Run each notebook top to bottom; data paths are relative (`../data/...`).
Notebook 02 is the slowest (the 1% and 2% Apriori runs enumerate itemsets
up to size 14 and took about a minute in total on the machine used here);
notebook 01 takes a similar time, notebook 03 a few seconds.

Validate the from-scratch Apriori against brute-force enumeration on a toy
dataset:

```bash
python tests/test_apriori_bruteforce.py
# OK: 21 frequent itemsets and 28 rules match brute-force enumeration
```

## Limitations

- Item values used for the expected-business-value ranking in notebook 01
  are hand-set scenario weights without a stated source or currency;
  expected value is defined as `confidence × consequent value` and ignores
  what is already in the basket.
- Notebook 01 removes 2 exact duplicate transactions. Identical baskets can
  be legitimate separate purchases, so this slightly changes support; the
  effect here is negligible (2 of 5,000 rows) and the choice is kept as
  originally written.
- At 1% support the rule set is very large (57k+ rules) and contains many
  overlapping/redundant rules; no redundancy filtering is applied.
- Weighted support credits the full sales value of every item in the
  itemset for each containing transaction, so it is a share-of-sales
  indicator, not incremental revenue caused by the association.

## Author

Ebrahim Hosseini — algorithms, analysis and notebooks. See
[`CHANGES.md`](CHANGES.md) for the fixes applied when packaging this
repository.
