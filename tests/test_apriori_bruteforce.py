"""Brute-force validation of the from-scratch Apriori in notebook 01.

The function definitions are loaded directly from
``notebooks/01_binary_apriori.ipynb`` so this test exercises the exact code
shown in the notebook, then compares its frequent itemsets and association
rules against an exhaustive enumeration on a small toy dataset.

Run from the repository root:

    python tests/test_apriori_bruteforce.py
"""

import json
from itertools import combinations
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "01_binary_apriori.ipynb"

# Toy market-basket data: 8 transactions over 5 items.
TRANSACTIONS = [
    {"bread", "milk"},
    {"bread", "diapers", "beer", "eggs"},
    {"milk", "diapers", "beer", "cola"},
    {"bread", "milk", "diapers", "beer"},
    {"bread", "milk", "diapers", "cola"},
    {"bread", "milk"},
    {"milk", "eggs"},
    {"bread", "diapers", "eggs"},
]
ITEMS = sorted({item for t in TRANSACTIONS for item in t})
MIN_SUPPORT = 0.25
MIN_CONFIDENCE = 0.6
MAX_K = 3


def load_notebook_functions():
    """Execute only the function-definition cells of notebook 01."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"combinations": combinations}
    wanted = ("def support(", "def generate_candidates(", "def prune_candidates(",
              "def apriori(", "def build_support_cache(", "def generate_rules(")
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        if any(marker in source for marker in wanted):
            exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    for name in ("support", "apriori", "generate_rules"):
        assert name in namespace, f"{name} not found in notebook"
    return namespace


def brute_force():
    """Exhaustively enumerate frequent itemsets and rules."""
    n = len(TRANSACTIONS)

    def brute_support(itemset):
        return sum(1 for t in TRANSACTIONS if itemset <= t) / n

    frequent = {}
    for k in range(1, MAX_K + 1):
        level = {
            frozenset(combo)
            for combo in combinations(ITEMS, k)
            if brute_support(frozenset(combo)) >= MIN_SUPPORT
        }
        if level:
            frequent[k] = level

    rules = {}
    for k, itemsets in frequent.items():
        if k < 2:
            continue
        for itemset in itemsets:
            for r in range(1, k):
                for antecedent in combinations(sorted(itemset), r):
                    antecedent = frozenset(antecedent)
                    consequent = itemset - antecedent
                    confidence = brute_support(itemset) / brute_support(antecedent)
                    if confidence >= MIN_CONFIDENCE:
                        lift = confidence / brute_support(consequent)
                        rules[(antecedent, consequent)] = (
                            brute_support(itemset), confidence, lift)
    return frequent, rules


def main():
    functions = load_notebook_functions()
    df = pd.DataFrame(
        [{item: item in t for item in ITEMS} for t in TRANSACTIONS])

    # support() must use the dataframe it is given, not any global.
    assert functions["support"]({"bread", "milk"}, df) == 4 / 8

    found = functions["apriori"](df, min_support=MIN_SUPPORT, max_k=MAX_K)
    found = {k: set(v) for k, v in found.items() if v}

    expected_frequent, expected_rules = brute_force()
    assert found == expected_frequent, (
        f"frequent itemsets differ:\nfound={found}\nexpected={expected_frequent}")

    rules = functions["generate_rules"](
        functions["apriori"](df, min_support=MIN_SUPPORT, max_k=MAX_K),
        df, min_confidence=MIN_CONFIDENCE)
    found_rules = {
        (rule["antecedent"], rule["consequent"]):
            (rule["support"], rule["confidence"], rule["lift"])
        for rule in rules
    }
    assert set(found_rules) == set(expected_rules), (
        f"rule sets differ:\nfound={sorted(map(str, found_rules))}\n"
        f"expected={sorted(map(str, expected_rules))}")
    for key, expected in expected_rules.items():
        for got, want in zip(found_rules[key], expected):
            assert abs(got - want) < 1e-12, (key, found_rules[key], expected)

    total_itemsets = sum(len(v) for v in found.values())
    print(f"OK: {total_itemsets} frequent itemsets and {len(found_rules)} rules "
          f"match brute-force enumeration on the toy dataset.")


if __name__ == "__main__":
    main()
