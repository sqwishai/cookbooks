"""Rerank search results: ask how well each product matches the search, then sort by the answer.

    pip install sqwishai
    export SQWISH_API_KEY='onehot_sk_...'
    python rerank.py

Reranks five products for one search written into this script, one call each. Costs well under $0.01.
"""
from sqwishai import OneHot

GAIN = {"exact": 1.0, "substitute": 0.1, "complement": 0.01, "irrelevant": 0.0}   # the KDD Cup 2022 gains

# What we wrote first: the question and the dataset's four labels.
FIRST = {"id": "match", "kind": "single", "question": "How well does this product match the search?", "outcomes": list(GAIN)}

# The four labels with a one-sentence description each, from the dataset's annotation guidelines.
DESCRIBED = {"id": "match", "kind": "single", "question": "How well does this product match what the shopper searched for?", "outcomes": {
    "exact": "It is the product searched for, and it has every detail the search asks for, such as brand, size, color, quantity or what it should be without.",
    "substitute": "It is a similar product that misses a detail of the search, such as another brand, size, color or model, but could still serve the same purpose.",
    "complement": "It isn't what was searched for, but it goes with it, such as a case for a phone or batteries for a toy.",
    "irrelevant": "It is unrelated to the search, or it contradicts an important part of it, such as having what the search said to be without.",
}}

# One yes-or-no question: is this the product? On base kettei chub, sorting by P(yes) put an exact match first most often,
# for 76.2% of the test searches.
YESNO = {"id": "match", "kind": "binary", "question": "Is this product what the shopper searched for, with every detail the search asks for?", "outcomes": {
    "yes": "It is the product searched for, with the brand, size, color, quantity and features the search names.",
    "no": "It is another product, misses a detail of the search, or only goes with what was searched for.",
}}
WORDINGS = {"first": FIRST, "described": DESCRIBED, "yesno": YESNO}


def score(probabilities):
    """One number to sort by: P(yes) for the yes-or-no question. For the four labels, the expected gain: each label's
    probability times its weight in GAIN, added up."""
    if "yes" in probabilities:
        return probabilities["yes"]
    return sum(GAIN[o] * probabilities[o] for o in GAIN)


def rerank(client, search, products, model="kettei-chub", decision=FIRST):
    scored = []
    for p in products:
        d = client.decide(model=model, context={"search": search, "product": p}, decisions=[decision])
        scored.append((score(d["decisions"]["match"]["probabilities"]), p))
    return sorted(scored, key=lambda x: -x[0])


SEARCH = "usb c charger 65w without cable"
PRODUCTS = [
    "USB C to USB C Cable 6ft, 100W Fast Charging Braided Cord",
    "65W USB C Charger, GaN Foldable Wall Charger with 6ft USB-C Cable Included",
    "65W USB C Wall Charger, 2-Port GaN Fast Charger Block (Cable Not Included)",
    "20W USB C Power Adapter, Fast Charger Block",
    "Laptop Sleeve 14 Inch, Water Resistant Carrying Case",
]

if __name__ == "__main__":
    with OneHot() as client:
        print(f"search: {SEARCH}")
        for s, p in rerank(client, SEARCH, PRODUCTS):
            print(f"  {s:5.0%}  {p}")
