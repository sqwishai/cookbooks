"""Turn Upworthy's headline A/B tests into training and test rows: "which of these two gets more clicks?"

    pip install pandas
    python build_pairs.py <folder with the archive's three CSV files> [out folder]

Data: the Upworthy Research Archive (https://upworthy.natematias.com, CC BY 4.0). Download its exploratory,
confirmatory and holdout "packages" CSV files from https://osf.io/jd64p/ and save them in one folder as
upworthy_exploratory.csv, upworthy_confirmatory.csv and upworthy_holdout.csv.

A pair is two headlines tested on the same story, with the same picture and summary, shown at random to the same
audience. It is kept only when one clearly got more clicks (a two-proportion z-test, |z| > 1.96). Tests started
before 2015 are for training; tests from 2015 are the test, the way you would use it: on headlines not written yet.
"""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

D = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "rows"
rng = random.Random(21)
WINNER = {"id": "winner", "kind": "single", "question": "Which of the two will get more engagement from readers?",
          "outcomes": {"A": "Option A gets more engagement.", "B": "Option B gets more engagement."}}


def row(a, b, a_wins):
    if rng.random() < 0.5:  # the winner goes in A or B at random, so its position can't give it away
        a, b, a_wins = b, a, not a_wins
    return {"context": f"Headline A:\n{a}\n\nHeadline B:\n{b}", "decisions": [WINNER],
            "targets": {"winner": {"A": float(a_wins), "B": float(not a_wins)}}}


up = pd.concat([pd.read_csv(D / f"upworthy_{p}.csv", low_memory=False) for p in ("exploratory", "confirmatory", "holdout")])
up = up.dropna(subset=["headline", "impressions", "clicks"])
up = up[up.impressions > 0].drop_duplicates(subset=["clickability_test_id", "headline", "eyecatcher_id", "excerpt", "lede"])
up["year"] = pd.to_datetime(up.created_at, format="mixed").dt.year
pairs = {"train": [], "test": []}
for test_id, group in up.groupby("clickability_test_id"):
    g = group.to_dict("records")
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            a, b = g[i], g[j]
            if a["headline"] == b["headline"] or a["eyecatcher_id"] != b["eyecatcher_id"] \
                    or a.get("excerpt") != b.get("excerpt") or a.get("lede") != b.get("lede"):
                continue  # only pairs where the headline is the one thing that differs
            p1, p2 = a["clicks"] / a["impressions"], b["clicks"] / b["impressions"]
            pool = (a["clicks"] + b["clicks"]) / (a["impressions"] + b["impressions"])
            se = math.sqrt(pool * (1 - pool) * (1 / a["impressions"] + 1 / b["impressions"])) or 1e-9
            if abs(p1 - p2) / se > 1.96:
                pairs["test" if a["year"] >= 2015 else "train"].append((test_id, row(a["headline"], b["headline"], p1 > p2)))


def cap(items, k):  # at most k pairs a test, so a few large tests don't dominate
    seen, out = {}, []
    for test_id, r in rng.sample(items, len(items)):
        if seen.get(test_id, 0) < k:
            seen[test_id] = seen.get(test_id, 0) + 1
            out.append((test_id, r))
    return out


OUT.mkdir(parents=True, exist_ok=True)
train, test = cap(pairs["train"], 3)[:4000], cap(pairs["test"], 2)[:1000]
counts = {"train": 0, "gate": 0}
with open(OUT / "train.jsonl", "w") as tr, open(OUT / "gate.jsonl", "w") as gate:
    for test_id, r in train:  # about one test in eight is held back for the gate, by a hash of its id
        held = int(hashlib.sha256(test_id.encode()).hexdigest(), 16) % 100 < 12
        (gate if held else tr).write(json.dumps(r) + "\n")
        counts["gate" if held else "train"] += 1
with open(OUT / "test.jsonl", "w") as f:
    for _, r in test:
        f.write(json.dumps(r) + "\n")
print(f"{counts['train']} training pairs, {counts['gate']} held back for the gate, {len(test)} test pairs from 2015, in {OUT}/")
