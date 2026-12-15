"""Score a wording and a model on the 80 test searches, 1,279 products: nDCG@10 and how often the top result is an
exact match.

    python measure.py                         # YESNO on kettei chub: 1,279 calls, about 12 minutes
    python measure.py first kettei-fat        # FIRST on kettei fat
    python measure.py random                  # the products in random order, the floor
    python measure.py first kettei-chub 10    # the first 10 searches only, to try it

nDCG@10 uses the KDD Cup 2022 gains: 1 for an exact match, 0.1 for a substitute, 0.01 for a complement, 0 for the
rest. 100% means the ten best products came first, in the best order.
"""
import collections
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import decide_all  # noqa: E402
from data import load  # noqa: E402
from rerank import GAIN, WORDINGS, score  # noqa: E402


def ndcg(labels, k=10):
    dcg = sum(GAIN[l] / math.log2(i + 2) for i, l in enumerate(labels[:k]))
    best = sum(g / math.log2(i + 2) for i, g in enumerate(sorted((GAIN[l] for l in labels), reverse=True)[:k]))
    return dcg / best if best else 0.0


def measure(rows, scores):
    by_search = collections.defaultdict(list)
    for r in rows:
        if r["key"] in scores:
            by_search[r["query"]].append((scores[r["key"]], r["label"]))
    ranked = [[l for _, l in sorted(items, key=lambda x: -x[0])] for items in by_search.values()]
    return len(ranked), sum(map(ndcg, ranked)) / len(ranked), sum(r[0] == "exact" for r in ranked) / len(ranked)


def report(name, rows, scores):
    n, nd, top = measure(rows, scores)
    print(f"{name:<28} searches {n}   nDCG@10 {nd:.1%}   top result exact {top:.1%}")


def first_searches(rows, n):
    """The rows of the first n searches."""
    keep = list(dict.fromkeys(r["query"] for r in rows))[:n]
    return [r for r in rows if r["query"] in set(keep)]


def scores_from(rows, decision, model):
    answers = decide_all([(r["key"], r["context"], [decision]) for r in rows], model)
    failed = [a["error"] for a in answers.values() if "error" in a]
    if failed:
        print(f"{len(failed)} calls failed. The first: {failed[0]}")
    return {k: score(a["decisions"]["match"]["probabilities"]) for k, a in answers.items() if "decisions" in a}


if __name__ == "__main__":
    wording = sys.argv[1] if len(sys.argv) > 1 else "yesno"
    model = sys.argv[2] if len(sys.argv) > 2 else "kettei-chub"
    rows = first_searches(load("test"), int(sys.argv[3]) if len(sys.argv) > 3 else 80)
    if wording == "random":   # the average of 200 shuffles
        rng = random.Random(1)
        runs = [measure(rows, {r["key"]: rng.random() for r in rows}) for _ in range(200)]
        print(f"{'random order':<28} searches {runs[0][0]}   nDCG@10 {sum(r[1] for r in runs) / 200:.1%}   "
              f"top result exact {sum(r[2] for r in runs) / 200:.1%}")
    else:
        report(f"{wording}, {model}", rows, scores_from(rows, WORDINGS[wording], model))
