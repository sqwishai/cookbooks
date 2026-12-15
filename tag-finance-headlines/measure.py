"""Score a wording and a model on the 508 test headlines.

    python measure.py                                  # TOPIC on kettei chub: 508 calls, about 5 minutes
    python measure.py first kettei-core 100            # FIRST on kettei core, the first 100 headlines
    python measure.py topic kettei-chub 508 calibrate  # also asks about the 381 validation headlines: about 8 minutes

Prints the share tagged right, macro F1 and, for each topic, the share of its headlines tagged right (its recall).
With `calibrate` it also fits one weight per topic on the validation headlines, adds the weights to the test answers'
log-probabilities and prints the same scores again.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import decide_all  # noqa: E402
from data import TOPIC_ID, load  # noqa: E402
from headlines import FIRST, TOPIC  # noqa: E402


def report(name, rows, picks):
    got = [(r["label"], picks[r["key"]]) for r in rows if r["key"] in picks]
    f1s, recall = [], {}
    for t in sorted({g for g, _ in got}):
        hit = sum(g == t and p == t for g, p in got)
        prec, rec = hit / max(1, sum(p == t for _, p in got)), hit / max(1, sum(g == t for g, _ in got))
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)
        recall[t] = rec
    print(f"{name:<34} n={len(got):<5} right {sum(g == p for g, p in got) / len(got):.1%}  macro F1 {sum(f1s) / len(f1s):.1%}")
    for t in TOPIC_ID.values():
        print(f"    {t:<20} {recall.get(t, 0):.1%} of {sum(g == t for g, _ in got)}")


def probabilities(rows, decision, model):
    answers = decide_all([(r["key"], r["context"], [decision]) for r in rows], model)
    failed = [a["error"] for a in answers.values() if "error" in a]
    if failed:
        print(f"{len(failed)} calls failed. The first: {failed[0]}")
    return {k: a["decisions"]["topic"]["probabilities"] for k, a in answers.items() if "decisions" in a}


def fit_bias(rows, probs, steps=300, lr=0.5):
    """One additive weight per topic on the log-probabilities, fit by log loss (gradient descent), first topic fixed at 0."""
    labels = list(next(iter(probs.values())))
    xs = [([math.log(max(probs[r["key"]][l], 1e-9)) for l in labels], labels.index(r["label"])) for r in rows if r["key"] in probs]
    b = [0.0] * len(labels)
    for _ in range(steps):
        g = [0.0] * len(labels)
        for x, y in xs:
            z = [xi + bi for xi, bi in zip(x, b)]
            m = max(z)
            e = [math.exp(v - m) for v in z]
            s = sum(e)
            for i in range(len(labels)):
                g[i] += e[i] / s - (i == y)
        b = [bi - lr * gi / len(xs) for bi, gi in zip(b, g)]
        b = [bi - b[0] for bi in b]
    return dict(zip(labels, b))


def apply_bias(p, bias):
    return max(p, key=lambda l: math.log(max(p[l], 1e-9)) + bias[l])


def run(name, decision, model, n=None, calibrate=False):
    rows = load("test")[:n]
    test = probabilities(rows, decision, model)
    report(name, rows, {k: max(p, key=p.get) for k, p in test.items()})
    if calibrate:
        val = load("val")
        bias = fit_bias(val, probabilities(val, decision, model))
        report(f"{name}, calibrated", rows, {k: apply_bias(p, bias) for k, p in test.items()})
        print("    weights", {t: round(w, 2) for t, w in bias.items()})


if __name__ == "__main__":
    wording = sys.argv[1] if len(sys.argv) > 1 else "topic"
    model = sys.argv[2] if len(sys.argv) > 2 else "kettei-chub"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else None
    run(f"{wording}, {model}", TOPIC if wording == "topic" else FIRST, model, n, sys.argv[4:5] == ["calibrate"])
