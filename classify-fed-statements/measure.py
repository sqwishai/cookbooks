"""Score a wording and a model on the 486 test sentences.

    python measure.py                               # STANCE on kettei chub: 486 calls, about 5 minutes
    python measure.py first kettei-core 100         # FIRST on kettei core, the first 100 sentences
    python measure.py stance kettei-chub 486 calibrate

Prints the share right, the macro F1 and the share of each stance found. With `calibrate` it also asks the same model
about the 300 validation sentences, fits one weight per stance there, adds the weights to the log-probabilities on the
test sentences and prints the scores again.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import decide_all  # noqa: E402
from data import STANCES, load  # noqa: E402
from fed import FIRST, STANCE  # noqa: E402


def report(name, rows, picks):
    got = [(r["label"], picks[r["key"]]) for r in rows if r["key"] in picks]
    f1s, found = [], {}
    for s in [s for s in STANCES if any(g == s for g, _ in got)]:
        tp = sum(g == s and p == s for g, p in got)
        precision = tp / max(1, sum(p == s for _, p in got))
        found[s] = (tp / sum(g == s for g, _ in got), sum(g == s for g, _ in got))
        f1s.append(2 * precision * found[s][0] / (precision + found[s][0]) if precision + found[s][0] else 0)
    print(f"{name:<40} n={len(got):<5} right {sum(g == p for g, p in got) / len(got):.1%}  macro F1 {sum(f1s) / len(f1s):.1%}")
    for s, (recall, n) in found.items():
        print(f"    {s:<8} {recall:.1%} of {n} found")


def probabilities(rows, decision, model):
    answers = decide_all([(r["key"], r["context"], [decision]) for r in rows], model)
    failed = [a["error"] for a in answers.values() if "error" in a]
    if failed:
        print(f"{len(failed)} calls failed. The first: {failed[0]}")
    return {k: a["decisions"]["stance"]["probabilities"] for k, a in answers.items() if "decisions" in a}


def fit_bias(rows, probs, steps=300, lr=0.5):
    """One additive weight per stance on the log-probabilities, fit by log loss (gradient descent), the first fixed at 0."""
    labels = list(next(iter(probs.values())))
    xs = [([math.log(max(probs[r["key"]][l], 1e-9)) for l in labels], labels.index(r["label"]))
          for r in rows if r["key"] in probs]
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


def measure(name, decision, model, rows, calibrate=False):
    test = probabilities(rows, decision, model)
    report(name, rows, {k: max(p, key=p.get) for k, p in test.items()})
    if calibrate:
        val = load("val")
        bias = fit_bias(val, probabilities(val, decision, model))
        report(f"{name}, calibrated", rows, {k: apply_bias(p, bias) for k, p in test.items()})
        print("    weights", {s: round(w, 2) for s, w in bias.items()})


if __name__ == "__main__":
    wording = sys.argv[1] if len(sys.argv) > 1 else "stance"
    model = sys.argv[2] if len(sys.argv) > 2 else "kettei-chub"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 486
    calibrate = len(sys.argv) > 4 and sys.argv[4] == "calibrate"
    measure(f"{wording}, {model}", STANCE if wording == "stance" else FIRST, model, load("test")[:n], calibrate)
