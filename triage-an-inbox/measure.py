"""Score a wording and a model on the 1,000 test complaints, from October to December 2023.

    python measure.py                              # ROUTE on kettei chub: 1,000 calls, about 10 minutes
    python measure.py first kettei-core 100        # FIRST on kettei core, the first 100 complaints
    python measure.py route kettei-chub 1000 0.85  # with a hand-off: below 85% sure, a person routes it

Prints the share routed right, overall and per team. With a cut-off it also prints the share handed to a person and
how often the rest were right.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import decide_all  # noqa: E402
from data import TEAMS, load  # noqa: E402
from triage import FIRST, ROUTE  # noqa: E402


def report(name, rows, answers, hand_off=None):
    got = [(r["label"], answers[r["key"]]) for r in rows if r["key"] in answers]
    top = [(g, max(p, key=p.get), max(p.values())) for g, p in got]
    print(f"{name:<34} n={len(top):<5} right {sum(g == t for g, t, _ in top) / len(top):.1%}")
    for team in TEAMS:
        part = [t for g, t, _ in top if g == team]
        print(f"    {team:<17} {sum(t == team for t in part) / max(1, len(part)):.1%} of {len(part)}")
    if hand_off is not None:
        kept = [(g, t) for g, t, p in top if p >= hand_off]
        print(f"    below {hand_off:.0%} sure: {1 - len(kept) / len(top):.1%} handed to a person; the rest {sum(g == t for g, t in kept) / max(1, len(kept)):.1%} right")


def probabilities(rows, decision, model):
    answers = decide_all([(r["key"], r["context"], [decision]) for r in rows], model)
    failed = [a["error"] for a in answers.values() if "error" in a]
    if failed:
        print(f"{len(failed)} calls failed. The first: {failed[0]}")
    return {k: a["decisions"]["team"]["probabilities"] for k, a in answers.items() if "decisions" in a}


if __name__ == "__main__":
    wording = sys.argv[1] if len(sys.argv) > 1 else "route"
    model = sys.argv[2] if len(sys.argv) > 2 else "kettei-chub"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    hand_off = float(sys.argv[4]) if len(sys.argv) > 4 else None
    rows = load("test")[:n]
    report(f"{wording}, {model}", rows, probabilities(rows, ROUTE if wording == "route" else FIRST, model), hand_off)
