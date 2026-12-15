"""Score a wording and a model on TorchSight's 1,000 test files, or on its 500 real files.

    python measure.py                          # CHECK on kettei chub, all 1,000 files: about 10 minutes
    python measure.py first kettei-fat 100     # the first wording, on kettei fat, the first 100 files
    python measure.py check kettei-chub 500 real   # the benchmark's 500 real files

With a fourth argument `real`, it scores the 500 real files; a file counts as right when the answer is its kind or the
second kind the benchmark also accepts. A fifth argument is a cut-off: a file counts as safe only when P(safe) reaches it.

On the test files it prints how often the kind was right, how often a safe file was flagged and how often a sensitive
one was let through; on the real files, how often the kind was right overall, without the 8 that overlap a training
file, and for each source.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check import CHECK, CUTOFF, FIRST, KINDS  # noqa: E402
from common import decide_all  # noqa: E402
from data import load  # noqa: E402


def report(name, rows, picks):
    if rows and "alt" in rows[0]:   # the real files: right when the answer is the kind or its accepted second kind
        got = [(r, picks[r["key"]]) for r in rows if r["key"] in picks]
        ok = [p in (r["label"], r["alt"]) for r, p in got]
        far = [p in (r["label"], r["alt"]) for r, p in got if not r["near"]]
        print(f"{name:<36} n={len(got):<5} right {sum(ok) / len(ok):.1%}   without the 8 that overlap a training file {sum(far) / len(far):.1%}")
        for source in sorted({r["source"] for r, _ in got}):
            part = [p in (r["label"], r["alt"]) for r, p in got if r["source"] == source]
            print(f"    {source:<20} {sum(part) / len(part):.1%} of {len(part)}")
        return
    got = [(r["label"], picks[r["key"]]) for r in rows if r["key"] in picks]
    right = sum(g == p for g, p in got) / len(got)
    safe = [p for g, p in got if g == "safe"]
    sensitive = [p for g, p in got if g != "safe"]
    print(f"{name:<36} n={len(got):<5} right {right:.1%}   safe files flagged {sum(p != 'safe' for p in safe) / max(1, len(safe)):.1%}   "
          f"sensitive files let through {sum(p == 'safe' for p in sensitive) / max(1, len(sensitive)):.1%}")
    for kind in KINDS:
        part = [p for g, p in got if g == kind]
        print(f"    {kind:<13} {sum(p == kind for p in part) / max(1, len(part)):.1%} of {len(part)}")


def pick(p, cutoff):
    """The likeliest kind; with a cut-off, safe when P(safe) reaches it, otherwise the likeliest of the other six."""
    if cutoff is None:
        return max(p, key=p.get)
    return "safe" if p["safe"] >= cutoff else max((k for k in p if k != "safe"), key=p.get)


def score(rows, decision, model, cutoff=CUTOFF):
    answers = decide_all([(r["key"], r["context"], [decision]) for r in rows], model)
    failed = [a["error"] for a in answers.values() if "error" in a]
    if failed:
        print(f"{len(failed)} calls failed. The first: {failed[0]}")
    return {k: pick(a["decisions"]["kind"]["probabilities"], cutoff) for k, a in answers.items() if "decisions" in a}


if __name__ == "__main__":
    wording = sys.argv[1] if len(sys.argv) > 1 else "check"
    model = sys.argv[2] if len(sys.argv) > 2 else "kettei-chub"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    split = sys.argv[4] if len(sys.argv) > 4 else "test"
    cutoff = float(sys.argv[5]) if len(sys.argv) > 5 else CUTOFF
    rows = load(split)[:n]
    report(f"{wording}, {model}, cut-off {cutoff}", rows, score(rows, CHECK if wording == "check" else FIRST, model, cutoff))
