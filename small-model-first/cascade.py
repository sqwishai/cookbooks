"""Small model first, LLM only for the unsure ones, on 1,814 contract questions.

    python cascade.py          # no API calls, no key, a second or two

It replays the answers each model gave to the same questions in our contracts run: `answers/` has, for every
question, the lawyers' answer, each model's answer and, for the kettei models, how sure they were. kettei keeps
its answer when its top probability clears the cut-off; otherwise the LLM's answer is used. To be fair, each
cut-off is chosen on half the questions and scored on the other half, both ways round.

The questions are from MAUD (https://huggingface.co/datasets/theatticusproject/maud, CC BY 4.0): lawyers' answers
about 30 merger agreements none of the models had seen. `../teach-it-your-contracts` builds them.

Costs per question: kettei fat as that run recorded it; kettei chub and the fine-tune from fat's input tokens at
$0.03 and $0.06 per million; GPT-6 Sol as billed; Claude Opus 5.5 at our estimate of $6 for all 1,814, spread evenly.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
FILES = {"kettei chub": "kettei-chub", "kettei fat": "kettei-fat", "kettei chub, fine-tuned": "chub-maud-ft",
         "GPT-6 Sol (high)": "gpt-6-sol-high", "Claude Opus 5.5": "opus-5.5-blind"}
SMALL, BIG = ["kettei fat", "kettei chub"], ["GPT-6 Sol (high)", "Claude Opus 5.5"]


def load():
    d = {name: {r["key"]: r for r in map(json.loads, open(HERE / "answers" / f"{f}.jsonl"))} for name, f in FILES.items()}
    keys = sorted(d["kettei chub"])
    for k in keys:
        tokens = d["kettei fat"][k]["input_tokens"]
        d["kettei chub"][k]["cost"] = tokens * 0.03e-6
        d["kettei chub, fine-tuned"][k]["cost"] = tokens * 0.06e-6
        d["Claude Opus 5.5"][k]["cost"] = 6.0 / len(keys)
    return d, keys


def run(d, small, big, cutoff, keys):
    right = cost = sent = 0
    for k in keys:
        s, b = d[small][k], d[big][k]
        cost += s["cost"]
        if s["p_top"] >= cutoff:
            right += s["top"] == s["gold"]
        else:
            sent += 1
            cost += b["cost"]
            right += b["top"] == b["gold"]
    return right / len(keys), cost / len(keys) * 1000, sent / len(keys)


def main():
    d, keys = load()
    print(f"{len(keys)} questions{'':<26}{'accuracy':>9}{'$ per 1,000':>13}{'sent to the LLM':>17}")
    for name in FILES:
        acc = sum(d[name][k]["top"] == d[name][k]["gold"] for k in keys) / len(keys)
        print(f"  {name + ' alone':<38}{acc:>8.1%}{sum(d[name][k]['cost'] for k in keys) / len(keys) * 1000:>13.2f}")

    halves = [[k for k in keys if int(hashlib.sha256(k.encode()).hexdigest(), 16) % 2 == h] for h in (0, 1)]
    grid = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    print("\nCut-off chosen on one half of the questions, scored on the other (the mean of both ways round)")
    for small in SMALL:
        for big in BIG:
            scored = []
            for choose, score in ((0, 1), (1, 0)):
                tried = [(c, run(d, small, big, c, halves[choose])) for c in grid]
                best = max(r[0] for _, r in tried)
                cutoff = min((r[1], c) for c, r in tried if r[0] >= best - 0.005)[1]  # the cheapest within half a point of the best
                scored.append(run(d, small, big, cutoff, halves[score]))
            acc, cost, sent = (sum(s[i] for s in scored) / 2 for i in range(3))
            print(f"  {small + ', then ' + big:<38}{acc:>8.1%}{cost:>13.2f}{sent:>16.0%}")


if __name__ == "__main__":
    main()
