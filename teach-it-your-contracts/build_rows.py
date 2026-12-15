"""Turn MAUD into OneHot training and evaluation rows, split by contract.

    python build_rows.py <folder with MAUD_train.csv and MAUD_test.csv> [out folder]

MAUD (the Atticus Project, Wang et al. 2023, CC BY 4.0) has lawyers' answers to the ABA's deal
points study over excerpts of 152 merger agreements. Get the two files from
https://huggingface.co/datasets/theatticusproject/maud (folder MAUD_v1/).

Each row is one excerpt with every deal point asked about it, as one decide() request plus its
expected answers. Train and test share no contract: the 30 test contracts are the ones our run
held out (test_contracts.json), so your numbers can be set beside ours.
"""
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
MAX_DECISIONS = 32  # a training row asks at most 32 decisions; longer excerpts become two rows
TARGET = 0.97       # soft label: most of the weight on the lawyers' answer, a little on the rest

csv.field_size_limit(sys.maxsize)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def decision_id(point):
    """A short readable id, made unique with a hash: some deal points share their first 40 characters."""
    return f"{slug(point)[:40].rstrip('_')}_{hashlib.sha256(point.encode()).hexdigest()[:6]}"


def main(src, out):
    rows = []
    for name in ("MAUD_train.csv", "MAUD_test.csv"):  # MAUD's own files share contracts, so pool them
        with open(Path(src) / name, newline="") as f:
            rows += [r for r in csv.DictReader(f) if r["data_type"] == "main" and r["subquestion"] == "<NONE>"]

    # Every deal point keeps one fixed list of answers, the same in every row that asks it.
    answers = defaultdict(set)
    for r in rows:
        answers[r["question"]].add(r["answer"])
    decisions = {}
    for question, options in answers.items():
        # MAUD names a deal point "X-Answer", "X - answer", "X Answer" or "X-Answer (Y/N)": keep the X.
        point = re.sub(r"\s*-?\s*answer\b", "", question, flags=re.I).strip(" -")
        options = sorted(options)
        decisions[question] = {
            "id": decision_id(point), "kind": "single",
            "question": f'In this merger agreement excerpt, what is the answer to the deal point "{point}"?',
            "outcomes": {slug(o) or "blank": o for o in options},
        }

    # One context per excerpt, with every deal point asked about it.
    excerpts = defaultdict(dict)
    for r in rows:
        excerpts[(r["contract_name"], r["text"])].setdefault(r["question"], r["answer"])

    test_contracts = set(json.loads((HERE / "test_contracts.json").read_text()))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"train": [0, 0, set()], "test": [0, 0, set()]}
    files = {side: open(out / f"{side}.jsonl", "w") for side in counts}
    for (contract, text), asked in sorted(excerpts.items()):
        side = "test" if contract in test_contracts else "train"
        questions = sorted(asked)
        for start in range(0, len(questions), MAX_DECISIONS):
            chunk = questions[start:start + MAX_DECISIONS]
            row = {"context": text, "decisions": [], "targets": {}}
            for q in chunk:
                d = decisions[q]
                gold = slug(asked[q]) or "blank"
                rest = (1 - TARGET) / (len(d["outcomes"]) - 1)
                row["decisions"].append(d)
                row["targets"][d["id"]] = {o: TARGET if o == gold else rest for o in d["outcomes"]}
            files[side].write(json.dumps(row) + "\n")
            counts[side][0] += 1
            counts[side][1] += len(chunk)
            counts[side][2].add(contract)
    for f in files.values():
        f.close()

    for side, (n_rows, n_questions, contracts) in counts.items():
        size = (out / f"{side}.jsonl").stat().st_size / 2**20
        print(f"{side}: {len(contracts)} contracts, {n_rows} rows, {n_questions} questions, {size:.1f} MiB")
    print(f"{len(decisions)} deal points; rows in {out}/")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else HERE / "rows")
