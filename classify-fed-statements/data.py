"""Sentences from the US Federal Reserve's statements, minutes, speeches and testimony, each labelled dovish, hawkish or
neutral, from the FOMC communication benchmark (Shah, Paturi and Chava, "Trillion Dollar Words", ACL 2023), as
published on Hugging Face by gtfintechlab/fomc_communication (CC BY-NC 4.0).

    python data.py     # downloads two CSV files (0.5 MB) once into fomc/, writes rows/{train,val,test}.jsonl

A text that appears with two labels is dropped, and a text that appears twice is kept once, the test split's copy
first. Test: 486 sentences from the dataset's test split. Validation: 300 from its train split. Training: the other
1,620 from its train split. split.json lists the validation and test sentences we used, by their row in the CSV (0 is
the first row under the header).
"""
import collections
import csv
import json
import random
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SRC, ROWS = HERE / "fomc", HERE / "rows"
URL = "https://huggingface.co/datasets/gtfintechlab/fomc_communication/resolve/6b0283f55f0005a6d38d49f271d795c21fccc1a3"
STANCES = ["dovish", "hawkish", "neutral"]   # the dataset's labels 0, 1 and 2


def norm(text):
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def build():
    SRC.mkdir(exist_ok=True)
    for split in ("train", "test"):
        if not (SRC / f"{split}.csv").exists():
            print(f"downloading {split}.csv, once", flush=True)
            urllib.request.urlretrieve(f"{URL}/{split}.csv", SRC / f"{split}.csv")
    rows = []   # (split, row in the CSV, key, text, stance), the test split first
    for split in ("test", "train"):
        with open(SRC / f"{split}.csv", newline="", encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f)):
                if r["sentence"].strip():
                    rows.append((split, i, f"fomc-{split}-{i}", r["sentence"].strip(), STANCES[int(r["label"])]))
    labels = collections.defaultdict(set)
    for r in rows:
        labels[norm(r[3])].add(r[4])
    chosen = json.load(open(HERE / "split.json"))
    val, test = set(chosen["val"]), set(chosen["test"])
    out, seen = {"test": [], "train": [], "val": []}, set()
    for split, i, key, text, stance in rows:
        if len(labels[norm(text)]) > 1 or norm(text) in seen:
            continue
        seen.add(norm(text))
        if split == "test" and i not in test:
            continue
        name = "val" if split == "train" and i in val else split
        out[name].append({"key": key, "context": {"text": text}, "label": stance})
    rng = random.Random(7)
    ROWS.mkdir(exist_ok=True)
    for name, rs in out.items():
        rng.shuffle(rs)
        with open(ROWS / f"{name}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        print(f"rows/{name}.jsonl: {len(rs):,} sentences,", ", ".join(f"{n} {s}" for s, n in sorted(collections.Counter(r["label"] for r in rs).items())))


def load(split):
    if not (ROWS / f"{split}.jsonl").exists():
        build()
    return [json.loads(line) for line in open(ROWS / f"{split}.jsonl")]


if __name__ == "__main__":
    build()
