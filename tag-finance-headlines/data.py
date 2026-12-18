"""Headlines from an accounting and consulting firm's websites, with their main topic, as rows. From MultiFin
(Jørgensen et al., 2023, CC BY-NC 4.0), on Hugging Face as awinml/MultiFin: config all_languages_highlevel, English
rows only, in MultiFin's own train, validation and test splits.

    pip install pyarrow
    python data.py     # downloads 0.6 MB once into multifin/, writes rows/{train,val,test}.jsonl

Six topics. A headline that has two topics is left out. A headline that is in more than one split is kept in the first
of test, validation and train, so no test headline is a training row. 1,345 training rows, 381 validation rows, 508 test
rows.
"""
import collections
import json
import random
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SRC, ROWS = HERE / "multifin", HERE / "rows"
REV = "d44a842791acb83a104440a5662b787537ff980b"
URL = f"https://huggingface.co/datasets/awinml/MultiFin/resolve/{REV}/all_languages_highlevel/{{}}-00000-of-00001.parquet"
TOPICS = ["Finance", "Technology", "Tax & Accounting", "Business & Management", "Government & Controls", "Industry"]
TOPIC_ID = {t: re.sub(r"[^a-z]+", "_", t.lower()).strip("_") for t in TOPICS}   # "Tax & Accounting" -> "tax_accounting"


def norm(text):
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def clean(rows):
    """rows: (split, key, text, label). Drop texts with two labels; keep each text once, in the first split listed."""
    labels = collections.defaultdict(set)
    for _, _, text, label in rows:
        labels[norm(text)].add(label)
    seen, out = set(), []
    for r in rows:
        k = norm(r[2])
        if len(labels[k]) == 1 and k not in seen:
            seen.add(k)
            out.append(r)
    return out


def build():
    import pyarrow.parquet as pq
    SRC.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        if not (SRC / f"{split}.parquet").exists():
            print(f"downloading MultiFin's {split} split, once", flush=True)
            urllib.request.urlretrieve(URL.format(split), SRC / f"{split}.parquet")
    # Test first, so a headline that is also in train stays in test.
    rows = []
    for split, name in (("test", "test"), ("validation", "val"), ("train", "train")):
        for r in pq.read_table(SRC / f"{split}.parquet").to_pylist():
            if r["lang"] == "English" and r["text"].strip():
                rows.append((name, f"mf-{r['id']}", r["text"].strip(), TOPIC_ID[r["label"]]))
    out = collections.defaultdict(list)
    for name, key, text, label in clean(rows):
        out[name].append({"key": key, "context": {"text": text}, "label": label})
    rng = random.Random(7)
    ROWS.mkdir(exist_ok=True)
    for name in ("test", "val", "train"):
        rng.shuffle(out[name])
        with open(ROWS / f"{name}.jsonl", "w") as f:
            for r in out[name]:
                f.write(json.dumps(r) + "\n")
        print(f"rows/{name}.jsonl: {len(out[name]):,} headlines", dict(collections.Counter(r["label"] for r in out[name])))


def load(split):
    if not (ROWS / f"{split}.jsonl").exists():
        build()
    return [json.loads(line) for line in open(ROWS / f"{split}.jsonl")]


if __name__ == "__main__":
    build()
