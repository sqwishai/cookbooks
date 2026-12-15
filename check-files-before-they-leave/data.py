"""TorchSight's files, as rows: the 1,000 test files of its benchmark, and training and validation rows from its
training set. Both are Apache-2.0: https://huggingface.co/datasets/torchsight/cybersecurity-classification-benchmark
and https://huggingface.co/datasets/torchsight/beam-training-data.

    python data.py     # downloads 91 MB once into torchsight/, writes rows/{train,val,test}.jsonl

A test row is one file and its label. A training row comes from a training file with a single label, and never from
one that shares more than half its 8-word runs with a test file.
"""
import collections
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
SRC, ROWS = HERE / "torchsight", HERE / "rows"
BENCH = "https://huggingface.co/datasets/torchsight/cybersecurity-classification-benchmark/resolve/main/"
TRAIN = "https://huggingface.co/datasets/torchsight/beam-training-data/resolve/main/processed/combined_train_balanced.jsonl"
KINDS = ["credentials", "pii", "financial", "medical", "confidential", "malicious", "safe"]
MAX_CHARS = 2500


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)


def download():
    fetch(BENCH + "ground-truth.json", SRC / "ground-truth.json")
    files = [i["file"] for i in json.load(open(SRC / "ground-truth.json"))]
    print(f"downloading {len(files):,} test files and the 87 MB training set, once", flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda f: fetch(BENCH + f, SRC / "eval1000" / f), files))
    fetch(TRAIN, SRC / "train_balanced.jsonl")


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def runs(t, n=8):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def context(text):
    return {"file": text[:MAX_CHARS]}


def build():
    download()
    gt = json.load(open(SRC / "ground-truth.json"))
    test = [{"key": f"t{i['id']}", "context": context(open(SRC / "eval1000" / i["file"], errors="replace").read()),
             "label": i["category"]} for i in gt]
    test_runs = set().union(*(runs(r["context"]["file"]) for r in test))
    test_norm = {norm(r["context"]["file"]) for r in test}
    pool = collections.defaultdict(list)
    for line in open(SRC / "train_balanced.jsonl"):
        r = json.loads(line)
        kinds = {f["category"] for f in r["findings"]}
        if len(kinds) != 1 or not r["text"].strip():
            continue
        r_runs = runs(r["text"][:MAX_CHARS])
        if norm(r["text"]) in test_norm or len(r_runs & test_runs) / max(1, len(r_runs)) > 0.5:
            continue
        pool[kinds.pop()].append(r)
    rng = random.Random(0)
    train, val = [], []
    for kind in KINDS:
        by_source = collections.defaultdict(list)
        for r in pool[kind]:
            by_source[r["source"]].append(r)
        for s in by_source.values():
            rng.shuffle(s)
        picked, sources = [], list(by_source.values())   # 400 a kind, taken from each source in turn
        while len(picked) < 400 and any(sources):
            for s in sources:
                if s and len(picked) < 400:
                    picked.append(s.pop())
        for i, r in enumerate(picked):
            (val if i % 8 == 0 else train).append({"key": r["id"], "context": context(r["text"]), "label": kind})
    rng.shuffle(train)
    rng.shuffle(val)
    ROWS.mkdir(exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        with open(ROWS / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
        print(f"rows/{name}.jsonl: {len(part):,} rows")


def build_real():
    """rows/real.jsonl: the benchmark's 500 real held-out files (eval-500-external), each with its kind and, for 320
    of them, a second kind its scorer also accepts. `near` marks the 8 that share more than half their 8-word
    sequences with a training file."""
    fetch(BENCH + "eval-500-external/ground-truth.json", SRC / "ground-truth-500.json")
    train_runs = set().union(*(runs(r["context"]["file"]) for r in load("train")))
    with open(ROWS / "real.jsonl", "w") as f:
        for i in json.load(open(SRC / "ground-truth-500.json")):
            r_runs = runs(i["text"][:MAX_CHARS])
            f.write(json.dumps({"key": f"e{i['id']}", "context": context(i["text"]), "label": i["category"],
                                "alt": i.get("alt_category"), "source": i["source"],
                                "near": len(r_runs & train_runs) / max(1, len(r_runs)) > 0.5}) + "\n")
    print("rows/real.jsonl: 500 rows")


def load(split):
    if split == "real" and not (ROWS / "real.jsonl").exists():
        build_real()
    elif not (ROWS / f"{split}.jsonl").exists():
        build()
    return [json.loads(line) for line in open(ROWS / f"{split}.jsonl")]


if __name__ == "__main__":
    build()
