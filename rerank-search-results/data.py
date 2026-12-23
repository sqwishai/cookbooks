"""Amazon's Shopping Queries Dataset (ESCI), Apache-2.0, as rows: a shopper's search and one product, labelled Exact,
Substitute, Complement or Irrelevant by human annotators. From https://huggingface.co/datasets/tasksource/esci, a copy
of https://github.com/amazon-science/esci-data.

    pip install pandas pyarrow
    python data.py     # downloads 276 MB once into esci/, writes rows/{train,val,test}.jsonl

US searches from the dataset's harder "small version". Test: 80 searches from its test split, up to 20 products
each. Validation: 25 searches from its train split, up to 12 products each. Training: 2,603 pairs from other searches
of the train split, up to 8 products each. No training or validation search is also a test search.
"""
import json
import random
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SRC, ROWS = HERE / "esci", HERE / "rows"
BASE = "https://huggingface.co/datasets/tasksource/esci/resolve/main/data/"
SHARDS = {"test": "test-00000-of-00004-d48474212b95f33b.parquet", "train": "train-00000-of-00011-2d36455632bef8a2.parquet"}
LABELS = {"Exact": "exact", "Substitute": "substitute", "Complement": "complement", "Irrelevant": "irrelevant"}
COLS = ["query_id", "query", "product_id", "product_locale", "esci_label", "small_version", "product_title",
        "product_bullet_point", "product_brand"]


def context(r):
    c = {"search": r.query, "product": r.product_title}
    if isinstance(r.product_brand, str) and r.product_brand.strip():
        c["brand"] = r.product_brand.strip()
    if isinstance(r.product_bullet_point, str) and r.product_bullet_point.strip():
        c["details"] = r.product_bullet_point.strip()[:500]
    return c


def pairs(d, searches, per_search, rng, once=True):
    out = []
    for q in searches:
        g = d[d.query_id == q]
        g = g.sample(n=min(per_search, len(g)), random_state=rng.randint(0, 10**6))
        out += [{"key": f"{r.query_id}:{r.product_id}", "query": int(r.query_id), "context": context(r),
                 "label": LABELS[r.esci_label]} for r in g.itertuples()]
    if not once:   # the training rows we fine-tuned on kept the shard's one repeated row
        return out
    keys = set()   # the shard repeats some search-and-product rows: keep the first of each
    return [r for r in out if not (r["key"] in keys or keys.add(r["key"]))]


def usable(d):
    """US rows of the small version with a title, and the searches with 10 or more products, at least one of them exact
    and one not."""
    d = d[(d.product_locale == "us") & (d.small_version == 1) & (d.product_title.str.len() > 0)]
    size = d.groupby("query_id").size()
    mixed = d.groupby("query_id").esci_label.agg(lambda s: ("Exact" in set(s)) and len(set(s) - {"Exact"}) > 0)
    return d, size, sorted(q for q in size[size >= 10].index if mixed[q])


def build():
    import pandas as pd
    SRC.mkdir(exist_ok=True)
    for name, file in SHARDS.items():
        if not (SRC / f"{name}.parquet").exists():
            print(f"downloading the {name} shard, once", flush=True)
            urllib.request.urlretrieve(BASE + file, SRC / f"{name}.parquet")
    rng = random.Random(0)
    te, _, ok = usable(pd.read_parquet(SRC / "test.parquet", columns=COLS))
    out = {"test": pairs(te, rng.sample(ok, 80), 20, rng)}
    tr = pd.read_parquet(SRC / "train.parquet", columns=COLS)
    tr = tr[(tr.product_locale == "us") & (tr.small_version == 1) & (tr.product_title.str.len() > 0)]
    tr = tr[~tr["query"].str.lower().isin({q.lower() for q in te["query"].unique()})]
    tr, size, ok = usable(tr)
    val_searches = rng.sample(ok, 25)
    out["val"] = pairs(tr, val_searches, 12, rng)
    rest = sorted(set(size[size >= 3].index) - set(val_searches))
    rng.shuffle(rest)
    out["train"] = []
    for q in rest:
        out["train"] += pairs(tr, [q], 8, rng, once=False)
        if len(out["train"]) >= 2600:
            break
    ROWS.mkdir(exist_ok=True)
    for name in ("train", "val", "test"):
        with open(ROWS / f"{name}.jsonl", "w") as f:
            for r in out[name]:
                f.write(json.dumps(r) + "\n")
        print(f"rows/{name}.jsonl: {len(out[name]):,} pairs, {len({r['query'] for r in out[name]})} searches")


def build_more(target=10000):
    """rows/train-more.jsonl: the 2,603 training pairs, then pairs from more searches of the train shard, until there are
    10,000 or just over.
    The fine-tune uses the first 7,000. No validation or test search is among them."""
    import pandas as pd
    train = load("train")
    rng = random.Random(7)
    te = pd.read_parquet(SRC / "test.parquet", columns=["query"])
    tr = pd.read_parquet(SRC / "train.parquet", columns=COLS)
    tr = tr[(tr.product_locale == "us") & (tr.small_version == 1) & (tr.product_title.str.len() > 0)]
    tr = tr[~tr["query"].str.lower().isin({q.lower() for q in te["query"].unique()})]
    size = tr.groupby("query_id").size()
    taken = {r["query"] for r in load("val")} | {r["query"] for r in train}
    rest = sorted(set(size[size >= 3].index) - taken)
    rng.shuffle(rest)
    for q in rest:
        train += pairs(tr, [q], 8, rng, once=False)
        if len(train) >= target:
            break
    with open(ROWS / "train-more.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    print(f"rows/train-more.jsonl: {len(train):,} pairs, {len({r['query'] for r in train})} searches")


def load(split):
    if split == "train-more" and not (ROWS / "train-more.jsonl").exists():
        build_more()
    elif not (ROWS / f"{split}.jsonl").exists():
        build()
    return [json.loads(line) for line in open(ROWS / f"{split}.jsonl")]


if __name__ == "__main__":
    build()
