"""Train kettei chub on labelled search-and-product pairs with the DESCRIBED wording, then score it on the 80 test
searches.

    python finetune.py price [pairs]    # writes the training rows, uploads them, prints the price. Free.
    python finetune.py start [pairs]    # prints the price, then starts the job: about an hour for 7,000 pairs
    python finetune.py score [pairs] [n] # the 1,279 test products on the fine-tune, or the first n searches: about 12 minutes

`pairs` is how many training pairs to use, 7,000 by default ($3.58 at list price). 2,603 fine-tunes on the smaller set,
for the $2.50 minimum. Each has its own family, so you can fine-tune both.
"""
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import HERE, load  # noqa: E402
from measure import first_searches, report, scores_from  # noqa: E402
from rerank import DESCRIBED  # noqa: E402

MAX_USD = Decimal("8")   # `start` won't start a job that costs more


def family(pairs):
    return os.environ.get("ONEHOT_FAMILY", f"rerank-{pairs}")   # the name the fine-tune answers to


def row(r):
    # Most of the weight on the annotators' label and a little on the others, in case a label is wrong.
    return {"context": r["context"], "decisions": [DESCRIBED],
            "targets": {"match": {o: 0.97 if o == r["label"] else 0.01 for o in DESCRIBED["outcomes"]}}}


def upload(client, pairs):
    """Uploads the rows once, as a dataset, and saves its id in rows/dataset-id-<pairs>.txt, so `start` reuses it."""
    from sqwishai import APIError
    saved = HERE / "rows" / f"dataset-id-{pairs}.txt"
    if saved.exists():
        try:
            return client.datasets.get(saved.read_text().strip())
        except APIError as gone:
            if gone.status not in (404, 410):
                raise
    for name, rows in ((f"ft-train-{pairs}", load("train-more")[:pairs]), ("ft-val", load("val"))):
        with open(HERE / "rows" / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(row(r)) + "\n")
    dataset = client.datasets.create(f"ESCI rerank, {pairs} pairs", training=HERE / "rows" / f"ft-train-{pairs}.jsonl",
                                     evaluation=HERE / "rows" / "ft-val.jsonl")
    saved.write_text(dataset["id"])
    return dataset


def start(pairs, really):
    from sqwishai import OneHot
    with OneHot(timeout=600) as client:
        dataset = upload(client, pairs)
        estimate = client.families.estimate(family(pairs), dataset["id"], start_from="kettei-chub")
        price = Decimal(estimate["price_usd"])
        print(f"dataset {dataset['id']}: {estimate['train_rows']:,} training rows, {estimate['trained_tokens']:,} training tokens, ${price:.2f}")
        if not really:
            return
        if price > MAX_USD:
            print(f"That is over MAX_USD (${MAX_USD:.2f}), so the job was not started.")
            return
        job = client.families.create(family(pairs), dataset["id"], start_from="kettei-chub",
                                     dataset_version=estimate["dataset_version"], max_price_usd=estimate["price_usd"])
        print(f"job {job['id']} started. Waiting for it: about an hour.", flush=True)
        job = client.fine_tuning.wait(job["id"], timeout=4 * 3600, poll_interval=30)
        print(f"outcome: {job['outcome']}")
        if job["outcome"] != "joined":
            print("The new model was not kept: it has to beat kettei chub on the validation pairs.")
            return
        try:   # A new account lets three fine-tunes answer calls at once. With all three in use, this one waits.
            client.families.wait(family(pairs), job["output_model"], timeout=900)
            print(f"{family(pairs)} is answering calls. Next: python finetune.py score {pairs}")
        except TimeoutError as waiting:
            print(waiting)


if __name__ == "__main__":
    mode, pairs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 7000
    if mode in ("price", "start"):
        start(pairs, really=mode == "start")
    else:
        rows = first_searches(load("test"), int(sys.argv[3]) if len(sys.argv) > 3 else 80)
        report(f"described, {family(pairs)}", rows, scores_from(rows, DESCRIBED, family(pairs)))
