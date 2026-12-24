"""Train kettei chub on labelled files with the CHECK prompt, then score it on the 1,000 test files.

    python finetune.py price    # writes the training rows, uploads them and prints the job's price. Free.
    python finetune.py start    # prints the price, then starts the job: about 30 minutes, $3.89 at list price
    python finetune.py score    # the 1,000 test files on the fine-tune: about 10 minutes
    python finetune.py score 1000 test 0.03   # the same with the cut-off we chose on the validation files
    python finetune.py score 500 real         # the 500 real files

A training row is one file from TorchSight's training set with CHECK and the file's kind as the answer. The job checks
the new model on the 350 validation files and keeps it only if it beats kettei chub there.
"""
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check import CHECK  # noqa: E402
from data import HERE, load  # noqa: E402
from measure import report, score  # noqa: E402

FAMILY = os.environ.get("ONEHOT_FAMILY", "file-check")   # the name the fine-tune answers to
MAX_USD = Decimal("8")                                   # `start` won't start a job that costs more


def row(r):
    # Most of the weight on the file's kind and a little on the others, in case a label is wrong.
    targets = {k: 0.97 if k == r["label"] else 0.005 for k in CHECK["outcomes"]}
    return {"context": r["context"], "decisions": [CHECK], "targets": {"kind": targets}}


def upload(client):
    """Uploads the rows once, as a dataset, and saves its id in rows/dataset-id.txt, so `start` reuses it."""
    from sqwishai import APIError
    saved = HERE / "rows" / "dataset-id.txt"
    if saved.exists():
        try:
            return client.datasets.get(saved.read_text().strip())
        except APIError as gone:
            if gone.status not in (404, 410):
                raise
    for split in ("train", "val"):
        with open(HERE / "rows" / f"ft-{split}.jsonl", "w") as f:
            for r in load(split):
                f.write(json.dumps(row(r)) + "\n")
    dataset = client.datasets.create("TorchSight file check", training=HERE / "rows" / "ft-train.jsonl",
                                     evaluation=HERE / "rows" / "ft-val.jsonl")
    saved.write_text(dataset["id"])
    return dataset


def start(really):
    from sqwishai import OneHot
    with OneHot(timeout=600) as client:
        dataset = upload(client)
        estimate = client.families.estimate(FAMILY, dataset["id"], start_from="kettei-chub")
        price = Decimal(estimate["price_usd"])
        print(f"dataset {dataset['id']}: {estimate['train_rows']:,} training rows, {estimate['trained_tokens']:,} training tokens, ${price:.2f}")
        if not really:
            return
        if price > MAX_USD:
            print(f"That is over MAX_USD (${MAX_USD:.2f}), so the job was not started.")
            return
        job = client.families.create(FAMILY, dataset["id"], start_from="kettei-chub",
                                     dataset_version=estimate["dataset_version"], max_price_usd=estimate["price_usd"])
        print(f"job {job['id']} started. Waiting for it: about 30 minutes.", flush=True)
        job = client.fine_tuning.wait(job["id"], timeout=4 * 3600, poll_interval=30)
        print(f"outcome: {job['outcome']}")
        if job["outcome"] != "joined":
            print("The new model was not kept: it has to beat kettei chub on the validation files.")
            return
        try:   # A new account lets three fine-tunes answer calls at once. With all three in use, this one waits.
            client.families.wait(FAMILY, job["output_model"], timeout=900)
            print(f"{FAMILY} is answering calls. Next: python finetune.py score")
        except TimeoutError as waiting:
            print(waiting)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("price", "start"):
        start(really=mode == "start")
    else:
        split = sys.argv[3] if len(sys.argv) > 3 else "test"
        cutoff = float(sys.argv[4]) if len(sys.argv) > 4 else None
        rows = load(split)[: int(sys.argv[2]) if len(sys.argv) > 2 else 1000]
        report(f"check, {FAMILY}, cut-off {cutoff}", rows, score(rows, CHECK, FAMILY, cutoff))
