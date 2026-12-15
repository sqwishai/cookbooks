"""Train kettei chub on 1,620 labelled Fed sentences with the STANCE wording, then score it on the 486 test sentences.

    python finetune.py price             # writes the training rows, uploads them and prints the job's price. Free.
    python finetune.py start             # prints the price, then starts the job: about 15 minutes, $2.50 at list price
    python finetune.py score             # the 486 test sentences on the fine-tune: about 5 minutes
    python finetune.py score calibrate   # also fits one weight per stance on the 300 validation sentences

A training row is one sentence, with STANCE and its stance as the answer. The job checks the new model on the 300
validation sentences and keeps it only if it beats untrained kettei chub there.
"""
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import HERE, load  # noqa: E402
from fed import STANCE  # noqa: E402
from measure import measure  # noqa: E402

FAMILY = os.environ.get("ONEHOT_FAMILY", "fed-stance")   # the name the fine-tune answers to
MAX_USD = Decimal("8")                                   # `start` won't start a job that costs more
TARGET = 0.8                                             # the weight on each training sentence's labelled stance


def row(r):
    # 0.8 on the sentence's stance and 0.1 on each of the others. The labels are often debatable, and with 0.97 the
    # model learned to be too sure: more answers right, but a worse log loss, so the job's check refused to keep it.
    return {"context": r["context"], "decisions": [STANCE],
            "targets": {"stance": {s: TARGET if s == r["label"] else (1 - TARGET) / 2 for s in STANCE["outcomes"]}}}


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
    dataset = client.datasets.create("FOMC sentence stance", training=HERE / "rows" / "ft-train.jsonl",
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
        print(f"job {job['id']} started. Waiting for it.", flush=True)
        job = client.fine_tuning.wait(job["id"], timeout=4 * 3600, poll_interval=30)
        print(f"outcome: {job['outcome']}")
        if job["outcome"] != "joined":
            print("The new model was not kept: it has to beat kettei chub on the validation sentences.")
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
        measure(f"stance, {FAMILY}", STANCE, FAMILY, load("test"), calibrate=len(sys.argv) > 2 and sys.argv[2] == "calibrate")
