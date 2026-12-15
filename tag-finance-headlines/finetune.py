"""Train kettei chub on MultiFin's 1,345 English training headlines with the TOPIC wording, then score it on the 508
test headlines.

    python finetune.py price            # writes the training rows, uploads them and prints the job's price. Free.
    python finetune.py start            # prints the price, then starts the job: about 15 minutes, $2.50 at list price
    python finetune.py score            # the 508 test headlines on the fine-tune: about 5 minutes
    python finetune.py score calibrate  # also fits a weight per topic on the 381 validation headlines: about 8 minutes

A training row is one headline, with TOPIC and its topic as the answer. The job checks the new model on the 381
validation headlines and keeps it only if it beats untrained kettei chub there.
"""
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import HERE, load  # noqa: E402
from headlines import TOPIC  # noqa: E402
from measure import run  # noqa: E402

FAMILY = os.environ.get("ONEHOT_FAMILY", "headline-topics")   # the name the fine-tune answers to
MAX_USD = Decimal("8")                                        # `start` won't start a job that costs more


def row(r):
    # Most of the weight on the headline's topic and a little on the others, in case a label is wrong.
    return {"context": r["context"], "decisions": [TOPIC],
            "targets": {"topic": {t: 0.97 if t == r["label"] else 0.03 / 5 for t in TOPIC["outcomes"]}}}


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
    dataset = client.datasets.create("MultiFin headline topics", training=HERE / "rows" / "ft-train.jsonl",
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
            print("The new model was not kept: it has to beat kettei chub on the validation headlines.")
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
        run(f"topic, {FAMILY}", TOPIC, FAMILY, calibrate=sys.argv[2:3] == ["calibrate"])
