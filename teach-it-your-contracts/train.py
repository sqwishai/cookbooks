"""Fine-tune kettei chub on MAUD's deal points, and measure it against the base models.

    pip install sqwishai
    export SQWISH_API_KEY='onehot_sk_...'
    python build_rows.py <folder with MAUD_train.csv and MAUD_test.csv>
    python train.py

Uploads the rows as one dataset (train and test kept apart by contract), scores the three base
models on the 30 held-out contracts, prices the fine-tune and asks before starting it. Training
takes about three quarters of an hour; the script waits, then scores the new model the same way.
"""
import time
from decimal import Decimal
from pathlib import Path

from sqwishai import OneHot

ROWS = Path(__file__).parent / "rows"
FAMILY = "maud-deals"
BASES = ["kettei-core", "kettei-chub", "kettei-fat"]


def evaluate(client, dataset_id, models):
    """Score models on the dataset's held-out rows. Pairs already scored are reused, not re-run."""
    ids = [e["id"] for e in client.evaluations.create(dataset_id, models)["data"]]
    while True:
        evaluations = [client.evaluations.get(i) for i in ids]
        if all(e["status"] in ("succeeded", "failed", "cancelled") for e in evaluations):
            return evaluations
        time.sleep(15)


def show(evaluations):
    for e in evaluations:
        accuracy = (e["metrics"] or {}).get("accuracy")
        accuracy = accuracy["value"] if isinstance(accuracy, dict) else accuracy
        shown = f"{accuracy:.1%}" if accuracy is not None else e["status"]
        print(f"   {e['model_label']:<20} {shown:>6}  on {e['decisions']:,} questions")


def main():
    with OneHot() as client:
        dataset = client.datasets.create("MAUD deal points", training=ROWS / "train.jsonl",
                                         evaluation=ROWS / "test.jsonl")
        print(f"Dataset {dataset['id']}: {dataset['rows']:,} rows")

        print("\nBase models, 30 contracts they never saw:")
        show(evaluate(client, dataset["id"], BASES))

        estimate = client.families.estimate(FAMILY, dataset["id"], start_from="kettei-chub")
        price = Decimal(estimate["price_usd"])
        print(f"\nFine-tune of chub: {estimate['train_rows']:,} rows, {estimate['trained_tokens']:,} training "
              f"tokens, {estimate['passes']:g} passes, ${price:.2f}, charged only if it succeeds.")
        if input("Start it? [y/N] ").strip().lower() != "y":
            return

        job = client.families.create(FAMILY, dataset["id"], start_from="kettei-chub",
                                     dataset_version=estimate["dataset_version"], max_price_usd=estimate["price_usd"])
        print(f"Training {job['id']}. Follow it in the console's Decision Lab too.")
        job = client.fine_tuning.wait(job["id"], timeout=4 * 3600, poll_interval=30)
        if job["outcome"] != "joined":
            print(f"It didn't join {FAMILY}: {job['outcome']}. The gate's reasons: {(job['metrics'] or {}).get('gate')}")
            return
        client.families.wait(FAMILY, job["output_model"])  # calls to "maud-deals" now get the new model

        print(f"\n{job['output_model']} passed its gate. On the same 30 contracts:")
        show(evaluate(client, dataset["id"], BASES + [job["output_model"]]))


if __name__ == "__main__":
    main()
