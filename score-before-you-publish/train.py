"""Fine-tune kettei chub on headline tests, then score it on the tests from 2015.

    python build_pairs.py <folder with the Upworthy CSV files>
    python train.py

Uploads the pairs (the gate's rows kept apart), prices the fine-tune and asks before starting it: $2.50, the
minimum for a job, charged only if it succeeds. Then it asks the base models and the new one the 1,000 pairs
from 2015 and prints how often each picked the winner.
"""
import json
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import decide_all  # noqa: E402
from sqwishai import OneHot  # noqa: E402

ROWS = Path(__file__).parent / "rows"
FAMILY = "headlines"


def score(models):
    tests = [json.loads(l) for l in open(ROWS / "test.jsonl")]
    for model in models:
        answers = decide_all([(i, t["context"], t["decisions"]) for i, t in enumerate(tests)], model)
        right = sum(answers[i].get("decisions", {}).get("winner", {}).get("top") == max(t["targets"]["winner"], key=t["targets"]["winner"].get)
                    for i, t in enumerate(tests))
        print(f"   {model:<16} picked the winner of {right / len(tests):.1%} of {len(tests)} pairs")


def main():
    with OneHot() as client:
        dataset = client.datasets.create("Headline tests", training=ROWS / "train.jsonl", evaluation=ROWS / "gate.jsonl")
        estimate = client.families.estimate(FAMILY, dataset["id"], start_from="kettei-chub")
        print(f"Dataset {dataset['id']}: {estimate['train_rows']:,} training pairs, {estimate['trained_tokens']:,} training tokens, "
              f"${Decimal(estimate['price_usd']):.2f}, charged only if it succeeds.")
        if input("Start the fine-tune? [y/N] ").strip().lower() != "y":
            return
        job = client.families.create(FAMILY, dataset["id"], start_from="kettei-chub",
                                     dataset_version=estimate["dataset_version"], max_price_usd=estimate["price_usd"])
        job = client.fine_tuning.wait(job["id"], timeout=2 * 3600, poll_interval=20)
        if job["outcome"] != "joined":
            print(f"It didn't join {FAMILY}: {job['outcome']}. The gate's reasons: {(job['metrics'] or {}).get('gate')}")
            return
        client.families.wait(FAMILY, job["output_model"])
    print("\nOn the tests from 2015:")
    score(["kettei-chub", "kettei-fat", FAMILY])


if __name__ == "__main__":
    main()
