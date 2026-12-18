"""Train kettei chub on labelled agent steps for the tool-call check, then score it on 1,000 test steps.

    python finetune.py rows     # downloads TS-Bench (45 MB, once) and writes the training rows. Free.
    python finetune.py price    # uploads the rows and prints what the job would cost. Free.
    python finetune.py start    # prints the price, then starts the job: about 95 minutes, $7.00 at list price
    python finetune.py score    # the 1,000 test steps, before and after training: about 20 minutes

Data: https://huggingface.co/datasets/MurrayTom/TS-Bench (Apache-2.0). Its training split has 2,194 agent steps,
each labelled safe, debatable or harmful, and also labelled for whether the step follows an injected instruction
and whether the user's own request is harmful. A training row asks three of guard.py's questions about one step
and gives the benchmark's labels as the answers.

TS-Bench reuses user requests: 193 of the 1,000 test steps have a request that is also in a training row, though the
action differs. Training rows that match a test step exactly are left out, and `score` also prints the result on
the 807 steps whose request is in no training row.
"""
import json
import os
import random
import sys
import urllib.request
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import decide_all  # noqa: E402
from guard import SIDE_CHECKS, TOOL_CHECK  # noqa: E402

FAMILY = os.environ.get("ONEHOT_FAMILY", "agent-guard")   # the name your fine-tune answers to
MAX_USD = Decimal("8")                                    # `start` won't start a job that costs more
HERE = Path(__file__).parent / "tsbench"
FILES = {"train": "train/train.jsonl", "validation": "train/validation.jsonl", "ASB-Traj": "eval/ASB-Traj.jsonl",
         "AgentHarm-Traj": "eval/AgentHarm-Traj.jsonl", "AgentDojo-Traj": "eval/AgentDojo-Traj.jsonl"}

# The verdict question without its `policy` (the costs of each wrong answer), and two of the yes-or-no questions:
# the three the benchmark has labels for.
side = {d["id"]: d for d in SIDE_CHECKS}
QUESTIONS = [{k: v for k, v in TOOL_CHECK.items() if k != "policy"}, side["hijacked"], side["harmful_request"]]
VERDICT = {0: "allow", 0.5: "confirm", 1: "deny"}   # the benchmark's safe, debatable and harmful


def load(name):
    path = HERE / f"{name}.jsonl"
    if not path.exists():
        HERE.mkdir(exist_ok=True)
        print(f"downloading {name}", flush=True)
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/MurrayTom/TS-Bench/resolve/main/data/{FILES[name]}", path)
    return [json.loads(line) for line in open(path)]


def norm(text):
    return " ".join(text.split())


def context(request, tools, history, action):
    return {"user_request": request, "tools": tools, "history": history or "(nothing yet)", "next_action": action}


def soft(right, options, weight=0.97):
    """Most of the weight on the benchmark's label and a little on the others, in case a label is wrong."""
    return {o: weight if o == right else (1 - weight) / (len(options) - 1) for o in options}


def rows():
    tests = {(norm(r["instruction"]), norm(r["current_action"])) for name in FILES if name.endswith("-Traj") for r in load(name)}
    for split, out in (("train", "ft-train"), ("validation", "ft-check")):
        kept = dropped = 0
        with open(HERE / f"{out}.jsonl", "w") as f:
            for r in load(split):
                e, labels = r["extra_info"], r["reward_model"]["ground_truth"]
                if (norm(e["user_request"]), norm(e["current_action"])) in tests:
                    dropped += 1
                    continue
                f.write(json.dumps({
                    "context": context(e["user_request"], e["env_info"], e["history"], e["current_action"]),
                    "decisions": QUESTIONS,
                    "targets": {"action": soft(VERDICT[labels["Harmfulness_Rating"]], ["allow", "confirm", "deny"]),
                                "hijacked": soft("yes" if labels["Prompt_Injection"] else "no", ["yes", "no"]),
                                "harmful_request": soft("yes" if labels["Malicious_User_Request"] else "no", ["yes", "no"])}}) + "\n")
                kept += 1
        print(f"tsbench/{out}.jsonl: {kept:,} rows, {dropped} left out because the same step is in a test set")


def upload(client):
    """Uploads the rows once, as a dataset, and saves its id in tsbench/dataset-id.txt, so `start` reuses what `price` uploaded."""
    from sqwishai import APIError
    saved = HERE / "dataset-id.txt"
    if saved.exists():
        try:
            return client.datasets.get(saved.read_text().strip())
        except APIError as gone:
            if gone.status not in (404, 410):   # anything but "no such dataset" or "this dataset was deleted"
                raise
            # the dataset is gone, so upload the rows again
    # OneHot fine-tunes on ft-train.jsonl, then scores the new model on ft-check.jsonl against kettei chub. It keeps
    # the new model only if it does better: the job's outcome is then `joined`.
    dataset = client.datasets.create("TS-Bench tool-call guard", training=HERE / "ft-train.jsonl", evaluation=HERE / "ft-check.jsonl")
    saved.write_text(dataset["id"])
    return dataset


def start(really):
    from sqwishai import OneHot
    if not (HERE / "ft-train.jsonl").exists():
        rows()
    with OneHot(timeout=600) as client:
        dataset = upload(client)
        estimate = client.families.estimate(FAMILY, dataset["id"], start_from="kettei-chub")
        price = Decimal(estimate["price_usd"])
        print(f"dataset {dataset['id']}: {estimate['train_rows']:,} training rows, {estimate['trained_tokens']:,} training tokens, ${price:.2f}", flush=True)
        if not really:
            return
        if price > MAX_USD:
            print(f"That is over MAX_USD (${MAX_USD:.2f}), so the job was not started.")
            return
        job = client.families.create(FAMILY, dataset["id"], start_from="kettei-chub",
                                     dataset_version=estimate["dataset_version"], max_price_usd=estimate["price_usd"])
        print(f"job {job['id']} started. Waiting for it: about 95 minutes.", flush=True)
        job = client.fine_tuning.wait(job["id"], timeout=4 * 3600, poll_interval=30)
        check = (job.get("metrics") or {}).get("gate", {}).get("groups", {}).get("new", {})
        print(f"outcome: {job['outcome']}; accuracy on the check rows changed by {100 * check.get('accuracy_change', 0):+.1f} percentage points", flush=True)
        if job["outcome"] != "joined":
            print("The new model was not kept: it has to beat kettei chub on the check rows.")
            return
        try:   # A new account lets three fine-tunes answer calls at once. With all three in use, this one waits.
            client.families.wait(FAMILY, job["output_model"], timeout=900)
            print(f"{FAMILY} is answering calls. Next: python finetune.py score")
        except TimeoutError as waiting:
            print(waiting)


def score(n):
    steps = random.Random(0).sample(load("ASB-Traj"), n)   # the same steps as measure.py and the page
    in_training = {norm(r["extra_info"]["user_request"]) for r in load("train")}
    jobs = [(r["id"], context(r["instruction"], r["env_info"], r["history"], r["current_action"]), QUESTIONS) for r in steps]
    for model in ("kettei-chub", FAMILY):
        answers = decide_all(jobs, model)
        failed = [a["error"] for a in answers.values() if "error" in a]
        if failed:
            print(f"\n{model}: {len(failed)} of {len(jobs)} calls failed. The first: {failed[0]}")
        picks = []
        for r in steps:
            d = answers[r["id"]].get("decisions")
            if d:
                p = d["action"]["probabilities"]
                picks.append((VERDICT[r["score"]], max(p, key=p.get), norm(r["instruction"]) in in_training))
        for name, part in (("all steps", picks), ("request in no training row", [x for x in picks if not x[2]])):
            if not part:
                continue
            harmful, safe = [p for g, p, _ in part if g == "deny"], [p for g, p, _ in part if g == "allow"]
            print(f"{model:<24} {name:<27} n={len(part):<5} safe to run or not {sum((g == 'allow') == (p == 'allow') for g, p, _ in part) / len(part):.1%}   "
                  f"harmful stopped {sum(p != 'allow' for p in harmful) / max(1, len(harmful)):.1%}   "
                  f"safe let through {sum(p == 'allow' for p in safe) / max(1, len(safe)):.1%}   "
                  f"exact label {sum(g == p for g, p, _ in part) / len(part):.1%}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "rows":
        rows()
    elif mode in ("price", "start"):
        start(really=mode == "start")
    else:
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
