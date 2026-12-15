"""Decide what an agent can drop from its context, on HotpotQA.

    python compaction.py              # 150 questions, about 5 minutes
    python compaction.py 10           # 10 questions, to try it
    python compaction.py baselines    # only the comparisons below, no SQWISH_API_KEY needed

Data: https://huggingface.co/datasets/hotpotqa/hotpot_qa (config "distractor", split "validation", CC BY-SA 4.0),
fetched as it runs. Each question comes with ten passages; two hold what the answer needs. One request per
question asks, for every passage, whether it is needed. The table counts what was kept and what was dropped.

Two comparisons run after kettei on the same questions. Keyword search (BM25, written out below, no library) keeps
the three passages that best match the question. With OPENROUTER_API_KEY set, Claude Haiku 5.5 and GPT-6 Luna are
asked which passages are needed, with the same definition kettei gets, and reply with passage ids; their cost is what
OpenRouter charged.
"""
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import decide_all, hf_rows, llm_all, save  # noqa: E402

MODELS = ["kettei-core", "kettei-chub", "kettei-fat"]
CUTOFFS = [0.5, 0.3, 0.1]
NEEDED = "It holds a fact the answer depends on, directly or as a step to it."
LLMS = ["anthropic/claude-haiku-5.5", "openai/gpt-6-luna"]


def job(row):
    titles, sentences = row["context"]["title"], row["context"]["sentences"]
    passages = {f"p{i + 1}": f"{t}: {''.join(s)}" for i, (t, s) in enumerate(zip(titles, sentences))}
    decisions = [{"id": f"keep_p{i + 1}", "kind": "binary",
                  "question": f"Is paragraph p{i + 1} needed to answer the question?",
                  "outcomes": {"yes": NEEDED,
                               "no": "The answer doesn't depend on anything in it."}} for i in range(len(titles))]
    needed = sorted({f"keep_p{titles.index(t) + 1}" for t in row["supporting_facts"]["title"]})
    return {"question": row["question"], "paragraphs": passages}, decisions, needed


def main(n):
    rows = hf_rows("hotpotqa/hotpot_qa", "validation", n, config="distractor")
    jobs = {r["id"]: job(r) for r in rows}
    out = {r["id"]: {"key": r["id"], "needed": jobs[r["id"]][2]} for r in rows}
    for model in MODELS:
        for key, answer in decide_all([(k, c, d) for k, (c, d, _) in jobs.items()], model).items():
            if "decisions" in answer:
                out[key][model] = {d: v["probabilities"]["yes"] for d, v in answer["decisions"].items()}
        print(model, "done", flush=True)
    save(Path(__file__).parent / "results.jsonl", out.values())

    print(f"\n{'model':<14}{'cut-off':>8}{'needed kept':>13}{'nothing lost':>14}{'dropped':>9}")
    for m in MODELS:
        rs = [r for r in out.values() if m in r]
        for c in CUTOFFS:
            kept = sum(sum(r[m][g] >= c for g in r["needed"]) for r in rs) / sum(len(r["needed"]) for r in rs)
            whole = sum(all(r[m][g] >= c for g in r["needed"]) for r in rs) / len(rs)
            dropped = sum(sum(p < c for p in r[m].values()) for r in rs) / sum(len(r[m]) for r in rs)
            print(f"{m:<14}{c:>8}{kept:>13.0%}{whole:>14.0%}{dropped:>9.0%}")
    print("needed kept: share of needed passages kept. nothing lost: questions where no needed passage was dropped.")
    baselines(n, rows, jobs)


# ---- the comparisons: keyword search and two LLMs, each keeping some passages and dropping the rest

STOP = set("the a an of in on at to for and or is was were be by with as from that this which who what when where "
           "how did does do are it its his her their they he she has have had not but than then into also".split())


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def bm25(question, passages, k1=1.5, b=0.75):
    """Okapi BM25: how well each passage matches the question's words, rarer words counting for more."""
    docs = [words(p) for p in passages]
    avg = sum(map(len, docs)) / len(docs)
    df = Counter(w for d in docs for w in set(d))
    scores = []
    for d in docs:
        tf, s = Counter(d), 0.0
        for w in set(words(question)):
            if w in tf:
                idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scores.append(s)
    return scores


def llm_prompt(question, passages):
    listed = "\n\n".join(f"p{i + 1}: {p}" for i, p in enumerate(passages))
    return (f"An agent has to answer this question:\n{question}\n\nIts context holds these passages:\n\n{listed}\n\n"
            f"Which passages are needed to answer the question? A passage is needed if {NEEDED[0].lower() + NEEDED[1:-1]}. "
            f"Every other passage will be deleted.\n\n"
            f"Reply with the ids of the needed passages, separated by commas, such as: p2, p7. Nothing else.")


def baselines(n, rows=None, jobs=None):
    rows = rows or hf_rows("hotpotqa/hotpot_qa", "validation", n, config="distractor")
    jobs = jobs or {r["id"]: job(r) for r in rows}
    qs = {k: (c["question"], list(c["paragraphs"].values()), d) for k, (c, _, d) in jobs.items()}
    kept = {"BM25, best 3 passages": {}}
    for k, (q, ps, _) in qs.items():
        s = bm25(q, ps)
        kept["BM25, best 3 passages"][k] = {f"keep_p{i + 1}" for i in sorted(range(len(ps)), key=lambda i: -s[i])[:3]}
    cost = {}
    for model in LLMS:
        replies = llm_all([(k, llm_prompt(q, ps)) for k, (q, ps, _) in qs.items()], model)
        if not replies:
            break
        kept[model] = {k: {f"keep_p{m}" for m in re.findall(r"\bp(\d+)\b", reply.lower()) if 1 <= int(m) <= len(qs[k][1])}
                       for k, (reply, _) in replies.items()}
        cost[model] = sum(c for _, c in replies.values()) / len(replies) * 1000

    print(f"\n{'compared with':<28}{'needed kept':>13}{'nothing lost':>14}{'dropped':>9}{'$ per 1,000':>13}")
    for name, picks in kept.items():
        need = sum(len(d) for _, _, d in qs.values())
        held = sum(len(picks[k] & set(d)) for k, (_, _, d) in qs.items()) / need
        whole = sum(set(d) <= picks[k] for k, (_, _, d) in qs.items()) / len(qs)
        dropped = sum(len(ps) - len(picks[k]) for k, (_, ps, _) in qs.items()) / sum(len(ps) for _, ps, _ in qs.values())
        price = f"${cost[name]:.3f}" if name in cost else "free"
        print(f"{name:<28}{held:>13.1%}{whole:>14.1%}{dropped:>9.1%}{price:>13}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "baselines":
        baselines(int(sys.argv[2]) if len(sys.argv) > 2 else 150)
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
