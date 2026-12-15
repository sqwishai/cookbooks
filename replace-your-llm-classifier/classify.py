"""Sort bank customers' messages into 77 kinds: kettei against an LLM asked for the label.

    python classify.py         # 300 messages, about 6 minutes
    python classify.py 20      # 20 messages, to try it

Data: https://huggingface.co/datasets/PolyAI/banking77 (test split, CC BY 4.0), fetched as it runs.
kettei core and kettei fat answer every message. With OPENROUTER_API_KEY set, Claude Haiku 5.5 answers them too,
asked to "reply with the intent name only", and the last table sends kettei's unsure answers on to a second model.
Costs: kettei at list price per input token, Haiku as OpenRouter charged it.
"""
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import decide_all, hf_rows, llm_all, save  # noqa: E402

PRICE = {"kettei-core": 0.02e-6, "kettei-fat": 0.06e-6}  # USD per input token
LLM = "anthropic/claude-haiku-5.5"
CUTOFFS = [0.5, 0.7, 0.8, 0.9, 0.95]


def main(n):
    info = json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/info?dataset=PolyAI/banking77", timeout=60))
    labels = info["dataset_info"]["default"]["features"]["label"]["names"]
    messages = random.Random(77).sample(hf_rows("PolyAI/banking77", "test", 3080), n)
    intent = {"id": "intent", "kind": "single", "question": "What does the bank customer need help with?",
              "outcomes": {name: name.replace("_", " ") for name in labels}}
    out = {i: {"text": m["text"], "gold": labels[m["label"]]} for i, m in enumerate(messages)}

    for model in PRICE:
        for key, answer in decide_all([(k, o["text"], [intent]) for k, o in out.items()], model).items():
            if "decisions" in answer:
                d = answer["decisions"]["intent"]
                out[key][model] = {"top": d["top"], "p_top": d["p_top"], "cost": answer["usage"]["input_tokens"] * PRICE[model]}
        print(model, "done", flush=True)
    prompt = ("Classify the bank customer's message into exactly one of these intents. Reply with the intent name only.\n\n"
              "INTENTS:\n" + "\n".join(labels) + "\n\nMESSAGE: {text}")
    for key, (reply, cost) in llm_all([(k, prompt.format(text=o["text"])) for k, o in out.items()], LLM).items():
        words = reply.strip().strip("`'\". ").split()
        out[key][LLM] = {"top": words[0] if words else None, "cost": cost}  # a reply that isn't one of the 77 counts as wrong
    save(Path(__file__).parent / "results.jsonl", out.values())

    rows = [r for r in out.values() if all(m in r for m in PRICE)]
    has_llm = all(LLM in r for r in rows)
    acc = lambda pairs: sum(p == g for p, g in pairs) / len(pairs)
    print(f"\n{len(rows)} messages, 77 intents")
    for m in list(PRICE) + ([LLM] if has_llm else []):
        print(f"  {m:<28} {acc([(r[m]['top'], r['gold']) for r in rows]):.1%}   ${sum(r[m]['cost'] for r in rows) * 1000 / len(rows):.4f} per 1,000")
    if has_llm:
        print(f"  replies from the LLM that weren't one of the 77 intents: {sum(r[LLM]['top'] not in labels for r in rows)}")
    for second in ["kettei-fat"] + ([LLM] if has_llm else []):
        print(f"\n  kettei-core first, {second} when core is under the cut-off")
        for c in CUTOFFS:
            unsure = [r for r in rows if r["kettei-core"]["p_top"] < c]
            picks = [(r[second]["top"] if r["kettei-core"]["p_top"] < c else r["kettei-core"]["top"], r["gold"]) for r in rows]
            cost = sum(r["kettei-core"]["cost"] for r in rows) + sum(r[second]["cost"] for r in unsure)
            print(f"    cut-off {c:<5} {acc(picks):.1%}   {len(unsure) / len(rows):.0%} sent on   ${cost * 1000 / len(rows):.4f} per 1,000")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
