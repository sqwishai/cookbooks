"""Shared by the examples: rows from a public Hugging Face dataset, paced OneHot calls, and an optional LLM.

Nothing here needs more than the standard library and `pip install sqwishai`.
"""
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqwishai import OneHot


def hf_rows(dataset, split, count, offset=0, config="default"):
    """`count` rows of a public Hugging Face dataset, from its datasets server: no token, no download of the whole set."""
    out = []
    for start in range(offset, offset + count, 100):
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": start,
                                    "length": min(100, offset + count - start)})
        for attempt in range(8):  # the server limits how fast one address may ask, so wait longer each time
            try:
                page = json.load(urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{q}", timeout=60))
                break
            except Exception as e:
                problem = e
                time.sleep(4 * (attempt + 1))
        else:
            raise SystemExit(f"Hugging Face didn't answer for {dataset} at row {start}: {problem}")
        out += [r["row"] for r in page["rows"]]
    return out


class Pace:
    """At most `per_minute` starts a minute, spread evenly. A new account allows 120 a minute, four at once."""
    def __init__(self, per_minute):
        self.gap, self.next, self.lock = 60 / per_minute, time.monotonic(), threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            self.next = max(self.next, now)
            delay, self.next = self.next - now, self.next + self.gap
        time.sleep(delay)


PACE = Pace(int(os.environ.get("ONEHOT_PER_MINUTE", 110)))


def decide_all(jobs, model):
    """jobs: (key, context, decisions). Returns {key: answer}; a call that failed after its retries is {"error": ...}.
    The client retries by itself, and only what can succeed later: a rate limit, a busy server, a lost connection. Every
    attempt of a call carries the same idempotency key, so a decision whose answer was lost isn't charged again. (With
    zero data retention no answer is kept, so there it runs and is charged again.)"""
    client = OneHot(timeout=300, max_retries=10)  # the timeout covers the retries too, so leave room for a rate limit

    def one(job):
        key, context, decisions = job
        PACE.wait()
        try:
            return key, client.decide(model=model, context=context, decisions=decisions)
        except Exception as e:
            return key, {"error": str(e)}

    with ThreadPoolExecutor(4) as pool:
        out = dict(pool.map(one, jobs))
    client.close()
    return out


def llm_all(jobs, model, max_tokens=300, retry_tokens=4000):
    """The same questions asked of an LLM through OpenRouter, to compare. jobs: (key, prompt). Returns
    {key: (reply, cost in USD)}, or {} when OPENROUTER_API_KEY isn't set: every example runs without it.
    A reasoning model can use up a short limit before it writes anything, so an empty reply is asked again with
    `retry_tokens`, and the cost counts both calls. A prompt OpenRouter's moderation blocks (HTTP 403) isn't asked
    again: it would be blocked again. Its reply starts with ERROR, so it parses as no answer."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY isn't set: skipping the LLM")
        return {}

    def ask(prompt, limit):
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": limit,
                           "temperature": 0, "usage": {"include": True}}).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, headers={
                    "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                d = json.load(urllib.request.urlopen(req, timeout=120))
                return d["choices"][0]["message"].get("content") or "", float(d.get("usage", {}).get("cost") or 0)
            except Exception as e:
                if attempt == 3 or "403" in str(e):
                    return f"ERROR {e}", 0.0
                time.sleep(5 * (attempt + 1))

    def one(job):
        reply, cost = ask(job[1], max_tokens)
        if not reply.strip() and retry_tokens > max_tokens:
            reply, more = ask(job[1], retry_tokens)
            cost += more
        return job[0], (reply, cost)

    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, jobs))


def save(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
