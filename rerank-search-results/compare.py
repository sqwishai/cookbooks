"""Two open rerankers on the same 1,279 test pairs, to compare. They run on your machine, with no key.

    pip install sentence-transformers
    python compare.py      # about a minute on our laptop once the two models have downloaded

Each scores the search against the product's text (title, brand and the start of its details), and the products are
sorted by that score.
"""
from data import load
from measure import report

MODELS = ["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-v2-m3"]

if __name__ == "__main__":
    from sentence_transformers import CrossEncoder
    rows = load("test")
    for name in MODELS:
        model = CrossEncoder(name, max_length=512)
        pairs = [(r["context"]["search"], " | ".join(v for k, v in r["context"].items() if k != "search")) for r in rows]
        scores = model.predict(pairs, batch_size=16, show_progress_bar=False)
        report(name.split("/")[-1], rows, {r["key"]: float(s) for r, s in zip(rows, scores)})
