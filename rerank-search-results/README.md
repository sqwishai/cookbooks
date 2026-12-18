# Rerank search results

Ask how well each product matches a search (exact, substitute, complement or irrelevant), and sort by the answer. The
page: [sqwish.ai/cookbook/rerank-search-results](https://sqwish.ai/cookbook/rerank-search-results).

## Data

- `rerank.py` needs none: its search and five products are written into the script.
- Amazon's [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (ESCI), Apache-2.0, from its copy
  on [Hugging Face](https://huggingface.co/datasets/tasksource/esci). `data.py` downloads one test shard and one
  training shard, 276 MB, once into `esci/`, and writes `rows/`: 80 test searches with up to 20 products each (1,279
  pairs), 25 validation searches (289 pairs) and 2,603 training pairs, all US searches from the dataset's harder set.
  For the fine-tune it also writes `rows/train-more.jsonl`: those 2,603 pairs, then more, up to 10,002. No training or
  validation search is a test search. It needs `pip install pandas pyarrow`.

## Run it

```bash
pip install sqwishai pandas pyarrow
export SQWISH_API_KEY='onehot_sk_...'
python rerank.py                      # 5 calls, a second or two
python measure.py first               # the short wording on kettei chub: 1,279 calls, about 12 minutes
python measure.py random              # the products in random order, for the floor
pip install sentence-transformers
python compare.py                     # two open rerankers on your machine, about a minute
```

Expected from `rerank.py`: the 65 W charger without a cable first, scoring 90%, the one with a cable second, and
the cable and the laptop sleeve last, at 4%.

Expected, as we measured on 19 November 2026 (nDCG@10 with the KDD Cup 2022 gains: 1 for exact, 0.1 for a
substitute, 0.01 for a complement):

| Ranking | nDCG@10 | Top result an exact match | Cost per 1,000 products |
| --- | --- | --- | --- |
| `measure.py first`, kettei chub | 78.9% | 72.5% | $0.007 |
| `measure.py described`, kettei chub | 78.5% | 67.5% | $0.012 |
| `measure.py yesno`, kettei chub | 78.6% | 76.2% | $0.009 |
| `compare.py`, bge-reranker-v2-m3 | 80.1% | 76.2% | your own hardware |
| `compare.py`, ms-marco-MiniLM-L-6-v2 | 75.3% | 63.7% | your own hardware |
| `measure.py random` | 60.3% | 43.3% | |

The four labels sort by the expected gain, P(exact) + 0.1 P(substitute) + 0.01 P(complement), and the yes-or-no
question by P(yes). `rerank.py` uses `FIRST`. Costs are at list price, $0.04 per million tokens on chub.

## Fine-tune it

```bash
python finetune.py price              # uploads 7,000 pairs and prints the job's price, free
python finetune.py start              # fine-tunes kettei chub: about an hour, $3.58 at list price
python finetune.py score              # the 1,279 test products on the fine-tune, about 12 minutes
python finetune.py start 2603         # the smaller set, for comparison: $2.50, the minimum for a job
```

`finetune.py` fine-tunes kettei chub on the first 7,000 pairs of `rows/train-more.jsonl` with `DESCRIBED`, the four
labels with a one-sentence description each from the dataset's annotation guidelines, and the annotators' label as the
answer. OneHot's gate checks the new model on the validation pairs and keeps it only if it beats base chub (kettei chub
before any fine-tuning) there. The fine-tune is saved as a family, the SDK's word for a fine-tune and the models that
follow it, named `rerank-7000`. Set `ONEHOT_FAMILY` for another name.

Expected from `score`:

| Training pairs | nDCG@10 | Top result an exact match | Labels right | Cost per 1,000 products |
| --- | --- | --- | --- | --- |
| 7,000 | 81.0% | 71.2% | 65.1% | $0.024 |
| 2,603 | 79.8% | 71.2% | 63.3% | $0.024 |

A fine-tuned model costs twice its base model's price per token. GPT-6 Sol, asked for one of the four labels, got 59.6%
of the labels right and nDCG@10 73.2%, for $0.95 per 1,000 products.

Limits:

- The annotators disagree with each other on some pairs, so no model gets near 100%.
- A new account lets three fine-tunes answer calls at once. If all three are in use, switch one off first:
  `client.families.switch("its-name", False)`.
