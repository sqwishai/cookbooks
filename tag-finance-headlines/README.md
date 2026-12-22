# Tag finance headlines by topic

Tags each headline from an accounting and consulting firm's website with its main topic, one of six: finance,
technology, tax and accounting, business and management, government and controls, or a particular industry. The page:
[sqwish.ai/cookbook/tag-finance-headlines](https://sqwish.ai/cookbook/tag-finance-headlines).

## Data

- `headlines.py` needs none: its five headlines are written into the script.
- MultiFin (Jørgensen et al., 2023, [paper](https://aclanthology.org/2023.findings-eacl.66/)), CC BY-NC 4.0, from its
  copy on [Hugging Face](https://huggingface.co/datasets/awinml/MultiFin) (awinml/MultiFin, config
  `all_languages_highlevel`). `data.py` downloads three files, 0.6 MB in all, once into `multifin/` and writes `rows/`
  from the English headlines, in MultiFin's own splits: 1,345 training headlines, 381 validation headlines and 508 test
  headlines. A headline with two topics is left out, and a headline in more than one split is kept in the first of test,
  validation and train. It needs `pip install pyarrow`.

## Run it

```bash
pip install sqwishai pyarrow
export SQWISH_API_KEY='onehot_sk_...'
python headlines.py                    # 5 calls, a second or two
python measure.py                      # kettei chub: 508 calls, about 5 minutes
python measure.py topic kettei-fat     # kettei fat; kettei-core for kettei core
python measure.py first                # the first prompt, with the bare topic names
```

Expected from `headlines.py`: finance, tax_accounting, technology, government_controls and industry, each at 97% or
more.

Expected from `measure.py`, as we measured on 25 November 2026:

| Model | Right topic | Macro F1 | Cost per 1,000 headlines |
| --- | --- | --- | --- |
| kettei chub | 87.8% | 86.7% | $0.014 |
| kettei fat | 87.2% | 86.1% | $0.021 |
| kettei core | 86.4% | 84.9% | $0.007 |
| GPT-6.1 Terra, for comparison | 88.8% | 87.7% | $0.51 |
| Claude Haiku 5.5, for comparison | 87.2% | 86.2% | $0.11 |
| GPT-6 Luna, for comparison | 86.6% | 85.2% | $0.06 |

The prompt is `TOPIC`: the question and a one-sentence description of each topic, written from the mistakes base chub
(kettei chub before any fine-tuning) made on the 381 validation headlines. It is 345 tokens a call. `measure.py first`
asks `FIRST`, the question with the bare topic names, 37 tokens a call. With it, base chub gets 78.1% right, macro F1
73.7%, at $0.001 per 1,000 headlines. We gave the LLMs `TOPIC`'s descriptions in their prompt and asked for one topic;
their cost is what OpenRouter charged. Costs are at list price: $0.04 per million tokens on chub, $0.02 on core, $0.06
on fat.

## Fine-tune it

```bash
python finetune.py price               # uploads the rows and prints the job's price, free
python finetune.py start               # fine-tunes kettei chub: about 15 minutes, $2.50 at list price
python finetune.py score               # the 508 test headlines on the fine-tune, about 5 minutes
```

`finetune.py` fine-tunes kettei chub on the 1,345 training headlines with `TOPIC` and each headline's topic as the
answer. The fine-tune read 0.9 million training tokens, which costs less than the $2.50 minimum, so the job costs $2.50.
OneHot's gate checks the new model on the validation headlines and keeps it only if its log loss there is no worse than
base chub's. The fine-tune is saved as a family, the SDK's word for a fine-tune and the models that follow it, named
`headline-topics`. Set `ONEHOT_FAMILY` for another name.

Expected from `score`: 93.3% right, macro F1 92.6%, at $0.028 per 1,000 headlines (a fine-tuned model costs twice its
base model's price per token).

Limits:

- The topics are MultiFin's six. Fine-tune on headlines your own editors have tagged, with your own topics.
- MultiFin is CC BY-NC 4.0, for non-commercial use. Check the licence before you use a model fine-tuned on it in a
  product.
- A new account lets three fine-tunes answer calls at once. If all three are in use, switch one off first:
  `client.families.switch("its-name", False)`.
