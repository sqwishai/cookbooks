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
python measure.py                      # the better wording on kettei chub: 508 calls, about 5 minutes
python measure.py first                # the first wording, to compare
python measure.py topic kettei-chub 508 calibrate   # adds a weight per topic, fit on the validation headlines
```

Expected from `headlines.py`: finance, tax_accounting, technology, government_controls and industry, each at 97% or
more.

Expected from `measure.py`, as we measured on 25 November 2026:

| Wording, model | Right topic | Macro F1 | Cost per 1,000 headlines |
| --- | --- | --- | --- |
| first wording (`first`), kettei chub | 78.1% | 73.7% | $0.001 |
| better wording (`topic`, the default), kettei chub | 87.8% | 86.7% | $0.014 |
| better wording, kettei chub, calibrated | 87.4% | – | $0.014 |
| better wording, kettei core | 86.4% | 84.9% | $0.007 |
| better wording, kettei fat | 87.2% | 86.1% | $0.021 |
| GPT-6.1 Terra, for comparison | 88.8% | 87.7% | $0.51 |
| Claude Haiku 5.5, for comparison | 87.2% | 86.2% | $0.11 |
| GPT-6 Luna, for comparison | 86.6% | 85.2% | $0.06 |

`FIRST` is the question with the topic names. `TOPIC` gives each topic a one-sentence description, written in two rounds
from the mistakes of base chub (kettei chub before any fine-tuning) on the 381 validation headlines, where it went from
74.5% to 82.9% to 88.7%. A call is 37 tokens with `FIRST` and 345 with `TOPIC`. We gave the LLMs `TOPIC`'s descriptions
in their prompt and asked for one topic; their cost is what OpenRouter charged. Costs are at list price: $0.04 per
million tokens on chub, $0.02 on core, $0.06 on fat.

With `calibrate`, `measure.py` also asks the same model about the 381 validation headlines, fits one weight per topic on
them, and adds the weights to the log-probabilities of the test answers before it picks the topic. It corrects a model
that leans toward some topics more than the labels do. It prints the weights it fit.

## Fine-tune it

```bash
python finetune.py price               # uploads the rows and prints the job's price, free
python finetune.py start               # fine-tunes kettei chub: about 15 minutes, $2.50 at list price
python finetune.py score               # the 508 test headlines on the fine-tune, about 5 minutes
python finetune.py score calibrate     # the same, with a weight per topic fit on the validation headlines
```

`finetune.py` fine-tunes kettei chub on the 1,345 training headlines with `TOPIC` and each headline's topic as the
answer. The fine-tune read 0.9 million training tokens, which costs less than the $2.50 minimum, so the job costs $2.50.
OneHot's gate checks the new model on the validation headlines and keeps it only if its log loss there is no worse than
base chub's. The fine-tune is saved as a family, the SDK's word for a fine-tune and the models that follow it, named
`headline-topics`. Set `ONEHOT_FAMILY` for another name.

Expected from `score`: 93.3% right, macro F1 92.6%, at $0.028 per 1,000 headlines (a fine-tuned model costs twice its
base model's price per token). With `calibrate`: 93.5% right. A second run of ours, fine-tuned with the first round's
wording, got 95.5%, so expect a couple of points either way between runs.

Limits:

- The topics are MultiFin's six. Fine-tune on headlines your own editors have tagged, with your own topics.
- MultiFin is CC BY-NC 4.0, for non-commercial use. Check the licence before you use a model fine-tuned on it in a
  product.
- A new account lets three fine-tunes answer calls at once. If all three are in use, switch one off first:
  `client.families.switch("its-name", False)`.
