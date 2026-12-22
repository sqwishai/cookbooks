# Triage a support inbox

Routes each complaint to one of nine teams, and hands the ones the model is unsure of to a person. The page:
[sqwish.ai/cookbook/triage-an-inbox](https://sqwish.ai/cookbook/triage-an-inbox).

## Data

- `triage.py` needs none: its four complaints are written into the script.
- The CFPB's [Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), US
  government, public domain, from its copy on [Hugging Face](https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints)
  (CC0). `data.py` downloads one 301 MB file once into `cfpb/` and writes `rows/`: 2,700 training complaints from 2022
  (300 a team), 306 validation complaints from January to March 2023 (34 a team) and 1,000 test complaints from October
  to December 2023 (111 or 112 a team). A complaint's team is the product the consumer filed it under. It needs
  `pip install pandas pyarrow`.

## Run it

```bash
pip install sqwishai pandas pyarrow
export SQWISH_API_KEY='onehot_sk_...'
python triage.py                       # 4 calls, a second or two
python measure.py                      # kettei chub: 1,000 calls, about 10 minutes
python measure.py route kettei-core    # kettei core
```

Expected from `triage.py`: money transfer, debt collection, vehicle loan and credit reporting, each above 90%.

Expected from `measure.py`, as we measured on 20 November 2026:

| Model | Right team | Cost per 1,000 complaints |
| --- | --- | --- |
| kettei chub | 78.3% | $0.020 |
| kettei core | 78.3% | $0.010 |
| GPT-6.1 Terra, for comparison | 81.8% | $0.40 |
| GPT-6 Luna, for comparison | 79.1% | $0.05 |
| Claude Haiku 5.5, for comparison | 78.1% | $0.10 |

The prompt is `ROUTE`: the question and a one-sentence description of each team, each aimed at a boundary that base chub
(kettei chub before any fine-tuning) got wrong on the 306 validation complaints. It is 503 tokens a call. Costs are at
list price: $0.04 per million tokens on chub, $0.02 on core.

## Fine-tune it

```bash
python finetune.py price               # uploads the rows and prints the job's price, free
python finetune.py start               # fine-tunes kettei chub: about 40 minutes, $2.50 at list price
python finetune.py score               # the 1,000 test complaints on the fine-tune, about 10 minutes
python finetune.py score 0.85          # the same with the hand-off cut-off we chose
```

`finetune.py` fine-tunes kettei chub on the 2,700 training complaints with `ROUTE` and each complaint's team as the
answer. The fine-tune read 2.8 million training tokens, which costs less than the $2.50 minimum, so the job costs $2.50.
OneHot's gate checks the new model on the validation complaints and keeps it only if it beats base chub there. The
fine-tune is saved as a family, the SDK's word for a fine-tune and the models that follow it, named `complaint-triage`.
Set `ONEHOT_FAMILY` for another name.

Expected from `score`: 81.8% to the right team, at $0.040 per 1,000 complaints (a fine-tuned model costs twice its base
model's price per token). With `0.85`, a complaint goes to a person when the model is less than 85% sure of its team:
9.8% go to a person and 86.1% of the rest are right. We chose 0.85 on the validation complaints: the lowest cut-off at
which at least 90% of the rest were right.

Limits:

- The team is the product the consumer chose when filing, which isn't always how a bank's own teams split the work.
  Train on complaints your own teams have routed.
- A new account lets three fine-tunes answer calls at once. If all three are in use, switch one off first:
  `client.families.switch("its-name", False)`.
