# Classify Fed statements as dovish or hawkish

Reads a sentence from the US Federal Reserve's statements, minutes, speeches or testimony and says which way it leans on
monetary policy: dovish (toward easier policy), hawkish (toward tighter policy) or neutral. The page:
[sqwish.ai/cookbook/classify-fed-statements](https://sqwish.ai/cookbook/classify-fed-statements).

## Data

- `fed.py` needs none: its five sentences are written into the script.
- The FOMC communication benchmark (Shah, Paturi and Chava, "Trillion Dollar Words", ACL 2023,
  [paper](https://aclanthology.org/2023.acl-long.368)), CC BY-NC 4.0, from
  [Hugging Face](https://huggingface.co/datasets/gtfintechlab/fomc_communication) (gtfintechlab/fomc_communication).
  `data.py` downloads its two CSV files, 0.5 MB in all, once into `fomc/` and writes `rows/`: 1,620 training
  sentences and 300 validation sentences from the dataset's train split, and 486 test sentences from its test split.
  `split.json` lists the validation and test sentences we used, by their row in the CSV. A sentence with two labels is
  left out, and a sentence in both splits is kept in test.

## Run it

```bash
pip install sqwishai
export SQWISH_API_KEY='onehot_sk_...'
python fed.py                          # 5 calls, a second or two
python measure.py                      # kettei chub: 486 calls, about 5 minutes
python measure.py stance kettei-fat    # kettei fat; kettei-core for kettei core
```

Expected from `fed.py`: dovish, hawkish, neutral, dovish and hawkish, each at 95% or more.

Expected from `measure.py`, as we measured on 25 November 2026:

| Model | Right stance | Macro F1 | Cost per 1,000 sentences |
| --- | --- | --- | --- |
| kettei chub | 70.8% | 69.2% | $0.009 |
| kettei fat | 71.4% | 70.2% | $0.013 |
| kettei core | 68.3% | 65.8% | $0.004 |
| GPT-6.1 Terra, for comparison | 69.5% | 68.5% | $0.52 |
| Claude Haiku 5.5, for comparison | 68.1% | 65.4% | $0.08 |
| Jev 1.14, for comparison | 67.5% | 66.4% | $0.022 |
| GPT-6 Luna, for comparison | 67.3% | 66.3% | $0.05 |
| Claude Opus 5.5 (low reasoning effort), for comparison | 66.7% | 65.4% | $2.38 |

The prompt is `STANCE`: the question and a one-sentence description of each stance, 219 tokens a call. We gave the LLMs
the same descriptions in their prompt and asked for one stance; their cost is what OpenRouter charged. Claude Opus 5.5
and Jev 1.14 ran on 10 December 2026. Opus always reasons on OpenRouter, and it ran at low effort. Jev, a decision
model, got the same descriptions as one choice question through OpenRouter's decisions endpoint. Costs are at list
price: $0.04 per million tokens on chub, $0.02 on core, $0.06 on fat.

## Fine-tune it

```bash
python finetune.py price               # uploads the rows and prints the job's price, free
python finetune.py start               # fine-tunes kettei chub: about 15 minutes, $2.50 at list price
python finetune.py score               # the 486 test sentences on the fine-tune, about 5 minutes
```

`finetune.py` fine-tunes kettei chub on the 1,620 training sentences with `STANCE` and each sentence's stance as the
answer. Each training sentence puts 0.8 on its labelled stance and 0.1 on each of the others (`TARGET`). With 0.97 the
fine-tune learns to be too sure, and OneHot's gate refuses it. The gate checks the new model on the validation sentences
and keeps it only if its log loss there is no worse than base chub's (kettei chub before any fine-tuning). The fine-tune
read 0.7 million training tokens, which costs less than the $2.50 minimum, so the job costs $2.50. It is saved as a
family, the SDK's word for a fine-tune and the models that follow it, named `fed-stance`. Set `ONEHOT_FAMILY` for
another name.

Expected from `score`: 76.7% right, macro F1 75.9%, at $0.017 per 1,000 sentences (a fine-tuned model costs twice its
base model's price per token).

Limits:

- Each label is an annotator's reading of one sentence on its own, without the rest of the statement. Train on sentences
  your own analysts have labelled.
- The FOMC communication data is CC BY-NC 4.0: fine for trying this out, not for a model you sell.
- A new account lets three fine-tunes answer calls at once. If all three are in use, switch one off first:
  `client.families.switch("its-name", False)`.
