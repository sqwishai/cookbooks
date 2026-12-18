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
python measure.py                      # the final wording on kettei chub: 486 calls, about 5 minutes
python measure.py first                # the first wording, to compare
python measure.py stance kettei-chub 486 calibrate   # adds a weight per stance, fit on the validation sentences
```

Expected from `fed.py`: dovish, hawkish, neutral, dovish and hawkish, each at 95% or more.

Expected from `measure.py`, as we measured on 25 November 2026:

| Wording, model | Right stance | Macro F1 | Cost per 1,000 sentences |
| --- | --- | --- | --- |
| first wording (`first`), kettei chub | 72.2% | 69.9% | $0.002 |
| final wording (`stance`, the default), kettei chub | 70.8% | 69.2% | $0.009 |
| final wording, kettei chub, calibrated | 71.6% | – | $0.009 |
| final wording, kettei core | 68.3% | 65.8% | $0.004 |
| final wording, kettei core, calibrated | 69.8% | 67.0% | $0.004 |
| final wording, kettei fat | 71.4% | 70.2% | $0.013 |
| final wording, kettei fat, calibrated | 69.8% | 67.6% | $0.013 |
| GPT-6.1 Terra, for comparison | 69.5% | 68.5% | $0.52 |
| Claude Haiku 5.5, for comparison | 68.1% | 65.4% | $0.08 |
| Jev 1.14, for comparison | 67.5% | 66.4% | $0.022 |
| GPT-6 Luna, for comparison | 67.3% | 66.3% | $0.05 |
| Claude Opus 5.5 (low reasoning effort), for comparison | 66.7% | 65.4% | $2.38 |

`FIRST` is the question with the three stances. `STANCE` gives each stance a one-sentence description, written in two
rounds from the mistakes of base chub (kettei chub before any fine-tuning) on the 300 validation sentences, where it
went from 73.7% to 74.0% to 74.7%. On the test sentences it didn't hold: the first wording does better there. A call is
59 tokens with `FIRST` and 219 with `STANCE`. We gave the LLMs `STANCE`'s descriptions in their prompt and asked for one
stance; their cost is what OpenRouter charged. Claude Opus 5.5 and Jev 1.14 ran on 10 December 2026: Opus always reasons
on OpenRouter and ran at low effort, and Jev, a decision model, got the same descriptions as one choice question through
OpenRouter's decisions endpoint. Costs are at list price: $0.04 per million tokens on chub, $0.02 on core, $0.06 on fat.

With `calibrate`, `measure.py` also asks the same model about the 300 validation sentences, fits one weight per stance
on them, and adds the weights to the log-probabilities of the test answers before it picks the stance. It corrects a
model that leans toward some stances more than the labels do. It prints the weights it fit.

## Fine-tune it

```bash
python finetune.py price               # uploads the rows and prints the job's price, free
python finetune.py start               # fine-tunes kettei chub: about 15 minutes, $2.50 at list price
python finetune.py score               # the 486 test sentences on the fine-tune, about 5 minutes
python finetune.py score calibrate     # the same, with a weight per stance fit on the validation sentences
```

`finetune.py` fine-tunes kettei chub on the 1,620 training sentences with `STANCE` and each sentence's stance as the
answer. Each training sentence puts 0.8 on its labelled stance and 0.1 on each of the others (`TARGET`). With 0.97 the
model learned to be too sure, and OneHot's gate refused it. The fine-tune read 0.7 million training tokens, which costs
less than the $2.50 minimum, so the job costs $2.50. The gate checks the new model on the validation sentences and keeps
it only if its log loss there is no worse than base chub's. The fine-tune is saved as a family, the SDK's word for a
fine-tune and the models that follow it, named `fed-stance`. Set `ONEHOT_FAMILY` for another name.

Expected from `score`: 76.7% right, macro F1 75.9%, at $0.017 per 1,000 sentences (a fine-tuned model costs twice its
base model's price per token). With `calibrate`: 76.5% right.

Limits:

- Each label is an annotator's reading of one sentence on its own, without the rest of the statement. Train on
  sentences your own analysts have labelled.
- The FOMC communication data is CC BY-NC 4.0: fine for trying this out, not for a model you sell.
- A new account lets three fine-tunes answer calls at once. If all three are in use, switch one off first:
  `client.families.switch("its-name", False)`.
