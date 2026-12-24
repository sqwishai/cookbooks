# Judge which answer is better

Asks kettei which of two answers is better, on pairs with a human-checked better answer. The page: [sqwish.ai/cookbook/judge-your-evals](https://sqwish.ai/cookbook/judge-your-evals).

## Data

- [RewardBench](https://huggingface.co/datasets/allenai/reward-bench), ODC-BY: split `filtered`; fetched as the script runs.

## Run it

```bash
pip install sqwishai
export SQWISH_API_KEY='onehot_sk_...'
python judge.py all  # all 2,985 pairs on kettei fat, about 30 minutes
python judge.py      # 50 pairs a section on core, chub and fat, about 6 minutes
python judge.py 10   # 10 a section, to try it
```

The script's table ends with a Scored column, the pairs each judge answered. If a call fails after its retries, that
pair is left out of the scores and the script says so under the table. Running it again scores every pair from the
start.

Expected from `judge.py all`, as we measured on 20 November 2026 (each pair's better answer goes in A or B by a seeded
coin, so always picking A scores about 50%):

| Judge | Chat | Chat, hard | Safety | Reasoning | All four sections, mean | All pairs | Cost per 1,000 pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kettei fat | 94.4% | 88.2% | 93.2% | 99.0% | 93.7% | 95.3% | $0.026 |
| GPT-6 Luna | 85.8% | 87.7% | 91.4% | 99.4% | 91.1% | 94.0% | $0.11 |
| GPT-6.1 Terra | 88.0% | 90.4% | 85.0% | 99.7% | 90.8% | 93.2% | $0.66 |
| Claude Haiku 5.5 | 92.5% | 87.3% | 85.9% | 97.1% | 90.7% | 92.3% | $0.21 |

Set `OPENROUTER_API_KEY` and `judge.py all` also has the three LLMs judge the same pairs, asked to reply A or B: about
$3 in all. Their cost is
what OpenRouter charged; kettei's is at list price, from a mean of 527 tokens a pair. RewardBench's filtered set uses one
pair id, 3692, for two different pairs; the script gives the second one its own key, so all 2,985 are scored.

Expected from `judge.py` on 50 pairs a section: kettei fat 94%, chub 89%, core 89%. That run also asks Claude Haiku 5.5
when `OPENROUTER_API_KEY` is set.
