# Cookbooks

The code behind each page of the [Sqwish Cookbook](https://sqwish.ai/cookbook): one folder per page, each with a script that
runs on public data and prints the page's table.

```bash
git clone https://github.com/sqwishai/cookbooks
cd cookbooks
pip install sqwishai
export SQWISH_API_KEY='onehot_sk_...'      # from https://console.sqwish.ai
```

Python 3.11 or newer. `small-model-first` needs no key, because it replays saved answers.

| Example | Data | Run |
| --- | --- | --- |
| [Teach a small model your contracts](teach-it-your-contracts/) | MAUD, the Merger Agreement Understanding Dataset | download two CSVs ([setup](teach-it-your-contracts/#data)), then `python build_rows.py ~/Downloads/maud` and `python train.py` |
| [Stop an agent before it forwards your invoices](guard-your-agent/) | TS-Bench and PromptShield, for the two checks' measured accuracy | `python guard.py` |
| [Check a file before it leaves](check-files-before-they-leave/) | TorchSight's benchmark and training set | `python check.py` |
| [Decision model first, LLM as a fallback](small-model-first/) | MAUD | `python cascade.py` |
| [Judge which answer is better](judge-your-evals/) | RewardBench | `python judge.py 10` |
| [Rerank search results](rerank-search-results/) | Amazon's Shopping Queries Dataset (ESCI) | `python rerank.py` |
| [Compaction that deletes instead of summarising](compaction-that-deletes/) | HotpotQA | `python compaction.py 10` |
| [Rate a vulnerability from its description](rate-a-vulnerability/) | NVD's CVSS ratings | `python rate.py` |
| [Triage a support inbox](triage-an-inbox/) | The CFPB's Consumer Complaint Database | `python triage.py` |
| [Replace your LLM classifier](replace-your-llm-classifier/) | Banking77 | `python classify.py 20` |
| [Tag finance headlines by topic](tag-finance-headlines/) | MultiFin | `python headlines.py` |
| [Classify Fed statements as hawkish or dovish](classify-fed-statements/) | FOMC communication | `python fed.py` |
| [Pick the headline that gets more clicks](score-before-you-publish/) | Upworthy Research Archive | download three CSVs ([setup](score-before-you-publish/#data)), then `python build_pairs.py ~/Downloads/upworthy` and `python train.py` |

Each folder's README has the dataset's link and licence, how long a run takes and what to expect.

- The scripts pace themselves for a new account: 110 calls a minute, four at once. With a higher limit, set
  `ONEHOT_PER_MINUTE`.
- The judge and the classifier can also ask an LLM the same questions, to compare: set `OPENROUTER_API_KEY`. They run
  without it.
- The fine-tuning scripts print a job's price before they start it.
- A run is a sample, so a few points either way between runs of 200 or 300 is noise.

The scripts share `common.py`. It reads rows from a Hugging Face dataset without downloading it, paces the calls and
makes the optional LLM call.

`time_calls.py` runs any of them one call at a time and prints how long the calls took: `python time_calls.py
triage-an-inbox/triage.py 60`. It is how the response times on the pages were measured.

## Licence

The code is under the [Apache License 2.0](LICENSE). Each dataset keeps its own licence, given in its folder's README.
