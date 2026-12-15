# Compaction that deletes instead of summarising

Asks, for each of ten passages, whether a question still needs it, and counts what is kept and dropped. The page: [sqwish.ai/cookbook/compaction-that-deletes](https://sqwish.ai/cookbook/compaction-that-deletes).

## Data

- [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), CC BY-SA 4.0: config `distractor`, split `validation`; fetched as the script runs.

## Run it

```bash
pip install sqwishai
export SQWISH_API_KEY='onehot_sk_...'
python compaction.py      # 150 questions, about 5 minutes
python compaction.py 10   # to try it
```

After kettei, the script runs two comparisons on the same questions. Keyword search (BM25, written out in the script) keeps the three passages that best match the question. With `OPENROUTER_API_KEY` set, the script asks Claude Haiku 5.5 and GPT-6 Luna which passages are needed, with kettei's definition, and they reply with passage ids. `python compaction.py baselines` runs only these, with no OneHot key.

Expected on 150 questions: kettei core at a 0.5 cut-off keeps 99% of needed passages and drops 74% of all. The comparisons, run on 8 December 2026:

| Compared with | Needed passages kept | Questions with nothing needed dropped | Passages dropped | Cost per 1,000 contexts |
| --- | --- | --- | --- | --- |
| Claude Haiku 5.5 | 95.0% | 91.3% | 80.3% | $0.323 |
| GPT-6 Luna | 90.3% | 82.7% | 81.3% | $0.243 |
| BM25, best 3 passages | 78.0% | 58.7% | 69.9% | free |

The LLMs' cost is what OpenRouter charged. The script asks again with 4,000 tokens when a reply comes back empty at the 300-token limit, and the cost counts both calls. We fed our saved replies through `compaction.py baselines` and it printed this table.
