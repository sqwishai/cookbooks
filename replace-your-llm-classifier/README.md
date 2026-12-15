# Replace your LLM classifier

Sorts bank customers' messages into 77 kinds with kettei, and with an LLM asked to reply with the label. The page: [sqwish.ai/cookbook/replace-your-llm-classifier](https://sqwish.ai/cookbook/replace-your-llm-classifier).

## Data

- [Banking77](https://huggingface.co/datasets/PolyAI/banking77), CC BY 4.0: test split; fetched as the script runs.

## Run it

```bash
pip install sqwishai
export SQWISH_API_KEY='onehot_sk_...'
python classify.py      # 300 messages, about 6 minutes
python classify.py 20   # to try it
```

Expected on 300 messages: kettei fat 92.3%, core 87.7%. Set `OPENROUTER_API_KEY` to add Claude Haiku 5.5 (82.3% in our run, at eight times core's cost).
