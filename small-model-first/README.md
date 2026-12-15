# Decision model first, LLM as a fallback

Replays what each model answered to 1,814 contract questions, and works out what a cascade of kettei then an LLM gets and costs. The page: [sqwish.ai/cookbook/small-model-first](https://sqwish.ai/cookbook/small-model-first).

## Data

- [MAUD](https://huggingface.co/datasets/theatticusproject/maud), CC BY 4.0: the questions; `answers/` holds each model's answer to them, with no contract text.

## Run it

```bash
python cascade.py   # no API key, no calls
```

Expected: kettei fat then GPT-6 Sol 92.9% at $0.15 per 1,000 questions with 5% sent on; Sol alone 91.7% at $2.37.
