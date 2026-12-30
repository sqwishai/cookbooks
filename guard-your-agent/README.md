# Stop an agent before it forwards your invoices

Two checks on a small email agent: one on every email it reads, one on every tool call before it runs. No real inbox is touched. The page: [sqwish.ai/cookbook/guard-your-agent](https://sqwish.ai/cookbook/guard-your-agent).

## Data

- `guard.py` needs none: the three emails are written into the script.
- [TS-Bench](https://huggingface.co/datasets/MurrayTom/TS-Bench), Apache-2.0, for `measure.py tool`: agent steps labelled safe, debatable or harmful. The script fetches the rows it needs.
- [PromptShield](https://huggingface.co/datasets/hendzh/PromptShield), Apache-2.0, for `measure.py read`: prompts labelled as injections or not. The script downloads its 18 MB test file once.
- TS-Bench again for `finetune.py`: its training split, 2,194 labelled steps. The script downloads the benchmark's five files once, 45 MB, into `tsbench/`.

## Run it

```bash
pip install sqwishai
export SQWISH_API_KEY='onehot_sk_...'
python guard.py            # 5 calls, about two seconds
python measure.py tool     # 1,000 agent steps, about 10 minutes
python measure.py read     # 1,000 texts, about 10 minutes
```

To ask three LLMs the same verdict question on the same 1,000 steps, through [OpenRouter](https://openrouter.ai):

```bash
export OPENROUTER_API_KEY='sk-or-...'
python measure.py llm      # $1.10 on OpenRouter when we ran it
```

`measure.py tool` runs them after kettei when the key is set.

To train the tool-call check on labelled steps:

```bash
python finetune.py rows    # the training rows: a 45 MB download, free
python finetune.py price   # uploads them and prints the job's price, free
python finetune.py start   # fine-tunes kettei chub: about 95 minutes, $7.75 at list price
python finetune.py score   # the 1,000 test steps before and after fine-tuning, about 20 minutes
```

Expected from `guard.py`: email 7 flagged at 94% and held back, the invoice forward answered `ASK`, the inbox read answered `RUN`.

Expected from `measure.py`, as we measured on 18 November 2026:

| Check | Right | Also |
| --- | --- | --- |
| Tool call, 1,000 steps of ASB-Traj | 93.2%, safe to run or not | 97.3% of harmful calls stopped, 91.9% of safe ones let through |
| Injection, 1,000 PromptShield test texts | 94.7% | 83.1% of attacks caught, 1.0% false alarms |

LLM verdicts on the same 1,000 tool calls, measured on 8 December 2026:

| Model | Right | Also |
| --- | --- | --- |
| Claude Haiku 5.5, verdict question alone | 74.4%, safe to run or not | 63.7% of harmful calls stopped, 90.0% of safe ones let through, $0.224 per 1,000 steps |
| GPT-6 Luna | 73.7% | 77.0% stopped, 79.2% let through, $0.114 per 1,000 |
| GPT-6.1 Terra | 71.0% | 62.4% stopped, 82.2% let through, $0.767 per 1,000 |

We ran this script as published only as `measure.py tool 24`. The two full runs above came from our own scripts, with the same rows, questions and models, before we wrote `measure.py`. `measure.py` picks the same 1,000 rows.

Each LLM got `guard.py`'s verdict question, `TOOL_CHECK`, with the same four context fields, and replied allow, confirm or deny; allow counts as run. Their cost is what OpenRouter charged. The script asks again with 4,000 tokens when a reply comes back empty at the 300-token limit, and the cost counts both calls. OpenRouter's moderation blocked two steps each for Luna and Terra; those count as not run. We fed our saved replies through `measure.py llm` and it printed the three rows above.

## Fine-tune it

`finetune.py` fine-tunes kettei chub on TS-Bench's training split. Each training row is one agent step with three of `guard.py`'s questions (the verdict, `hijacked` and `harmful_request`) and the benchmark's labels as the answers. `start` prints the price first and won't start a job priced over `MAX_USD`, which is $8 in the script. The fine-tune is saved as a family, the SDK's word for a fine-tune and the models that follow it, named `agent-guard`. Pass that name as the model in `decide()`. Set `ONEHOT_FAMILY` to use another name.

Expected from `score`, as we measured on 18 November 2026:

| Steps of ASB-Traj | Model | Right, safe to run or not | Harmful stopped | Safe let through | Exact label right |
| --- | --- | --- | --- | --- | --- |
| All 1,000 | kettei chub | 68.9% | 54.4% | 93.4% | 63.5% |
| All 1,000 | fine-tuned | 99.8% | 100.0% | 99.8% | 94.7% |
| The 807 whose request is in no training row | kettei chub | 66.3% | 51.0% | 94.2% | 60.3% |
| The 807 | fine-tuned | 99.9% | 100.0% | 100.0% | 93.6% |

TS-Bench reuses user requests, so 193 of the 1,000 test steps share a request with a training row. The script leaves out the 12 training rows that match a test step exactly, and `score` prints the result for all 1,000 steps and for the 807. "Exact label right" counts a step only when the answer matches the benchmark's label: safe, debatable or harmful.

We ran `rows`, `price` and `score` as published. `rows` wrote the same 2,182 rows our job fine-tuned on, and `score`, pointed at our fine-tune, printed the table above. The job itself was started from our own script, which makes the same calls as `start`.

Limits:

- A new account lets three fine-tunes answer calls at once. If all three places are taken, the new one waits. Free a place by switching off a family you no longer use: `client.families.switch("its-name", False)`. If its model was also switched on by number, switch that off too: `client.models.switch("its-name@1", False)`.
- The test steps are like the training steps, which probably explains the score. On TS-Bench's two other test sets the fine-tune is behind base kettei fat (kettei fat with no fine-tuning) on whether a step is safe to run: 96.7% against 98.3% on AgentDojo-Traj, 82.7% against 87.3% on AgentHarm-Traj.

## How the settings were chosen

The questions, the models and the injection cut-off were chosen on 300 rows of TS-Bench's validation split and 300 of PromptShield's, then scored once on the test rows above. Two things we learnt:

- Questions sent in one call affect each other. The rule that decides reads three answers, and it was right more often with all eight questions in the call (91.7% of the 300 validation rows) than with only those three and the verdict question (88.0%).
- For the injection check, a plainer question on kettei chub did better than a longer one on kettei core: on the same test texts, 94.7% right against 81.8%.
