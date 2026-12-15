# Teach a small model your contracts

Fine-tune kettei chub on lawyers' answers about merger agreements, and measure it on 30 agreements it never saw. The page: [sqwish.ai/cookbook/teach-it-your-contracts](https://sqwish.ai/cookbook/teach-it-your-contracts).

## Data

- [MAUD, the Merger Agreement Understanding Dataset](https://huggingface.co/datasets/theatticusproject/maud), CC BY 4.0: download `MAUD_train.csv` and `MAUD_test.csv` from its `MAUD_v1/` folder, about 100 MB.

## Run it

```bash
pip install sqwishai
export SQWISH_API_KEY='onehot_sk_...'
python build_rows.py ~/Downloads/maud   # 2,064 training rows, 505 test rows, in rows/
python train.py                         # prices the fine-tune and asks before starting it
```

`build_rows.py` was run on the real files: 122 training contracts, 30 test contracts, 82 deal points. `train.py` has not been run end to end through the API: our fine-tune ran on our own GPU with the trainer the API uses. The fine-tune is about $11 at list price, and the dataset is over the free 1,000 rows, so it pays for storage by the day.
