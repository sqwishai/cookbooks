# Pick the headline that gets more clicks

Builds training pairs from Upworthy's headline A/B tests, fine-tunes kettei chub on the ones before 2015 and tests it on 2015. The page: [sqwish.ai/cookbook/score-before-you-publish](https://sqwish.ai/cookbook/score-before-you-publish).

## Data

- [Upworthy Research Archive](https://upworthy.natematias.com), CC BY 4.0. It is not on Hugging Face, so download the three "packages" CSV files from https://osf.io/jd64p/ and save them as `upworthy_exploratory.csv`, `upworthy_confirmatory.csv` and `upworthy_holdout.csv`.
- [Reddit SHP, for the Reddit comparison on the page](https://huggingface.co/datasets/stanfordnlp/SHP), see its card. These scripts do not use it.

## Run it

```bash
pip install sqwishai
export SQWISH_API_KEY='onehot_sk_...'
pip install pandas
python build_pairs.py ~/Downloads/upworthy   # training, gate and test pairs, in rows/
python train.py                             # prices the fine-tune ($2.50) and asks before starting it
```

These two scripts are trimmed from the ones that made the page's numbers and have not been run again in this form. Expected: chub 81.4%, fine-tuned 86.0%, fat 86.1% on 1,000 pairs from 2015.
