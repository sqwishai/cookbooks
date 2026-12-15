"""Real complaints to US banks and lenders, as rows: the consumer's own words and the product they complained about,
from the CFPB's Consumer Complaint Database (US government, public domain), as copied to Hugging Face by
BEE-spoke-data/consumer-finance-complaints (config has-text, CC0).

    pip install pandas pyarrow
    python data.py     # downloads 301 MB once into cfpb/, writes rows/{train,val,test}.jsonl

Nine teams, from the complaint's product. Training rows: 300 a team from 2022. Validation: 34 a team from January to
March 2023. Test: 111 or 112 a team from October to December 2023, 1,000 in all.
"""
import json
import random
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SRC, ROWS = HERE / "cfpb", HERE / "rows"
URL = "https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints/resolve/main/has-text/train-00000-of-00003.parquet"
TEAMS = {
    "credit_reporting": ["Credit reporting, credit repair services, or other personal consumer reports",
                         "Credit reporting or other personal consumer reports", "Credit reporting"],
    "debt_collection": ["Debt collection"],
    "credit_card": ["Credit card or prepaid card", "Credit card", "Prepaid card"],
    "bank_account": ["Checking or savings account", "Bank account or service"],
    "mortgage": ["Mortgage"],
    "money_transfer": ["Money transfer, virtual currency, or money service", "Money transfers"],
    "vehicle_loan": ["Vehicle loan or lease"],
    "student_loan": ["Student loan"],
    "personal_loan": ["Payday loan, title loan, or personal loan", "Payday loan, title loan, personal loan, or advance loan",
                      "Payday loan", "Consumer Loan"],
}
TEAM_OF = {product: team for team, products in TEAMS.items() for product in products}
MAX_CHARS = 1500


def build():
    import pandas as pd
    if not (SRC / "has-text-0.parquet").exists():
        SRC.mkdir(exist_ok=True)
        print("downloading 301 MB of complaints, once", flush=True)
        urllib.request.urlretrieve(URL, SRC / "has-text-0.parquet")
    d = pd.read_parquet(SRC / "has-text-0.parquet", columns=["Date received", "Product", "Consumer complaint narrative", "Complaint ID"])
    d = d[d["Product"].isin(TEAM_OF)].copy()
    d["team"] = d["Product"].map(TEAM_OF)
    d["date"] = d["Date received"].astype(str)
    d = d[d["Consumer complaint narrative"].str.len() >= 80].drop_duplicates("Consumer complaint narrative")
    rng = random.Random(3)
    ROWS.mkdir(exist_ok=True)
    for name, (lo, hi), per_team in (("train", ("2022-01-01", "2022-12-31"), 300), ("val", ("2023-01-01", "2023-03-31"), 34),
                                     ("test", ("2023-10-01", "2023-12-31"), None)):
        span = d[(d.date >= lo) & (d.date <= hi)]
        rows = []
        for i, team in enumerate(TEAMS):
            g = span[span.team == team]
            g = g.sample(n=min(per_team or (112 if i < 1 else 111), len(g)), random_state=rng.randint(0, 10**6))
            rows += [{"key": str(r["Complaint ID"]), "context": {"complaint": r["Consumer complaint narrative"][:MAX_CHARS]},
                      "label": team} for _, r in g.iterrows()]
        rng.shuffle(rows)
        with open(ROWS / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"rows/{name}.jsonl: {len(rows):,} complaints")


def load(split):
    if not (ROWS / f"{split}.jsonl").exists():
        build()
    return [json.loads(line) for line in open(ROWS / f"{split}.jsonl")]


if __name__ == "__main__":
    build()
