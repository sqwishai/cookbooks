"""Say which way a sentence from the US Federal Reserve leans on monetary policy: dovish, hawkish or neutral.

    pip install sqwishai
    export SQWISH_API_KEY='onehot_sk_...'
    python fed.py

Reads five sentences written into this script, one call each. Costs well under $0.01.
"""
from sqwishai import OneHot

from data import STANCES

# What we wrote first: the question and the three stances.
FIRST = {"id": "stance", "kind": "single", "question": "Is this sentence hawkish, dovish or neutral?", "outcomes": STANCES}

# A description of each stance, after two rounds of reading base kettei chub's mistakes on the 300 validation sentences.
# The first round took the stances from the dataset paper's annotation guide; the second says that a calm mention of
# slack or low inflation still counts as dovish, that stressing price stability counts as hawkish, and that a forecast of
# things returning to normal is usually neutral.
STANCE = {"id": "stance", "kind": "single",
          "question": "This sentence comes from the US Federal Reserve (a statement, minutes, a speech or testimony). Which way does it lean on monetary policy?",
          "outcomes": {
    "dovish": "Points toward easier policy, even in a calm tone: slack in the economy, slow or gradual progress on jobs, unemployment or underemployment, low or falling inflation, falling market rates, weaker demand at home or abroad, or support for keeping rates low or adding stimulus.",
    "hawkish": "Points toward tighter policy: strong demand, a tight labour market, rising prices, wages or inflation expectations, the costs of inflation, a commitment to price stability, or support for raising rates or shrinking the balance sheet.",
    "neutral": "Points neither way: a plain report of data or markets, a description of procedures, votes, history or the framework, a forecast that things will return to normal, or a sentence that weighs both sides.",
}}
MODEL = "kettei-chub"

SENTENCES = [
    "With inflation running below 2 percent and many people still out of work, members agreed to keep the federal funds rate near zero.",
    "Participants noted that inflation had risen well above the Committee's objective and that further increases in the target range would likely be appropriate.",
    "The manager of the System Open Market Account reported on developments in financial markets over the intermeeting period.",
    "Business investment fell for a third straight quarter, and household spending slowed as job gains weakened.",
    "Labor markets remained very tight, with wages rising briskly and job openings far exceeding the number of people looking for work.",
]


def stance(client, text, model=MODEL, decision=STANCE):
    p = client.decide(model=model, context={"text": text}, decisions=[decision])["decisions"]["stance"]["probabilities"]
    pick = max(p, key=p.get)
    return pick, p[pick]


if __name__ == "__main__":
    with OneHot() as client:
        for text in SENTENCES:
            pick, p = stance(client, text)
            print(f"{pick:<8} {p:4.0%}  {text[:70]}...")
