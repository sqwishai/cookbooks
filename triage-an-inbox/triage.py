"""Route a complaint to the team that handles it, and hand the unclear ones to a person.

    pip install sqwishai
    export SQWISH_API_KEY='onehot_sk_...'
    python triage.py

Routes four complaints written into this script, one call each. Costs well under $0.01.
"""
from sqwishai import OneHot

from data import TEAMS

# What we wrote first: the question and the team names.
FIRST = {"id": "team", "kind": "single", "question": "Which team should handle this complaint?", "outcomes": list(TEAMS)}

# What we ended with, after reading the mistakes on 306 validation complaints: a description of each team from the
# CFPB's own product categories, aimed at the boundaries the model got wrong (a payment app is money transfer; a debt
# on a credit report is credit reporting only when the complaint is about the report).
ROUTE = {"id": "team", "kind": "single", "question": "Which team should handle this complaint?", "outcomes": {
    "credit_reporting": "What a credit report shows, or how a credit bureau or credit repair company handles it: wrong or unknown accounts, identity theft on the report, disputes the bureau didn't fix.",
    "debt_collection": "A debt collector or a company collecting a debt: calls, letters, threats, demands for payment, or a debt the consumer says they don't owe.",
    "credit_card": "A credit card or prepaid card account: charges, fees, interest, rewards, billing disputes or fraud on the card.",
    "bank_account": "A checking or savings account: deposits, withdrawals, holds, overdraft fees, a debit card, or opening and closing the account.",
    "mortgage": "A home loan: payments, escrow, refinancing, modification, foreclosure or the servicer.",
    "money_transfer": "Sending or receiving money through an app or service such as PayPal, Zelle, Cash App, Venmo or Western Union, wire transfers, or virtual currency.",
    "vehicle_loan": "A car loan or lease: payments, repossession, the dealer's or lender's handling of the loan.",
    "student_loan": "A federal or private student loan: repayment plans, forgiveness, the loan servicer.",
    "personal_loan": "A payday, title, installment or personal loan, or a cash advance from a lender or an app, but not a card, car or home loan.",
}}
MODEL = "kettei-chub"
HAND_OFF = 0.85  # below this probability for the likeliest team, a person routes it; we chose 0.85 on the validation complaints

COMPLAINTS = [
    "I sent $400 to my landlord through Zelle and it went to the wrong person. My bank says it can't reverse it.",
    "A company keeps calling me at work about a medical bill I already paid, and now it is on my credit report.",
    "My car was repossessed even though I made every payment on time. The lender won't tell me why.",
    "There is an account on my report I never opened. I disputed it twice and the bureau says it is verified.",
]


def route(client, complaint, model=MODEL, decision=ROUTE, hand_off=HAND_OFF):
    p = client.decide(model=model, context={"complaint": complaint[:1500]}, decisions=[decision])["decisions"]["team"]["probabilities"]
    team = max(p, key=p.get)
    return (team if p[team] >= hand_off else "a person"), p[team]


if __name__ == "__main__":
    with OneHot() as client:
        for text in COMPLAINTS:
            team, p = route(client, text)
            print(f"{team:<17} {p:4.0%}  {text[:70]}...")
