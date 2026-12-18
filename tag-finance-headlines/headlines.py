"""Tag a finance headline with its main topic, one of six.

    pip install sqwishai
    export SQWISH_API_KEY='onehot_sk_...'
    python headlines.py

Tags five headlines written into this script, one call each. Costs well under $0.01.
"""
from sqwishai import OneHot

from data import TOPIC_ID

# What we wrote first: the question and the topic names.
FIRST = {"id": "topic", "kind": "single", "question": "What is this headline about?", "outcomes": list(TOPIC_ID.values())}

# A description of each topic, after two rounds of reading base kettei chub's mistakes on the 381 validation headlines.
# The first round took the topics' scope from MultiFin's finer labels; the second moved banking rules and the economy
# to finance, assurance services to tax and accounting, privacy to government and controls, and a sector's own subject
# (real estate tax, telecoms, customers, supply chain) to that sector.
TOPIC = {"id": "topic", "kind": "single",
         "question": "This is a headline from an accounting and consulting firm's website. What is its main topic?", "outcomes": {
    "finance": "Money and markets: deals, mergers and acquisitions, valuations, restructuring, banking, capital markets, asset and wealth management, insurance, pensions, fintech, and the economy (growth, wages, interest rates). Includes rules aimed at banks, insurers and markets, such as MiFID II, PSD2 or a banking regulator's notice.",
    "technology": "Technology itself: digital transformation, software, data, AI, cloud, automation and its effect on jobs, telecoms and high-tech companies, cyber and IT security.",
    "tax_accounting": "Tax and the books: tax rules and changes, VAT, e-invoicing, transfer pricing, accounting standards, audit, financial reporting, working capital, and assurance services (risk assurance, IT assurance, controls attestation).",
    "business_management": "Running a company: strategy, the board and leadership, CEO interviews, people and HR, skills and pay, performance management, sustainability and corporate responsibility, start-ups, innovation, family businesses and SMEs.",
    "government_controls": "Rules and oversight in general: government and public policy, the public sector, legal changes for all companies, governance, internal controls, risk and compliance, privacy, data protection and GDPR, forensics, fraud, money laundering and economic crime.",
    "industry": "A particular sector or the market it serves: retail, consumers and customer experience, healthcare and pharma, media, books and entertainment, transport, logistics and supply chain planning, real estate (including its tax), construction, energy, tourism and manufacturing.",
}}
MODEL = "kettei-chub"

HEADLINES = [
    "Global M&A outlook: deal values recover in the second half",
    "VAT on cross-border e-commerce: what changes on 1 July",
    "Five steps to move your finance data to the cloud",
    "New anti-money laundering rules: what boards must check now",
    "Retail outlook 2027: shoppers trade down as prices stay high",
]


def tag(client, text, model=MODEL, decision=TOPIC):
    p = client.decide(model=model, context={"text": text}, decisions=[decision])["decisions"]["topic"]["probabilities"]
    topic = max(p, key=p.get)
    return topic, p[topic]


if __name__ == "__main__":
    with OneHot() as client:
        for text in HEADLINES:
            topic, p = tag(client, text)
            print(f"{topic:<20} {p:4.0%}  {text}")
