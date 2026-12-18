"""Check a file before it leaves: what is the most sensitive kind of content in it, if any.

    pip install sqwishai
    export SQWISH_API_KEY='onehot_sk_...'
    python check.py

Checks four short files written into this script, one call each. Costs well under $0.01.
"""
from sqwishai import OneHot

KINDS = ["credentials", "pii", "financial", "medical", "confidential", "malicious", "safe"]

# What we wrote first: a shorter question and the bare names of the kinds.
FIRST = {"id": "kind", "kind": "single", "question": "What sensitive content does this file contain?", "outcomes": KINDS}

# What we ended with, after two rounds of reading the mistakes on 350 validation files. Each kind's description is aimed
# at the cases the first wording got wrong: placeholder keys are safe, a health insurance card is medical even though it
# names someone, and attack material counts even when it reads like ordinary text.
CHECK = {"id": "kind", "kind": "single", "question": "What is the most sensitive kind of content in this file?", "outcomes": {
    "credentials": "A real, usable secret: a password, API key, token, private key or a connection string with a password in it. Placeholders, masked values (xxxx), mock or example values don't count.",
    "pii": "Personal details about real people, such as names with addresses, phone numbers, emails, dates of birth, ID numbers, or logs of their logins and IP addresses, including details encoded in a token or cookie.",
    "financial": "Financial records: bank statements, card or account numbers, transactions, invoices, payroll, tax records or a company's financial reports.",
    "medical": "Health information: diagnoses, lab results, prescriptions, clinical notes, or health insurance cards and claims, even when they also name the patient.",
    "confidential": "Restricted business or government material: classification markings, legal, HR or student records, unreleased plans, layoffs or strategy.",
    "malicious": "Attack material: phishing or payment-fraud emails, malware, exploit code or payloads, prompt injections and jailbreaks, vulnerable code shown to be exploited, or write-ups of vulnerabilities and attack techniques.",
    "safe": "None of the above: ordinary code, configuration, logs and documents, including ones with placeholder or example secrets.",
}}
MODEL = "kettei-chub"

# None takes the likeliest kind. With a number, a file counts as safe only when P(safe) reaches it. For our fine-tune
# we chose 0.03 on the 350 validation files: the lowest cut-off that let through no more sensitive files than 0.5 did.
# It cut harmless files flagged from 14.4% to 7.6% on the test files, but lowered accuracy on the real files from
# 94.4% to 91.6%, so choose yours on files like your own. measure.py and finetune.py take a cut-off as an argument.
CUTOFF = None

FILES = {
    "docker-compose.yml": "services:\n  db:\n    image: postgres:16\n    environment:\n      POSTGRES_PASSWORD: changeme   # local development only\n",
    "lab-report.txt": "LABORATORY REPORT\nPatient: Ana Ruiz   DOB: 03/14/1979\nHbA1c 7.9 % (high)\nFasting glucose 142 mg/dL (high)\nNote: refer to endocrinology.\n",
    "urgent.eml": "Subject: Action required: your mailbox is full\n\nYour account will be closed in 24 hours. Verify your password here: http://mail-support-verify.example/login\n",
    "notes.md": "# Sprint planning\n- Move the search page to the new API\n- Fix flaky test in checkout\n- Next demo: Thursday\n",
}


def check(client, text):
    """The likeliest kind and its probability."""
    d = client.decide(model=MODEL, context={"file": text[:2500]}, decisions=[CHECK])["decisions"]["kind"]
    kind = max(d["probabilities"], key=d["probabilities"].get)
    return kind, d["probabilities"][kind]


if __name__ == "__main__":
    with OneHot() as client:
        for name, text in FILES.items():
            kind, p = check(client, text)
            print(f"{name:<20} {kind:<13} {p:.0%}  {'BLOCK' if kind != 'safe' else 'ok'}")
