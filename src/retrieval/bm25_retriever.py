import re

# Keeps identifiers like "PO.1.1" or "PR.PS-02" as single lowercase tokens.
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*")


def tokenize(text):
    return [t.lower() for t in TOKEN_RE.findall(text)]


# Saved test cases: query -> chunk that must be retrieved
EXPECTED = {
    "PO.1.1": "nist_sp_800_218.pdf-p14-c137",
    "GOVERN 1.1": "nist_ai_rmf_1_0.pdf-p27-c40",
}