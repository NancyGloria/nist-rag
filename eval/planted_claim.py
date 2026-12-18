import argparse
import json
import logging
import math
import re
import time
from pathlib import Path

from ragas.metrics.collections import Faithfulness

from src.config.llm_factory import describe, get_ragas_llm
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_pdfs

logging.getLogger("asyncio").setLevel(logging.CRITICAL)  # hides harmless cleanup messages

CITATION_RE = re.compile(r"\s*(?:\[[\d,\s]+\]|【[^】]*】)")
PLANTED = "It also requires every organization to pass a mandatory external audit each year."


def clean(answer):
    return CITATION_RE.sub("", answer).strip()


def score(question, response, contexts, model, max_tokens):
    metric = Faithfulness(llm=get_ragas_llm(model, max_tokens))
    try:
        value = metric.score(user_input=question, response=response, retrieved_contexts=contexts).value
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "none"
        return round(float(value), 3)
    except Exception as e:
        return f"ERR:{type(e).__name__}"


def main():
    ap = argparse.ArgumentParser(description="Does the judge notice a planted unsupported sentence?")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--model")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--pause", type=float, default=15.0)
    args = ap.parse_args()

    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    rows = [r for r in run["rows"] if r["id"] in args.ids and r["status"] == "answered" and r.get("retrieved_ids")]
    chunks = {c.metadata["chunk_id"]: c for c in chunk_documents(load_pdfs())}
    print(f"Judge: {args.model or describe('judge')}")
    print(f"Planted sentence (false for all three documents): {PLANTED}\n")

    caught = missed = 0
    first = True
    for row in rows:
        contexts = [chunks[i].page_content for i in row["retrieved_ids"]]
        original = clean(row["answer"])
        results = []
        for text in (original, original + " " + PLANTED):
            if not first:
                time.sleep(args.pause)
            first = False
            results.append(score(row["question"], text, contexts, args.model, args.max_tokens))
        a, b = results
        if isinstance(a, float) and isinstance(b, float):
            verdict = "caught" if b < a else "MISSED"
            caught += verdict == "caught"
            missed += verdict == "MISSED"
        else:
            verdict = "n/a"
        print(f"{row['id']:6} original={str(a):8} with_planted={str(b):8} {verdict}", flush=True)

    print(f"\nCaught: {caught} | Missed: {missed}")


if __name__ == "__main__":
    main()