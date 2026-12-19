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

logging.getLogger("asyncio").setLevel(logging.CRITICAL)  # hides harmless 'Event loop is closed' cleanup messages

CITATION_RE = re.compile(r"\s*(?:\[[\d,\s]+\]|【[^】]*】)")


def clean(answer):
    return CITATION_RE.sub("", answer).strip()


def main():
    ap = argparse.ArgumentParser(description="Re-score saved answers with a chosen judge, without regenerating them.")
    ap.add_argument("--run", required=True, help="results file, e.g. eval/results/run_20261207_192729.json")
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    ap.add_argument("--model", help="judge model override, e.g. openai/gpt-oss-20b")
    ap.add_argument("--max-tokens", type=int, help="judge max_tokens override")
    ap.add_argument("--repeat", type=int, default=1, help="score each answer this many times")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between judge calls")
    args = ap.parse_args()

    path = Path(args.run)
    run = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in run["rows"] if r["status"] == "answered" and r.get("retrieved_ids")]
    if args.ids:
        rows = [r for r in rows if r["id"] in args.ids]
    if not rows:
        raise SystemExit("No answered rows with saved retrieved_ids in that file.")

    chunks = {c.metadata["chunk_id"]: c for c in chunk_documents(load_pdfs())}
    print(f"Run file: {path.name} | answers written by {run.get('generator')}")
    print(f"Judge: {args.model or describe('judge')}\n")

    all_scores = []
    first = True
    for row in rows:
        contexts = [chunks[i].page_content for i in row["retrieved_ids"]]
        scores = []
        for _ in range(args.repeat):
            if not first:
                time.sleep(args.pause)
            first = False
            metric = Faithfulness(llm=get_ragas_llm(args.model, args.max_tokens))
            try:
                value = metric.score(
                    user_input=row["question"],
                    response=clean(row["answer"]),
                    retrieved_contexts=contexts,
                ).value
                bad = value is None or (isinstance(value, float) and math.isnan(value))
                scores.append("none" if bad else round(float(value), 3))
            except Exception as e:
                scores.append(f"ERR:{type(e).__name__}: {str(e)[:400]}")
        print(f"{row['id']:6} saved={str(row.get('faithfulness')):6} new={scores}", flush=True)
        all_scores += [s for s in scores if isinstance(s, float)]

    if all_scores:
        print(f"\nMean of {len(all_scores)} numeric scores: {sum(all_scores) / len(all_scores):.3f}")


if __name__ == "__main__":
    main()