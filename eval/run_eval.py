import argparse
import json
import logging
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from ragas.metrics.collections import Faithfulness

from eval.gate import evaluate_gate, load_thresholds
from src.config.llm_factory import get_chat_model, get_ragas_llm, describe
from src.generation.generator import PROMPT_VERSION
from src.generation.pipeline import answer_question, TOP_N
from src.retrieval.hybrid_retriever import build_hybrid
from src.retrieval.reranker import Reranker

logging.getLogger("asyncio").setLevel(logging.CRITICAL)  # hides harmless 'Event loop is closed' cleanup messages

GOLDEN = Path("eval/golden_set.json")
RESULTS_DIR = Path("eval/results")
DEFAULT_IDS = ["q001", "q002", "q013", "q019", "q020", "q022"]
CITATION_RE = re.compile(r"\s*(?:\[[\d,\s]+\]|【[^】]*】)")


def clean(answer):
    """Remove citation markers like [3] or 【3】 so the claim-splitter sees plain text."""
    return CITATION_RE.sub("", answer).strip()


def read_ids(path):
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            ids.append(line)
    return ids


def page_hit(docs, item):
    return any(
        d.metadata["source"] == item["source"] and d.metadata["page"] in item["pdf_pages"]
        for d in docs
    )


def score_faithfulness(question, answer, contexts, retries=2, wait=20):
    """Return (value, note). Builds a fresh judge client per attempt (reusing one
    fails with 'Event loop is closed') and retries on errors or empty scores."""
    last_error = None
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(wait)
        try:
            metric = Faithfulness(llm=get_ragas_llm())
            value = metric.score(
                user_input=question, response=clean(answer), retrieved_contexts=contexts
            ).value
            if value is None or (isinstance(value, float) and math.isnan(value)):
                last_error = "RAGAS returned no score"
                continue
            return float(value), (f"scored on attempt {attempt + 1}" if attempt else None)
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"[:700]
    return None, f"judge failed after {retries + 1} attempts: {last_error}"


def show(row):
    print(json.dumps({k: v for k, v in row.items() if k not in ("answer", "retrieved_ids")}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description="Evaluate the pipeline on golden-set questions.")
    ap.add_argument("--ids", nargs="*", default=DEFAULT_IDS, help="golden set ids, e.g. q002 q013")
    ap.add_argument("--ids-file", help="text file with one id per line, e.g. eval/ci_ids.txt")
    ap.add_argument("--all", action="store_true", help="use every golden-set question")
    ap.add_argument("--no-judge", action="store_true", help="skip RAGAS; generation and simple checks only")
    ap.add_argument("--gate", action="store_true", help="apply eval/thresholds.yaml; exit 1 on quality failure, 2 on infrastructure failure")
    ap.add_argument("--pause", type=float, default=15.0, help="seconds to wait between questions (rate limits)")
    ap.add_argument("--retries", type=int, default=2, help="judge retries per answer")
    args = ap.parse_args()

    if args.gate and args.no_judge:
        raise SystemExit("--gate needs the judge, so it can't be combined with --no-judge")

    golden = {i["id"]: i for i in json.loads(GOLDEN.read_text(encoding="utf-8"))}
    if args.all:
        ids = list(golden)
    elif args.ids_file:
        ids = read_ids(args.ids_file)
    else:
        ids = args.ids
    unknown = [i for i in ids if i not in golden]
    if unknown:
        raise SystemExit(f"Unknown ids: {unknown}")

    hybrid = build_hybrid()
    reranker = Reranker()
    gen_llm = get_chat_model("generator")
    print(f"Generator: {describe('generator')} | Judge: {describe('judge')} | top_n {TOP_N}")

    rows = []
    for n, qid in enumerate(ids):
        if n:
            time.sleep(args.pause)
        item = golden[qid]
        t0 = time.perf_counter()
        try:
            r = answer_question(item["question"], hybrid, reranker, gen_llm)
        except Exception as e:
            row = {
                "id": qid, "type": item["type"], "question": item["question"],
                "status": "generation_error", "answer": None,
                "behaved_correctly": None, "page_hit": None, "faithfulness": None,
                "generation_note": f"{type(e).__name__}: {e}"[:500],
            }
            rows.append(row)
            show(row)
            continue
        gen_s = time.perf_counter() - t0
        answered = r["status"] == "answered"

        row = {
            "id": qid,
            "type": item["type"],
            "question": item["question"],
            "status": r["status"],
            "answer": r["answer"],
            "behaved_correctly": answered if item["answerable"] else not answered,
            "page_hit": page_hit(r["retrieved"], item) if item["answerable"] else None,
            "faithfulness": None,
            "generation_seconds": round(gen_s, 1),
            "rejected_text": r.get("rejected_text"),
            "retrieved_ids": [d.metadata["chunk_id"] for d in r["retrieved"]],
        }

        if answered and not args.no_judge:
            t1 = time.perf_counter()
            value, note = score_faithfulness(
                item["question"], r["answer"],
                [d.page_content for d in r["retrieved"]], retries=args.retries,
            )
            row["faithfulness"] = None if value is None else round(value, 3)
            if note:
                row["judge_note"] = note
            row["judge_seconds"] = round(time.perf_counter() - t1, 1)

        rows.append(row)
        show(row)

    ok = [r for r in rows if r["status"] != "generation_error"]
    answerable_ok = [r for r in ok if golden[r["id"]]["answerable"]]
    unanswerable_ok = [r for r in ok if not golden[r["id"]]["answerable"]]
    answered_rows = [r for r in ok if r["status"] == "answered"]
    scored = [r["faithfulness"] for r in answered_rows if r["faithfulness"] is not None]

    summary = {
        "questions": len(rows),
        "generation_errors": len(rows) - len(ok),
        "answered": len(answered_rows),
        "answerable_checked": len(answerable_ok),
        "false_refusals": sum(r["status"] != "answered" for r in answerable_ok),
        "unanswerable_checked": len(unanswerable_ok),
        "false_answers": sum(r["status"] == "answered" for r in unanswerable_ok),
        "behaved_correctly": f"{sum(bool(r['behaved_correctly']) for r in ok)}/{len(ok)}",
        "faithfulness_scored": len(scored),
        "judge_failures": None if args.no_judge else sum(r["faithfulness"] is None for r in answered_rows),
        "faithfulness_mean": round(sum(scored) / len(scored), 3) if scored else None,
        "faithfulness_min": min(scored) if scored else None,
    }
    print("\nSUMMARY", json.dumps(summary, indent=2))

    gate = None
    exit_code = 0
    if args.gate:
        quality, infra = evaluate_gate(summary, load_thresholds())
        gate = {"quality_problems": quality, "infrastructure_problems": infra}
        for message in quality:
            print("QUALITY FAILURE:", message)
        for message in infra:
            print("INFRASTRUCTURE FAILURE (re-run before blaming the code):", message)
        if quality:
            exit_code = 1
        elif infra:
            exit_code = 2
        else:
            print("GATE: PASSED")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({
        "generator": describe("generator"), "judge": describe("judge"),
        "prompt_version": PROMPT_VERSION, "top_n": TOP_N,
        "summary": summary, "gate": gate, "rows": rows,
    }, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()