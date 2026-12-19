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
from src.config.llm_factory import get_chat_model, get_ragas_llm, describe, load_models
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


def judge_models():
    """Primary judge first, then the fallback (if one is configured)."""
    cfg = load_models()["judge"]
    models = [cfg["model"]]
    fallback = cfg.get("fallback_model")
    if fallback and fallback != cfg["model"]:
        models.append(fallback)
    return models


def score_faithfulness(question, answer, contexts, wait=10):
    """Return (value, note, judge_model_used). Tries each judge once, in order.
    A fresh client is built per call, because reusing one fails with 'Event loop is closed'."""
    errors = []
    for i, model in enumerate(judge_models()):
        if i:
            time.sleep(wait)
        try:
            metric = Faithfulness(llm=get_ragas_llm(model))
            value = metric.score(
                user_input=question, response=clean(answer), retrieved_contexts=contexts
            ).value
            if value is None or (isinstance(value, float) and math.isnan(value)):
                errors.append(f"{model}: no score returned")
                continue
            note = None if i == 0 else f"scored by fallback judge after: {errors[-1]}"
            return float(value), note, model
        except Exception as e:
            errors.append(f"{model}: {type(e).__name__}: {e}"[:300])
    return None, "judge failed: " + " | ".join(errors), None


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
    judges = judge_models()
    print(f"Generator: {describe('generator')} | Judge: {judges[0]} (fallback: {judges[1] if len(judges) > 1 else 'none'}) | top_n {TOP_N}")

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
            value, note, used = score_faithfulness(
                item["question"], r["answer"], [d.page_content for d in r["retrieved"]]
            )
            row["faithfulness"] = None if value is None else round(value, 3)
            row["judge_model"] = used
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
        "scored_by_fallback_judge": sum(
            1 for r in answered_rows if r.get("judge_model") and r["judge_model"] != judges[0]
        ),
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
        "generator": describe("generator"), "judge": judges[0],
        "judge_fallback": judges[1] if len(judges) > 1 else None,
        "prompt_version": PROMPT_VERSION, "top_n": TOP_N,
        "summary": summary, "gate": gate, "rows": rows,
    }, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()