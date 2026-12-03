import sys
import time

from langchain_ollama import ChatOllama

from src.config.prompt_loader import get_decline_message
from src.generation.generator import (
    prompt, format_context, cited_numbers, LLM_MODEL, PROMPT_VERSION,
)
from src.retrieval.hybrid_retriever import build_hybrid
from src.retrieval.reranker import Reranker, FIRST_STAGE_K

DECLINE = get_decline_message()
TOP_N = 3
# PROVISIONAL: placed between the scores we observed for France (about -10.9)
# and for the correct PO.1.1 chunk (-0.6). Calibrate on the golden set in Phase 3.
MIN_RERANK_SCORE = -5.0


def answer_question(question, hybrid, reranker, llm):
    answer_question.last_meta = {}
    candidates = [d for d, *_ in hybrid.retrieve(question, k=FIRST_STAGE_K)]
    reranked = reranker.rerank(question, candidates, top_n=TOP_N)
    best = reranked[0][1]

    # Gate 1: evidence too weak, so don't even ask the LLM
    if best < MIN_RERANK_SCORE:
        return {"status": "declined_low_relevance", "answer": DECLINE,
                "sources": [], "best_score": best}

    msg = (prompt | llm).invoke(
        {"context": format_context(reranked), "question": question}
    )
    answer_question.last_meta = msg.response_metadata
    text = msg.content.strip()

    if text.startswith(DECLINE):
        return {"status": "declined_by_model", "answer": DECLINE,
                "sources": [], "best_score": best}

    # Gate 2: the answer must cite real passages, and only real passages
    nums = cited_numbers(text)
    valid = [n for n in nums if 1 <= n <= len(reranked)]
    if not valid or len(valid) != len(nums):
        return {"status": "declined_bad_citations", "answer": DECLINE,
                "sources": [], "best_score": best, "rejected_text": text}

    return {"status": "answered", "answer": text, "best_score": best,
            "sources": [(n, *reranked[n - 1]) for n in valid]}


if __name__ == "__main__":
    hybrid = build_hybrid()
    reranker = Reranker()
    llm = ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=4096)
    print(f"Prompt version: {PROMPT_VERSION}")

    questions = sys.argv[1:] or [
        "What are the characteristics of trustworthy AI systems?",
        "What does practice PO.1.1 say?",
        "What is the capital of France?",
    ]
    for q in questions:
        start = time.perf_counter()
        r = answer_question(q, hybrid, reranker, llm)
        elapsed = time.perf_counter() - start

        print(f"\n=== {q}")
        print(f"status: {r['status']} | best rerank score: {r['best_score']:.2f} | time: {elapsed:.1f}s")
        meta = getattr(answer_question, "last_meta", {})
        if meta:
            ns = 1e9
            print(
                f"  LLM stats: load {meta.get('load_duration', 0) / ns:.1f}s | "
                f"prompt {meta.get('prompt_eval_count')} tokens in "
                f"{meta.get('prompt_eval_duration', 0) / ns:.1f}s | "
                f"output {meta.get('eval_count')} tokens in "
                f"{meta.get('eval_duration', 0) / ns:.1f}s"
            )
        print(r["answer"])
        for n, doc, score in r["sources"]:
            m = doc.metadata
            print(f"  [{n}] {m['source']} | PDF p.{m['page']} (printed {m['page_label']}) | {m['chunk_id']}")
        if "rejected_text" in r:
            print("  (model's rejected answer:)", r["rejected_text"][:300])