import json
from pathlib import Path

from src.generation.pipeline import MIN_RERANK_SCORE
from src.retrieval.hybrid_retriever import build_hybrid
from src.retrieval.reranker import Reranker, FIRST_STAGE_K

GOLDEN = Path("eval/golden_set.json")
CUTOFFS = (3, 5, 6, 8, 10)


def page_hit(docs, item):
    """True if any chunk is from the expected file and one of the expected PDF pages."""
    return any(
        d.metadata["source"] == item["source"] and d.metadata["page"] in item["pdf_pages"]
        for d in docs
    )


def fmt(x):
    return "-" if x is None else ("HIT" if x else "MISS")


def main():
    items = json.loads(GOLDEN.read_text(encoding="utf-8"))
    hybrid = build_hybrid()
    reranker = Reranker()

    cols = ["vector@5", "hybrid@5", f"hybrid@{FIRST_STAGE_K}"] + [f"rerank@{n}" for n in CUTOFFS]
    print(f"{'id':6} {'type':13} " + " ".join(f"{c:10}" for c in cols) + " best_score")

    totals = {c: 0 for c in cols}
    n_answerable = 0
    unanswerable_scores = []

    for item in items:
        q = item["question"]
        candidates = [d for d, *_ in hybrid.retrieve(q, k=FIRST_STAGE_K)]
        ranked = reranker.rerank(q, candidates, top_n=len(candidates))
        best = ranked[0][1]

        if not item["answerable"]:
            unanswerable_scores.append(best)
            print(f"{item['id']:6} {item['type']:13} " + " ".join(f"{'-':10}" for _ in cols) + f" {best:.2f}")
            continue

        vector_docs = [hybrid.by_id[c] for c in hybrid.vector_ranked(q, 5)]
        results = [
            page_hit(vector_docs, item),
            page_hit(candidates[:5], item),
            page_hit(candidates, item),
        ] + [page_hit([d for d, _ in ranked[:n]], item) for n in CUTOFFS]

        n_answerable += 1
        for c, r in zip(cols, results):
            totals[c] += r
        print(f"{item['id']:6} {item['type']:13} " + " ".join(f"{fmt(r):10}" for r in results) + f" {best:.2f}")

    print(f"\nAnswerable questions: {n_answerable}")
    for c in cols:
        print(f"  {c:12} {totals[c]}/{n_answerable}")

    if unanswerable_scores:
        declined = sum(s < MIN_RERANK_SCORE for s in unanswerable_scores)
        print(f"\nUnanswerable: {len(unanswerable_scores)} | declined by score gate "
              f"(threshold {MIN_RERANK_SCORE}): {declined}/{len(unanswerable_scores)}")


if __name__ == "__main__":
    main()