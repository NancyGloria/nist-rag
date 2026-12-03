import json
from pathlib import Path

from src.generation.pipeline import TOP_N, MIN_RERANK_SCORE
from src.retrieval.hybrid_retriever import build_hybrid
from src.retrieval.reranker import Reranker, FIRST_STAGE_K

GOLDEN = Path("eval/golden_set.json")


def page_hit(docs, item):
    """True if any retrieved chunk is from the expected file and PDF page."""
    return any(
        d.metadata["source"] == item["source"] and d.metadata["page"] == item["pdf_page"]
        for d in docs
    )


def main():
    items = json.loads(GOLDEN.read_text(encoding="utf-8"))
    hybrid = build_hybrid()
    reranker = Reranker()

    rows = []
    for item in items:
        q = item["question"]
        vector_docs = [hybrid.by_id[c] for c in hybrid.vector_ranked(q, 5)]
        hybrid_docs = [d for d, *_ in hybrid.retrieve(q, k=5)]
        candidates = [d for d, *_ in hybrid.retrieve(q, k=FIRST_STAGE_K)]
        reranked = reranker.rerank(q, candidates, top_n=TOP_N)
        best = reranked[0][1]

        if item["answerable"]:
            rows.append((item["id"], item["type"],
                         page_hit(vector_docs, item),
                         page_hit(hybrid_docs, item),
                         page_hit([d for d, _ in reranked], item),
                         best))
        else:
            rows.append((item["id"], item["type"], None, None, None, best))

    print(f"{'id':6} {'type':13} {'vector@5':9} {'hybrid@5':9} {'rerank@' + str(TOP_N):9} best_rerank_score")
    for id_, typ, v, h, r, best in rows:
        fmt = lambda x: "-" if x is None else ("HIT" if x else "MISS")
        print(f"{id_:6} {typ:13} {fmt(v):9} {fmt(h):9} {fmt(r):9} {best:.2f}")

    answerable = [r for r in rows if r[2] is not None]
    n = len(answerable)
    if n:
        print(f"\nAnswerable questions: {n}")
        print(f"  vector@5 hits:        {sum(r[2] for r in answerable)}/{n}")
        print(f"  hybrid@5 hits:        {sum(r[3] for r in answerable)}/{n}")
        print(f"  hybrid+rerank@{TOP_N} hits: {sum(r[4] for r in answerable)}/{n}")

    unans = [r for r in rows if r[2] is None]
    if unans:
        declined = sum(r[5] < MIN_RERANK_SCORE for r in unans)
        print(f"\nUnanswerable questions: {len(unans)} | declined by score gate "
              f"(threshold {MIN_RERANK_SCORE}): {declined}/{len(unans)}")


if __name__ == "__main__":
    main()