import json
import sys
from pathlib import Path

from src.retrieval.hybrid_retriever import build_hybrid
from src.retrieval.reranker import Reranker, FIRST_STAGE_K

GOLDEN = Path("eval/golden_set.json")


def main():
    wanted = set(sys.argv[1:])
    items = [i for i in json.loads(GOLDEN.read_text(encoding="utf-8")) if i["id"] in wanted]
    if not items:
        print("Usage: python -m eval.diagnose q007 q008 ...")
        return

    hybrid = build_hybrid()
    reranker = Reranker()

    for item in items:
        q = item["question"]
        candidates = [d for d, *_ in hybrid.retrieve(q, k=FIRST_STAGE_K)]
        ranked = reranker.rerank(q, candidates, top_n=len(candidates))

        print("=" * 80)
        print(f"{item['id']}: {q}")
        print(f"Expected: {item['source']} pages {item['pdf_pages']}")
        found = False
        for rank, (doc, score) in enumerate(ranked, start=1):
            m = doc.metadata
            expected = m["source"] == item["source"] and m["page"] in item["pdf_pages"]
            found = found or expected
            if rank <= 5 or expected:
                flag = "  <-- EXPECTED PAGE" if expected else ""
                print(f"  rank {rank:2} | score={score:6.2f} | {m['source']} p.{m['page']} | {m['chunk_id']}{flag}")
                if rank <= 5:
                    print("      " + doc.page_content[:160].replace("\n", " "))
        if not found:
            print(f"  Expected page is NOT among the {len(candidates)} candidates (first-stage miss).")


if __name__ == "__main__":
    main()