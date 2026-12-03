from sentence_transformers import CrossEncoder

from src.retrieval.hybrid_retriever import build_hybrid
from src.retrieval.bm25_retriever import EXPECTED

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
FIRST_STAGE_K = 20   # candidates passed from hybrid retrieval to the reranker


class Reranker:
    def __init__(self, model_name=RERANK_MODEL):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, docs, top_n=5):
        """Score each (query, chunk) pair together and return the best top_n."""
        pairs = [(query, d.page_content) for d in docs]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [(doc, float(score)) for doc, score in ranked[:top_n]]


if __name__ == "__main__":
    hybrid = build_hybrid()
    reranker = Reranker()
    print(f"Reranker max input length: {reranker.model.max_seq_length}")

    queries = list(EXPECTED) + [
        "What are the characteristics of trustworthy AI systems?",
        "What is the capital of France?",
    ]
    for q in queries:
        print(f"\n=== {q}")
        candidates = [d for d, *_ in hybrid.retrieve(q, k=FIRST_STAGE_K)]
        before = [d.metadata["chunk_id"] for d in candidates[:5]]
        after = reranker.rerank(q, candidates, top_n=5)

        print("  Before rerank (hybrid top 5):")
        for cid in before:
            print(f"    {cid}")
        print("  After rerank:")
        for rank, (doc, score) in enumerate(after, start=1):
            m = doc.metadata
            print(f"    [{rank}] score={score:.3f} | {m['chunk_id']} | PDF p.{m['page']}")
        if q in EXPECTED:
            ids = [d.metadata["chunk_id"] for d, _ in after]
            print("  RESULT:", "HIT" if EXPECTED[q] in ids else "MISS")