from rank_bm25 import BM25Okapi

from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import chunk_documents
from src.retrieval.vector_store import load_vector_store
from src.retrieval.bm25_retriever import tokenize, EXPECTED

RRF_K = 60        # standard RRF constant
CANDIDATES = 20   # how many results to take from each method before fusing


class HybridRetriever:
    def __init__(self, chunks, store):
        self.chunks = chunks
        self.by_id = {c.metadata["chunk_id"]: c for c in chunks}
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])
        self.store = store

    def bm25_ranked(self, query, n):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [self.chunks[i].metadata["chunk_id"] for i in order if scores[i] > 0]

    def vector_ranked(self, query, n):
        results = self.store.similarity_search_with_score(query, k=n)
        return [d.metadata["chunk_id"] for d, _ in results]

    def retrieve(self, query, k=5, n=CANDIDATES):
        vec = self.vector_ranked(query, n)
        kw = self.bm25_ranked(query, n)
        fused = {}
        for ranked in (vec, kw):
            for rank, cid in enumerate(ranked, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [
            (self.by_id[cid], fused[cid], cid in vec, cid in kw) for cid in top
        ]


def build_hybrid():
    chunks = chunk_documents(load_pdfs())
    return HybridRetriever(chunks, load_vector_store())


if __name__ == "__main__":
    hybrid = build_hybrid()
    queries = list(EXPECTED) + [
        "What are the characteristics of trustworthy AI systems?",
        "What is the capital of France?",
    ]
    for q in queries:
        print(f"\n=== {q}")
        ids = []
        for rank, (doc, score, in_vec, in_kw) in enumerate(hybrid.retrieve(q), start=1):
            m = doc.metadata
            ids.append(m["chunk_id"])
            src = ("vector " if in_vec else "") + ("bm25" if in_kw else "")
            print(f"  [{rank}] score={score:.4f} | {m['chunk_id']} | PDF p.{m['page']} | from: {src.strip()}")
        if q in EXPECTED:
            print("  RESULT:", "HIT" if EXPECTED[q] in ids else "MISS")