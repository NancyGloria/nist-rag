from src.retrieval.vector_store import load_vector_store


def retrieve(store, query: str, k: int = 5):
    """Return the top-k most similar chunks with their distance scores."""
    return store.similarity_search_with_score(query, k=k)


if __name__ == "__main__":
    store = load_vector_store()
    test_queries = [
        "What are the characteristics of trustworthy AI systems?",   # meaning-based
        "GOVERN 1.1",                                                # exact identifier
        "PO.1.1",                                                    # exact identifier
        "What is the capital of France?",                            # not in corpus
    ]
    for q in test_queries:
        print(f"\n=== {q}")
        for doc, dist in retrieve(store, q):
            m = doc.metadata
            print(f"  dist={dist:.3f} | {m['chunk_id']} | PDF p.{m['page']} (printed {m['page_label']})")
            print("    " + doc.page_content[:150].replace("\n", " "))