from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import chunk_documents

EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
PERSIST_DIR = "chroma_db"
COLLECTION = "nist_docs"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store():
    """Load, chunk, embed, and store everything in ChromaDB."""
    docs = load_pdfs()
    chunks = chunk_documents(docs)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION,
        persist_directory=PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},
        ids=[c.metadata["chunk_id"] for c in chunks],
    )
    print(f"Stored {len(chunks)} chunks in '{PERSIST_DIR}/'")
    return store


def load_vector_store():
    """Open the already-built store."""
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=PERSIST_DIR,
    )


if __name__ == "__main__":
    build_vector_store()