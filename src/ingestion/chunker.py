from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.loader import load_pdfs

TOKENIZER_NAME = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
CHUNK_SIZE = 500      # tokens: bottom of transcript's 500-800 range; fits model limit of 512
CHUNK_OVERLAP = 100   # tokens (transcript: ~100)


def get_tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def chunk_documents(docs):
    tokenizer = get_tokenizer()
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"{c.metadata['source']}-p{c.metadata['page']}-c{i}"
    return chunks


if __name__ == "__main__":
    docs = load_pdfs()
    chunks = chunk_documents(docs)
    tok = get_tokenizer()
    lengths = [len(tok.encode(c.page_content)) for c in chunks]

    print(f"Pages loaded: {len(docs)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Tokens per chunk -> min: {min(lengths)}, "
          f"avg: {sum(lengths) // len(lengths)}, max: {max(lengths)}")
    print(f"Chunks over 512 tokens: {sum(l > 512 for l in lengths)}")
    print(f"Chunks under 100 tokens: {sum(l < 100 for l in lengths)}")
    print("\n--- Sample chunk ---")
    print(chunks[10].page_content[:500])
    print(chunks[10].metadata)