import sys
from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import chunk_documents

term = sys.argv[1]
chunks = chunk_documents(load_pdfs())
hits = [c for c in chunks if term in c.page_content]
print(f"'{term}' appears in {len(hits)} chunks:")
for c in hits:
    m = c.metadata
    print(f"  {m['source']} | PDF p.{m['page']} | {m['chunk_id']}")