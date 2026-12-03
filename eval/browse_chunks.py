from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import chunk_documents

OUT = "eval/chunks_dump.txt"

if __name__ == "__main__":
    chunks = chunk_documents(load_pdfs())
    with open(OUT, "w", encoding="utf-8") as f:
        for c in chunks:
            m = c.metadata
            f.write("=" * 80 + "\n")
            f.write(f"{m['chunk_id']} | {m['source']} | PDF p.{m['page']} (printed {m['page_label']})\n")
            f.write("=" * 80 + "\n")
            f.write(c.page_content.strip() + "\n\n")
    print(f"Wrote {len(chunks)} chunks to {OUT}")