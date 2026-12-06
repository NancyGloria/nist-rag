import argparse

from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import chunk_documents


def main():
    ap = argparse.ArgumentParser(description="Find terms in the chunked corpus.")
    ap.add_argument("terms", nargs="+", help="one or more terms (case-insensitive)")
    ap.add_argument("--show", action="store_true", help="print text starting at the first match in each chunk")
    args = ap.parse_args()

    chunks = chunk_documents(load_pdfs())
    flat = [(c, " ".join(c.page_content.split())) for c in chunks]

    for term in args.terms:
        t = term.lower()
        hits = [(c, text) for c, text in flat if t in text.lower()]
        print("=" * 70)
        if not hits:
            print(f"'{term}': NOT FOUND in any chunk")
            continue
        print(f"'{term}': found in {len(hits)} chunk(s)")
        for c, text in hits:
            m = c.metadata
            print(f"  {m['source']} | PDF p.{m['page']} (printed {m['page_label']}) | {m['chunk_id']}")
            if args.show:
                i = text.lower().find(t)
                print("     " + text[i:i + 500])


if __name__ == "__main__":
    main()