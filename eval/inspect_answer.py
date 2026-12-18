import json
import sys
from pathlib import Path

from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_pdfs

RESULTS_DIR = Path("eval/results")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m eval.inspect_answer q019 [results_file.json]")
    qid = sys.argv[1]
    files = [Path(sys.argv[2])] if len(sys.argv) > 2 else sorted(RESULTS_DIR.glob("run_*.json"), reverse=True)

    row = path = None
    for path in files:
        run = json.loads(path.read_text(encoding="utf-8"))
        row = next((r for r in run["rows"] if r["id"] == qid), None)
        if row is not None:
            break
    if row is None:
        raise SystemExit(f"{qid} not found")

    print(f"Run file: {path.name}")
    print(f"Question: {row['question']}")
    print(f"Status: {row['status']} | faithfulness: {row['faithfulness']}")
    print("\nANSWER:\n" + row["answer"])

    ids = row.get("retrieved_ids")
    if not ids:
        raise SystemExit("\n(This run did not save retrieved_ids, so the chunks cannot be shown.)")
    chunks = {c.metadata["chunk_id"]: c for c in chunk_documents(load_pdfs())}
    for i, cid in enumerate(ids, start=1):
        m = chunks[cid].metadata
        print("\n" + "=" * 70)
        print(f"[{i}] {cid} | PDF p.{m['page']}")
        print(chunks[cid].page_content.strip())


if __name__ == "__main__":
    main()