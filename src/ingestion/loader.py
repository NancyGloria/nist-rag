from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_pdfs(data_dir: str = "data"):
    """Load every PDF in data_dir, one Document per page, with clean metadata."""
    docs = []
    for pdf in sorted(Path(data_dir).glob("*.pdf")):
        pages = PyPDFLoader(str(pdf)).load()
        for p in pages:
            p.metadata = {
                "source": pdf.name,
                "title": p.metadata.get("title") or pdf.stem,
                "page": p.metadata.get("page", 0) + 1,        # PDF page, 1-based
                "page_label": str(p.metadata.get("page_label", "")),  # printed page
            }
        docs.extend(pages)
    return docs