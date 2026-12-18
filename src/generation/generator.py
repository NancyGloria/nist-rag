import re
import sys

from langchain_ollama import ChatOllama

from src.config.prompt_loader import get_prompt
from src.retrieval.vector_store import load_vector_store
from src.retrieval.retriever import retrieve

LLM_MODEL = "llama3.2"
TOP_K = 5

prompt, PROMPT_VERSION = get_prompt()


def format_context(results):
    """Number each retrieved chunk so the model can cite it as [1], [2], ..."""
    parts = []
    for i, (doc, _) in enumerate(results, start=1):
        m = doc.metadata
        parts.append(f"[{i}] ({m['source']}, p.{m['page']})\n{doc.page_content}")
    return "\n\n".join(parts)


CITATION_PATTERNS = [
    re.compile(r"\[([\d,\s]+)\]"),                    # [1] or [1, 3]
    re.compile(r"【\s*(\d+)\s*(?:†[^】]*)?】"),          # 【1】 or 【2†L1-L9】
]


def cited_numbers(text):
    """Find passage numbers cited in the answer. Accepts [1], [1, 3], 【1】 and 【2†L1-L9】."""
    nums = set()
    for pattern in CITATION_PATTERNS:
        for group in pattern.findall(text):
            nums.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(nums)


def answer(question, store, llm):
    results = retrieve(store, question, k=TOP_K)
    response = (prompt | llm).invoke(
        {"context": format_context(results), "question": question}
    )
    return response.content, results


def show(question, store, llm):
    text, results = answer(question, store, llm)
    print(f"\n=== {question}\n")
    print(text)

    print("\n--- Retrieved chunks ---")
    for i, (doc, dist) in enumerate(results, start=1):
        print(f"  [{i}] dist={dist:.3f} | {doc.metadata['chunk_id']}")

    cited = cited_numbers(text)
    print("\n--- Sources cited ---")
    if not cited:
        print("  (no citations found in the answer)")
    for n in cited:
        if 1 <= n <= len(results):
            doc, dist = results[n - 1]
            m = doc.metadata
            print(f"  [{n}] {m['source']} | PDF p.{m['page']} (printed {m['page_label']}) | {m['chunk_id']}")
            print("      " + doc.page_content[:200].replace("\n", " ") + "...")
        else:
            print(f"  [{n}] INVALID: the model cited a passage that doesn't exist")


if __name__ == "__main__":
    store = load_vector_store()
    llm = ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=4096)
    questions = sys.argv[1:] or [
        "What are the characteristics of trustworthy AI systems?",
        "What does practice PO.1.1 say?",
        "What is the capital of France?",
    ]
    for q in questions:
        show(q, store, llm)