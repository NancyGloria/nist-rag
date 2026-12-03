import re
import sys

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src.retrieval.vector_store import load_vector_store
from src.retrieval.retriever import retrieve

LLM_MODEL = "llama3.2"
TOP_K = 5

# Prompt lives here for Phase 1. In Phase 2 we move it into a versioned config file.
SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages provided.
Rules:
- Use only information stated in the passages. Do not use outside knowledge.
- After each claim, cite the passage number in square brackets, like [1] or [2].
- If the passages do not contain the answer, reply exactly: I cannot answer this from the provided documents.
- Be concise."""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context passages:\n\n{context}\n\nQuestion: {question}"),
])


def format_context(results):
    """Number each retrieved chunk so the model can cite it as [1], [2], ..."""
    parts = []
    for i, (doc, _) in enumerate(results, start=1):
        m = doc.metadata
        parts.append(f"[{i}] ({m['source']}, p.{m['page']})\n{doc.page_content}")
    return "\n\n".join(parts)


def cited_numbers(text):
    """Find passage numbers the model cited, e.g. [1] or [1, 3]."""
    nums = set()
    for group in re.findall(r"\[([\d,\s]+)\]", text):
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