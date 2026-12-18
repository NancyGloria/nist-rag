import json
import sys
import time
from pathlib import Path

from src.config.llm_factory import get_chat_model
from src.generation.generator import cited_numbers
from src.generation.pipeline import answer_question
from src.retrieval.hybrid_retriever import build_hybrid
from src.retrieval.reranker import Reranker

GOLDEN = Path("eval/golden_set.json")
DEFAULT_IDS = ["q005", "q006", "q010", "q011", "q015", "q016"]


def main():
    ids = sys.argv[1:] or DEFAULT_IDS
    golden = {i["id"]: i for i in json.loads(GOLDEN.read_text(encoding="utf-8"))}
    hybrid = build_hybrid()
    reranker = Reranker()
    llm = get_chat_model("generator")

    for n, qid in enumerate(ids):
        if n:
            time.sleep(10)
        r = answer_question(golden[qid]["question"], hybrid, reranker, llm)
        text = r.get("rejected_text") or r["answer"]
        print("=" * 70)
        print(qid, "|", golden[qid]["question"])
        print("status:", r["status"])
        print("FULL TEXT:\n" + text)
        print("cited numbers found:", cited_numbers(text), "| chunks given:", len(r["retrieved"]))
        print("last 80 characters, exactly:", repr(text[-80:]))


if __name__ == "__main__":
    main()