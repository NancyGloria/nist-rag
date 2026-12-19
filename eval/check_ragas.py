import sys
import time

from ragas.metrics.collections import Faithfulness

from src.config.llm_factory import get_ragas_llm, load_models

QUESTION = "Where and when was Einstein born?"
CONTEXT = ["Albert Einstein was a theoretical physicist. He was born in Germany on 14 March 1879."]
CASES = [
    ("fully supported (expect 1.0)", "Einstein was born in Germany on 14 March 1879."),
    ("one wrong claim (expect about 0.5)", "Einstein was born in Germany on 20 March 1879."),
    ("unsupported claim (expect low)", "Einstein was born in France and won a gold medal in swimming."),
]

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else load_models()["judge"]["model"]
    print(f"Judge model: {model}")
    for label, response in CASES:
        # A fresh judge client per call: reusing one fails with 'Event loop is closed'.
        metric = Faithfulness(llm=get_ragas_llm(model))
        t0 = time.perf_counter()
        try:
            result = metric.score(user_input=QUESTION, response=response, retrieved_contexts=CONTEXT)
            print(f"{label}: score={result.value} ({time.perf_counter() - t0:.1f}s)")
        except Exception as e:
            print(f"{label}: FAILED {type(e).__name__}: {str(e)[:300]}")