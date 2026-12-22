import json
import re
import sys
from pathlib import Path

GOLDEN = Path("eval/golden_set.json")
RESULTS_DIR = Path("eval/results")


def norm(text):
    text = text.lower()
    text = re.sub(r"[\u2010-\u2015\-]", " ", text)  # hyphens and dashes
    return re.sub(r"\s+", " ", text).strip()


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        files = sorted(RESULTS_DIR.glob("run_*.json"))
        if not files:
            raise SystemExit("No results found in eval/results/")
        path = files[-1]

    golden = {i["id"]: i for i in json.loads(GOLDEN.read_text(encoding="utf-8"))}
    run = json.loads(path.read_text(encoding="utf-8"))
    print(f"Run file: {path.name}")

    checked = complete = 0
    for row in run["rows"]:
        terms = golden.get(row["id"], {}).get("must_include")
        if not terms:
            continue
        if row["status"] != "answered":
            print(f"{row['id']:6} not answered ({row['status']})")
            continue
        text = norm(row["answer"])
        missing = [t for t in terms if norm(t) not in text]
        checked += 1
        complete += not missing
        print(f"{row['id']:6} " + ("complete" if not missing else "MISSING: " + ", ".join(missing)))

    print(f"\nComplete: {complete}/{checked} answered questions that have must_include terms")


if __name__ == "__main__":
    main()