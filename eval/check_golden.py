import json
import sys
from collections import Counter
from pathlib import Path

PATH = Path("eval/golden_set.json")
REQUIRED = ["id", "question", "reference_answer", "source", "pdf_pages", "answerable", "type"]
TYPES = {"identifier", "semantic", "unanswerable"}


def main():
    try:
        data = json.loads(PATH.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Cannot read {PATH}: {e}")
        sys.exit(1)

    problems = []
    id_counts = Counter(item.get("id") for item in data)

    for i, item in enumerate(data):
        label = item.get("id", f"item #{i}")
        for key in REQUIRED:
            if key not in item:
                problems.append(f"{label}: missing '{key}'")
        if id_counts[item.get("id")] > 1:
            problems.append(f"{label}: duplicate id")
        if item.get("type") not in TYPES:
            problems.append(f"{label}: type must be one of {sorted(TYPES)}")

        if item.get("answerable"):
            ref = item.get("reference_answer") or ""
            if not ref.strip() or ref.strip().startswith("<"):
                problems.append(f"{label}: reference_answer is empty or still a placeholder")
            if ref != ref.strip():
                problems.append(f"{label}: reference_answer has leading or trailing spaces")
            if not item.get("source") or not (Path("data") / item["source"]).exists():
                problems.append(f"{label}: source file not found in data/")
            pages = item.get("pdf_pages")
            if not (isinstance(pages, list) and pages and all(isinstance(p, int) for p in pages)):
                problems.append(f"{label}: pdf_pages must be a non-empty list of numbers, e.g. [18] or [18, 19]")
            if item.get("type") == "unanswerable":
                problems.append(f"{label}: answerable is true but type is 'unanswerable'")
        else:
            if item.get("source") or item.get("pdf_pages") or item.get("reference_answer"):
                problems.append(f"{label}: unanswerable items must have null source, pdf_pages and answer")
            if item.get("type") != "unanswerable":
                problems.append(f"{label}: answerable is false but type is not 'unanswerable'")

    print(f"{len(data)} items | by type: {dict(Counter(d.get('type') for d in data))}")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("Structure looks valid. (This checks format only, not whether the answers are correct.)")


if __name__ == "__main__":
    main()