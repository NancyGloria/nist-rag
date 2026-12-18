import json
import sys
from pathlib import Path

RESULTS_DIR = Path("eval/results")


def cell(row):
    if row is None:
        return "-"
    if row["faithfulness"] is not None:
        return f"{row['faithfulness']:.3f}"
    if row["status"] == "answered":
        return "NOSCORE"
    return "declined"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    files = sorted(RESULTS_DIR.glob("run_*.json"))[-n:]
    if not files:
        raise SystemExit("No results found in eval/results/")
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]

    ids = []
    for run in runs:
        for r in run["rows"]:
            if r["id"] not in ids:
                ids.append(r["id"])

    print("Runs:", ", ".join(f.name for f in files))
    print(f"\n{'id':6} {'type':13} " + " ".join(f"run{i + 1:<8}" for i in range(len(runs))) + " changed?")
    changed = 0
    for qid in ids:
        rows = [next((r for r in run["rows"] if r["id"] == qid), None) for run in runs]
        cells = [cell(r) for r in rows]
        differs = len(set(cells)) > 1
        changed += differs
        qtype = next((r["type"] for r in rows if r), "")
        print(f"{qid:6} {qtype:13} " + " ".join(f"{c:<11}" for c in cells) + (" <--" if differs else ""))

    print()
    for i, run in enumerate(runs, start=1):
        s = run["summary"]
        print(f"run{i}: behaved_correctly {s['behaved_correctly']} | answered {s['answered']} | "
              f"faithfulness mean {s['faithfulness_mean']} over {s['faithfulness_scored']} scored")
    print(f"\nQuestions whose result differs between runs: {changed}/{len(ids)}")


if __name__ == "__main__":
    main()