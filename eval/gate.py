from pathlib import Path

import yaml

THRESHOLDS_FILE = Path(__file__).parent / "thresholds.yaml"


def load_thresholds():
    with open(THRESHOLDS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_gate(summary, th):
    """Return (quality_problems, infrastructure_problems) as lists of messages."""
    quality, infra = [], []
    n = summary["questions"]

    errors = summary["generation_errors"] + (summary["judge_failures"] or 0)
    if n and errors / n > th["max_infra_failure_rate"]:
        infra.append(f"{errors} of {n} questions hit generation or judge errors")

    mean = summary["faithfulness_mean"]
    if mean is None:
        infra.append("no faithfulness score could be computed")
    elif mean < th["min_faithfulness_mean"]:
        quality.append(f"faithfulness mean {mean} is below {th['min_faithfulness_mean']}")

    if summary["false_answers"] > th["max_false_answers"]:
        quality.append(
            f"{summary['false_answers']} unanswerable question(s) were answered "
            f"(allowed: {th['max_false_answers']})"
        )

    checked = summary["answerable_checked"]
    if checked:
        rate = summary["false_refusals"] / checked
        if rate > th["max_false_refusal_rate"]:
            quality.append(
                f"{summary['false_refusals']} of {checked} answerable questions were declined "
                f"({rate:.0%}, allowed: {th['max_false_refusal_rate']:.0%})"
            )
    return quality, infra