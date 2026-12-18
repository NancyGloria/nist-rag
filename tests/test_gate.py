from eval.gate import evaluate_gate

TH = {
    "min_faithfulness_mean": 0.85,
    "max_false_answers": 0,
    "max_false_refusal_rate": 0.15,
    "max_infra_failure_rate": 0.20,
}


def make(**changes):
    summary = {
        "questions": 10, "generation_errors": 0, "judge_failures": 0,
        "faithfulness_mean": 0.95, "false_answers": 0,
        "answerable_checked": 8, "false_refusals": 0,
    }
    summary.update(changes)
    return summary


def test_clean_run_passes():
    assert evaluate_gate(make(), TH) == ([], [])


def test_answering_an_unanswerable_question_is_a_quality_failure():
    quality, infra = evaluate_gate(make(false_answers=1), TH)
    assert quality and not infra


def test_low_faithfulness_is_a_quality_failure():
    quality, infra = evaluate_gate(make(faithfulness_mean=0.6), TH)
    assert quality and not infra


def test_too_many_false_refusals_is_a_quality_failure():
    quality, infra = evaluate_gate(make(false_refusals=3), TH)
    assert quality and not infra


def test_many_judge_failures_is_an_infrastructure_failure():
    quality, infra = evaluate_gate(make(judge_failures=4), TH)
    assert infra and not quality


def test_no_scores_at_all_is_an_infrastructure_failure():
    quality, infra = evaluate_gate(make(faithfulness_mean=None), TH)
    assert infra